#!/usr/bin/env python
"""Khoang tin cay bootstrap + paired randomization giua cac cau hinh.

Bat buoc phai co: MIRACL-yo dev chi 119 query. Chenh lech 0.3342 vs 0.4027 nghe
to nhung voi n=119 thi khoang tin cay rat rong — bao cao trung binh khong kem
kiem dinh la khong du cho phan bien.

Paired bootstrap duoc dung de lay 95% CI. P-value cua H0 dung paired sign-flip:
duoi H0, dau cua tung hieu per-query co the doi ngau nhien. Ban cu dem bootstrap
distribution (centered quanh observed effect) qua 0 va goi do la null p-value;
do khong phai la kiem dinh H0.
"""

from __future__ import annotations

import argparse
import json
import random
import time
import unicodedata
from pathlib import Path

import numpy as np

from xir.eval.miracl import evaluate, load_corpus, load_qrels, load_topics


def read_text_retry(path: str | Path, attempts: int = 600, delay: float = 0.2) -> str:
    """Read a small evidence artifact robustly on occasionally flaky storage."""
    target = Path(path)
    last_error: OSError | None = None
    for attempt in range(attempts):
        try:
            return target.read_text(encoding="utf-8")
        except OSError as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(delay)
    raise RuntimeError(
        f"could not read evidence artifact after {attempts} attempts: {target}"
    ) from last_error


def read_json_retry(path: str | Path, attempts: int = 600, delay: float = 0.2):
    """Read and parse JSON, retrying transient missing/partial-file states."""
    target = Path(path)
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return json.loads(read_text_retry(target, attempts=1))
        except (OSError, RuntimeError, json.JSONDecodeError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(delay)
    raise RuntimeError(
        f"could not parse evidence artifact after {attempts} attempts: {target}"
    ) from last_error


def paired_bootstrap(
    a: list[float],
    b: list[float],
    clusters: list[list[int]],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Tra ve observed difference va percentile bootstrap 95% CI."""
    rng = random.Random(seed)
    diffs = [x - y for x, y in zip(a, b)]
    obs = sum(diffs) / len(diffs)
    boots = []
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        values = [diffs[i] for cluster in picked for i in cluster]
        boots.append(sum(values) / len(values))
    boots.sort()
    return {
        "diff": obs,
        "ci_low": boots[int(0.025 * n_boot)],
        "ci_high": boots[int(0.975 * n_boot)],
    }


def paired_sign_flip(
    a: list[float],
    b: list[float],
    clusters: list[list[int]],
    n_perm: int = 100000,
    seed: int = 0,
    chunk: int = 10000,
) -> float:
    """Two-sided Monte Carlo paired randomization p-value.

    Cong them 1 vao tu/mau so de p khong bao gio bang 0 do Monte Carlo.
    """
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    obs = abs(float(d.mean()))
    cluster_sums = np.asarray(
        [sum(d[i] for i in cluster) for cluster in clusters],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    extreme = 0
    done = 0
    while done < n_perm:
        n = min(chunk, n_perm - done)
        signs = rng.integers(0, 2, size=(n, len(clusters)), dtype=np.int8)
        signs = signs * 2 - 1
        null = np.abs((signs * cluster_sums).sum(axis=1) / d.size)
        extreme += int(np.count_nonzero(null >= obs - 1e-15))
        done += n
    return (extreme + 1) / (n_perm + 1)


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise-error adjusted p-values, tra ve theo thu tu goc."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def normalized_query(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    metavar="TAG=PATH", help="vd ours=runs/run_dense_align.json")
    ap.add_argument("--lang", default="yo")
    ap.add_argument("--data", default="data/raw/miracl")
    ap.add_argument("--metric", default="ndcg10", choices=["ndcg10", "ndcg20", "r100"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-perm", type=int, default=100000)
    ap.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="A:B",
        help="primary comparison khai bao truoc; lap lai option. Mac dinh = moi cap.",
    )
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = Path(a.data) / a.lang
    qrels = load_qrels(root / "qrels.tsv")
    topics = load_topics(root / "topics.tsv")

    # Resolve and read every artifact before metric computation.  Besides being
    # faster to fail, this prevents a later relative-path lookup from depending
    # on any library-side working-directory change.
    loaded_runs = []
    for spec in a.runs:
        tag, path = spec.split("=", 1)
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = Path.cwd() / target
        loaded_runs.append((tag, read_json_retry(target)))

    per: dict[str, dict[str, float]] = {}
    for tag, run in loaded_runs:
        m = evaluate(run, qrels)
        per[tag] = {q: v[a.metric] for q, v in m["per_query"].items()}
        aggregate = {"ndcg10": "nDCG@10", "ndcg20": "nDCG@20", "r100": "R@100"}[a.metric]
        print(f"{tag:24} {a.metric} = {m[aggregate]:.4f} "
              f"(n={m['n_queries']})")

    tags = list(per)
    qids = sorted(set.intersection(*[set(per[t]) for t in tags]))
    expected = set(qrels)
    for tag in tags:
        if set(per[tag]) != expected:
            raise SystemExit(
                f"{tag} khong co dung full judged query set: "
                f"got={len(per[tag])} expected={len(expected)}"
            )
    print(f"\nso query chung: {len(qids)}")
    by_text: dict[str, list[int]] = {}
    for i, qid in enumerate(qids):
        if qid not in topics:
            raise SystemExit(f"qrels query {qid!r} khong co topic text")
        by_text.setdefault(normalized_query(topics[qid]), []).append(i)
    clusters = list(by_text.values())
    duplicate_ids = len(qids) - len(clusters)
    print(
        f"query-text clusters: {len(clusters)} "
        f"(exact-normalized duplicate IDs={duplicate_ids})"
    )
    if a.compare:
        pairs = []
        for spec in a.compare:
            A, B = spec.split(":", 1)
            if A not in per or B not in per:
                raise SystemExit(f"comparison {spec}: tag khong co trong --runs")
            pairs.append((A, B))
    else:
        pairs = [(tags[i], tags[j]) for i in range(len(tags)) for j in range(i + 1, len(tags))]

    rows = []
    for i, (A, B) in enumerate(pairs):
        av = [per[A][q] for q in qids]
        bv = [per[B][q] for q in qids]
        r = paired_bootstrap(av, bv, clusters, a.n_boot, a.seed + i)
        r["p_raw"] = paired_sign_flip(
            av, bv, clusters, a.n_perm, a.seed + i
        )
        rows.append((A, B, r))
    adjusted = holm_adjust([r["p_raw"] for _, _, r in rows])

    print(f"\n{'A vs B':>38}{'diff':>9}{'bootstrap 95% CI':>22}{'p sign':>10}{'p Holm':>10}")
    print("-" * 91)
    for (A, B, r), p_holm in zip(rows, adjusted):
        sig = "***" if p_holm < 0.001 else "**" if p_holm < 0.01 else \
              "*" if p_holm < 0.05 else "n.s."
        print(
            f"{A + ' vs ' + B:>38}{r['diff']:>+9.4f}"
            f"  [{r['ci_low']:+.4f},{r['ci_high']:+.4f}]"
            f"{r['p_raw']:>10.5f}{p_holm:>10.5f} {sig}"
        )
    print(
        "\nCI = paired cluster bootstrap; p = two-sided paired cluster sign-flip; "
        "cluster = exact-normalized query text; Holm tren cac dong tren."
    )


if __name__ == "__main__":
    main()
