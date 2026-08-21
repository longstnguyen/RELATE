#!/usr/bin/env python
"""Hybrid BM25 + dense bang Reciprocal Rank Fusion.

Vi sao dang lam: dense retriever cua ta dat 0.4027 con BM25 0.5915 — thua 32%.
Nhung hai he MAC LOI KHAC NHAU: BM25 khop tu vung chinh xac, dense khop ngu nghia.
O ngon ngu low-resource, ket hop hai loai tin hieu thuong vuot han ca hai — day la
cach lam chuan trong MIRACL, khong phai thu doan.

RRF khong can chuan hoa diem (diem ColBERT va diem BM25 khong cung thang do):
    score(d) = sum_i  1 / (k + rank_i(d))
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from xir.eval.baselines import BM25, tokenize
from xir.eval.miracl import evaluate, load_corpus, load_qrels, load_topics


def rrf(runs: list[dict[str, list[str]]], k: int = 60, weights: list[float] | None = None
        ) -> dict[str, list[str]]:
    """Gop nhieu ranking. k=60 la gia tri chuan trong tai lieu RRF."""
    weights = weights or [1.0] * len(runs)
    out: dict[str, list[str]] = {}
    qids = set().union(*[set(r) for r in runs])
    for q in qids:
        sc: dict[str, float] = defaultdict(float)
        for run, w in zip(runs, weights):
            for rank, d in enumerate(run.get(q, [])):
                sc[d] += w / (k + rank + 1)
        out[q] = [d for d, _ in sorted(sc.items(), key=lambda x: -x[1])[:100]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense-run", required=True,
                    help="jsonl {qid: [docid,...]} tu run_eval --dump-run")
    ap.add_argument("--lang", default="yo")
    ap.add_argument("--data", default="data/raw/miracl")
    ap.add_argument("--queries-file", default=None)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--weights", nargs=2, type=float, default=[1.0, 1.0],
                    metavar=("W_DENSE", "W_BM25"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="runs/eval_hybrid.jsonl")
    a = ap.parse_args()

    root = Path(a.data) / a.lang
    topics = load_topics(a.queries_file or (root / "topics.tsv"))
    qrels = load_qrels(root / "qrels.tsv")
    docids, texts = load_corpus(root / "corpus.jsonl")
    topics = {q: t for q, t in topics.items() if q in qrels}

    dense_run = json.loads(Path(a.dense_run).read_text(encoding="utf-8"))
    print(f"dense run: {len(dense_run)} query")

    bm = BM25([tokenize(t) for t in texts])
    bm25_run = {q: [docids[i] for i in bm.search(tokenize(t))] for q, t in topics.items()}

    m_d = evaluate(dense_run, qrels)
    m_b = evaluate(bm25_run, qrels)
    fused = rrf([dense_run, bm25_run], k=a.k, weights=a.weights)
    m_h = evaluate(fused, qrels)

    print(f"\n{'he':22}{'nDCG@10':>10}{'R@100':>10}")
    print("-" * 42)
    for name, m in [("dense", m_d), ("BM25", m_b), ("HYBRID (RRF)", m_h)]:
        print(f"{name:22}{m['nDCG@10']:>10.4f}{m['R@100']:>10.4f}")
    best = max(m_d["nDCG@10"], m_b["nDCG@10"])
    print(f"\nhybrid so voi he tot nhat: {100*(m_h['nDCG@10']-best)/best:+.1f}%")

    rec = {"tag": a.tag or f"hybrid_{a.lang}", "lang": a.lang,
           "k": a.k, "weights": a.weights,
           "nDCG@10": m_h["nDCG@10"], "R@100": m_h["R@100"],
           "n_queries": m_h["n_queries"],
           "dense_nDCG@10": m_d["nDCG@10"], "bm25_nDCG@10": m_b["nDCG@10"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(a.out).open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
