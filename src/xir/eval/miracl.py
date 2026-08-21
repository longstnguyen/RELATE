"""Doc MIRACL va tinh metric chuan (nDCG@10, Recall@100)."""

from __future__ import annotations

import json
import math
from pathlib import Path


def load_topics(path: str | Path) -> dict[str, str]:
    """topics.tsv: <qid>\\t<query>"""
    out = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """qrels.tsv: <qid> <Q0> <docid> <rel>"""
    out: dict[str, dict[str, int]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                out.setdefault(p[0], {})[p[2]] = int(p[3])
    return out


def load_corpus(path: str | Path) -> tuple[list[str], list[str]]:
    """corpus.jsonl -> (docids, texts). MIRACL noi title va text."""
    ids, texts = [], []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids.append(r["docid"])
            title = (r.get("title") or "").strip()
            body = (r.get("text") or "").strip()
            texts.append(f"{title} {body}".strip() if title else body)
    return ids, texts


def ndcg_at_k(ranked: list[str], rel: dict[str, int], k: int = 10) -> float:
    dcg = sum(
        (2 ** rel.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k])
    )
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked: list[str], rel: dict[str, int], k: int = 100) -> float:
    pos = {d for d, r in rel.items() if r > 0}
    if not pos:
        return 0.0
    return len(pos & set(ranked[:k])) / len(pos)


def evaluate(
    run: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    require_complete: bool = True,
) -> dict[str, float]:
    """run: qid -> danh sach docid da xep hang.

    Tra ve ca diem TUNG QUERY (`per_query`) — bat buoc phai co de kiem dinh
    thong ke sau nay. MIRACL-yo dev chi 119 query nen khoang tin cay rat rong;
    bao cao trung binh khong kem significance test la khong du.
    """
    missing = sorted(set(qrels) - set(run))
    if require_complete and missing:
        raise ValueError(
            f"run thieu {len(missing)}/{len(qrels)} judged queries; "
            f"vi du={missing[:5]}"
        )
    qs = [q for q in qrels if q in run]
    if not qs:
        return {"nDCG@10": 0.0, "R@100": 0.0, "n_queries": 0, "per_query": {}}
    per = {q: {"ndcg10": ndcg_at_k(run[q], qrels[q], 10),
               "ndcg20": ndcg_at_k(run[q], qrels[q], 20),
               "r100": recall_at_k(run[q], qrels[q], 100)} for q in qs}
    return {
        "nDCG@10": sum(v["ndcg10"] for v in per.values()) / len(qs),
        "nDCG@20": sum(v["ndcg20"] for v in per.values()) / len(qs),
        "R@100": sum(v["r100"] for v in per.values()) / len(qs),
        "n_queries": len(qs),
        "per_query": per,
    }
