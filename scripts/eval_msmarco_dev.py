#!/usr/bin/env python
"""Evaluate retrievers on a fixed official MS MARCO top-1000 dev subset.

Unlike the old ``skip480000`` diagnostic, this uses official dev query IDs,
official candidate passages and official qrels. A deterministic manifest fixes
the query subset once for every backbone. Query text hashes are checked against
the actual training triples and any overlap is excluded before evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path

import torch
from transformers import AutoTokenizer

from xir.langs import SOURCE_LANG
from xir.modeling.retriever import XmodRetriever
from xir.modeling.xlmr_retriever import XlmrRetriever


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()


def load_qrels(path: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) < 4 or int(parts[3]) <= 0:
                continue
            out.setdefault(parts[0], set()).add(parts[2])
    return out


def training_query_hashes(path: str, cache: Path) -> set[str]:
    if cache.exists():
        return set(cache.read_text(encoding="utf-8").splitlines())
    hashes: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            hashes.add(text_hash(json.loads(line)["query"]))
            if i % 500000 == 0:
                print(f"  train query hashes: {i:,}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(sorted(hashes)) + "\n", encoding="utf-8")
    return hashes


def discover_queries(top1000: str) -> dict[str, str]:
    queries: dict[str, str] = {}
    with Path(top1000).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            qid, _pid, query, _passage = line.rstrip("\n").split("\t", 3)
            queries.setdefault(qid, query)
    return queries


def load_or_create_manifest(
    path: Path,
    top1000: str,
    qrels: dict[str, set[str]],
    train_hashes: set[str],
    n_queries: int,
) -> dict:
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["n_requested"] != n_queries:
            raise SystemExit(
                f"manifest da khoa n_requested={manifest['n_requested']}; "
                f"khong duoc doi thanh {n_queries} cung mot path"
            )
        return manifest

    queries = discover_queries(top1000)
    eligible, overlap = [], []
    for qid, query in queries.items():
        if qid not in qrels:
            continue
        item = {"qid": qid, "query_hash": text_hash(query)}
        if item["query_hash"] in train_hashes:
            overlap.append(item)
        else:
            eligible.append(item)
    eligible.sort(key=lambda x: hashlib.sha256(x["qid"].encode()).hexdigest())
    selected, seen_query_hashes = [], set()
    for item in eligible:
        if item["query_hash"] in seen_query_hashes:
            continue
        selected.append(item)
        seen_query_hashes.add(item["query_hash"])
        if len(selected) == n_queries:
            break
    if len(selected) < n_queries:
        raise SystemExit(f"chi co {len(selected)} query eligible, can {n_queries}")

    manifest = {
        "protocol": "official MS MARCO passage top1000.dev reranking",
        "selection": (
            "lowest sha256(qid) among judged, train-query-hash-disjoint candidates; "
            "one qid per unique normalized query text"
        ),
        "n_requested": n_queries,
        "n_discovered": len(queries),
        "n_train_query_hash_overlaps_excluded": len(overlap),
        "queries": selected,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_candidates(top1000: str, selected: set[str]) -> dict[str, dict]:
    rows = {qid: {"query": None, "pids": [], "passages": []} for qid in selected}
    with Path(top1000).open(encoding="utf-8", errors="replace") as f:
        for line in f:
            qid, pid, query, passage = line.rstrip("\n").split("\t", 3)
            if qid not in rows:
                continue
            row = rows[qid]
            row["query"] = query
            if pid not in row["pids"]:
                row["pids"].append(pid)
                row["passages"].append(passage)
    return rows


@torch.no_grad()
def encode(model, texts, tok, dev, max_len, bs):
    vectors, masks = [], []
    for i in range(0, len(texts), bs):
        batch = tok(
            texts[i : i + bs],
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        ).to(dev)
        vectors.append(
            model.encode(batch["input_ids"], batch["attention_mask"], SOURCE_LANG).cpu()
        )
        masks.append(batch["attention_mask"].cpu())
    return torch.cat(vectors), torch.cat(masks)


def reciprocal_rank_at_10(ranked: list[str], relevant: set[str]) -> float:
    for rank, pid in enumerate(ranked[:10], 1):
        if pid in relevant:
            return 1.0 / rank
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--top1000", default="data/raw/msmarco_dev/top1000.dev")
    ap.add_argument("--qrels", default="data/raw/msmarco_dev/qrels.dev.tsv")
    ap.add_argument("--train-triples", default="data/proc/msmarco_distill.jsonl")
    ap.add_argument("--manifest", default="data/proc/msmarco_dev_manifest_1000.json")
    ap.add_argument("--n-queries", type=int, default=1000)
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--d-len", type=int, default=180)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="runs/msmarco_dev.jsonl")
    a = ap.parse_args()

    qrels = load_qrels(a.qrels)
    # Cache key gan voi artifact train. Cache cu chi gan voi manifest nen neu
    # triples bi thay the, contamination audit van dung danh sach hash cu ma
    # khong bao loi.
    train_stat = Path(a.train_triples).stat()
    train_cache = Path(a.manifest).with_suffix(
        f".train_query_hashes.{train_stat.st_size}.{train_stat.st_mtime_ns}.txt"
    )
    train_hashes = training_query_hashes(a.train_triples, train_cache)
    manifest = load_or_create_manifest(
        Path(a.manifest), a.top1000, qrels, train_hashes, a.n_queries
    )
    selected = {item["qid"] for item in manifest["queries"]}
    rows = load_candidates(a.top1000, selected)

    ck = torch.load(a.retriever, map_location="cpu", weights_only=False)
    bb = ck.get("backbone", "xmod")
    if bb == "xlmr":
        if ck.get("adapter_architecture") != "per_language_pre_ln_v2":
            raise SystemExit("MS MARCO eval refuses legacy XLM-R adapter v1 checkpoint")
        model = XlmrRetriever(
            a.model, mode=ck["mode"], dim=ck["dim"], dtype=torch.float32,
            revision=a.model_revision,
        )
        model.add_language(SOURCE_LANG)
    else:
        model = XmodRetriever(
            a.model, mode=ck["mode"], dim=ck["dim"], dtype=torch.float32,
            revision=a.model_revision,
        )
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"checkpoint/model mismatch: missing={len(missing)} unexpected={len(unexpected)}"
        )

    dev = torch.device("cuda")
    model = model.to(dev).eval()
    tok = AutoTokenizer.from_pretrained(
        a.tokenizer or a.model,
        revision=a.tokenizer_revision or a.model_revision,
    )

    rr, r100, r1000, evaluated = [], [], [], 0
    per_query = {}
    for index, item in enumerate(manifest["queries"], 1):
        qid = item["qid"]
        row = rows[qid]
        if not row["query"] or not row["passages"]:
            continue
        if text_hash(row["query"]) in train_hashes:
            raise SystemExit(f"query contamination sau khi khoa manifest: {qid}")

        qv, _ = encode(model, [row["query"]], tok, dev, a.q_len, 1)
        dv, dm = encode(model, row["passages"], tok, dev, a.d_len, a.bs)
        parts = []
        for start in range(0, len(dv), 256):
            d = dv[start : start + 256].to(dev)
            mask = dm[start : start + 256].to(dev)
            score = model.score(qv.to(dev), d, mask if model.mode == "colbert" else None)
            parts.append(score.cpu())
        scores = torch.cat(parts, dim=1)[0]
        order = scores.argsort(descending=True).tolist()
        ranked = [row["pids"][i] for i in order]
        rel = qrels[qid]
        q_rr = reciprocal_rank_at_10(ranked, rel)
        q_r100 = float(any(pid in rel for pid in ranked[:100]))
        q_r1000 = float(any(pid in rel for pid in ranked[:1000]))
        rr.append(q_rr)
        r100.append(q_r100)
        r1000.append(q_r1000)
        per_query[qid] = {"rr10": q_rr, "r100": q_r100, "r1000": q_r1000}
        evaluated += 1
        if index % 25 == 0:
            print(
                f"{index}/{len(manifest['queries'])} "
                f"MRR@10={sum(rr)/len(rr):.4f}",
                flush=True,
            )

    rec = {
        "tag": a.tag,
        "retriever": a.retriever,
        "checkpoint_step": ck.get("step"),
        "backbone": bb,
        "model": a.model,
        "model_revision": a.model_revision,
        "tokenizer": a.tokenizer or a.model,
        "tokenizer_revision": a.tokenizer_revision or a.model_revision,
        "protocol": manifest["protocol"],
        "manifest": a.manifest,
        "n_queries": evaluated,
        "MRR@10": sum(rr) / len(rr),
        "Recall@100": sum(r100) / len(r100),
        "Recall@1000": sum(r1000) / len(r1000),
        "train_query_hash_overlaps_excluded": manifest[
            "n_train_query_hash_overlaps_excluded"
        ],
        "per_query": per_query,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "per_query"}, indent=2))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
