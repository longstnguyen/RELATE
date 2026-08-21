#!/usr/bin/env python
"""Exact-normalized overlap audit for language/retriever train vs final eval."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def digest(text: str) -> bytes:
    return hashlib.sha256(norm(text).encode()).digest()


def load_topics(path: Path) -> dict[bytes, set[str]]:
    out: dict[bytes, set[str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, text = line.rstrip("\n").split("\t", 1)
            out.setdefault(digest(text), set()).add(qid)
    return out


def audit_corpus(
    path: Path,
    mono: set[bytes],
    parallel_en: set[bytes],
    parallel_yo: set[bytes],
    judged: set[str],
    positive: set[str],
) -> dict[str, int]:
    """Stream corpus overlap without materializing millions of doc-id sets.

    The old implementation retained ``hash -> set(docids)`` for the complete
    4.9M-passage Chinese corpus. Two concurrent audits consumed multiple GiB
    even though the scientific question only needs train/eval intersections.
    Keep only the (normally tiny) intersecting hashes and counters.
    """
    n_doc_ids = 0
    mono_hits: set[bytes] = set()
    parallel_yo_hits: set[bytes] = set()
    parallel_en_hits: set[bytes] = set()
    mono_judged_ids: set[str] = set()
    mono_positive_ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n_doc_ids += 1
            text = " ".join(
                value
                for value in (
                    (row.get("title") or "").strip(),
                    (row.get("text") or "").strip(),
                )
                if value
            )
            key = digest(text)
            docid = row["docid"]
            if key in mono:
                mono_hits.add(key)
                if docid in judged:
                    mono_judged_ids.add(docid)
                if docid in positive:
                    mono_positive_ids.add(docid)
            if key in parallel_yo:
                parallel_yo_hits.add(key)
            if key in parallel_en:
                parallel_en_hits.add(key)
    return {
        "n_doc_ids": n_doc_ids,
        "doc_texts_in_mono": len(mono_hits),
        "doc_texts_in_parallel_yo": len(parallel_yo_hits),
        "doc_texts_in_parallel_en": len(parallel_en_hits),
        "doc_in_mono_and_judged": len(mono_judged_ids),
        "doc_in_mono_and_positive": len(mono_positive_ids),
    }


def load_qrels(path: Path) -> tuple[set[str], set[str]]:
    judged, positive = set(), set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            _qid, _, docid, rel = line.split()
            judged.add(docid)
            if int(rel) > 0:
                positive.add(docid)
    return judged, positive


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mono", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--msmarco", default="data/proc/msmarco_distill.jsonl")
    ap.add_argument(
        "--dataset",
        action="append",
        default=[],
        metavar="NAME=ROOT",
        help=(
            "ROOT is either a language directory containing topics.tsv, "
            "corpus.jsonl and qrels.tsv, or a legacy parent containing yo/"
        ),
    )
    ap.add_argument("--out", default="runs/data_overlap_audit.json")
    a = ap.parse_args()
    specs = a.dataset or [
        "miracl=data/raw/miracl",
        "ciral=data/raw/ciral",
    ]

    mono = set()
    with Path(a.mono).open(encoding="utf-8") as f:
        for line in f:
            mono.add(digest(json.loads(line)["text"]))

    parallel_en, parallel_yo, parallel_pairs = set(), set(), set()
    held_en, held_yo, held_pairs = set(), set(), set()
    n_parallel_train = n_parallel_held = 0
    with Path(a.parallel).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            en, yo = digest(row["en"]), digest(row["yo"])
            if row.get("src") == "flores_devtest":
                n_parallel_held += 1
                held_en.add(en)
                held_yo.add(yo)
                held_pairs.add((en, yo))
                continue
            n_parallel_train += 1
            parallel_en.add(en)
            parallel_yo.add(yo)
            parallel_pairs.add((en, yo))

    records = {}
    query_hashes = {}
    for spec in specs:
        name, root_text = spec.split("=", 1)
        root = Path(root_text)
        if not (root / "topics.tsv").is_file():
            root = root / "yo"
        queries = load_topics(root / "topics.tsv")
        judged, positive = load_qrels(root / "qrels.tsv")
        corpus_audit = audit_corpus(
            root / "corpus.jsonl", mono, parallel_en, parallel_yo,
            judged, positive,
        )
        n_query_ids = sum(len(ids) for ids in queries.values())
        records[name] = {
            "root": root_text,
            "n_query_ids": n_query_ids,
            "n_unique_query_texts": len(queries),
            "duplicate_query_text_ids": n_query_ids - len(queries),
            "query_texts_in_mono": len(set(queries) & mono),
            "query_texts_in_parallel_yo": len(set(queries) & parallel_yo),
            "query_texts_in_parallel_en": len(set(queries) & parallel_en),
            **corpus_audit,
        }
        query_hashes[name] = queries

    # Only English eval topics can overlap the English MS MARCO train queries.
    # CIRAL is such a task; MIRACL-yo topics are Yoruba and are not compared.
    ciral = query_hashes.get("ciral", {})
    hits = set()
    if ciral:
        with Path(a.msmarco).open(encoding="utf-8") as f:
            for line in f:
                key = digest(json.loads(line)["query"])
                if key in ciral:
                    hits.update(ciral[key])
        records["ciral"]["query_in_msmarco_train"] = len(hits)

    result = {
        "normalization": "NFKC + lowercase + whitespace collapse + SHA256 exact match",
        "flores_devtest_excluded_from_parallel_train": True,
        "parallel": {
            "train_rows": n_parallel_train,
            "train_unique_pairs": len(parallel_pairs),
            "train_duplicate_pair_rows": n_parallel_train - len(parallel_pairs),
            "train_duplicate_en_rows": n_parallel_train - len(parallel_en),
            "train_duplicate_yo_rows": n_parallel_train - len(parallel_yo),
            "heldout_rows": n_parallel_held,
            "heldout_unique_pairs": len(held_pairs),
            "heldout_en_in_train": len(held_en & parallel_en),
            "heldout_yo_in_train": len(held_yo & parallel_yo),
            "heldout_pairs_in_train": len(held_pairs & parallel_pairs),
        },
        "datasets": records,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
