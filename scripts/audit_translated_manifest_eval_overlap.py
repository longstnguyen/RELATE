#!/usr/bin/env python3
"""Audit translated-supervision manifests against locked evaluation text."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text: str) -> str:
    return hashlib.sha256(canonical(text).encode("utf-8")).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def topics(path: Path) -> set[str]:
    result = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                _qid, text = line.rstrip("\n").split("\t", 1)
                result.add(digest(text))
    return result


def qrels(path: Path) -> tuple[set[str], set[str]]:
    judged, positive = set(), set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            _qid, _iteration, docid, relevance = line.split()
            judged.add(docid)
            if int(relevance) > 0:
                positive.add(docid)
    return judged, positive


def eval_hashes(root: Path) -> tuple[set[str], set[str], set[str]]:
    query_hashes = topics(root / "topics.tsv")
    judged_ids, positive_ids = qrels(root / "qrels.tsv")
    judged_hashes, positive_hashes = set(), set()
    with (root / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            docid = str(row["docid"])
            if docid not in judged_ids:
                continue
            text = " ".join(
                value
                for value in (
                    (row.get("title") or "").strip(),
                    (row.get("text") or "").strip(),
                )
                if value
            )
            key = digest(text)
            judged_hashes.add(key)
            if docid in positive_ids:
                positive_hashes.add(key)
    return query_hashes, judged_hashes, positive_hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    target_query, target_judged, target_positive = eval_hashes(args.target_root)
    if args.source_root:
        source_query, source_judged, source_positive = eval_hashes(args.source_root)
    else:
        source_query = source_judged = source_positive = set()

    counts = {
        "target_query_overlap_rows": 0,
        "target_judged_doc_overlap_rows": 0,
        "target_positive_doc_overlap_rows": 0,
        "source_query_overlap_rows": 0,
        "source_judged_doc_overlap_rows": 0,
        "source_positive_doc_overlap_rows": 0,
    }
    examples: dict[str, list[int]] = {key: [] for key in counts}
    rows = active_rows = 0
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            if row.get("split") not in {"train", "dev"}:
                continue
            active_rows += 1
            source = {digest(row[key]) for key in ("q_en", "d_en", "n_en")}
            target = {digest(row[key]) for key in ("q_yo", "d_yo", "n_yo")}
            flags = {
                "target_query_overlap_rows": bool(target & target_query),
                "target_judged_doc_overlap_rows": bool(target & target_judged),
                "target_positive_doc_overlap_rows": bool(target & target_positive),
                "source_query_overlap_rows": bool(source & source_query),
                "source_judged_doc_overlap_rows": bool(source & source_judged),
                "source_positive_doc_overlap_rows": bool(source & source_positive),
            }
            for key, present in flags.items():
                if present:
                    counts[key] += 1
                    if len(examples[key]) < 20:
                        examples[key].append(row["source_index"])

    failures = [f"{key}={value}" for key, value in counts.items() if value]
    result = {
        "schema": "translated-manifest-eval-overlap-audit-v1",
        "normalization": "NFKC + Unicode casefold + whitespace collapse",
        "manifest": str(args.manifest),
        "manifest_sha256": file_digest(args.manifest),
        "target_root": str(args.target_root),
        "source_root": str(args.source_root) if args.source_root else None,
        "rows": rows,
        "active_train_dev_rows": active_rows,
        **counts,
        "example_source_indices": examples,
        "passed": not failures,
        "failures": failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
