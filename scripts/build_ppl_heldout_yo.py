#!/usr/bin/env python3
"""Build a deterministic adapter-held-out Yoruba MLM diagnostic split.

The original FLORES diagnostic was invalid because almost every Yoruba
FLORES-devtest sentence occurred verbatim in the monolingual adapter-training
file. This replacement selects unjudged MIRACL-Wikipedia passages only after
excluding exact-normalized training overlaps. It is report-only and must not
select checkpoints, loss weights, or methods.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mono-train", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--corpus", default="data/raw/miracl/yo/corpus.jsonl")
    ap.add_argument("--qrels", default="data/raw/miracl/yo/qrels.tsv")
    ap.add_argument("--lang", default="yo")
    ap.add_argument(
        "--exclude-qrels",
        choices=("all", "positive"),
        default="all",
        help="exclude every judged doc, or only positive-relevance docs",
    )
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-words", type=int, default=20)
    ap.add_argument("--max-words", type=int, default=256)
    ap.add_argument("--out", default="data/proc/ppl_yo_heldout_v2.jsonl")
    ap.add_argument("--manifest", default="data/proc/ppl_yo_heldout_v2.manifest.json")
    a = ap.parse_args()

    mono_path, corpus_path, qrels_path = map(
        Path, (a.mono_train, a.corpus, a.qrels)
    )
    train_hashes = {
        digest(json.loads(line)["text"])
        for line in mono_path.open(encoding="utf-8")
    }
    excluded_qrel_docs = set()
    with qrels_path.open(encoding="utf-8") as handle:
        for line in handle:
            _qid, _q0, docid, rel = line.split()
            if a.exclude_qrels == "all" or int(rel) > 0:
                excluded_qrel_docs.add(docid)

    candidates = []
    counts = {
        "corpus_rows": 0,
        "excluded_qrels": 0,
        "excluded_length": 0,
        "excluded_train_exact": 0,
        "excluded_duplicate": 0,
    }
    seen = set()
    with corpus_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            counts["corpus_rows"] += 1
            docid = str(row["docid"])
            if docid in excluded_qrel_docs:
                counts["excluded_qrels"] += 1
                continue
            text = " ".join(
                value.strip()
                for value in (row.get("title") or "", row.get("text") or "")
                if value.strip()
            )
            words = len(text.split())
            if words < a.min_words or words > a.max_words:
                counts["excluded_length"] += 1
                continue
            key = digest(text)
            if key in train_hashes:
                counts["excluded_train_exact"] += 1
                continue
            if key in seen:
                counts["excluded_duplicate"] += 1
                continue
            seen.add(key)
            # Hash ordering is deterministic and independent of corpus order.
            prefix = "xir-ppl-v2:" if a.lang == "yo" else f"xir-ppl-v2:{a.lang}:"
            rank = hashlib.sha256((prefix + key).encode()).hexdigest()
            candidates.append((rank, docid, key, text))

    candidates.sort()
    selected = candidates[: a.size]
    if len(selected) != a.size:
        raise SystemExit(f"only {len(selected)} eligible rows, expected {a.size}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for _rank, docid, key, text in selected:
            handle.write(json.dumps({
                "text": text,
                "docid": docid,
                "sha256_normalized": key,
                "src": f"retrieval_{a.lang}_nonpositive_deterministic_v2",
            }, ensure_ascii=False) + "\n")

    manifest = {
        "protocol": f"xir_ppl_{a.lang}_heldout_v2",
        "language": a.lang,
        "selection": (
            "smallest SHA256('xir-ppl-v2:' + normalized_text_sha256)"
            if a.lang == "yo" else
            f"smallest SHA256('xir-ppl-v2:{a.lang}:' + normalized_text_sha256)"
        ),
        "normalization": "NFKC + casefold + whitespace collapse",
        "report_only": True,
        "checkpoint_or_method_selection_allowed": False,
        "qrel_exclusion": a.exclude_qrels,
        "size": len(selected),
        "min_words": a.min_words,
        "max_words": a.max_words,
        "counts": counts,
        "eligible_before_selection": len(candidates),
        "inputs": {
            "mono_train": str(mono_path),
            "mono_train_sha256": file_sha256(mono_path),
            "corpus": str(corpus_path),
            "corpus_sha256": file_sha256(corpus_path),
            "qrels": str(qrels_path),
            "qrels_sha256": file_sha256(qrels_path),
        },
        "output": str(out),
        "output_sha256": file_sha256(out),
    }
    manifest_path = Path(a.manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
