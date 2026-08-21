#!/usr/bin/env python
"""Fail-fast validation for the immutable RelAlign-TD manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def norm(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-out", required=True)
    ap.add_argument("--expected-n", type=int, default=200_000)
    ap.add_argument("--min-target-unique-ratio", type=float, default=0.95)
    ap.add_argument("--max-query-copy-ratio", type=float, default=0.25)
    ap.add_argument("--max-passage-copy-ratio", type=float, default=0.10)
    ap.add_argument("--min-dev-ratio", type=float, default=0.02)
    ap.add_argument("--max-dev-ratio", type=float, default=0.10)
    args = ap.parse_args()

    path = Path(args.manifest)
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    if meta.get("format") != "realign_td_manifest_v2":
        raise SystemExit(f"unexpected manifest format: {meta.get('format')!r}")
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if actual_hash != meta.get("manifest_sha256"):
        raise SystemExit("manifest SHA-256 mismatch")
    if len(rows) != args.expected_n or meta.get("n") != args.expected_n:
        raise SystemExit(
            f"manifest count mismatch rows={len(rows)} meta={meta.get('n')}"
        )
    split_names = {row.get("split") for row in rows}
    if split_names != {"train", "dev"}:
        raise SystemExit(f"invalid/missing split set: {split_names}")

    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "dev"]
    if meta.get("splits") != {"train": len(train), "dev": len(dev)}:
        raise SystemExit(
            f"metadata split counts mismatch: {meta.get('splits')} vs "
            f"train={len(train)} dev={len(dev)}"
        )
    train_q = {norm(row["q_en"]) for row in train}
    dev_q = {norm(row["q_en"]) for row in dev}
    train_d = {norm(row["d_en"]) for row in train}
    dev_d = {norm(row["d_en"]) for row in dev}
    train_qy = {norm(row["q_yo"]) for row in train}
    dev_qy = {norm(row["q_yo"]) for row in dev}
    train_dy = {norm(row["d_yo"]) for row in train}
    dev_dy = {norm(row["d_yo"]) for row in dev}
    q_overlap = train_q & dev_q
    d_overlap = train_d & dev_d
    qy_overlap = train_qy & dev_qy
    dy_overlap = train_dy & dev_dy
    en_text_overlap = (train_q | train_d) & (dev_q | dev_d)
    yo_text_overlap = (train_qy | train_dy) & (dev_qy | dev_dy)
    if q_overlap or d_overlap or qy_overlap or dy_overlap or en_text_overlap or yo_text_overlap:
        raise SystemExit(
            f"entity leakage: query_overlap={len(q_overlap)} "
            f"passage_overlap={len(d_overlap)} "
            f"query_yo_overlap={len(qy_overlap)} "
            f"passage_yo_overlap={len(dy_overlap)} "
            f"en_text_overlap={len(en_text_overlap)} "
            f"yo_text_overlap={len(yo_text_overlap)}"
        )

    q_en = {norm(row["q_en"]) for row in rows}
    q_yo = {norm(row["q_yo"]) for row in rows}
    d_en = {norm(row["d_en"]) for row in rows}
    d_yo = {norm(row["d_yo"]) for row in rows}
    q_unique_ratio = len(q_yo) / max(len(q_en), 1)
    d_unique_ratio = len(d_yo) / max(len(d_en), 1)
    q_copy = sum(
        norm(row["q_en"]).casefold() == norm(row["q_yo"]).casefold()
        for row in rows
    ) / len(rows)
    d_copy = sum(
        norm(row["d_en"]).casefold() == norm(row["d_yo"]).casefold()
        for row in rows
    ) / len(rows)
    failures = []
    dev_ratio = len(dev) / len(rows)
    if not args.min_dev_ratio <= dev_ratio <= args.max_dev_ratio:
        failures.append(f"dev ratio outside bounds: {dev_ratio:.4f}")
    if q_unique_ratio < args.min_target_unique_ratio:
        failures.append(f"query target uniqueness too low: {q_unique_ratio:.4f}")
    if d_unique_ratio < args.min_target_unique_ratio:
        failures.append(f"passage target uniqueness too low: {d_unique_ratio:.4f}")
    if q_copy > args.max_query_copy_ratio:
        failures.append(f"query exact-copy ratio too high: {q_copy:.4f}")
    if d_copy > args.max_passage_copy_ratio:
        failures.append(f"passage exact-copy ratio too high: {d_copy:.4f}")

    result = {
        "format": "realign_td_manifest_audit_v1",
        "manifest_sha256": actual_hash,
        "n": len(rows),
        "train_n": len(train),
        "dev_n": len(dev),
        "dev_ratio": dev_ratio,
        "query_overlap": len(q_overlap),
        "passage_overlap": len(d_overlap),
        "query_yo_overlap": len(qy_overlap),
        "passage_yo_overlap": len(dy_overlap),
        "en_text_overlap": len(en_text_overlap),
        "yo_text_overlap": len(yo_text_overlap),
        "query_target_unique_ratio": q_unique_ratio,
        "passage_target_unique_ratio": d_unique_ratio,
        "query_exact_copy_ratio": q_copy,
        "passage_exact_copy_ratio": d_copy,
        "thresholds": {
            "min_target_unique_ratio": args.min_target_unique_ratio,
            "max_query_copy_ratio": args.max_query_copy_ratio,
            "max_passage_copy_ratio": args.max_passage_copy_ratio,
            "min_dev_ratio": args.min_dev_ratio,
            "max_dev_ratio": args.max_dev_ratio,
        },
        "passed": not failures,
        "failures": failures,
        "limitation": (
            "automatic checks detect leakage/collapse/copying, not semantic "
            "translation adequacy; deterministic sample still requires review"
        ),
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    # Stable sample independent of input ordering.
    sampled = sorted(
        rows,
        key=lambda row: hashlib.sha256(
            (row["q_en"] + "\n" + row["d_en"]).encode("utf-8")
        ).hexdigest(),
    )[:20]
    Path(args.sample_out).write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in sampled) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
