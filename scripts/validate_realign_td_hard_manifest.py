#!/usr/bin/env python3
"""Fail-fast validation for the explicit-negative RelAlign-TD manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path

try:
    from scripts.audit_translation_fallbacks import quality_flags
except ModuleNotFoundError:
    from audit_translation_fallbacks import quality_flags


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-n", type=int, default=200_000)
    ap.add_argument("--min-dev-ratio", type=float, default=0.02)
    ap.add_argument("--max-dev-ratio", type=float, default=0.10)
    ap.add_argument("--max-negative-copy-ratio", type=float, default=0.10)
    ap.add_argument("--max-fallback-source-ratio", type=float, default=0.001)
    ap.add_argument("--max-fallback-row-ratio", type=float, default=0.001)
    args = ap.parse_args()

    path = Path(args.manifest)
    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    failures = []
    if meta.get("format") not in {
        "realign_td_hard_manifest_v1",
        "realign_td_hard_manifest_v2_eval_clean",
    }:
        failures.append(f"unexpected format {meta.get('format')!r}")
    if actual_hash != meta.get("manifest_sha256"):
        failures.append("manifest SHA-256 mismatch")
    if len(rows) != args.expected_n or meta.get("n") != args.expected_n:
        failures.append(f"row count mismatch rows={len(rows)} meta={meta.get('n')}")
    required = {
        "source_index", "q_en", "q_yo", "d_en", "d_yo", "n_en", "n_yo",
        "teacher_margin", "split", "n_en_sha256", "n_yo_sha256",
    }
    if rows and any(required - set(row) for row in rows):
        failures.append("one or more rows omit required hard-manifest fields")
    if len({row.get("source_index") for row in rows}) != len(rows):
        failures.append("duplicate source_index")
    if any(not math.isfinite(float(row.get("teacher_margin", float("nan")))) for row in rows):
        failures.append("non-finite teacher margin")
    train = [row for row in rows if row.get("split") == "train"]
    dev = [row for row in rows if row.get("split") == "dev"]
    excluded = [row for row in rows if row.get("split") == "excluded_eval_overlap"]
    allowed_excluded = meta.get("format") == "realign_td_hard_manifest_v2_eval_clean"
    if len(train) + len(dev) + len(excluded) != len(rows):
        failures.append("invalid split value")
    if excluded and not allowed_excluded:
        failures.append("excluded_eval_overlap requires the v2 clean format")
    dev_ratio = len(dev) / max(len(rows), 1)
    if not args.min_dev_ratio <= dev_ratio <= args.max_dev_ratio:
        failures.append(f"dev ratio outside bounds: {dev_ratio:.4f}")

    def views(part):
        en = {norm(row[key]) for row in part for key in ("q_en", "d_en", "n_en")}
        yo = {norm(row[key]) for row in part for key in ("q_yo", "d_yo", "n_yo")}
        return en, yo

    train_en, train_yo = views(train)
    dev_en, dev_yo = views(dev)
    en_overlap = train_en & dev_en
    yo_overlap = train_yo & dev_yo
    if en_overlap or yo_overlap:
        failures.append(
            f"connected-component leakage en={len(en_overlap)} yo={len(yo_overlap)}"
        )
    bad_hashes = sum(
        hashlib.sha256(norm(row["n_en"]).encode()).hexdigest() != row["n_en_sha256"]
        or hashlib.sha256(norm(row["n_yo"]).encode()).hexdigest() != row["n_yo_sha256"]
        for row in rows
    )
    if bad_hashes:
        failures.append(f"negative text hash mismatches={bad_hashes}")
    copy_ratio = sum(
        norm(row["n_en"]).casefold() == norm(row["n_yo"]).casefold() for row in rows
    ) / max(len(rows), 1)
    if copy_ratio > args.max_negative_copy_ratio:
        failures.append(f"negative exact-copy ratio too high: {copy_ratio:.4f}")
    fallback = meta.get("translation_fallbacks", {})
    fallback_count = fallback.get("count")
    fallback_hashes = fallback.get("source_sha256")
    if fallback.get("rule") not in {
        "latin1_utf8_repair_only_after_empty_pinned_model_output",
        "deterministic_retry_only_after_empty_pinned_model_output",
    }:
        failures.append("missing or unexpected translation fallback rule")
    if not isinstance(fallback_count, int) or fallback_count < 0:
        failures.append(f"invalid translation fallback count: {fallback_count!r}")
    if not isinstance(fallback_hashes, list) or fallback_count != len(fallback_hashes):
        failures.append("translation fallback count/hash-list mismatch")
    elif len(set(fallback_hashes)) != len(fallback_hashes):
        failures.append("duplicate translation fallback source hash")
    fallback_source_ratio = None
    fallback_row_ratio = None
    fallback_quality_flagged = None
    fallback_quality_flags = {}
    if isinstance(fallback_hashes, list) and all(isinstance(value, str) for value in fallback_hashes):
        fallback_hash_set = set(fallback_hashes)
        all_source_hashes = set()
        fallback_views: dict[str, tuple[str, set[str]]] = {}
        affected_rows = 0
        for row in rows:
            affected = False
            for role in ("q", "d", "n"):
                source = norm(row[f"{role}_en"])
                source_hash = hashlib.sha256(source.encode()).hexdigest()
                all_source_hashes.add(source_hash)
                if source_hash in fallback_hash_set:
                    previous_source, targets = fallback_views.setdefault(
                        source_hash, (source, set())
                    )
                    if previous_source != source:
                        failures.append(f"fallback source hash collision: {source_hash}")
                    targets.add(norm(row[f"{role}_yo"]))
                    affected = True
            affected_rows += int(affected)
        missing_fallbacks = fallback_hash_set - set(fallback_views)
        if missing_fallbacks:
            failures.append(f"fallback hashes absent from manifest: {len(missing_fallbacks)}")
        ambiguous_fallbacks = sum(len(targets) != 1 for _, targets in fallback_views.values())
        if ambiguous_fallbacks:
            failures.append(f"fallback sources with non-unique target views: {ambiguous_fallbacks}")
        fallback_source_ratio = len(fallback_hash_set) / max(len(all_source_hashes), 1)
        fallback_row_ratio = affected_rows / max(len(rows), 1)
        if fallback_source_ratio > args.max_fallback_source_ratio:
            failures.append(
                f"translation fallback source ratio too high: {fallback_source_ratio:.6f}"
            )
        if fallback_row_ratio > args.max_fallback_row_ratio:
            failures.append(
                f"translation fallback row ratio too high: {fallback_row_ratio:.6f}"
            )
        quality_counter = {}
        fallback_quality_flagged = 0
        for source, targets in fallback_views.values():
            if len(targets) != 1:
                continue
            flags, _ = quality_flags(source, next(iter(targets)))
            fallback_quality_flagged += int(bool(flags))
            for flag in flags:
                quality_counter[flag] = quality_counter.get(flag, 0) + 1
        fallback_quality_flags = dict(sorted(quality_counter.items()))
        if fallback_quality_flagged:
            failures.append(
                f"structurally degenerate fallback translations: {fallback_quality_flagged}"
            )
    result = {
        "format": "realign_td_hard_manifest_audit_v1",
        "manifest_sha256": actual_hash,
        "n": len(rows),
        "train_n": len(train),
        "dev_n": len(dev),
        "excluded_eval_overlap_n": len(excluded),
        "dev_ratio": dev_ratio,
        "en_text_overlap": len(en_overlap),
        "yo_text_overlap": len(yo_overlap),
        "negative_exact_copy_ratio": copy_ratio,
        "translation_fallback_count": fallback_count,
        "translation_fallback_source_ratio": fallback_source_ratio,
        "translation_fallback_row_ratio": fallback_row_ratio,
        "translation_fallback_quality_flagged": fallback_quality_flagged,
        "translation_fallback_quality_flags": fallback_quality_flags,
        "passed": not failures,
        "failures": failures,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
