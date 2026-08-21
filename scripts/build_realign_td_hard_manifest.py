#!/usr/bin/env python3
"""Build a leakage-safe translated MS MARCO manifest with explicit negatives.

The base RelAlign-TD manifest contains translated queries and positive passages.
This builder joins the original teacher-scored negative for exactly the same
source rows, translates the missing negatives with the pinned NLLB revision,
and recomputes connected-component train/dev splits over all six text views.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def norm(text: str) -> str:
    return " ".join(text.strip().split())


def digest(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def load_cache(
    path: Path, model: str, revision: str, fallback_audit: dict[str, str]
) -> dict[str, str]:
    result: dict[str, str] = {}
    if not path.is_file():
        return result
    last_good = 0
    with path.open("rb") as handle:
        while True:
            raw = handle.readline()
            if not raw:
                break
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                if handle.read().strip():
                    raise SystemExit(f"corrupt non-final JSONL record in {path}")
                with path.open("r+b") as repair:
                    repair.truncate(last_good)
                print(f"repaired incomplete final record in {path}", flush=True)
                break
            if row.get("model") != model or row.get("model_revision") != revision:
                raise SystemExit(f"mixed MT provenance in {path}")
            source, target = norm(row["en"]), norm(row["yo"])
            if source and target:
                result[source] = target
                transform = row.get("input_transform")
                if transform:
                    fallback_audit[source] = transform
            last_good = handle.tell()
    return result


def repair_latin1_utf8_mojibake(text: str) -> str | None:
    """Reverse one common UTF-8-as-Latin-1 corruption, if lossless.

    This is deliberately a fallback rather than unconditional normalization:
    the frozen English negative remains byte-for-byte unchanged in the output
    manifest.  Only NLLB's input view is repaired after the pinned model emits
    an empty translation for the original view.
    """
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    repaired = norm(repaired)
    return repaired if repaired and repaired != text else None


def translate_missing(
    missing: list[str], cache_path: Path, cache: dict[str, str],
    fallback_audit: dict[str, str], args
) -> None:
    if not missing:
        return
    if not torch.cuda.is_available():
        raise SystemExit("negative translation requires CUDA")
    tok = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, src_lang="eng_Latn"
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, revision=args.model_revision, dtype=torch.float16
    ).cuda().eval()
    bos = tok.convert_tokens_to_ids("yor_Latn")
    if bos == tok.unk_token_id:
        raise SystemExit("NLLB tokenizer does not contain yor_Latn")
    order = sorted(range(len(missing)), key=lambda index: len(missing[index]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with cache_path.open("a", encoding="utf-8") as output, torch.no_grad():
        for offset in range(0, len(order), args.bs):
            indices = order[offset : offset + args.bs]
            source = [missing[index] for index in indices]
            encoded = tok(
                source, return_tensors="pt", padding=True, truncation=True,
                max_length=args.max_src,
            ).to("cuda")
            generated = model.generate(
                **encoded, forced_bos_token_id=bos,
                max_new_tokens=args.max_new, num_beams=1,
            )
            targets = tok.batch_decode(generated, skip_special_tokens=True)
            for english, yoruba in zip(source, targets):
                yoruba = norm(yoruba)
                input_transform = None
                if not yoruba:
                    repaired = repair_latin1_utf8_mojibake(english)
                    if repaired is not None:
                        retry = tok(
                            [repaired], return_tensors="pt", truncation=True,
                            max_length=args.max_src,
                        ).to("cuda")
                        retry_generated = model.generate(
                            **retry, forced_bos_token_id=bos,
                            max_new_tokens=args.max_new, num_beams=1,
                        )
                        yoruba = norm(tok.batch_decode(
                            retry_generated, skip_special_tokens=True
                        )[0])
                        input_transform = "latin1_utf8_repair_after_empty"
                if not yoruba:
                    raise SystemExit(f"empty negative translation for {english!r}")
                cache[english] = yoruba
                record = {
                    "en": english, "yo": yoruba, "model": args.model,
                    "model_revision": args.model_revision,
                }
                if input_transform:
                    record["input_transform"] = input_transform
                    fallback_audit[english] = input_transform
                    print(
                        "translation fallback "
                        f"{input_transform} sha256={digest(english)}",
                        flush=True,
                    )
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            if offset % (args.bs * 50) == 0:
                done = min(offset + len(indices), len(order))
                rate = done / max(time.time() - started, 1e-9)
                print(f"translated negatives {done:,}/{len(order):,} ({rate:.1f}/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-manifest", default="data/proc/realign_td_manifest.jsonl")
    ap.add_argument("--base-meta", default="data/proc/realign_td_manifest.meta.json")
    ap.add_argument("--triples", default="data/proc/msmarco_distill.jsonl")
    ap.add_argument("--negative-cache", default="data/proc/realign_td_neg_mt_pinned.jsonl")
    ap.add_argument(
        "--seed-cache",
        action="append",
        default=[],
        help="compatible pinned EN->YO cache(s) used read-only to avoid retranslation",
    )
    ap.add_argument("--out", default="data/proc/realign_td_hard_manifest.jsonl")
    ap.add_argument("--meta", default="data/proc/realign_td_hard_manifest.meta.json")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--expected-n", type=int, default=200_000)
    ap.add_argument("--dev-percent", type=int, default=5)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--max-src", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    base_path = Path(args.base_manifest)
    base_meta = json.loads(Path(args.base_meta).read_text(encoding="utf-8"))
    if hashlib.sha256(base_path.read_bytes()).hexdigest() != base_meta["manifest_sha256"]:
        raise SystemExit("base manifest hash mismatch")
    rows = [json.loads(line) for line in base_path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != args.expected_n:
        raise SystemExit(f"base manifest count {len(rows)} != {args.expected_n}")
    by_index = {row["source_index"]: row for row in rows}
    if len(by_index) != len(rows):
        raise SystemExit("duplicate source_index in base manifest")

    remaining = set(by_index)
    with Path(args.triples).open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if source_index not in remaining:
                continue
            source = json.loads(line)
            row = by_index[source_index]
            if norm(source["query"]) != norm(row["q_en"]) or norm(source["pos"]) != norm(row["d_en"]):
                raise SystemExit(f"source join mismatch at index {source_index}")
            negative = norm(source["neg"])
            if not negative:
                raise SystemExit(f"empty negative at index {source_index}")
            row["n_en"] = negative
            row["teacher_margin"] = float(source["margin"])
            remaining.remove(source_index)
            if not remaining:
                break
    if remaining:
        raise SystemExit(f"missing {len(remaining)} source rows")

    cache_path = Path(args.negative_cache)
    cache = {}
    fallback_audit: dict[str, str] = {}
    seed_cache_hashes = {}
    for seed_cache_name in args.seed_cache:
        seed_cache = Path(seed_cache_name)
        cache.update(load_cache(
            seed_cache, args.model, args.model_revision, fallback_audit
        ))
        seed_cache_hashes[seed_cache_name] = hashlib.sha256(seed_cache.read_bytes()).hexdigest()
    # The dedicated negative cache wins on duplicate source strings and is the
    # only cache mutated by this builder.
    cache.update(load_cache(cache_path, args.model, args.model_revision, fallback_audit))
    negatives = list(dict.fromkeys(row["n_en"] for row in rows))
    missing = [text for text in negatives if text not in cache]
    print(f"negative cache {len(cache):,}; missing {len(missing):,}/{len(negatives):,}", flush=True)
    translate_missing(missing, cache_path, cache, fallback_audit, args)
    for row in rows:
        row["n_yo"] = cache[row["n_en"]]

    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            small, large = sorted((left_root, right_root))
            parent[large] = small

    for row in rows:
        nodes = [
            f"en:{digest(row[field])}" for field in ("q_en", "d_en", "n_en")
        ] + [f"yo:{digest(row[field])}" for field in ("q_yo", "d_yo", "n_yo")]
        for node in nodes[1:]:
            union(nodes[0], node)
    members: dict[str, list[str]] = {}
    for node in list(parent):
        members.setdefault(find(node), []).append(node)
    component_key = {root: min(nodes) for root, nodes in members.items()}

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    incoming = output.with_suffix(output.suffix + ".incoming")
    split_counts = {"train": 0, "dev": 0}
    content_hash = hashlib.sha256()
    with incoming.open("w", encoding="utf-8") as handle:
        for row in rows:
            root = find(f"en:{digest(row['q_en'])}")
            split_hash = hashlib.sha256(component_key[root].encode("ascii")).hexdigest()
            split = "dev" if int(split_hash[:8], 16) % 100 < args.dev_percent else "train"
            record = {
                **{key: value for key, value in row.items() if key != "split"},
                "split": split,
                "n_en_sha256": digest(row["n_en"]),
                "n_yo_sha256": digest(row["n_yo"]),
            }
            encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            handle.write(encoded.decode("utf-8"))
            content_hash.update(encoded)
            split_counts[split] += 1
        handle.flush()
        os.fsync(handle.fileno())
    incoming.replace(output)

    metadata = {
        "format": "realign_td_hard_manifest_v1",
        "n": len(rows),
        "splits": split_counts,
        "model": args.model,
        "model_revision": args.model_revision,
        "base_manifest": args.base_manifest,
        "base_manifest_sha256": base_meta["manifest_sha256"],
        "triples": args.triples,
        "triples_sha256": hashlib.sha256(Path(args.triples).read_bytes()).hexdigest(),
        "negative_cache": args.negative_cache,
        "negative_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "seed_cache_sha256": seed_cache_hashes,
        "manifest_sha256": content_hash.hexdigest(),
        "selection": "same source_index rows as frozen RelAlign-TD v2 manifest",
        "negative": "original teacher-scored MS MARCO distillation negative",
        "split_rule": (
            "connected components over normalized query/positive/negative in "
            f"English and Yoruba; sha256(min member) mod 100 < {args.dev_percent}"
        ),
        "n_components": len(members),
        "quality_counts": {
            "unique_negative_en": len(set(negatives)),
            "unique_negative_yo": len({row["n_yo"] for row in rows}),
            "exact_negative_copy": sum(
                norm(row["n_en"]).casefold() == norm(row["n_yo"]).casefold()
                for row in rows
            ),
        },
        "translation_fallbacks": {
            "rule": "latin1_utf8_repair_only_after_empty_pinned_model_output",
            "count": len(fallback_audit),
            "source_sha256": sorted(digest(source) for source in fallback_audit),
        },
    }
    meta_path = Path(args.meta)
    meta_incoming = meta_path.with_suffix(meta_path.suffix + ".incoming")
    meta_incoming.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    meta_incoming.replace(meta_path)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
