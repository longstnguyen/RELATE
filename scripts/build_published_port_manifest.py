#!/usr/bin/env python3
"""Translate the frozen hard manifest to one matched-port target language."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def clean_text(text: str) -> str:
    return " ".join(text.strip().split())


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text: str) -> str:
    return hashlib.sha256(norm(text).encode("utf-8")).hexdigest()


def repair_latin1_utf8_mojibake(text: str) -> str | None:
    try:
        repaired = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return None
    repaired = clean_text(repaired)
    return repaired if repaired and repaired != text else None


def load_cache(path: Path, args, fallback: dict[str, dict[str, str]]) -> dict[str, str]:
    cache = {}
    if not path.is_file():
        return cache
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
                    raise SystemExit(f"corrupt non-final cache record in {path}")
                with path.open("r+b") as repair:
                    repair.truncate(last_good)
                print(f"repaired incomplete final cache record in {path}", flush=True)
                break
            if (
                row.get("model") != args.model
                or row.get("model_revision") != args.model_revision
                or row.get("target_code") != args.target_code
            ):
                raise SystemExit(f"mixed MT provenance in {path}")
            # Cache keys preserve their human-readable spelling; canonical
            # normalization is used only for hashes, components and audits.
            source = clean_text(row["en"])
            target = clean_text(row["target"])
            if source and target:
                cache[source] = target
                if row.get("input_transform"):
                    fallback[source] = {
                        "recipe": row["input_transform"],
                        "model": row.get("fallback_model", row["model"]),
                        "model_revision": row.get(
                            "fallback_model_revision", row["model_revision"]
                        ),
                    }
            last_good = handle.tell()
    return cache


def translate(missing: list[str], cache_path: Path, cache: dict[str, str],
              fallback: dict[str, dict[str, str]], args) -> None:
    if not missing:
        return
    if not torch.cuda.is_available():
        raise SystemExit("translation requires CUDA")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, src_lang="eng_Latn"
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model, revision=args.model_revision, dtype=torch.float16
    ).cuda().eval()
    bos = tokenizer.convert_tokens_to_ids(args.target_code)
    if bos == tokenizer.unk_token_id:
        raise SystemExit(f"NLLB tokenizer lacks {args.target_code}")
    order = sorted(missing, key=len)
    started = time.time()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as output, torch.no_grad():
        for offset in range(0, len(order), args.bs):
            sources = order[offset:offset + args.bs]
            encoded = tokenizer(
                sources, return_tensors="pt", padding=True, truncation=True,
                max_length=args.max_src,
            ).to("cuda")
            generated = model.generate(
                **encoded, forced_bos_token_id=bos,
                max_new_tokens=args.max_new, num_beams=1,
            )
            targets = tokenizer.batch_decode(generated, skip_special_tokens=True)
            for source, target in zip(sources, targets):
                target = clean_text(target)
                transform = None
                if not target:
                    repaired = repair_latin1_utf8_mojibake(source)
                    if repaired:
                        retry = tokenizer(
                            [repaired], return_tensors="pt", truncation=True,
                            max_length=args.max_src,
                        ).to("cuda")
                        generated = model.generate(
                            **retry, forced_bos_token_id=bos,
                            max_new_tokens=args.max_new, num_beams=1,
                        )
                        target = clean_text(tokenizer.batch_decode(
                            generated, skip_special_tokens=True
                        )[0])
                        transform = "latin1_utf8_repair_after_empty"
                if not target:
                    # Some short, valid English strings make the pinned NLLB
                    # decoder emit only special/UNK tokens (observed for
                    # ``can nickel rust`` in the Chinese pack). A diagnostic
                    # locked before scores showed min_new_tokens still decoded
                    # empty. Add only terminal punctuation inferred from a
                    # fixed auxiliary-question rule and use deterministic
                    # beam-4 decoding. The source row and teacher value remain
                    # untouched; the retry view is recorded in provenance.
                    question_auxiliaries = {
                        "am", "are", "can", "could", "did", "do", "does",
                        "had", "has", "have", "is", "may", "might", "must",
                        "shall", "should", "was", "were", "will", "would",
                    }
                    first = source.split(maxsplit=1)[0].casefold() if source else ""
                    punctuation = "?" if first in question_auxiliaries else "."
                    retry_text = source if source.endswith((".", "?", "!")) else source + punctuation
                    retry = tokenizer(
                        [retry_text], return_tensors="pt", truncation=True,
                        max_length=args.max_src,
                    ).to("cuda")
                    generated = model.generate(
                        **retry, forced_bos_token_id=bos,
                        max_new_tokens=args.max_new, num_beams=4,
                    )
                    target = clean_text(tokenizer.batch_decode(
                        generated, skip_special_tokens=True
                    )[0])
                    transform = "terminal_punctuation_beam4_after_empty"
                if not target:
                    raise SystemExit(f"empty translation for {source!r}")
                cache[source] = target
                record = {
                    "en": source, "target": target,
                    "target_language": args.language,
                    "target_code": args.target_code,
                    "model": args.model, "model_revision": args.model_revision,
                }
                if transform:
                    record["input_transform"] = transform
                    fallback[source] = {
                        "recipe": transform,
                        "model": args.model,
                        "model_revision": args.model_revision,
                    }
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            if offset % (args.bs * 50) == 0:
                done = min(offset + len(sources), len(order))
                print(
                    f"{args.language}: translated {done:,}/{len(order):,} "
                    f"({done / max(time.time() - started, 1e-9):.1f}/s)",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", default="data/proc/realign_td_hard_manifest.jsonl")
    parser.add_argument("--source-meta", default="data/proc/realign_td_hard_manifest.meta.json")
    parser.add_argument("--language", choices=("sw", "zh"), required=True)
    parser.add_argument("--target-code", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--expected-n", type=int, default=200_000)
    parser.add_argument("--dev-percent", type=int, default=5)
    parser.add_argument("--bs", type=int, default=96)
    parser.add_argument("--max-src", type=int, default=256)
    parser.add_argument("--max-new", type=int, default=256)
    args = parser.parse_args()
    expected_codes = {"sw": "swh_Latn", "zh": "zho_Hans"}
    if args.target_code != expected_codes[args.language]:
        raise SystemExit("language/NLLB target-code mismatch")

    source_path = Path(args.source_manifest)
    source_meta = json.loads(Path(args.source_meta).read_text(encoding="utf-8"))
    source_sha = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if source_sha != source_meta["manifest_sha256"]:
        raise SystemExit("source hard-manifest SHA mismatch")
    rows = [json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != args.expected_n:
        raise SystemExit(f"source row count {len(rows)} != {args.expected_n}")
    if len({row["source_index"] for row in rows}) != len(rows):
        raise SystemExit("duplicate source_index")

    english = list(dict.fromkeys(
        row[field] for row in rows for field in ("q_en", "d_en", "n_en")
    ))
    fallback: dict[str, dict[str, str]] = {}
    cache_path = Path(args.cache)
    cache = load_cache(cache_path, args, fallback)
    missing = [text for text in english if text not in cache]
    print(
        f"{args.language}: cache={len(cache):,}; "
        f"missing={len(missing):,}/{len(english):,}", flush=True,
    )
    translate(missing, cache_path, cache, fallback, args)
    if any(text not in cache for text in english):
        raise SystemExit("translation cache remains incomplete")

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
            *(f"en:{digest(row[field])}" for field in ("q_en", "d_en", "n_en")),
            *(f"{args.language}:{digest(cache[row[field]])}"
              for field in ("q_en", "d_en", "n_en")),
        ]
        for node in nodes[1:]:
            union(nodes[0], node)
    members: dict[str, list[str]] = {}
    for node in list(parent):
        members.setdefault(find(node), []).append(node)
    component_key = {root: min(nodes) for root, nodes in members.items()}

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    incoming = output.with_suffix(output.suffix + ".incoming")
    content_hash = hashlib.sha256()
    split_counts = {"train": 0, "dev": 0}
    with incoming.open("w", encoding="utf-8") as handle:
        for source in rows:
            root = find(f"en:{digest(source['q_en'])}")
            split_hash = hashlib.sha256(component_key[root].encode("ascii")).hexdigest()
            split = "dev" if int(split_hash[:8], 16) % 100 < args.dev_percent else "train"
            record = {
                "source_index": source["source_index"],
                "q_en": source["q_en"], "q_yo": cache[source["q_en"]],
                "d_en": source["d_en"], "d_yo": cache[source["d_en"]],
                "n_en": source["n_en"], "n_yo": cache[source["n_en"]],
                "teacher_margin": float(source["teacher_margin"]), "split": split,
                "q_en_sha256": digest(source["q_en"]),
                "d_en_sha256": digest(source["d_en"]),
                "n_en_sha256": digest(source["n_en"]),
                "n_yo_sha256": digest(cache[source["n_en"]]),
            }
            encoded = (json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode()
            handle.write(encoded.decode())
            content_hash.update(encoded)
            split_counts[split] += 1
        handle.flush()
        os.fsync(handle.fileno())
    incoming.replace(output)

    metadata = {
        "format": "realign_td_hard_manifest_v1",
        "target_language": args.language, "target_code": args.target_code,
        "n": len(rows), "splits": split_counts,
        "model": args.model, "model_revision": args.model_revision,
        "source_manifest": args.source_manifest,
        "source_manifest_sha256": source_sha,
        "translation_cache": args.cache,
        "translation_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "manifest_sha256": content_hash.hexdigest(),
        "split_rule": (
            "connected components over normalized query/positive/negative in "
            f"English and {args.language}; sha256(min member) mod 100 < {args.dev_percent}"
        ),
        "n_components": len(members),
        "quality_counts": {
            "unique_target": len({cache[text] for text in english}),
            "exact_negative_copy": sum(
                norm(row["n_en"]).casefold() == norm(cache[row["n_en"]]).casefold()
                for row in rows
            ),
        },
        "translation_fallbacks": {
            "rule": "deterministic_retry_only_after_empty_pinned_model_output",
            "count": len(fallback),
            "source_sha256": sorted(digest(text) for text in fallback),
            "recipes": dict(sorted(Counter(
                record["recipe"] for record in fallback.values()
            ).items())),
            "models": dict(sorted(Counter(
                f"{record['model']}@{record['model_revision']}"
                for record in fallback.values()
            ).items())),
        },
    }
    meta_path = Path(args.meta)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_incoming = meta_path.with_suffix(meta_path.suffix + ".incoming")
    meta_incoming.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    meta_incoming.replace(meta_path)
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()
