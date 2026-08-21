#!/usr/bin/env python
"""Build an immutable dual-view MS MARCO MT manifest on a GPU host.

The existing artifact contains English->Yoruba translations for 200k positive
passages.  RelAlign-TD also needs translated queries; otherwise its retrieval
loss only trains the CLIR path q_en->d_yo and does not cover monolingual
q_yo->d_yo evaluation.

Query translations are appended to a resumable cache.  The final manifest is
written atomically only after every selected query has a translation.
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


def load_doc_mt(path: Path, model: str, revision: str) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("model") != model or row.get("model_revision") != revision:
                raise SystemExit(
                    f"unpinned/mixed document MT provenance in {path}: "
                    f"{row.get('model')}@{row.get('model_revision')}"
                )
            en, yo = norm(row["en"]), norm(row["yo"])
            if en and yo and en not in result:
                result[en] = yo
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", default="data/proc/msmarco_distill.jsonl")
    ap.add_argument("--doc-mt", default="data/proc/mt_align_en-yo.jsonl")
    ap.add_argument("--out", default="data/proc/realign_td_manifest.jsonl")
    ap.add_argument("--query-cache", default="data/proc/realign_td_query_mt.jsonl")
    ap.add_argument("--meta", default="data/proc/realign_td_manifest.meta.json")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--dev-percent", type=int, default=5)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-src", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=80)
    args = ap.parse_args()

    doc_mt = load_doc_mt(Path(args.doc_mt), args.model, args.model_revision)
    print(f"loaded {len(doc_mt):,} translated passages", flush=True)

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    with Path(args.triples).open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            row = json.loads(line)
            q_en, d_en = norm(row["query"]), norm(row["pos"])
            d_yo = doc_mt.get(d_en)
            key = (q_en, d_en)
            if not q_en or not d_yo or key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "source_index": source_index,
                    "q_en": q_en,
                    "d_en": d_en,
                    "d_yo": d_yo,
                    "teacher_margin": row.get("margin"),
                }
            )
            if len(rows) >= args.n:
                break
    if len(rows) < args.n:
        raise SystemExit(f"only matched {len(rows):,}/{args.n:,} examples")
    print(f"selected {len(rows):,} unique query-positive examples", flush=True)

    cache_path = Path(args.query_cache)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    q_mt: dict[str, str] = {}
    if cache_path.is_file():
        last_good = 0
        with cache_path.open("rb") as handle:
            while True:
                raw = handle.readline()
                if not raw:
                    break
                try:
                    row = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if handle.read().strip():
                        raise SystemExit(
                            f"corrupt non-final JSONL record in {cache_path}"
                        )
                    with cache_path.open("r+b") as repair:
                        repair.truncate(last_good)
                    print(
                        f"repaired incomplete final record in {cache_path}",
                        flush=True,
                    )
                    break
                if (
                    row.get("model") != args.model
                    or row.get("model_revision") != args.model_revision
                ):
                    raise SystemExit(
                        f"{cache_path} mixes query MT provenance: "
                        f"{row.get('model')}@{row.get('model_revision')}"
                    )
                q_en, q_yo = norm(row["q_en"]), norm(row["q_yo"])
                if q_en and q_yo:
                    q_mt[q_en] = q_yo
                last_good = handle.tell()
    queries = list(dict.fromkeys(row["q_en"] for row in rows))
    missing = [query for query in queries if query not in q_mt]
    print(
        f"query cache {len(q_mt):,}; need translate {len(missing):,}/"
        f"{len(queries):,}",
        flush=True,
    )

    if missing:
        if not torch.cuda.is_available():
            raise SystemExit("query translation requires CUDA; run on H200")
        tok = AutoTokenizer.from_pretrained(
            args.model, revision=args.model_revision, src_lang="eng_Latn"
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            args.model, revision=args.model_revision, dtype=torch.float16
        ).cuda().eval()
        bos = tok.convert_tokens_to_ids("yor_Latn")
        if bos == tok.unk_token_id:
            raise SystemExit("NLLB tokenizer does not contain yor_Latn")
        order = sorted(range(len(missing)), key=lambda i: len(missing[i]))
        start = time.time()
        with cache_path.open("a", encoding="utf-8") as out, torch.no_grad():
            for offset in range(0, len(order), args.bs):
                indices = order[offset : offset + args.bs]
                source = [missing[i] for i in indices]
                encoded = tok(
                    source,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=args.max_src,
                ).to("cuda")
                generated = model.generate(
                    **encoded,
                    forced_bos_token_id=bos,
                    max_new_tokens=args.max_new,
                    num_beams=1,
                )
                targets = tok.batch_decode(generated, skip_special_tokens=True)
                for query, target in zip(source, targets):
                    target = norm(target)
                    if not target:
                        raise SystemExit(f"empty translation for {query!r}")
                    q_mt[query] = target
                    out.write(
                        json.dumps(
                            {
                                "q_en": query,
                                "q_yo": target,
                                "model": args.model,
                                "model_revision": args.model_revision,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                out.flush()
                os.fsync(out.fileno())
                if offset % (args.bs * 50) == 0:
                    done = min(offset + len(indices), len(order))
                    rate = done / max(time.time() - start, 1e-9)
                    print(
                        f"translated {done:,}/{len(order):,} queries "
                        f"({rate:.1f}/s)",
                        flush=True,
                    )

    pending = [query for query in queries if query not in q_mt]
    if pending:
        raise SystemExit(f"missing {len(pending)} query translations after generation")

    # Component split prevents source- and target-text leakage. Hashing each
    # (query, passage) pair independently would allow a repeated query,
    # passage, or collapsed translation to appear in both train and dev.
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
            # Lexicographic root makes the component identity deterministic.
            small, large = sorted((left_root, right_root))
            parent[large] = small

    for row in rows:
        nodes = (
            f"en:{digest(row['q_en'])}",
            f"en:{digest(row['d_en'])}",
            f"yo:{digest(q_mt[row['q_en']])}",
            f"yo:{digest(row['d_yo'])}",
        )
        for node in nodes[1:]:
            union(nodes[0], node)
    # Path-compress after all unions, then use the smallest member ID as stable
    # component key even if implementation details change.
    members: dict[str, list[str]] = {}
    for node in list(parent):
        members.setdefault(find(node), []).append(node)
    component_key = {
        root: min(nodes) for root, nodes in members.items()
    }

    output = Path(args.out)
    tmp = output.with_suffix(output.suffix + ".incoming")
    split_counts = {"train": 0, "dev": 0}
    content_hash = hashlib.sha256()
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            root = find(f"en:{digest(row['q_en'])}")
            key_hash = hashlib.sha256(
                component_key[root].encode("ascii")
            ).hexdigest()
            split = (
                "dev"
                if int(key_hash[:8], 16) % 100 < args.dev_percent
                else "train"
            )
            record = {
                **row,
                "q_yo": q_mt[row["q_en"]],
                "split": split,
                "q_en_sha256": digest(row["q_en"]),
                "d_en_sha256": digest(row["d_en"]),
            }
            encoded = (
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            ).encode("utf-8")
            handle.write(encoded.decode("utf-8"))
            content_hash.update(encoded)
            split_counts[split] += 1
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(output)

    meta = {
        "format": "realign_td_manifest_v2",
        "n": len(rows),
        "splits": split_counts,
        "model": args.model,
        "model_revision": args.model_revision,
        "triples": args.triples,
        "doc_mt": args.doc_mt,
        "query_cache": args.query_cache,
        "doc_mt_sha256": hashlib.sha256(Path(args.doc_mt).read_bytes()).hexdigest(),
        "query_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
        "manifest_sha256": content_hash.hexdigest(),
        "selection": "first N unique (normalized query, positive) with passage MT",
        "split_rule": (
            "connected components over normalized English/Yoruba query and "
            "passage text identities; "
            f"sha256(min component member) mod 100 < {args.dev_percent}"
        ),
        "n_components": len(members),
        "quality_counts": {
            "unique_q_en": len({row["q_en"] for row in rows}),
            "unique_q_yo": len({q_mt[row["q_en"]] for row in rows}),
            "unique_d_en": len({row["d_en"] for row in rows}),
            "unique_d_yo": len({row["d_yo"] for row in rows}),
            "exact_query_copy": sum(
                norm(row["q_en"]).casefold()
                == norm(q_mt[row["q_en"]]).casefold()
                for row in rows
            ),
            "exact_passage_copy": sum(
                norm(row["d_en"]).casefold()
                == norm(row["d_yo"]).casefold()
                for row in rows
            ),
        },
    }
    meta_path = Path(args.meta)
    meta_tmp = meta_path.with_suffix(meta_path.suffix + ".incoming")
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
