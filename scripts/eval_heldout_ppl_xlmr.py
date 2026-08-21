#!/usr/bin/env python3
"""Deterministic FLORES-devtest MLM CE/PPL for clean XLM-R adapter artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from xir.modeling import xlmr_adapter as A
try:
    from scripts.eval_heldout_ppl import deterministic_mask
except ModuleNotFoundError:
    from eval_heldout_ppl import deterministic_mask

EN, YO = "en_XX", "yo_NG"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--mono-train", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--heldout", default="data/proc/ppl_yo_heldout_v2.jsonl")
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--source-language", default=EN)
    ap.add_argument("--target-language", default=None,
                    help="mac dinh doc metadata adapter, fallback yo_NG")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--mask-seed", type=int, default=20260729)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default=None,
                    help="ten split provenance; mac dinh suy ra tu heldout")
    ap.add_argument("--out", default="runs/heldout_ppl_xlmrL_v2.jsonl")
    args = ap.parse_args()

    train_hashes = set()
    with Path(args.mono_train).open(encoding="utf-8") as handle:
        for line in handle:
            text = json.loads(line)["text"]
            train_hashes.add(hashlib.sha256(norm(text).encode()).hexdigest())
    texts, dropped = [], 0
    with Path(args.heldout).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            text = row["text"].strip()
            if hashlib.sha256(norm(text).encode()).hexdigest() in train_hashes:
                dropped += 1
            elif text:
                texts.append(text)
    if dropped:
        raise SystemExit(f"held-out contamination: {dropped} exact training overlaps")
    if len(texts) < 1000:
        raise SystemExit(f"held-out split too small: {len(texts)} texts")

    adapter = torch.load(args.adapter, map_location="cpu", weights_only=False)
    retriever = torch.load(args.retriever, map_location="cpu", weights_only=False)
    if adapter.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("unclean XLM-R adapter architecture")
    if adapter.get("mlm_head") != "pretrained_frozen_tied":
        raise SystemExit("adapter was not trained with the auditable pretrained MLM head")
    if adapter.get("model_revision") != args.model_revision:
        raise SystemExit("adapter/model revision mismatch")
    if retriever.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("unclean retriever architecture")
    source_language = adapter.get("source_language", args.source_language)
    target_language = args.target_language or adapter.get("target_language", YO)
    if adapter.get("target_language") not in (None, target_language):
        raise SystemExit("target-language/adapter metadata mismatch")

    dtype = torch.bfloat16
    model = AutoModelForMaskedLM.from_pretrained(
        args.model, revision=args.model_revision, dtype=dtype
    )
    A.attach_adapters(model, reduction=int(adapter["reduction"]))
    A.add_language(model, source_language)
    A.add_language(model, target_language)
    backbone = {
        key[len("backbone."):]: value
        for key, value in retriever["state_dict"].items()
        if key.startswith("backbone.")
    }
    missing, unexpected = model.roberta.load_state_dict(backbone, strict=False)
    bad_missing = [
        key for key in missing if f".adapters.{target_language}." not in key
    ]
    bad_unexpected = [key for key in unexpected if not key.startswith("pooler.")]
    if bad_missing or bad_unexpected:
        raise SystemExit(
            f"retriever/MLM mismatch missing={bad_missing[:10]} unexpected={bad_unexpected[:10]}"
        )
    A.load_adapter_state(model, target_language, adapter["adapter"])
    A.set_language(model, target_language)

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    enc = tok(texts, truncation=True, max_length=args.max_len,
              padding="max_length", return_tensors="pt")
    masked, labels = deterministic_mask(enc["input_ids"], tok, args.mask_seed, 0.15)
    device = torch.device("cuda")
    model = model.to(device=device, dtype=dtype).eval()
    total_nll, total_masked = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(texts), args.bs):
            ids = masked[i:i + args.bs].to(device)
            mask = enc["attention_mask"][i:i + args.bs].to(device)
            lab = labels[i:i + args.bs].to(device)
            n = int((lab != -100).sum())
            loss = model(input_ids=ids, attention_mask=mask, labels=lab).loss
            total_nll += float(loss) * n
            total_masked += n
    ce = total_nll / total_masked
    record = {
        "tag": args.tag, "adapter": args.adapter, "retriever": args.retriever,
        "model": args.model, "model_revision": args.model_revision,
        "split": args.split or f"{Path(args.heldout).stem}_deterministic",
        "heldout": args.heldout, "mask_seed": args.mask_seed,
        "n_texts": len(texts), "exact_duplicates_removed": dropped,
        "n_masked_tokens": total_masked, "cross_entropy": ce,
        "perplexity": math.exp(min(ce, 20)), "mlm_head": adapter["mlm_head"],
        "seed": adapter.get("seed"), "objective": adapter.get("objective"),
        "source_language": source_language, "target_language": target_language,
    }
    print(json.dumps(record, indent=2))
    with Path(args.out).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
