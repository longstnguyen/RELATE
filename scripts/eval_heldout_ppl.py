#!/usr/bin/env python
"""Deterministic held-out MLM perplexity for an X-MOD language bundle.

Evaluation text is the target side (stored under the dataset's historical
``yo`` field) of FLORES devtest. Exact normalized strings that occur in the
monolingual training corpus are removed. The masking pattern is fixed by seed
and reused across arms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import unicodedata
from pathlib import Path

import torch
from transformers import AutoTokenizer, XmodForMaskedLM

from xir.langs import TARGET_LANG, TARGET_MIRACL
from xir.modeling import xmod_lang as X


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def load_train_hashes(path: str) -> set[str]:
    hashes: set[str] = set()
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            text = json.loads(line)["text"]
            hashes.add(hashlib.sha256(normalized(text).encode()).hexdigest())
    return hashes


def load_heldout(
    path: str, train_hashes: set[str], direct_jsonl: bool = False
) -> tuple[list[str], int]:
    texts, dropped = [], 0
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if direct_jsonl:
                text = row["text"].strip()
            else:
                if row.get("src") != "flores_devtest":
                    continue
                text = row["yo"].strip()
            h = hashlib.sha256(normalized(text).encode()).hexdigest()
            if h in train_hashes:
                dropped += 1
            elif text:
                texts.append(text)
    return texts, dropped


def deterministic_mask(
    input_ids: torch.Tensor,
    tokenizer,
    seed: int,
    mlm_prob: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BERT 80/10/10 masking generated on CPU from one fixed generator."""
    labels = input_ids.clone()
    special = torch.tensor(
        [
            tokenizer.get_special_tokens_mask(row, already_has_special_tokens=True)
            for row in labels.tolist()
        ],
        dtype=torch.bool,
    )
    valid = ~special & (labels != tokenizer.pad_token_id)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    masked = (torch.rand(labels.shape, generator=gen) < mlm_prob) & valid

    # Guarantee at least one evaluated token per non-empty row.
    for i in range(masked.size(0)):
        if not masked[i].any() and valid[i].any():
            first = int(valid[i].nonzero(as_tuple=False)[0])
            masked[i, first] = True

    labels[~masked] = -100
    out = input_ids.clone()
    draw = torch.rand(labels.shape, generator=gen)
    replace = masked & (draw < 0.8)
    randomize = masked & (draw >= 0.8) & (draw < 0.9)
    out[replace] = tokenizer.mask_token_id
    random_ids = torch.randint(len(tokenizer), labels.shape, generator=gen)
    out[randomize] = random_ids[randomize]
    return out, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--retriever", default=None,
                    help="shared backbone checkpoint used before language training")
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--mono-train", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument(
        "--heldout",
        default=None,
        help="prebuilt report-only JSONL with a text field; preferred over FLORES fallback",
    )
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260729)
    ap.add_argument("--mlm-prob", type=float, default=0.15)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default="runs/heldout_ppl.jsonl")
    a = ap.parse_args()

    train_hashes = load_train_hashes(a.mono_train)
    texts, duplicates = load_heldout(
        a.heldout or a.parallel, train_hashes, direct_jsonl=a.heldout is not None
    )
    if a.heldout and duplicates:
        raise SystemExit(f"held-out contamination: {duplicates} exact training overlaps")
    if len(texts) < 1000:
        raise SystemExit(f"held-out split too small after decontamination: {len(texts)}")

    tok = AutoTokenizer.from_pretrained(
        a.tokenizer or a.model,
        revision=a.tokenizer_revision or a.model_revision,
    )
    enc = tok(
        texts,
        truncation=True,
        max_length=a.max_len,
        padding="max_length",
        return_tensors="pt",
    )
    masked_ids, labels = deterministic_mask(
        enc["input_ids"], tok, seed=a.seed, mlm_prob=a.mlm_prob
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    model = XmodForMaskedLM.from_pretrained(
        a.model, dtype=dtype, revision=a.model_revision
    )
    if a.retriever:
        ck = torch.load(a.retriever, map_location="cpu", weights_only=False)
        state = {
            key[len("backbone.") :]: value
            for key, value in ck["state_dict"].items()
            if key.startswith("backbone.")
        }
        missing, unexpected = model.roberta.load_state_dict(state, strict=False)
        bad_unexpected = [k for k in unexpected if not k.startswith("pooler.")]
        if missing or bad_unexpected:
            raise SystemExit(
                "retriever->PPL backbone mismatch: "
                f"missing={missing[:20]} unexpected={bad_unexpected[:20]}"
            )
        print(
            f"retriever backbone step={ck.get('step')} "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )

    raw_bundle = torch.load(a.bundle, map_location="cpu", weights_only=False)
    if raw_bundle.get("format_version") != 2 or raw_bundle.get("mlm_head") is None:
        raise SystemExit(
            "held-out PPL chi chap nhan bundle format v2 co MLM head da train; "
            "artifact legacy se am tham dung head pretrained."
        )
    if (
        raw_bundle.get("model_revision") is not None
        and a.model_revision is not None
        and raw_bundle["model_revision"] != a.model_revision
    ):
        raise SystemExit(
            f"bundle model revision={raw_bundle['model_revision']} "
            f"nhung eval revision={a.model_revision}"
        )

    X.add_language_module(model, TARGET_LANG, donor=None)
    X.load_language_bundle(model, a.bundle, TARGET_LANG)
    X.set_language(model, TARGET_LANG)
    model = model.to(device=dev, dtype=dtype).eval()

    total_nll = 0.0
    total_masked = 0
    with torch.no_grad():
        for i in range(0, len(texts), a.bs):
            ids = masked_ids[i : i + a.bs].to(dev)
            mask = enc["attention_mask"][i : i + a.bs].to(dev)
            lab = labels[i : i + a.bs].to(dev)
            n = int((lab != -100).sum())
            out = model(input_ids=ids, attention_mask=mask, labels=lab)
            total_nll += float(out.loss) * n
            total_masked += n

    ce = total_nll / total_masked
    rec = {
        "tag": a.tag or Path(a.bundle).parent.name,
        "bundle": a.bundle,
        "bundle_format_version": raw_bundle.get("format_version", 1),
        "mlm_head_restored": True,
        "model": a.model,
        "model_revision": a.model_revision,
        "tokenizer": a.tokenizer or a.model,
        "tokenizer_revision": a.tokenizer_revision or a.model_revision,
        "retriever": a.retriever,
        "split": Path(a.heldout).stem if a.heldout else f"flores_devtest_{TARGET_MIRACL}",
        "heldout": a.heldout,
        "mask_seed": a.seed,
        "mlm_prob": a.mlm_prob,
        "batch_size": a.bs,
        "max_length": a.max_len,
        "precision": a.precision,
        "n_texts": len(texts),
        "exact_duplicates_removed": duplicates,
        "n_masked_tokens": total_masked,
        "cross_entropy": ce,
        "perplexity": math.exp(min(ce, 20)),
    }
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
