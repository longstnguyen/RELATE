#!/usr/bin/env python
"""Mine English semantic neighbors inside the existing human bitext.

No target relevance labels and no machine translation are used.  Neighbors are
only a batching device: they make off-diagonal teacher relations informative
instead of filling each minibatch with unrelated, trivially easy sentences.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from xir.data.datasets import ParallelDataset
from xir.modeling import xlmr_adapter as A
from xir.modeling.xlmr_retriever import XlmrRetriever

EN = "en_XX"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--out", default="data/proc/core_bitext_neighbors.pt")
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    args = ap.parse_args()

    source_hash = hashlib.sha256(Path(args.parallel).read_bytes()).hexdigest()
    checkpoint = torch.load(args.retriever, map_location="cpu", weights_only=False)
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("retriever is not clean XLM-R adapter v2")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    ret = XlmrRetriever(
        args.model,
        mode=checkpoint["mode"],
        dim=checkpoint["dim"],
        dtype=dtype,
        revision=args.model_revision,
    )
    ret.add_language(EN)
    missing, unexpected = ret.load_state_dict(checkpoint["state_dict"], strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"retriever mismatch missing={missing[:10]} unexpected={unexpected[:10]}"
        )
    ret = ret.cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    dataset = ParallelDataset(args.parallel, tok, max_len=args.max_len)
    loader = DataLoader(
        dataset, batch_size=args.bs, shuffle=False, num_workers=4, pin_memory=True
    )
    vectors = []
    A.set_language(ret.backbone, EN)
    with torch.no_grad():
        for batch in loader:
            ids = batch["en_input_ids"].cuda(non_blocking=True)
            mask = batch["en_attention_mask"].cuda(non_blocking=True)
            hidden = ret.backbone(
                input_ids=ids, attention_mask=mask
            ).last_hidden_state
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = F.normalize(
                (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9),
                dim=-1,
            )
            vectors.append(pooled.float().cpu())
    vectors = torch.cat(vectors)
    if len(vectors) != len(dataset):
        raise SystemExit("encoded vector count mismatch")
    print(f"encoded {len(vectors):,} English bitext sentences", flush=True)

    neighbors = torch.empty((len(vectors), args.k), dtype=torch.int64)
    device_vectors = vectors.cuda()
    for start in range(0, len(vectors), args.chunk):
        end = min(start + args.chunk, len(vectors))
        scores = device_vectors[start:end] @ device_vectors.t()
        local = torch.arange(end - start, device="cuda")
        scores[local, torch.arange(start, end, device="cuda")] = -torch.inf
        neighbors[start:end] = scores.topk(args.k, dim=-1).indices.cpu()
        if start % (args.chunk * 10) == 0:
            print(f"neighbors {end:,}/{len(vectors):,}", flush=True)

    artifact = {
        "format": "core_bitext_neighbors_v1",
        "parallel": args.parallel,
        "parallel_sha256": source_hash,
        "n": len(dataset),
        "k": args.k,
        "retriever": args.retriever,
        "retriever_step": checkpoint.get("step"),
        "model": args.model,
        "model_revision": args.model_revision,
        "representation": "frozen English adapter final-layer mean pool cosine",
        "neighbors": neighbors,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    incoming = output.with_suffix(output.suffix + ".incoming")
    torch.save(artifact, incoming)
    incoming.replace(output)
    meta = {key: value for key, value in artifact.items() if key != "neighbors"}
    output.with_suffix(".json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
