#!/usr/bin/env python
"""Core MaxSim-RelAlign: retrieval-aware alignment without MT/relevance labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from xir.data.datasets import (
    MonoTextDataset,
    ParallelDataset,
    mlm_mask,
    set_seed,
)
from xir.modeling import xlmr_adapter as A
from xir.modeling.xlmr_retriever import XlmrRetriever
from xir.training.train_lang_module import info_nce, relational_loss

logger = logging.getLogger("maxsim_realign")
EN = "en_XX"
YO = "yo_NG"


class NeighborBatchSampler(Sampler[list[int]]):
    """One shuffled anchor plus its frozen-English nearest neighbors per batch."""

    def __init__(
        self, neighbors: torch.Tensor, batch_size: int, seed: int,
        neighbor_skip: int = 8,
    ):
        self.neighbors = neighbors
        self.batch_size = batch_size
        self.seed = seed
        self.neighbor_skip = neighbor_skip
        self.epoch = 0
        if neighbors.size(1) - neighbor_skip < batch_size - 1:
            raise ValueError("not enough neighbors after neighbor_skip")

    def __len__(self):
        return math.ceil(len(self.neighbors) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        anchors = list(range(len(self.neighbors)))
        rng.shuffle(anchors)
        self.epoch += 1
        for anchor in anchors[:: self.batch_size]:
            batch = [anchor]
            # The very nearest sentences have the highest false-negative risk
            # under the one-hot InfoNCE term (duplicates/paraphrases).  Mine a
            # moderately hard semantic neighborhood instead of ranks 1..K.
            candidates = self.neighbors[anchor, self.neighbor_skip :].tolist()
            rng.shuffle(candidates)
            for candidate in candidates:
                if candidate not in batch:
                    batch.append(candidate)
                if len(batch) == self.batch_size:
                    break
            if len(batch) == self.batch_size:
                yield batch


def encode_views(ret, ids, mask, language):
    A.set_language(ret.backbone, language)
    hidden = ret.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = F.normalize(
        (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9), dim=-1
    )
    tokens = F.normalize(ret.proj(hidden), dim=-1) * weights
    return pooled, tokens


def offdiag_zscore(scores):
    """Row-normalize off-diagonal scores; hide translation/self diagonal.

    MaxSim magnitude depends on query token count.  Independent row z-scoring
    makes the loss preserve candidate ordering/relative geometry instead of
    forcing English and Yoruba raw score scales to match.
    """
    n = scores.size(0)
    if n < 3:
        raise ValueError("MaxSim relational loss needs batch size >= 3")
    off = ~torch.eye(n, dtype=torch.bool, device=scores.device)
    values = scores.masked_fill(~off, 0.0)
    mean = values.sum(-1, keepdim=True) / (n - 1)
    centered = (scores - mean).masked_fill(~off, 0.0)
    variance = centered.square().sum(-1, keepdim=True) / (n - 1)
    normalized = centered / variance.clamp(min=1e-6).sqrt()
    return normalized.masked_fill(~off, -1e4)


def maxsim_relational_loss(teacher, mono, clir, temperature):
    teacher_logits = offdiag_zscore(teacher.float()) / temperature
    teacher_prob = F.softmax(teacher_logits, dim=-1)

    def kd(student):
        student_logits = offdiag_zscore(student.float()) / temperature
        return (
            F.kl_div(
                F.log_softmax(student_logits, dim=-1),
                teacher_prob,
                reduction="batchmean",
            )
            * temperature
            * temperature
        )

    mono_loss = kd(mono)
    clir_loss = kd(clir)
    return 0.5 * (mono_loss + clir_loss), mono_loss, clir_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--mono", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--neighbors", required=True)
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--arm", choices=("point", "rel_v1", "maxsim", "combined"), required=True
    )
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--bs-mlm", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--neighbor-skip", type=int, default=8)
    ap.add_argument("--batching", choices=("neighbor", "random"), default="neighbor")
    ap.add_argument("--mlm-weight", type=float, default=1.0)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--reduction", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--dev-batches", type=int, default=32)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    set_seed(args.seed)
    point_w, rel_w, maxsim_w = {
        "point": (1, 0, 0),
        "rel_v1": (1, 1, 0),
        "maxsim": (1, 0, 1),
        "combined": (1, 1, 1),
    }[args.arm]
    parallel_hash = hashlib.sha256(Path(args.parallel).read_bytes()).hexdigest()
    neighbor_artifact = torch.load(
        args.neighbors, map_location="cpu", weights_only=False
    )
    if neighbor_artifact.get("format") != "core_bitext_neighbors_v1":
        raise SystemExit("invalid neighbor artifact format")
    if neighbor_artifact["parallel_sha256"] != parallel_hash:
        raise SystemExit("parallel data hash does not match neighbor artifact")
    if neighbor_artifact["model"] != args.model:
        raise SystemExit("neighbor artifact model mismatch")
    if neighbor_artifact["model_revision"] != args.model_revision:
        raise SystemExit("neighbor artifact model revision mismatch")

    checkpoint = torch.load(args.retriever, map_location="cpu", weights_only=False)
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("retriever is not clean XLM-R adapter v2")
    if neighbor_artifact["retriever_step"] != checkpoint.get("step"):
        raise SystemExit("neighbor artifact uses a different retriever step")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    device = torch.device("cuda")
    ret = XlmrRetriever(
        args.model,
        mode=checkpoint["mode"],
        dim=checkpoint["dim"],
        reduction=args.reduction,
        dtype=dtype,
        revision=args.model_revision,
    )
    ret.add_language(EN)
    ret.add_language(YO)
    missing, unexpected = ret.load_state_dict(checkpoint["state_dict"], strict=False)
    bad_missing = [key for key in missing if f".adapters.{YO}." not in key]
    if bad_missing or unexpected:
        raise SystemExit(
            f"retriever mismatch missing={bad_missing[:10]} "
            f"unexpected={unexpected[:10]}"
        )
    params = A.freeze_all_but(ret.backbone, YO, train_embeddings=False)
    ret = ret.to(device)

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    train_ds = ParallelDataset(args.parallel, tok, max_len=args.max_len)
    held_ds = ParallelDataset(
        args.parallel, tok, max_len=args.max_len,
        exclude_src=set(), only_src={"flores_devtest"},
    )
    held_ds.pairs.sort(
        key=lambda pair: hashlib.sha256(
            (pair[0] + "\n" + pair[1]).encode("utf-8")
        ).hexdigest()
    )
    held_eval_pairs = held_ds.pairs[: args.bs * args.dev_batches]
    held_eval_sha256 = hashlib.sha256(
        "".join(en + "\n" + yo + "\n" for en, yo in held_eval_pairs).encode(
            "utf-8"
        )
    ).hexdigest()
    if neighbor_artifact["n"] != len(train_ds):
        raise SystemExit("neighbor count does not match deduplicated train bitext")
    if args.batching == "neighbor":
        batch_sampler = NeighborBatchSampler(
            neighbor_artifact["neighbors"], args.bs, args.seed, args.neighbor_skip
        )
        train_dl = DataLoader(
            train_ds, batch_sampler=batch_sampler, num_workers=4, pin_memory=True
        )
    else:
        train_dl = DataLoader(
            train_ds, batch_size=args.bs, shuffle=True, drop_last=True,
            num_workers=4, pin_memory=True,
        )
    held_dl = DataLoader(
        held_ds, batch_size=args.bs, shuffle=False, drop_last=True,
        num_workers=2, pin_memory=True,
    )
    mono_ds = MonoTextDataset(args.mono, tok, max_len=args.max_len)
    mono_dl = DataLoader(
        mono_ds, batch_size=args.bs_mlm, shuffle=True, drop_last=True,
        num_workers=2, pin_memory=True,
    )

    mlm_source, loading = AutoModelForMaskedLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        dtype=dtype,
        output_loading_info=True,
    )
    if any("lm_head" in key for key in loading.get("missing_keys", [])):
        raise SystemExit("pretrained MLM head missing")
    lm_head = mlm_source.lm_head
    if hasattr(lm_head, "decoder"):
        lm_head.decoder.weight = ret.backbone.get_input_embeddings().weight
    lm_head = lm_head.to(device=device, dtype=dtype).eval()
    for param in lm_head.parameters():
        param.requires_grad = False
    del mlm_source
    logger.info(
        "arm=%s weights point/rel/maxsim/mlm=%s/%s/%s/%s "
        "train=%d held=%d batching=%s neighbors=%s trainable=%.2fM",
        args.arm, point_w, rel_w, maxsim_w, args.mlm_weight,
        len(train_ds), len(held_ds), args.batching, args.neighbors,
        sum(param.numel() for param in params) / 1e6,
    )

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, args.warmup, args.steps
    )

    def pair_losses(batch):
        en_ids = batch["en_input_ids"].to(device)
        en_mask = batch["en_attention_mask"].to(device)
        yo_ids = batch["yo_input_ids"].to(device)
        yo_mask = batch["yo_attention_mask"].to(device)
        # no_grad() alone does not disable backbone dropout. The frozen
        # English teacher must be deterministic; restore the caller's mode
        # before encoding the trainable Yoruba student.
        student_training = ret.training
        ret.eval()
        with torch.no_grad():
            en_pool, en_tokens = encode_views(ret, en_ids, en_mask, EN)
            teacher_scores = ret.score(en_tokens, en_tokens, en_mask)
        ret.train(student_training)
        yo_pool, yo_tokens = encode_views(ret, yo_ids, yo_mask, YO)
        mono_scores = ret.score(yo_tokens, yo_tokens, yo_mask)
        clir_scores = ret.score(en_tokens, yo_tokens, yo_mask)
        point = info_nce(yo_pool, en_pool.to(yo_pool.dtype), 0.05)
        rel = relational_loss(yo_pool, en_pool.to(yo_pool.dtype))
        maxsim, maxsim_mono, maxsim_clir = maxsim_relational_loss(
            teacher_scores, mono_scores, clir_scores, args.temperature
        )
        agreement_mono = (
            offdiag_zscore(mono_scores).argmax(-1)
            == offdiag_zscore(teacher_scores).argmax(-1)
        ).float().mean()
        agreement_clir = (
            offdiag_zscore(clir_scores).argmax(-1)
            == offdiag_zscore(teacher_scores).argmax(-1)
        ).float().mean()
        return (
            point, rel, maxsim, maxsim_mono, maxsim_clir,
            agreement_mono, agreement_clir,
        )

    @torch.no_grad()
    def evaluate():
        ret.eval()
        totals = torch.zeros(7)
        count = 0
        for batch_index, batch in enumerate(held_dl):
            if batch_index >= args.dev_batches:
                break
            values = pair_losses(batch)
            totals += torch.tensor([float(value) for value in values])
            count += 1
        ret.train()
        if not count:
            raise RuntimeError("empty held-out bitext loader")
        return (totals / count).tolist()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(
        json.dumps(
            {**vars(args), "parallel_sha256": parallel_hash},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    train_iter, mono_iter = iter(train_dl), iter(mono_dl)
    running = torch.zeros(5)
    start = time.time()
    for step in range(1, args.steps + 1):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            batch = next(train_iter)
        try:
            mono_batch = next(mono_iter)
        except StopIteration:
            mono_iter = iter(mono_dl)
            mono_batch = next(mono_iter)

        ret.train()
        optimizer.zero_grad(set_to_none=True)
        point, rel, maxsim, _, _, _, _ = pair_losses(batch)
        masked_ids, labels = mlm_mask(mono_batch["input_ids"], tok)
        masked_ids = masked_ids.to(device)
        labels = labels.to(device)
        mono_mask = mono_batch["attention_mask"].to(device)
        A.set_language(ret.backbone, YO)
        hidden = ret.backbone(
            input_ids=masked_ids, attention_mask=mono_mask
        ).last_hidden_state
        mlm = F.cross_entropy(
            lm_head(hidden).view(-1, ret.backbone.config.vocab_size),
            labels.view(-1),
            ignore_index=-100,
        )
        total = (
            point_w * point + rel_w * rel + maxsim_w * maxsim
            + args.mlm_weight * mlm
        )
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        running += torch.tensor(
            [float(total), float(point), float(rel), float(maxsim), float(mlm)]
        )
        if step % args.log_every == 0:
            values = (running / args.log_every).tolist()
            logger.info(
                "step %d/%d total=%.4f point=%.4f rel=%.4f maxsim=%.4f "
                "mlm=%.4f %.2f step/s",
                step, args.steps, *values, step / (time.time() - start),
            )
            running.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            values = evaluate()
            logger.info(
                "[heldout] step=%d point=%.4f rel=%.4f maxsim=%.4f "
                "monoKD=%.4f clirKD=%.4f agree_mono=%.4f agree_clir=%.4f",
                step, *values,
            )
        if step == args.steps:
            torch.save(
                {
                    "model": args.model,
                    "model_revision": args.model_revision,
                    "reduction": args.reduction,
                    "adapter_architecture": "per_language_pre_ln_v2",
                    "adapter": A.adapter_state(ret.backbone, YO),
                    "step": step,
                    "seed": args.seed,
                    "objective": args.arm,
                    "weights": {
                        "point": point_w,
                        "rel": rel_w,
                        "maxsim": maxsim_w,
                        "mlm": args.mlm_weight,
                    },
                    "retriever_ckpt": args.retriever,
                    "retriever_step": checkpoint.get("step"),
                    "parallel_sha256": parallel_hash,
                    "heldout_eval_n": len(held_eval_pairs),
                    "heldout_eval_sha256": held_eval_sha256,
                    "neighbor_artifact": args.neighbors,
                    "batching": args.batching,
                    "neighbor_skip": (
                        args.neighbor_skip if args.batching == "neighbor" else None
                    ),
                    "supervision": "human_bitext_no_target_relevance_no_mt",
                    "teacher_mode": "frozen_eval_deterministic",
                    "mlm_head": "pretrained_frozen_tied",
                },
                out / "adapter_yo.pt",
            )
    logger.info("done in %.1f min", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
