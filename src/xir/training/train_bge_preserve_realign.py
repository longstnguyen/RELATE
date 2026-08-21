#!/usr/bin/env python
"""Checkpoint-matched Preserve-RelAlign pilot on the released BGE-M3 model.

This trainer intentionally does not use retrieval qrels, translated MS MARCO or
pseudo labels.  BGE-M3 is frozen; only an exact-zero-initialized Yoruba adapter
trains.  See PRESERVE_REALIGN_WSDM.md for the locked experiment contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import ParallelDataset, set_seed
from xir.modeling import xlmr_adapter as A
from xir.training.train_lang_module import info_nce, relational_loss

logger = logging.getLogger("bge_preserve_realign")
YO = "yo_NG"
PROTOCOL = "bge_preserve_realign_v1"
MODEL_WEIGHT_SHA256 = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode(model, ids: torch.Tensor, mask: torch.Tensor, language: str | None):
    A.set_language(model, language)
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    if not torch.isfinite(h).all():
        raise RuntimeError(f"non-finite hidden state for language={language}")
    m = mask.unsqueeze(-1).to(h.dtype)
    mean = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)
    cls = F.normalize(h[:, 0], dim=-1)
    return mean, cls


def offdiag_row_z(scores: torch.Tensor) -> torch.Tensor:
    """Row-standardize the off-diagonal candidates without a diagonal confound."""
    n = scores.size(0)
    if scores.ndim != 2 or scores.size(1) != n or n < 3:
        raise ValueError(f"preservation matrix must be square with n>=3, got {scores.shape}")
    mask = ~torch.eye(n, dtype=torch.bool, device=scores.device)
    rows = scores[mask].view(n, n - 1)
    return (rows - rows.mean(1, keepdim=True)) / rows.std(
        1, keepdim=True, unbiased=False
    ).clamp(min=1e-5)


def preservation_loss(
    en_cls: torch.Tensor,
    yo_base_cls: torch.Tensor,
    yo_student_cls: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    teacher_cross = offdiag_row_z((en_cls @ yo_base_cls.t()).float())
    student_cross = offdiag_row_z((en_cls @ yo_student_cls.t()).float())
    teacher_mono = offdiag_row_z((yo_base_cls @ yo_base_cls.t()).float())
    student_mono = offdiag_row_z((yo_student_cls @ yo_student_cls.t()).float())
    cross = F.mse_loss(student_cross, teacher_cross)
    mono = F.mse_loss(student_mono, teacher_mono)
    anchor = (1.0 - (yo_student_cls * yo_base_cls).sum(-1)).mean()
    total = (cross + mono + anchor) / 3.0
    return total, {"pres_cross": cross, "pres_mono": mono, "pres_anchor": anchor}


@torch.no_grad()
def evaluate(model, dl, dev, adapter_language: str) -> dict[str, float]:
    model.eval()
    en_mean, yo_mean, yo_base_cls, yo_cls = [], [], [], []
    for b in dl:
        ei = b["en_input_ids"].to(dev)
        em = b["en_attention_mask"].to(dev)
        yi = b["yo_input_ids"].to(dev)
        ym = b["yo_attention_mask"].to(dev)
        e_mean, _ = encode(model, ei, em, None)
        y_base_mean, y_base_c = encode(model, yi, ym, None)
        y_mean, y_c = encode(model, yi, ym, adapter_language)
        en_mean.append(e_mean.float().cpu())
        yo_mean.append(y_mean.float().cpu())
        yo_base_cls.append(y_base_c.float().cpu())
        yo_cls.append(y_c.float().cpu())
    e = torch.cat(en_mean)
    y = torch.cat(yo_mean)
    yb = torch.cat(yo_base_cls)
    yc = torch.cat(yo_cls)
    sim = y @ e.t()
    gold = torch.arange(len(e))
    rank = (sim > sim.gather(1, gold[:, None])).sum(1)
    return {
        "alignment_acc1": (rank == 0).float().mean().item(),
        "alignment_acc10": (rank < 10).float().mean().item(),
        "base_adapter_cls_cos": (yb * yc).sum(-1).mean().item(),
        "base_adapter_cls_max_abs": (yb - yc).abs().max().item(),
    }


def save_artifact(model, path: Path, args, step: int, metrics: dict, runtime: dict):
    torch.save(
        {
            "protocol": PROTOCOL,
            "model": args.model,
            "model_revision": args.model_revision,
            "model_weight_sha256": args.model_weight_sha256,
            "adapter_architecture": "per_language_pre_ln_v2_zero_up",
            "adapter_init": "zero_up_exact_noop",
            "reduction": args.reduction,
            "adapter": A.adapter_state(model, args.adapter_language),
            "target_language": args.adapter_language,
            "arm": args.arm,
            "seed": args.seed,
            "step": step,
            "objective": {
                "point_weight": 1.0,
                "rel_weight": float(args.arm in {"relalign", "preserve_realign"}),
                "preserve_weight": float(args.arm in {"preserve_point", "preserve_realign"}),
                "preserve_terms": "equal_cross_mono_anchor",
            },
            "parallel": args.parallel,
            "parallel_sha256": sha256(args.parallel),
            "metrics": metrics,
            "runtime": runtime,
        },
        path,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument(
        "--model-revision",
        default="5617a9f61b028005a4858fdac845db406aefb181",
    )
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--adapter-language", default=YO)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--arm",
        required=True,
        choices=["point", "relalign", "preserve_point", "preserve_realign"],
    )
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--reduction", type=int, default=16)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    a = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    if a.bs < 3:
        raise SystemExit("--bs must be >=3 for off-diagonal preservation")
    set_seed(a.seed)
    weight_path = hf_hub_download(
        a.model, "pytorch_model.bin", revision=a.model_revision,
        local_files_only=True,
    )
    weight_sha = sha256(weight_path)
    if weight_sha != MODEL_WEIGHT_SHA256:
        raise SystemExit(
            f"BGE weight hash mismatch: {weight_sha} != {MODEL_WEIGHT_SHA256}"
        )
    a.model_weight_sha256 = weight_sha
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2), encoding="utf-8")

    dev = torch.device("cuda")
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    snapshot = str(Path(weight_path).parent)
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModel.from_pretrained(
        snapshot, dtype=dtype, use_safetensors=False, local_files_only=True
    ).to(dev)
    if not (
        model.config.model_type == "xlm-roberta"
        and model.config.num_hidden_layers == 24
        and model.config.hidden_size == 1024
    ):
        raise SystemExit(
            "BGE architecture mismatch: expected XLM-R 24x1024, got "
            f"{model.config.model_type}/{model.config.num_hidden_layers}x"
            f"{model.config.hidden_size}"
        )
    A.attach_adapters(model, reduction=a.reduction)
    A.add_language(model, a.adapter_language, init_mode="zero_up")
    params = A.freeze_all_but(model, a.adapter_language, train_embeddings=False)
    model.eval()  # deterministic frozen teacher and student; gradients still flow.

    ds = ParallelDataset(a.parallel, tok, max_len=a.max_len)
    held = ParallelDataset(
        a.parallel, tok, max_len=a.max_len, exclude_src=set(), only_src={"flores_devtest"}
    )
    if len(ds) != 10987 or len(held) != 1012:
        raise SystemExit(f"bitext contract mismatch: train={len(ds)} held={len(held)}")
    dl = DataLoader(
        ds, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
        pin_memory=True,
    )
    hdl = DataLoader(held, batch_size=32, shuffle=False, num_workers=2)

    # Exact no-op validation on deterministic held-out examples.
    b0 = next(iter(hdl))
    yi = b0["yo_input_ids"].to(dev)
    ym = b0["yo_attention_mask"].to(dev)
    with torch.no_grad():
        _, base0 = encode(model, yi, ym, None)
        _, inserted0 = encode(model, yi, ym, a.adapter_language)
    noop_max_abs = (base0 - inserted0).abs().max().item()
    noop_cos = (base0 * inserted0).sum(-1).mean().item()
    if noop_max_abs != 0.0 or noop_cos < 0.999:
        raise SystemExit(
            f"exact no-op gate failed: max_abs={noop_max_abs} cos={noop_cos}"
        )
    logger.info(
        "exact no-op PASS | train=%d held=%d | trainable=%.2fM/%.0fM",
        len(ds), len(held), sum(p.numel() for p in params) / 1e6,
        sum(p.numel() for p in model.parameters()) / 1e6,
    )

    before = evaluate(model, hdl, dev, a.adapter_language)
    (out / "step0.json").write_text(
        json.dumps({"noop_max_abs": noop_max_abs, "noop_cos": noop_cos, **before}, indent=2),
        encoding="utf-8",
    )

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, a.warmup, a.steps)
    rel_on = a.arm in {"relalign", "preserve_realign"}
    preserve_on = a.arm in {"preserve_point", "preserve_realign"}
    it = iter(dl)
    sums = {k: 0.0 for k in ["loss", "point", "rel", "pres", "pres_cross", "pres_mono", "pres_anchor"]}
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(dev)

    for step in range(1, a.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)
        ei = b["en_input_ids"].to(dev)
        em = b["en_attention_mask"].to(dev)
        yi = b["yo_input_ids"].to(dev)
        ym = b["yo_attention_mask"].to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            en_mean, en_cls = encode(model, ei, em, None)
            _, yo_base_cls = encode(model, yi, ym, None)
        yo_mean, yo_cls = encode(model, yi, ym, a.adapter_language)
        l_point = info_nce(yo_mean, en_mean.to(yo_mean.dtype), a.temp)
        l_rel = relational_loss(yo_mean, en_mean.to(yo_mean.dtype)) if rel_on else yo_mean.new_zeros(())
        if preserve_on:
            l_pres, parts = preservation_loss(
                en_cls.to(yo_cls.dtype), yo_base_cls.to(yo_cls.dtype), yo_cls
            )
        else:
            l_pres = yo_mean.new_zeros(())
            parts = {k: yo_mean.new_zeros(()) for k in ["pres_cross", "pres_mono", "pres_anchor"]}
        loss = l_point + l_rel + l_pres
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        vals = {
            "loss": loss, "point": l_point, "rel": l_rel, "pres": l_pres, **parts
        }
        for k, v in vals.items():
            sums[k] += float(v.detach())
        if step % a.log_every == 0:
            logger.info(
                "step %d/%d | %s | lr %.2e | %.2f step/s",
                step, a.steps,
                " ".join(f"{k}={sums[k] / a.log_every:.4f}" for k in sums),
                sched.get_last_lr()[0], step / (time.time() - t0),
            )
            sums = {k: 0.0 for k in sums}

        metrics = None
        if step % a.eval_every == 0 or step == a.steps:
            metrics = evaluate(model, hdl, dev, a.adapter_language)
            logger.info("held-out step %d | %s", step, json.dumps(metrics, sort_keys=True))
        if step % a.save_every == 0 or step == a.steps:
            runtime = {
                "wall_seconds": time.time() - t0,
                "peak_vram_mib": torch.cuda.max_memory_allocated(dev) / (1024 ** 2),
                "deterministic_backbone_eval_mode": True,
            }
            save_artifact(model, out / f"adapter_step{step}.pt", a, step, metrics or {}, runtime)

    final = evaluate(model, hdl, dev, a.adapter_language)
    runtime = {
        "wall_seconds": time.time() - t0,
        "peak_vram_mib": torch.cuda.max_memory_allocated(dev) / (1024 ** 2),
        "deterministic_backbone_eval_mode": True,
    }
    save_artifact(model, out / "adapter_yo.pt", a, a.steps, final, runtime)
    (out / "final_dev.json").write_text(
        json.dumps({"protocol": PROTOCOL, "arm": a.arm, "seed": a.seed, **final, **runtime}, indent=2),
        encoding="utf-8",
    )
    logger.info("COMPLETE %s seed%d in %.1f min", a.arm, a.seed, runtime["wall_seconds"] / 60)


if __name__ == "__main__":
    main()
