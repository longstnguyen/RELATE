#!/usr/bin/env python
"""Train retrieval-aware RelAlign with dual mono/CLIR score distillation."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import set_seed
from xir.modeling import xlmr_adapter as A
from xir.modeling.xlmr_retriever import XlmrRetriever
from xir.training.train_lang_module import info_nce, relational_loss

logger = logging.getLogger("realign_td")
EN = "en_XX"
YO = "yo_NG"

# Frozen experimental contract.  Keep this mapping importable so queue
# preflights and training use the same source of truth.
ARM_WEIGHTS = {
    "point_mt": (1, 0, 0, 0),
    "relalign_mt": (1, 1, 0, 0),
    "rank_kd": (0, 0, 1, 0),
    # Exact matched control for the causal question "does the relational
    # term improve rank-KD?"  The legacy realign_td arm also enables the
    # point term, so realign_td-vs-rank_kd changes two factors at once.
    "rank_realign": (0, 1, 1, 0),
    "realign_td": (1, 1, 1, 0),
    # Explicit-negative factorial: supervised translate-train and
    # teacher-distribution rank-KD, each with a matched +RelAlign arm.
    "translate_train": (0, 0, 0, 1),
    "translate_realign": (0, 1, 0, 1),
    "hard_rank_kd": (0, 0, 1, 0),
    "hard_rank_realign": (0, 1, 1, 0),
}


class TDDataset(Dataset):
    def __init__(self, path: str, tok, split: str, q_len: int, d_len: int):
        self.rows = []
        self.tok, self.q_len, self.d_len = tok, q_len, d_len
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row["split"] == split:
                    self.rows.append(row)
        if split == "dev":
            # The trainer evaluates a bounded number of batches every 500
            # updates. Hash ordering makes that subset deterministic and
            # independent of MS MARCO source-file order.
            self.rows.sort(
                key=lambda row: hashlib.sha256(
                    (row["q_en"] + "\n" + row["d_en"]).encode("utf-8")
                ).hexdigest()
            )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        result = {}
        views = [
            ("qe", row["q_en"], self.q_len),
            ("qy", row["q_yo"], self.q_len),
            ("de", row["d_en"], self.d_len),
            ("dy", row["d_yo"], self.d_len),
        ]
        if "n_en" in row:
            views.extend((
                ("ne", row["n_en"], self.d_len),
                ("ny", row["n_yo"], self.d_len),
            ))
        for name, text, length in views:
            encoded = self.tok(
                text,
                truncation=True,
                max_length=length,
                padding="max_length",
                return_tensors="pt",
            )
            result[f"{name}_ids"] = encoded["input_ids"].squeeze(0)
            result[f"{name}_mask"] = encoded["attention_mask"].squeeze(0)
        return result


def encode_views(ret, ids, mask, language):
    A.set_language(ret.backbone, language)
    hidden = ret.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    pooled = F.normalize(
        (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9), dim=-1
    )
    tokens = F.normalize(ret.proj(hidden), dim=-1)
    tokens = tokens * weights
    return pooled, tokens


def row_zscore(scores):
    """Remove per-query MaxSim scale caused by language/token-count differences."""
    scores = scores.float()
    centered = scores - scores.mean(-1, keepdim=True)
    scale = centered.square().mean(-1, keepdim=True).clamp(min=1e-6).sqrt()
    return centered / scale


def listwise_kd(student, teacher, temperature):
    teacher_prob = F.softmax(row_zscore(teacher) / temperature, dim=-1)
    student_log_prob = F.log_softmax(
        row_zscore(student) / temperature, dim=-1
    )
    return (
        F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
        * temperature
        * temperature
    )


def freeze_target_adapter_only(ret: XlmrRetriever, language: str) -> list[torch.nn.Parameter]:
    """Make the target adapter the complete and exact trainable parameter set.

    ``freeze_all_but`` operates on the backbone.  The retriever projection is
    outside that module, so leaving it untouched creates gradients that are
    never stepped or cleared by the adapter-only optimizer.  That does not
    update the projection, but it is a silent contract violation and wastes
    memory/compute.  Freeze every non-optimizer parameter and fail if the two
    sets ever diverge again.
    """
    params = A.freeze_all_but(ret.backbone, language, train_embeddings=False)
    allowed = {id(param) for param in params}
    for param in ret.parameters():
        if id(param) not in allowed:
            param.requires_grad = False
            param.grad = None
    actual = {id(param) for param in ret.parameters() if param.requires_grad}
    if actual != allowed:
        raise RuntimeError(
            "trainable-parameter contract drift: target adapter is not the "
            "only trainable parameter set"
        )
    return params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest-meta", required=True)
    ap.add_argument("--retriever", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--arm",
        choices=tuple(ARM_WEIGHTS),
        required=True,
    )
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--model-revision", required=True)
    ap.add_argument("--source-language", default=EN)
    ap.add_argument("--target-language", default=YO)
    ap.add_argument("--adapter-filename", default="adapter_yo.pt")
    ap.add_argument(
        "--contract",
        help="optional experiment-contract JSON embedded by SHA in the artifact",
    )
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--d-len", type=int, default=180)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--point-weight", type=float, default=1.0)
    ap.add_argument("--rel-weight", type=float, default=1.0)
    ap.add_argument("--rank-weight", type=float, default=1.0)
    ap.add_argument("--hard-weight", type=float, default=1.0)
    ap.add_argument("--reduction", type=int, default=16)
    ap.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--dev-batches", type=int, default=32)
    args = ap.parse_args()

    if args.source_language == args.target_language:
        raise SystemExit("source-language and target-language must differ")
    if Path(args.adapter_filename).name != args.adapter_filename:
        raise SystemExit("adapter-filename must be a basename")
    contract_hash = None
    if args.contract:
        contract_path = Path(args.contract)
        if not contract_path.is_file():
            raise SystemExit(f"missing experiment contract: {contract_path}")
        contract_hash = hashlib.sha256(contract_path.read_bytes()).hexdigest()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    set_seed(args.seed)
    weights = ARM_WEIGHTS[args.arm]
    point_w = args.point_weight * weights[0]
    rel_w = args.rel_weight * weights[1]
    rank_w = args.rank_weight * weights[2]
    hard_w = args.hard_weight * weights[3]

    meta_text = Path(args.manifest_meta).read_text(encoding="utf-8")
    meta = json.loads(meta_text)
    manifest_hash = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    if manifest_hash != meta["manifest_sha256"]:
        raise SystemExit(
            f"manifest hash mismatch: {manifest_hash} != {meta['manifest_sha256']}"
        )

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    checkpoint = torch.load(args.retriever, map_location="cpu", weights_only=False)
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("retriever is not clean XLM-R adapter v2")
    ret = XlmrRetriever(
        args.model,
        mode=checkpoint["mode"],
        dim=checkpoint["dim"],
        reduction=args.reduction,
        dtype=dtype,
        revision=args.model_revision,
    )
    ret.add_language(args.source_language)
    ret.add_language(args.target_language)
    missing, unexpected = ret.load_state_dict(checkpoint["state_dict"], strict=False)
    bad_missing = [
        key for key in missing
        if f".adapters.{args.target_language}." not in key
    ]
    if bad_missing or unexpected:
        raise SystemExit(
            f"retriever mismatch missing={bad_missing[:10]} "
            f"unexpected={unexpected[:10]}"
        )
    params = freeze_target_adapter_only(ret, args.target_language)
    ret = ret.to(device)
    logger.info(
        "arm=%s weights point/rel/rank/hard=%s/%s/%s/%s trainable=%.2fM",
        args.arm, point_w, rel_w, rank_w, hard_w,
        sum(param.numel() for param in params) / 1e6,
    )

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    train_ds = TDDataset(args.manifest, tok, "train", args.q_len, args.d_len)
    dev_ds = TDDataset(args.manifest, tok, "dev", args.q_len, args.d_len)
    has_negatives = bool(train_ds.rows and "n_en" in train_ds.rows[0])
    hard_arms = {
        "translate_train", "translate_realign", "hard_rank_kd",
        "hard_rank_realign",
    }
    if args.arm in hard_arms and not has_negatives:
        raise SystemExit(f"arm {args.arm} requires n_en/n_yo explicit negatives")
    train_dl = DataLoader(
        train_ds, batch_size=args.bs, shuffle=True, drop_last=True,
        num_workers=4, pin_memory=True,
    )
    dev_dl = DataLoader(
        dev_ds, batch_size=args.bs, shuffle=False, drop_last=True,
        num_workers=2, pin_memory=True,
    )
    dev_eval_rows = dev_ds.rows[: args.bs * args.dev_batches]
    dev_eval_sha256 = hashlib.sha256(
        "".join(
            row["q_en_sha256"] + row["d_en_sha256"]
            + row.get("n_en_sha256", "") + row.get("n_yo_sha256", "")
            for row in dev_eval_rows
        ).encode("ascii")
    ).hexdigest()
    logger.info("manifest train=%d dev=%d sha256=%s", len(train_ds), len(dev_ds),
                manifest_hash)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, args.warmup, args.steps
    )

    def move(batch, name):
        return batch[f"{name}_ids"].to(device), batch[f"{name}_mask"].to(device)

    def losses(batch):
        qe_i, qe_m = move(batch, "qe")
        qy_i, qy_m = move(batch, "qy")
        de_i, de_m = move(batch, "de")
        dy_i, dy_m = move(batch, "dy")
        # A frozen teacher still has stochastic dropout under train(). Make
        # English targets deterministic and restore the student's caller mode.
        student_training = ret.training
        ret.eval()
        with torch.no_grad():
            qe_pool, qe_tok = encode_views(
                ret, qe_i, qe_m, args.source_language
            )
            de_pool, de_tok = encode_views(
                ret, de_i, de_m, args.source_language
            )
            if has_negatives:
                ne_i, ne_m = move(batch, "ne")
                _, ne_tok = encode_views(
                    ret, ne_i, ne_m, args.source_language
                )
                teacher_scores = ret.score(
                    qe_tok,
                    torch.cat((de_tok, ne_tok), dim=0),
                    torch.cat((de_m, ne_m), dim=0),
                )
            else:
                teacher_scores = ret.score(qe_tok, de_tok, de_m)
        ret.train(student_training)
        qy_pool, qy_tok = encode_views(
            ret, qy_i, qy_m, args.target_language
        )
        dy_pool, dy_tok = encode_views(
            ret, dy_i, dy_m, args.target_language
        )
        point = 0.5 * (
            info_nce(qy_pool, qe_pool.to(qy_pool.dtype), 0.05)
            + info_nce(dy_pool, de_pool.to(dy_pool.dtype), 0.05)
        )
        rel = 0.5 * (
            relational_loss(qy_pool, qe_pool.to(qy_pool.dtype))
            + relational_loss(dy_pool, de_pool.to(dy_pool.dtype))
        )
        if has_negatives:
            ny_i, ny_m = move(batch, "ny")
            _, ny_tok = encode_views(
                ret, ny_i, ny_m, args.target_language
            )
            target_tok = torch.cat((dy_tok, ny_tok), dim=0)
            target_mask = torch.cat((dy_m, ny_m), dim=0)
        else:
            target_tok, target_mask = dy_tok, dy_m
        clir_scores = ret.score(qe_tok, target_tok, target_mask)
        mono_scores = ret.score(qy_tok, target_tok, target_mask)
        rank_clir = listwise_kd(clir_scores, teacher_scores, args.temperature)
        rank_mono = listwise_kd(mono_scores, teacher_scores, args.temperature)
        rank = 0.5 * (rank_clir + rank_mono)
        labels = torch.arange(clir_scores.shape[0], device=device)
        hard = 0.5 * (
            F.cross_entropy(clir_scores.float(), labels)
            + F.cross_entropy(mono_scores.float(), labels)
        )
        total = point_w * point + rel_w * rel + rank_w * rank + hard_w * hard
        agreement_clir = (
            clir_scores.argmax(-1) == teacher_scores.argmax(-1)
        ).float().mean()
        agreement_mono = (
            mono_scores.argmax(-1) == teacher_scores.argmax(-1)
        ).float().mean()
        return (
            total, point, rel, rank_clir, rank_mono, hard,
            agreement_clir, agreement_mono,
        )

    @torch.no_grad()
    def evaluate():
        ret.eval()
        totals = torch.zeros(7)
        count = 0
        for batch_index, batch in enumerate(dev_dl):
            if batch_index >= args.dev_batches:
                break
            values = losses(batch)
            measured = values[1:]
            totals += torch.tensor([float(value) for value in measured])
            count += 1
        ret.train()
        if not count:
            raise RuntimeError("empty held-out score-fidelity loader")
        return (totals / count).tolist()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(
        json.dumps({**vars(args), "manifest_sha256": manifest_hash}, indent=2) + "\n",
        encoding="utf-8",
    )
    iterator = iter(train_dl)
    running = torch.zeros(6)
    start = time.time()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_dl)
            batch = next(iterator)
        ret.train()
        optimizer.zero_grad(set_to_none=True)
        total, point, rel, rank_clir, rank_mono, hard, _, _ = losses(batch)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        running += torch.tensor(
            [
                float(total), float(point), float(rel), float(rank_clir),
                float(rank_mono), float(hard),
            ]
        )
        if step % args.log_every == 0:
            values = (running / args.log_every).tolist()
            logger.info(
                "step %d/%d total=%.4f point=%.4f rel=%.4f "
                "rank_clir=%.4f rank_mono=%.4f hard=%.4f %.2f step/s",
                step, args.steps, *values, step / (time.time() - start),
            )
            running.zero_()
        if step % args.eval_every == 0 or step == args.steps:
            point_d, rel_d, rc_d, rm_d, hard_d, ac_d, am_d = evaluate()
            logger.info(
                "[heldout] step=%d point=%.4f rel=%.4f rank_clir=%.4f "
                "rank_mono=%.4f hard=%.4f agree_clir=%.4f agree_mono=%.4f",
                step, point_d, rel_d, rc_d, rm_d, hard_d, ac_d, am_d,
            )
        if step == args.steps:
            final_dev = {
                "step": step,
                "point": point_d,
                "rel": rel_d,
                "rank_clir": rc_d,
                "rank_mono": rm_d,
                "hard": hard_d,
                "agreement_clir": ac_d,
                "agreement_mono": am_d,
                "manifest_sha256": manifest_hash,
                "dev_eval_n": len(dev_eval_rows),
                "dev_eval_sha256": dev_eval_sha256,
                "arm": args.arm,
            }
            (out / "final_dev.json").write_text(
                json.dumps(final_dev, indent=2) + "\n", encoding="utf-8"
            )
            torch.save(
                {
                    "model": args.model,
                    "model_revision": args.model_revision,
                    "reduction": args.reduction,
                    "adapter_architecture": "per_language_pre_ln_v2",
                    "adapter": A.adapter_state(
                        ret.backbone, args.target_language
                    ),
                    "source_language": args.source_language,
                    "target_language": args.target_language,
                    "step": step,
                    "seed": args.seed,
                    "objective": args.arm,
                    "weights": {
                        "point": point_w, "rel": rel_w, "rank": rank_w,
                        "hard": hard_w,
                    },
                    "retriever_ckpt": args.retriever,
                    "retriever_step": checkpoint.get("step"),
                    "manifest_sha256": manifest_hash,
                    "supervision": "synthetic_target_relevance_translate_distill",
                    "teacher_mode": "frozen_eval_deterministic",
                    "contract_sha256": contract_hash,
                },
                out / args.adapter_filename,
            )
    logger.info("done in %.1f min", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
