#!/usr/bin/env python3
"""Matched target-adapter ports of audited published training objectives."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import set_seed
from xir.modeling import xlmr_adapter as A
from xir.modeling.xlmr_retriever import XlmrRetriever
from xir.training.published_objectives import (
    anchored_pairdistill_loss,
    drdecr_representation_stage,
    drdecr_greedy_token_mse,
    drdecr_relevance_kd,
    language_correlation_loss,
    pairdistill_loss,
)
from xir.training.train_lang_module import relational_loss
from xir.training.train_realign_td import (
    TDDataset,
    encode_views,
    freeze_target_adapter_only,
)


logger = logging.getLogger("published_port")
SOURCE_LANGUAGE = "en_XX"


class PublishedDataset(TDDataset):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        result["teacher_margin"] = torch.tensor(
            float(self.rows[index]["teacher_margin"]), dtype=torch.float32
        )
        return result


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("pairdistill", "lancer", "drdecr"), required=True)
    parser.add_argument("--relalign", action="store_true")
    parser.add_argument("--contract", default="configs/published_ports_v1.json")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-meta", required=True)
    parser.add_argument("--retriever", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--target-language", required=True)
    parser.add_argument("--model", default="xlm-roberta-large")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--drdecr-rep-steps", type=int, default=10_000)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--q-len", type=int, default=32)
    parser.add_argument("--d-len", type=int, default=180)
    parser.add_argument("--rel-weight", type=float, default=1.0)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, choices=(42, 7, 23), required=True)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--dev-batches", type=int, default=16)
    parser.add_argument("--smoke-test", action="store_true",
                        help="allow a non-releasable short integration run")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S"
    )
    set_seed(args.seed)
    contract_path = Path(args.contract)
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    common = contract["common"]
    if args.method not in contract["methods"]:
        raise SystemExit("method missing from frozen port contract")
    if args.method == "pairdistill":
        pair_contract = contract["methods"]["pairdistill"]
        if pair_contract.get("only_pair_loss") is not False:
            raise SystemExit("PairDistill contract must retain its retrieval anchor")
        if float(pair_contract.get("pair_loss_alpha", 0.0)) != 3.0:
            raise SystemExit("PairDistill contract must use pinned alpha=3.0")
    if not args.smoke_test:
        if args.steps != common["updates"] or args.bs != common["batch_size"]:
            raise SystemExit("step/batch budget differs from frozen port contract")
        if args.lr != common["learning_rate"] or args.warmup != common["warmup"]:
            raise SystemExit("optimizer differs from frozen port contract")
    if args.model != common["backbone"] or args.model_revision != common["model_revision"]:
        raise SystemExit("model/revision differs from frozen port contract")
    if args.method == "drdecr" and not args.smoke_test and args.drdecr_rep_steps != 10_000:
        raise SystemExit("DR.DECR matched port requires the locked 10k/10k stages")

    manifest_meta = json.loads(Path(args.manifest_meta).read_text(encoding="utf-8"))
    manifest_sha = file_sha256(args.manifest)
    if manifest_sha != manifest_meta["manifest_sha256"]:
        raise SystemExit("manifest/meta SHA mismatch")
    language_item = next(
        ((name, value) for name, value in contract["manifests"].items()
         if value.get("target_module") == args.target_language), None
    )
    if language_item is None:
        raise SystemExit(f"target manifest is absent from contract: {args.target_language}")
    language_name, language_contract = language_item
    if language_contract["path"] != args.manifest or language_contract["meta"] != args.manifest_meta:
        raise SystemExit("manifest paths differ from frozen port contract")
    if language_contract.get("status", "ready") == "ready":
        if language_contract["sha256"] != manifest_sha:
            raise SystemExit("manifest SHA differs from frozen port contract")
    elif language_contract.get("status") == "deterministic_pending_before_scores":
        if file_sha256("scripts/build_published_port_manifest.py") != language_contract["builder_sha256"]:
            raise SystemExit("deterministic manifest builder changed")
        for key, expected in {
            "target_language": language_name,
            "target_code": language_contract["target_code"],
            "source_manifest_sha256": language_contract["source_manifest_sha256"],
            "model_revision": "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
            "manifest_sha256": manifest_sha,
        }.items():
            if manifest_meta.get(key) != expected:
                raise SystemExit(f"deterministic manifest metadata mismatch: {key}")
    else:
        raise SystemExit("unknown manifest contract state")

    checkpoint = torch.load(args.retriever, map_location="cpu", weights_only=False)
    if file_sha256(args.retriever) != common["retriever_sha256"]:
        raise SystemExit("retriever SHA differs from frozen port contract")
    if checkpoint.get("step") != common["retriever_step"]:
        raise SystemExit("retriever step mismatch")
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("retriever is not clean XLM-R adapter v2")

    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    retriever = XlmrRetriever(
        args.model, mode=checkpoint["mode"], dim=checkpoint["dim"],
        reduction=16, dtype=dtype, revision=args.model_revision,
    )
    retriever.add_language(SOURCE_LANGUAGE)
    retriever.add_language(args.target_language)
    missing, unexpected = retriever.load_state_dict(checkpoint["state_dict"], strict=False)
    bad_missing = [
        key for key in missing if f".adapters.{args.target_language}." not in key
    ]
    if bad_missing or unexpected:
        raise SystemExit(
            f"retriever mismatch missing={bad_missing[:10]} unexpected={unexpected[:10]}"
        )
    parameters = freeze_target_adapter_only(retriever, args.target_language)
    trainable_count = sum(parameter.numel() for parameter in parameters)
    if trainable_count != common["trainable_parameters"]:
        raise SystemExit(f"trainable set changed: {trainable_count}")
    retriever = retriever.to(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    train_dataset = PublishedDataset(
        args.manifest, tokenizer, "train", args.q_len, args.d_len
    )
    dev_dataset = PublishedDataset(
        args.manifest, tokenizer, "dev", args.q_len, args.d_len
    )
    if not train_dataset.rows or "n_en" not in train_dataset.rows[0]:
        raise SystemExit("published ports require explicit positive/negative rows")
    train_loader = DataLoader(
        train_dataset, batch_size=args.bs, shuffle=True, drop_last=True,
        num_workers=4, pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_dataset, batch_size=args.bs, shuffle=False, drop_last=True,
        num_workers=2, pin_memory=True,
    )
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup, args.steps)

    def move(batch, name):
        return batch[f"{name}_ids"].to(device), batch[f"{name}_mask"].to(device)

    def calculate(batch, step):
        qe_ids, qe_mask = move(batch, "qe")
        qy_ids, qy_mask = move(batch, "qy")
        de_ids, de_mask = move(batch, "de")
        dy_ids, dy_mask = move(batch, "dy")
        ne_ids, ne_mask = move(batch, "ne")
        ny_ids, ny_mask = move(batch, "ny")
        teacher_margin = batch["teacher_margin"].to(device)

        student_was_training = retriever.training
        retriever.eval()
        with torch.no_grad():
            qe_pool, qe_tok = encode_views(retriever, qe_ids, qe_mask, SOURCE_LANGUAGE)
            de_pool, de_tok = encode_views(retriever, de_ids, de_mask, SOURCE_LANGUAGE)
            ne_pool, ne_tok = encode_views(retriever, ne_ids, ne_mask, SOURCE_LANGUAGE)
            teacher_scores = retriever.score(
                qe_tok, torch.cat((de_tok, ne_tok), 0),
                torch.cat((de_mask, ne_mask), 0),
            )
        retriever.train(student_was_training)
        qy_pool, qy_tok = encode_views(retriever, qy_ids, qy_mask, args.target_language)
        dy_pool, dy_tok = encode_views(retriever, dy_ids, dy_mask, args.target_language)
        ny_pool, ny_tok = encode_views(retriever, ny_ids, ny_mask, args.target_language)
        target_tokens = torch.cat((dy_tok, ny_tok), 0)
        target_mask = torch.cat((dy_mask, ny_mask), 0)
        clir_scores = retriever.score(qe_tok, target_tokens, target_mask)
        mono_scores = retriever.score(qy_tok, target_tokens, target_mask)
        batch_size = qe_ids.size(0)
        rows = torch.arange(batch_size, device=device)
        labels = rows
        hard = 0.5 * (
            F.cross_entropy(clir_scores.float(), labels)
            + F.cross_entropy(mono_scores.float(), labels)
        )
        relational = (
            relational_loss(qy_pool, qe_pool.to(qy_pool.dtype))
            + relational_loss(dy_pool, de_pool.to(dy_pool.dtype))
            + relational_loss(ny_pool, ne_pool.to(ny_pool.dtype))
        ) / 3.0

        pair = torch.zeros((), device=device)
        correlation = torch.zeros((), device=device)
        representation = torch.zeros((), device=device)
        relevance = torch.zeros((), device=device)
        if args.method == "pairdistill":
            def paired(scores):
                return torch.stack((scores[rows, rows], scores[rows, rows + batch_size]), 1)
            pair = 0.5 * (
                pairdistill_loss(paired(clir_scores), teacher_margin)
                + pairdistill_loss(paired(mono_scores), teacher_margin)
            )
            pair_alpha = float(contract["methods"]["pairdistill"]["pair_loss_alpha"])
            base = anchored_pairdistill_loss(hard, pair, pair_alpha)
            stage = "inbatch_ce_plus_pairwise_kd"
        elif args.method == "lancer":
            features = torch.cat((
                qe_pool, de_pool, ne_pool, qy_pool, dy_pool, ny_pool,
            ), 0)
            language_ids = torch.cat((
                torch.zeros(3 * batch_size, dtype=torch.long, device=device),
                torch.ones(3 * batch_size, dtype=torch.long, device=device),
            ))
            language_labels = F.one_hot(language_ids, num_classes=2)
            correlation = language_correlation_loss(features, language_labels)
            base = hard + correlation
            stage = "rank_plus_language_correlation"
        else:
            if step <= args.drdecr_rep_steps:
                representation_query = drdecr_greedy_token_mse(
                    qy_tok, qe_tok, qy_mask, qe_mask
                )
                representation_passage = 0.5 * (
                    drdecr_greedy_token_mse(
                        dy_tok, de_tok, dy_mask, de_mask
                    )
                    + drdecr_greedy_token_mse(
                        ny_tok, ne_tok, ny_mask, ne_mask
                    )
                )
                query_weight = float(
                    contract["methods"]["drdecr"]["query_weight"]
                )
                representation = drdecr_representation_stage(
                    representation_query,
                    representation_passage,
                    query_weight,
                )
                base = representation
                stage = "representation_kd_query_plus_passage"
            else:
                relevance = 0.5 * (
                    drdecr_relevance_kd(clir_scores, teacher_scores, 2.0)
                    + drdecr_relevance_kd(mono_scores, teacher_scores, 2.0)
                )
                base = relevance
                stage = "relevance_kd"
        total = base + (args.rel_weight * relational if args.relalign else 0.0)
        return {
            "total": total, "base": base, "rel": relational, "hard": hard,
            "pair": pair, "correlation": correlation,
            "representation": representation, "relevance": relevance,
            "stage": stage,
        }

    @torch.no_grad()
    def evaluate(step):
        retriever.eval()
        totals = {key: 0.0 for key in (
            "total", "base", "rel", "hard", "pair", "correlation",
            "representation", "relevance",
        )}
        count = 0
        for batch_index, batch in enumerate(dev_loader):
            if batch_index >= args.dev_batches:
                break
            values = calculate(batch, step)
            for key in totals:
                totals[key] += float(values[key])
            count += 1
        retriever.train()
        if count == 0:
            raise RuntimeError("empty published-port dev loader")
        return {key: value / count for key, value in totals.items()}

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    contract_sha = file_sha256(contract_path)
    provenance = {
        **vars(args), "contract_sha256": contract_sha,
        "manifest_sha256": manifest_sha, "trainable_parameters": trainable_count,
        "official_source": contract["methods"][args.method]["official_source"],
        "deviations": contract["methods"][args.method]["deviations"],
    }
    (output / "args.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    iterator = iter(train_loader)
    running_total = running_base = running_rel = 0.0
    start = time.time()
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        retriever.train()
        optimizer.zero_grad(set_to_none=True)
        values = calculate(batch, step)
        if not torch.isfinite(values["total"]):
            raise RuntimeError(f"non-finite loss at step {step}: {values}")
        values["total"].backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        running_total += float(values["total"])
        running_base += float(values["base"])
        running_rel += float(values["rel"])
        if step % args.log_every == 0:
            logger.info(
                "step %d/%d stage=%s total=%.6f base=%.6f rel=%.6f %.2f step/s",
                step, args.steps, values["stage"],
                running_total / args.log_every,
                running_base / args.log_every,
                running_rel / args.log_every,
                step / (time.time() - start),
            )
            running_total = running_base = running_rel = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            dev = evaluate(step)
            logger.info("[heldout] step=%d %s", step, json.dumps(dev, sort_keys=True))

    final_dev = {"step": args.steps, "method": args.method,
                 "relalign": args.relalign, **dev}
    (output / "final_dev.json").write_text(
        json.dumps(final_dev, indent=2) + "\n", encoding="utf-8"
    )
    torch.save(
        {
            "model": args.model, "model_revision": args.model_revision,
            "reduction": 16, "adapter_architecture": "per_language_pre_ln_v2",
            "adapter": A.adapter_state(retriever.backbone, args.target_language),
            "source_language": SOURCE_LANGUAGE,
            "target_language": args.target_language,
            "step": args.steps, "seed": args.seed,
            "objective": args.method, "relalign": args.relalign,
            "rel_weight": args.rel_weight if args.relalign else 0.0,
            "pairdistill_anchor": (
                contract["methods"][args.method].get("anchor")
                if args.method == "pairdistill" else None
            ),
            "pair_loss_alpha": (
                contract["methods"][args.method].get("pair_loss_alpha")
                if args.method == "pairdistill" else None
            ),
            "drdecr_query_weight": (
                contract["methods"][args.method].get("query_weight")
                if args.method == "drdecr" else None
            ),
            "drdecr_representation_views": (
                "query_plus_positive_and_negative_passages"
                if args.method == "drdecr" else None
            ),
            "retriever_ckpt": args.retriever,
            "retriever_step": checkpoint.get("step"),
            "manifest_sha256": manifest_sha,
            "contract_sha256": contract_sha,
            "official_source": contract["methods"][args.method]["official_source"],
            "label": contract["label"],
            "releasable": not args.smoke_test,
        },
        output / "adapter_target.pt",
    )
    logger.info("done in %.1f min", (time.time() - start) / 60)


if __name__ == "__main__":
    main()
