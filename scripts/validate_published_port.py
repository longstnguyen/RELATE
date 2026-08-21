#!/usr/bin/env python3
"""Fail-closed preflight/artifact validator for Tier-C matched ports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

# The queue executes this file directly (``python scripts/validate_...py``),
# where Python puts ``scripts/`` rather than the repository root on sys.path.
# Package import is still useful for ``python -m``/test callers, so support
# both entry points explicitly instead of depending on an inherited PYTHONPATH.
try:
    from scripts.test_published_objectives import check_pins
except ModuleNotFoundError:
    from test_published_objectives import check_pins


CONTRACT = Path("configs/published_ports_v1.json")
CONTRACT_SHA = "9e3953037e870ae47120bb508c57aeaaba35cc55f5c6853ff06aae4148e04f13"
PAIRDISTILL_CONTRACT = Path("configs/published_ports_v2.json")
PAIRDISTILL_CONTRACT_SHA = "db1d13a7b8eafa5978a83ab39fc17243223cddb94bd028237146d83541096075"
DRDECR_CONTRACT = Path("configs/published_ports_v3.json")
DRDECR_CONTRACT_SHA = "70dd995820a21980e79307ac130efbfe10fade2dea9f7daff0c499d9928d2487"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--method", choices=("pairdistill", "lancer", "drdecr"))
    parser.add_argument("--relalign", type=int, choices=(0, 1))
    parser.add_argument("--seed", type=int, choices=(42, 7, 23))
    parser.add_argument("--target-language")
    args = parser.parse_args()

    require(sha256(CONTRACT) == CONTRACT_SHA, "published-port contract changed")
    require(
        sha256(PAIRDISTILL_CONTRACT) == PAIRDISTILL_CONTRACT_SHA,
        "anchored PairDistill contract changed",
    )
    require(
        sha256(DRDECR_CONTRACT) == DRDECR_CONTRACT_SHA,
        "query+passage DR.DECR contract changed",
    )
    check_pins()
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    common = contract["common"]
    retriever = Path(common["retriever"])
    require(sha256(retriever) == common["retriever_sha256"], "retriever SHA changed")
    for language, spec in contract["manifests"].items():
        path = Path(spec["path"])
        if not path.is_file() and spec.get("status") == "deterministic_pending_before_scores":
            continue
        require(path.is_file(), f"missing {language} manifest")
        actual = sha256(path)
        meta_path = Path(spec["meta"])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        require(meta["manifest_sha256"] == actual, f"{language} manifest metadata changed")
        if "meta_sha256" in spec:
            require(sha256(meta_path) == spec["meta_sha256"],
                    f"{language} manifest metadata SHA changed")
        if spec.get("status", "ready") == "ready":
            require(actual == spec["sha256"], f"{language} manifest SHA changed")
        else:
            require(sha256(Path("scripts/build_published_port_manifest.py")) == spec["builder_sha256"],
                    f"{language} manifest builder changed")
            require(meta.get("target_language") == language, f"{language} metadata language")
            require(meta.get("target_code") == spec["target_code"], f"{language} target code")
            require(meta.get("source_manifest_sha256") == spec["source_manifest_sha256"],
                    f"{language} source manifest")
        if spec.get("requires_eval_overlap_gate"):
            gate = meta.get("eval_overlap_gate", {})
            require(meta.get("format") == "realign_td_hard_manifest_v2_eval_clean",
                    f"{language} manifest is not the eval-clean v2 format")
            require(gate.get("passed") is True, f"{language} eval-overlap gate failed")
            require(gate.get("normalization") ==
                    "NFKC + Unicode casefold + whitespace collapse",
                    f"{language} eval-overlap normalization changed")
            for key in (
                "residual_eval_query_overlap_rows",
                "residual_eval_judged_doc_overlap_rows",
                "residual_eval_positive_doc_overlap_rows",
                "train_dev_en_overlap",
                "train_dev_target_overlap",
            ):
                require(gate.get(key) == 0, f"{language} overlap gate {key} != 0")
            require(gate.get("excluded_rows") == spec["excluded_eval_overlap_rows"],
                    f"{language} excluded-row count changed")
            require(gate.get("topics_sha256") == spec["eval_topics_sha256"],
                    f"{language} eval topics changed")
            require(gate.get("qrels_sha256") == spec["eval_qrels_sha256"],
                    f"{language} eval qrels changed")
            require(gate.get("corpus_sha256") == spec["eval_corpus_sha256"],
                    f"{language} eval corpus changed")
            require(meta.get("repair_script_sha256") == spec["repair_script_sha256"],
                    f"{language} repair script changed")

    if args.adapter:
        require(None not in (args.method, args.relalign, args.seed, args.target_language),
                "artifact validation needs method/relalign/seed/target-language")
        artifact_contract_path = {
            "pairdistill": PAIRDISTILL_CONTRACT,
            "drdecr": DRDECR_CONTRACT,
            "lancer": CONTRACT,
        }[args.method]
        artifact_contract_sha = {
            "pairdistill": PAIRDISTILL_CONTRACT_SHA,
            "drdecr": DRDECR_CONTRACT_SHA,
            "lancer": CONTRACT_SHA,
        }[args.method]
        artifact_contract = json.loads(
            artifact_contract_path.read_text(encoding="utf-8")
        )
        artifact_common = artifact_contract["common"]
        checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=False)
        require(checkpoint.get("releasable") is True, "artifact is a smoke/non-release run")
        require(
            checkpoint.get("label") == artifact_contract["label"],
            "port label mismatch",
        )
        require(checkpoint.get("objective") == args.method, "method mismatch")
        require(checkpoint.get("relalign") is bool(args.relalign), "RelAlign arm mismatch")
        require(checkpoint.get("seed") == args.seed, "seed mismatch")
        require(checkpoint.get("target_language") == args.target_language,
                "target language mismatch")
        require(checkpoint.get("step") == artifact_common["updates"], "not fixed final step")
        require(checkpoint.get("model_revision") == artifact_common["model_revision"],
                "model revision mismatch")
        require(checkpoint.get("retriever_step") == artifact_common["retriever_step"],
                "retriever step mismatch")
        require(checkpoint.get("contract_sha256") == artifact_contract_sha,
                "artifact contract SHA mismatch")
        if args.method == "pairdistill":
            require(
                checkpoint.get("pairdistill_anchor")
                == artifact_contract["methods"]["pairdistill"]["anchor"],
                "PairDistill retrieval anchor mismatch",
            )
            require(checkpoint.get("pair_loss_alpha") == 3.0,
                    "PairDistill alpha mismatch")
        if args.method == "drdecr":
            require(checkpoint.get("drdecr_query_weight") == 0.5,
                    "DR.DECR query/passage weight mismatch")
            require(
                checkpoint.get("drdecr_representation_views")
                == "query_plus_positive_and_negative_passages",
                "DR.DECR representation branch mismatch",
            )
        count = sum(value.numel() for value in checkpoint["adapter"].values())
        require(count == artifact_common["trainable_parameters"],
                "adapter parameter count mismatch")
    print("PASS published-port preflight" + (" and artifact" if args.adapter else ""))


if __name__ == "__main__":
    main()
