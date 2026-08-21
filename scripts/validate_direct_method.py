#!/usr/bin/env python3
"""Fail-closed validator for the same-pack full-method comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


CONTRACT = Path("configs/direct_method_comparison_v1.json")
CONTRACT_SHA256 = "1fb288a497c262f329120c57ba83f9b6cb7aebca8ba2ea7bf3922b0cff96036b"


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
    parser.add_argument("--lang", choices=("sw", "zh"))
    parser.add_argument("--arm", choices=("base", "rel"))
    parser.add_argument("--seed", type=int, choices=(42, 7, 23))
    args = parser.parse_args()

    require(sha256(CONTRACT) == CONTRACT_SHA256, "direct-method contract changed")
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    common = contract["common"]
    trainer = Path(common["trainer"])
    require(sha256(trainer) == common["trainer_sha256"], "trainer changed")
    retriever = Path(common["retriever"])
    require(sha256(retriever) == common["retriever_sha256"], "retriever changed")

    source_contract_path = Path(common["source_pack_contract"])
    require(
        sha256(source_contract_path) == common["source_pack_contract_sha256"],
        "source-pack contract changed",
    )
    source_contract = json.loads(source_contract_path.read_text(encoding="utf-8"))

    ready_manifests: dict[str, tuple[Path, str]] = {}
    for lang, cell in contract["new_cells"]["languages"].items():
        source_spec = source_contract["manifests"][cell["manifest_key"]]
        manifest = Path(source_spec["path"])
        if source_spec.get("status", "ready") != "ready" and not manifest.is_file():
            continue
        require(manifest.is_file(), f"missing {lang} manifest")
        actual = sha256(manifest)
        meta_path = Path(source_spec["meta"])
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        require(meta.get("manifest_sha256") == actual, f"{lang} manifest metadata")
        if "meta_sha256" in source_spec:
            require(sha256(meta_path) == source_spec["meta_sha256"],
                    f"{lang} manifest metadata SHA")
        if source_spec.get("status", "ready") == "ready":
            require(actual == source_spec["sha256"], f"{lang} manifest SHA")
        else:
            builder = Path("scripts/build_published_port_manifest.py")
            require(sha256(builder) == source_spec["builder_sha256"],
                    f"{lang} manifest builder changed")
            require(meta.get("target_language") == lang,
                    f"{lang} metadata target language")
            require(meta.get("target_code") == source_spec["target_code"],
                    f"{lang} metadata target code")
            require(meta.get("source_manifest_sha256") ==
                    source_spec["source_manifest_sha256"],
                    f"{lang} source manifest")
        if source_spec.get("requires_eval_overlap_gate"):
            gate = meta.get("eval_overlap_gate", {})
            require(meta.get("format") == "realign_td_hard_manifest_v2_eval_clean",
                    f"{lang} manifest is not eval-clean v2")
            require(gate.get("passed") is True, f"{lang} eval-overlap gate")
            for key in (
                "residual_eval_query_overlap_rows",
                "residual_eval_judged_doc_overlap_rows",
                "residual_eval_positive_doc_overlap_rows",
                "train_dev_en_overlap",
                "train_dev_target_overlap",
            ):
                require(gate.get(key) == 0, f"{lang} overlap gate {key}")
            require(gate.get("excluded_rows") ==
                    source_spec["excluded_eval_overlap_rows"],
                    f"{lang} excluded-row count")
        ready_manifests[lang] = (manifest, actual)

    if args.adapter is not None:
        require(None not in (args.lang, args.arm, args.seed),
                "artifact validation requires lang/arm/seed")
        require(args.lang in ready_manifests, f"{args.lang} manifest is not ready")
        checkpoint = torch.load(args.adapter, map_location="cpu", weights_only=False)
        arm = contract["arms"][args.arm]
        cell = contract["new_cells"]["languages"][args.lang]
        require(checkpoint.get("objective") == arm["trainer_arm"], "objective mismatch")
        require(checkpoint.get("weights") == arm["weights"], "loss-weight mismatch")
        require(checkpoint.get("seed") == args.seed, "seed mismatch")
        require(checkpoint.get("step") == common["updates"], "not fixed final step")
        require(checkpoint.get("model_revision") == common["model_revision"],
                "model revision mismatch")
        require(checkpoint.get("retriever_step") == common["retriever_step"],
                "retriever step mismatch")
        require(checkpoint.get("source_language") == common["source_language"],
                "source language mismatch")
        require(checkpoint.get("target_language") == cell["target_module"],
                "target language mismatch")
        require(checkpoint.get("manifest_sha256") == ready_manifests[args.lang][1],
                "manifest mismatch")
        require(checkpoint.get("contract_sha256") == CONTRACT_SHA256,
                "embedded contract mismatch")
        count = sum(value.numel() for value in checkpoint["adapter"].values())
        require(count == common["trainable_parameters"], "adapter parameter count")

    print("PASS direct-method preflight" + (" and artifact" if args.adapter else ""))


if __name__ == "__main__":
    main()
