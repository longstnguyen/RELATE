#!/usr/bin/env python
"""Validate the locked mean-angular-scale control and its artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/relational_scale_control_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"FAIL: {message}")


def check_preflight(contract: dict) -> None:
    if contract.get("affected_scores_observed_before_lock") is not False:
        fail("design was not locked before scale-control scores")
    scope = contract["scope"]
    if scope["seeds"] != [42, 7, 23] or scope["steps"] != 20000:
        fail("seed/step matrix differs from the locked design")
    rule = contract.get("decision_rule", "")
    if "all three seeds" not in rule or "both datasets" not in rule:
        fail("missing no-gate completion rule")
    for name, item in contract["frozen_artifacts"].items():
        path = ROOT / item["path"]
        if not path.is_file():
            fail(f"missing frozen {name}: {path}")
        actual = sha256(path)
        if actual != item["sha256"]:
            fail(f"hash mismatch for {name}: {actual} != {item['sha256']}")


def check_adapter(path: Path, seed: int, contract: dict) -> None:
    if not path.is_file():
        fail(f"missing adapter: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    scope = contract["scope"]
    expected = {
        "model": scope["backbone"],
        "model_revision": scope["backbone_revision"],
        "step": scope["steps"],
        "seed": seed,
        "source_language": scope["source_language"],
        "target_language": scope["target_language"],
        "retriever_ckpt": "runs/ret_xlmrL_v2/retriever_last.pt",
        "retriever_step": 40000,
    }
    for key, value in expected.items():
        if checkpoint.get(key) != value:
            fail(f"{path}: {key}={checkpoint.get(key)!r}, expected {value!r}")
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        fail(f"{path}: wrong adapter architecture")
    expected_objective = {
        "align_weight": 1.0,
        "rel_weight": 1.0,
        "rel_target": "mean-scale",
        "mlm_weight": 1.0,
    }
    if checkpoint.get("objective", {}) != expected_objective:
        fail(f"{path}: objective={checkpoint.get('objective')!r}")

    args_path = path.parent / "args.json"
    if not args_path.is_file():
        fail(f"missing args manifest: {args_path}")
    args = json.loads(args_path.read_text(encoding="utf-8"))
    expected_args = {
        "steps": 20000,
        "bs": 16,
        "bs_mlm": 8,
        "lr": 0.0001,
        "warmup": 500,
        "align_weight": 1.0,
        "rel_weight": 1.0,
        "rel_target": "mean-scale",
        "mlm_weight": 1.0,
        "precision": "bf16",
        "seed": seed,
        "parallel": "data/raw/parallel/en-yo.jsonl",
        "mono": "data/proc/mono_yo_clean.jsonl",
        "retriever_ckpt": "runs/ret_xlmrL_v2/retriever_last.pt",
        "source_language": "en_XX",
        "target_language": "yo_NG",
        "adapter_filename": "adapter_yo.pt",
    }
    for key, value in expected_args.items():
        if args.get(key) != value:
            fail(f"{args_path}: {key}={args.get(key)!r}, expected {value!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, choices=[42, 7, 23])
    args = parser.parse_args()
    contract = json.loads(CONFIG.read_text(encoding="utf-8"))
    check_preflight(contract)
    if args.adapter:
        if args.seed is None:
            fail("--adapter requires --seed")
        check_adapter(ROOT / args.adapter, args.seed, contract)
    elif not args.preflight:
        fail("request --preflight or provide --adapter and --seed")
    print("PASS: relational mean-scale control contract")


if __name__ == "__main__":
    main()
