#!/usr/bin/env python
"""Fail-closed preflight for the frozen post-core WSDM experiment contract."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

from xir.training.train_realign_td import ARM_WEIGHTS, freeze_target_adapter_only


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/wsdm_methodology_preflight.json"
EXPECTED_ARMS = {
    "translate_train": (0, 0, 0, 1),
    "translate_realign": (0, 1, 0, 1),
    "hard_rank_kd": (0, 0, 1, 0),
    "hard_rank_realign": (0, 1, 1, 0),
}
EXPECTED_SEEDS = (42, 7, 23)
EXPECTED_STEPS = 20_000
NLLB_REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
XLMR_REVISION = "c23d21b0620b635a76227c604d44e43a9f0ee389"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def hash_and_count(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    lines = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
            lines += block.count(b"\n")
    return digest.hexdigest(), lines


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def main() -> None:
    errors: list[str] = []
    checks: dict[str, object] = {}
    try:
        actual_arms = {name: ARM_WEIGHTS.get(name) for name in EXPECTED_ARMS}
        require(actual_arms == EXPECTED_ARMS, f"arm weights drifted: {actual_arms}")
        for base, method in (
            ("translate_train", "translate_realign"),
            ("hard_rank_kd", "hard_rank_realign"),
        ):
            delta = tuple(b != m for b, m in zip(EXPECTED_ARMS[base], EXPECTED_ARMS[method]))
            require(delta == (False, True, False, False), f"non-causal pair {base}/{method}")
        checks["arms"] = {key: list(value) for key, value in EXPECTED_ARMS.items()}
        require(callable(freeze_target_adapter_only), "target-only freezing guard missing")
        checks["trainable_parameters"] = "target adapter only; runtime exact-set assertion"

        manifest = ROOT / "data/proc/realign_td_manifest.jsonl"
        meta_path = ROOT / "data/proc/realign_td_manifest.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest_hash, manifest_lines = hash_and_count(manifest)
        require(meta.get("n") == 200_000, f"base manifest n={meta.get('n')}")
        require(manifest_lines == 200_000, f"base manifest lines={manifest_lines}")
        require(manifest_hash == meta.get("manifest_sha256"), "base manifest hash mismatch")
        require(meta.get("model") == "facebook/nllb-200-distilled-600M", "translation model drift")
        require(meta.get("model_revision") == NLLB_REVISION, "translation revision drift")
        require("connected components" in meta.get("split_rule", ""), "unsafe split rule")
        checks["base_manifest"] = {
            "n": manifest_lines,
            "sha256": manifest_hash,
            "model_revision": meta["model_revision"],
            "split_rule": meta["split_rule"],
        }

        retriever_path = ROOT / "runs/ret_xlmrL_v2/retriever_last.pt"
        checkpoint = torch.load(retriever_path, map_location="cpu", weights_only=False, mmap=True)
        require(checkpoint.get("adapter_architecture") == "per_language_pre_ln_v2", "unclean adapter")
        require(checkpoint.get("model_name") == "xlm-roberta-large", "backbone drift")
        require(checkpoint.get("model_revision") == XLMR_REVISION, "backbone revision drift")
        require(checkpoint.get("step") == 40_000, "retriever checkpoint step drift")
        checks["retriever"] = {
            key: checkpoint.get(key)
            for key in ("model_name", "model_revision", "adapter_architecture", "step", "mode", "dim")
        }
        del checkpoint

        runner = (ROOT / "scripts/run_hard_td_seed.sh").read_text(encoding="utf-8")
        controller = (ROOT / "scripts/queue_hard_td_factorial.sh").read_text(encoding="utf-8")
        require("STEPS=${HARD_TD_STEPS:-20000}" in runner, "runner is not fixed at 20k")
        require("arms=(translate_train translate_realign hard_rank_kd hard_rank_realign)" in runner,
                "runner arm set/order drift")
        require("for seed in 42 7 23" in controller, "controller seed set/order drift")
        require("multilang_extra_seeds.complete" in controller, "full-core release gate missing")
        require("td_point_realign_replication.complete" in controller, "matched-core release gate missing")
        require("XIR_WSDM_GPU_CANDIDATES" in controller,
                "runtime GPU-candidate policy hook missing")
        checks["queue"] = {
            "seeds": list(EXPECTED_SEEDS),
            "steps": EXPECTED_STEPS,
            # Device placement is operational rather than part of the causal
            # estimand. env.sh currently restricts the local checkout to GPUs
            # 0/1;
            # remote H200/RTX hosts retain their separately audited mappings.
            "gpu_policy": "runtime host policy; local GPUs 0/1 only",
            "release_gates": [
                "multilang_extra_seeds.complete",
                "td_point_realign_replication.complete",
            ],
        }

        env_text = (ROOT / "env.sh").read_text(encoding="utf-8")
        port_runner = (ROOT / "scripts/run_published_port_seed.sh").read_text(
            encoding="utf-8"
        )
        port_controller = (ROOT / "scripts/queue_published_ports.sh").read_text(
            encoding="utf-8"
        )
        falsification_controller = (
            ROOT / "scripts/queue_relational_falsification.sh"
        ).read_text(encoding="utf-8")
        require('export XIR_WSDM_GPU_CANDIDATES="0 1"' in env_text,
                "local GPU0/1 candidate policy missing")
        require('case "$GPU" in 0|1)' in port_runner,
                "published-port local GPU0/1 guard missing")
        require("gpu=0" in port_controller,
                "published-port controller is not pinned to local GPU0")
        require('"$seed" 0' in falsification_controller,
                "falsification controller is not serialized on local GPU0")
        checks["local_resource_policy"] = {
            "allowed_physical_gpus": [0, 1],
            "primary_physical_gpus": [0],
            "opportunistic_shared_gpus": [1],
            "max_concurrent_xir_jobs_on_shared_gpu1": 1,
            "shared_gpu_min_free_mib": 16000,
            "excluded_physical_gpus": [2, 3],
            "scientific_contract_changed": False,
        }

        direct_path = ROOT / "configs/direct_method_comparison_v1.json"
        direct = json.loads(direct_path.read_text(encoding="utf-8"))
        require(direct.get("protocol") == "wsdm27-realign-v1",
                "direct-method protocol drift")
        require(direct["new_cells"].get("count") == 12,
                "direct-method cell count drift")
        require(direct["new_cells"].get("seeds") == list(EXPECTED_SEEDS),
                "direct-method seed drift")
        require(set(direct["new_cells"]["languages"]) == {"sw", "zh"},
                "direct-method language drift")
        require(direct["arms"]["base"]["weights"] ==
                {"point": 0.0, "rel": 0.0, "rank": 0.0, "hard": 1.0},
                "direct base objective drift")
        require(direct["arms"]["rel"]["weights"] ==
                {"point": 0.0, "rel": 1.0, "rank": 0.0, "hard": 1.0},
                "direct RelAlign objective drift")
        require(direct["amendment_status"].get("core_scores_observed") is True,
                "direct amendment evidence disclosure missing")
        require(direct["amendment_status"].get(
                    "swahili_chinese_direct_scores_observed") is False,
                "new direct score-at-lock disclosure drift")
        direct_common = direct["common"]
        direct_trainer = ROOT / direct_common["trainer"]
        require(hash_and_count(direct_trainer)[0] ==
                direct_common["trainer_sha256"], "direct trainer SHA drift")
        source_contract = ROOT / direct_common["source_pack_contract"]
        require(hash_and_count(source_contract)[0] ==
                direct_common["source_pack_contract_sha256"],
                "direct source-pack contract SHA drift")

        direct_controller = (ROOT / "scripts/queue_direct_method.sh").read_text(
            encoding="utf-8"
        )
        port_controller = (ROOT / "scripts/queue_published_ports.sh").read_text(
            encoding="utf-8"
        )
        require("run_language sw" in direct_controller and
                "run_language zh" in direct_controller,
                "direct controller language order drift")
        require("xlmrL_backbone_breadth.complete" in direct_controller,
                "direct controller breadth gate missing")
        require("direct_method_sw.complete" in port_controller,
                "published-port Swahili direct gate missing")
        require("direct_method_zh.complete" in port_controller,
                "published-port Chinese direct gate missing")
        checks["direct_method_completion"] = {
            "new_cells": 12,
            "languages": ["sw", "zh"],
            "seeds": list(EXPECTED_SEEDS),
            "arms": ["hard-CE", "hard-CE+RelAlign"],
            "unique_total_training_cells": 166,
            "ordering": [
                "Chinese XLM-R breadth",
                "Swahili direct pair",
                "Yoruba published ports",
                "Chinese direct pair",
                "Swahili/Chinese published ports",
            ],
        }
    except Exception as exc:
        errors.append(str(exc))

    payload = {
        "schema": "wsdm_methodology_preflight_v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "passed": not errors,
        "paper_estimand": "same training recipe versus same recipe plus RelAlign",
        "checks": checks,
        "errors": errors,
    }
    atomic_json(OUT, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
