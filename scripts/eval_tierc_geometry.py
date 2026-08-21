#!/usr/bin/env python3
"""Evaluate frozen Tier-C adapters on a locked held-out geometry diagnostic.

This script never trains, selects, or mutates an adapter.  It fails before
model construction if the contract, held-out rows, training-overlap gate, or
54 checkpoint provenance records are incomplete.  Results are append-only and
resume only when every stored provenance hash matches the current contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from xir.modeling import xlmr_adapter as A  # noqa: E402
from xir.modeling.xlmr_retriever import XlmrRetriever  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def selected_heldout(path: Path, source: str, count: int) -> list[dict[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("src") == source:
                rows.append({"en": row["en"], "tgt": row["yo"]})
    rows.sort(key=lambda row: hashlib.sha256(norm(row["en"]).encode()).hexdigest())
    if len(rows) < count:
        raise SystemExit(f"{path}: only {len(rows)} rows for {source}, need {count}")
    rows = rows[:count]
    if len({norm(row["en"]) for row in rows}) != count:
        raise SystemExit(f"{path}: duplicate normalized English held-out row")
    if len({norm(row["tgt"]) for row in rows}) != count:
        raise SystemExit(f"{path}: duplicate normalized target held-out row")
    return rows


def rows_sha(rows: list[dict[str, str]]) -> str:
    payload = "".join(f"{norm(row['en'])}\t{norm(row['tgt'])}\n" for row in rows)
    return hashlib.sha256(payload.encode()).hexdigest()


def audit_overlap(manifest: Path, rows: list[dict[str, str]]) -> dict:
    held_en = {norm(row["en"]) for row in rows}
    held_tgt = {norm(row["tgt"]) for row in rows}
    overlaps: list[dict] = []
    train_rows = 0
    with manifest.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            row = json.loads(line)
            if row.get("split") != "train":
                continue
            train_rows += 1
            for field in ("q_en", "d_en", "n_en"):
                if field in row and norm(row[field]) in held_en:
                    overlaps.append({"line": line_no, "field": field})
            for field in ("q_yo", "d_yo", "n_yo"):
                if field in row and norm(row[field]) in held_tgt:
                    overlaps.append({"line": line_no, "field": field})
            if len(overlaps) >= 20:
                break
    if overlaps:
        raise SystemExit(f"held-out/train exact-normalized overlap: {manifest}: {overlaps}")
    return {"train_rows_checked": train_rows, "exact_normalized_overlaps": 0}


def adapter_path(template: str, lang: str, method: str, arm: str, seed: int) -> Path:
    return REPO / template.format(lang=lang, method=method, arm=arm, seed=seed)


def validate_adapter(path: Path, cfg: dict, lang: str, method: str,
                     arm: str, seed: int) -> dict:
    if not path.is_file():
        raise SystemExit(f"missing adapter: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    expected = {
        "model": cfg["model"],
        "model_revision": cfg["model_revision"],
        "adapter_architecture": "per_language_pre_ln_v2",
        "source_language": cfg["source_language"],
        "target_language": cfg["languages"][lang]["target_language"],
        "step": 20000,
        "seed": seed,
        "objective": method,
        "relalign": arm == "rel",
        "retriever_step": cfg["retriever_step"],
        "manifest_sha256": cfg["languages"][lang]["manifest_sha256"],
        "releasable": True,
    }
    failures = {key: {"got": state.get(key), "expected": value}
                for key, value in expected.items() if state.get(key) != value}
    expected_weight = 1.0 if arm == "rel" else 0.0
    if float(state.get("rel_weight", -1)) != expected_weight:
        failures["rel_weight"] = {
            "got": state.get("rel_weight"), "expected": expected_weight,
        }
    if failures:
        raise SystemExit(f"adapter provenance mismatch {path}: {failures}")
    if not isinstance(state.get("adapter"), dict) or not state["adapter"]:
        raise SystemExit(f"empty adapter state: {path}")
    return state


def preflight(cfg: dict, config_sha: str) -> tuple[dict, dict]:
    retriever = REPO / cfg["retriever"]
    if sha256(retriever) != cfg["retriever_sha256"]:
        raise SystemExit("retriever SHA mismatch")
    heldout: dict[str, list[dict[str, str]]] = {}
    audit = {"schema": "tierc-geometry-preflight-v1", "config_sha256": config_sha,
             "languages": {}, "adapters": {}}
    for lang, lang_cfg in cfg["languages"].items():
        parallel = REPO / lang_cfg["parallel"]
        manifest = REPO / lang_cfg["manifest"]
        if sha256(manifest) != lang_cfg["manifest_sha256"]:
            raise SystemExit(f"{lang}: manifest SHA mismatch")
        rows = selected_heldout(parallel, cfg["heldout_source"], cfg["n_heldout"])
        heldout[lang] = rows
        audit["languages"][lang] = {
            "parallel": lang_cfg["parallel"],
            "parallel_sha256": sha256(parallel),
            "manifest": lang_cfg["manifest"],
            "manifest_sha256": sha256(manifest),
            "heldout_rows_sha256": rows_sha(rows),
            **audit_overlap(manifest, rows),
        }
    for lang in cfg["languages"]:
        for method in cfg["methods"]:
            pair_contracts = set()
            for seed in cfg["seeds"]:
                for arm in cfg["arms"]:
                    path = adapter_path(cfg["adapter_template"], lang, method, arm, seed)
                    state = validate_adapter(path, cfg, lang, method, arm, seed)
                    key = f"{lang}/{method}/{seed}/{arm}"
                    audit["adapters"][key] = {
                        "path": str(path.relative_to(REPO)),
                        "sha256": sha256(path),
                        "contract_sha256": state.get("contract_sha256"),
                    }
                    pair_contracts.add(state.get("contract_sha256"))
            if len(pair_contracts) != 1:
                raise SystemExit(f"contract drift within {lang}/{method}: {pair_contracts}")
    if len(audit["adapters"]) != 54:
        raise SystemExit(f"expected 54 adapters, found {len(audit['adapters'])}")
    return heldout, audit


def pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    hidden = hidden.float()
    mask = attention_mask.unsqueeze(-1).float()
    return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9), dim=-1)


@torch.inference_mode()
def encode(backbone, tokenizer, texts: list[str], language: str, device: torch.device,
           max_length: int, batch_size: int) -> torch.Tensor:
    A.set_language(backbone, language)
    result = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start:start + batch_size], padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        hidden = backbone(**encoded).last_hidden_state
        result.append(pool(hidden, encoded["attention_mask"]).cpu())
    return torch.cat(result)


def geometry(target: torch.Tensor, teacher: torch.Tensor, block: int) -> dict:
    off = ~torch.eye(block, dtype=torch.bool)
    errors, target_cos, teacher_cos = [], [], []
    for start in range(0, len(teacher), block):
        target_block = target[start:start + block]
        teacher_block = teacher[start:start + block]
        if len(target_block) != block:
            raise RuntimeError("held-out count must be divisible by geometry block size")
        target_gram = target_block @ target_block.T
        teacher_gram = teacher_block @ teacher_block.T
        errors.append(F.mse_loss(target_gram[off], teacher_gram[off]).item())
        target_cos.append(target_gram[off].mean().item())
        teacher_cos.append(teacher_gram[off].mean().item())
    return {
        "rel_error": sum(errors) / len(errors),
        "offdiag_cos": sum(target_cos) / len(target_cos),
        "offdiag_cos_teacher": sum(teacher_cos) / len(teacher_cos),
        "n_blocks": len(errors),
    }


def alignment(target: torch.Tensor, teacher: torch.Tensor) -> dict:
    similarity = target @ teacher.T
    gold = torch.arange(len(teacher))
    rank = (similarity > similarity.gather(1, gold[:, None])).sum(1)
    return {
        "acc@1": (rank == 0).float().mean().item(),
        "acc@10": (rank < 10).float().mean().item(),
        "cos_gold": similarity.gather(1, gold[:, None]).mean().item(),
    }


def load_existing(path: Path, config_sha: str, audit: dict) -> dict[tuple, dict]:
    result = {}
    if not path.exists():
        return result
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["language"], row["method"], row["seed"], row["arm"])
        if key in result:
            raise SystemExit(f"duplicate existing result at line {line_no}: {key}")
        adapter_key = f"{key[0]}/{key[1]}/{key[2]}/{key[3]}"
        expected = audit["adapters"][adapter_key]["sha256"]
        if row.get("config_sha256") != config_sha or row.get("adapter_sha256") != expected:
            raise SystemExit(f"stale existing result: {key}")
        result[key] = row
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tierc_geometry_diagnostic_v1.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    config_path = REPO / args.config
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("schema") != "tierc-geometry-diagnostic-v1":
        raise SystemExit("unexpected diagnostic contract schema")
    if cfg["n_heldout"] % cfg["geometry_block_size"]:
        raise SystemExit("n_heldout must be divisible by geometry block size")
    config_sha = sha256(config_path)
    heldout, audit = preflight(cfg, config_sha)
    audit_path = REPO / "runs/tierc_geometry_diagnostic_v1.preflight.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    incoming = audit_path.with_suffix(".json.incoming")
    incoming.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    incoming.replace(audit_path)
    print(f"PASS preflight: 3 languages, 54 adapters, zero held-out/train overlap; {audit_path}")
    if args.preflight_only:
        return

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("released diagnostic requires CUDA bf16 forward")
    checkpoint = torch.load(REPO / cfg["retriever"], map_location="cpu", weights_only=False)
    if checkpoint.get("step") != cfg["retriever_step"]:
        raise SystemExit("retriever step mismatch")
    if checkpoint.get("adapter_architecture") != "per_language_pre_ln_v2":
        raise SystemExit("retriever architecture mismatch")
    retriever = XlmrRetriever(
        cfg["model"], mode=checkpoint["mode"], dim=checkpoint["dim"],
        reduction=16, dtype=torch.bfloat16, revision=cfg["model_revision"],
    )
    retriever.add_language(cfg["source_language"])
    for lang_cfg in cfg["languages"].values():
        retriever.add_language(lang_cfg["target_language"])
    missing, unexpected = retriever.load_state_dict(checkpoint["state_dict"], strict=False)
    target_names = {item["target_language"] for item in cfg["languages"].values()}
    bad_missing = [key for key in missing
                   if not any(f".adapters.{name}." in key for name in target_names)]
    if bad_missing or unexpected:
        raise SystemExit(f"retriever mismatch: missing={bad_missing[:8]} unexpected={unexpected[:8]}")
    retriever = retriever.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["model_revision"])

    output = REPO / cfg["output"]
    existing = load_existing(output, config_sha, audit)
    for lang, lang_cfg in cfg["languages"].items():
        rows = heldout[lang]
        teacher = encode(
            retriever.backbone, tokenizer, [row["en"] for row in rows],
            cfg["source_language"], device, cfg["max_length"], cfg["encode_batch"],
        )
        for method in cfg["methods"]:
            for seed in cfg["seeds"]:
                for arm in cfg["arms"]:
                    key = (lang, method, seed, arm)
                    if key in existing:
                        print(f"SKIP complete {lang}/{method}/s{seed}/{arm}")
                        continue
                    adapter = adapter_path(cfg["adapter_template"], lang, method, arm, seed)
                    state = validate_adapter(adapter, cfg, lang, method, arm, seed)
                    A.load_adapter_state(retriever.backbone, lang_cfg["target_language"], state["adapter"])
                    target = encode(
                        retriever.backbone, tokenizer, [row["tgt"] for row in rows],
                        lang_cfg["target_language"], device, cfg["max_length"],
                        cfg["encode_batch"],
                    )
                    row = {
                        "schema": cfg["schema"], "config_sha256": config_sha,
                        "language": lang, "target_language": lang_cfg["target_language"],
                        "method": method, "seed": seed, "arm": arm,
                        "adapter": str(adapter.relative_to(REPO)),
                        "adapter_sha256": audit["adapters"][f"{lang}/{method}/{seed}/{arm}"]["sha256"],
                        "heldout_rows_sha256": audit["languages"][lang]["heldout_rows_sha256"],
                        **geometry(target, teacher, cfg["geometry_block_size"]),
                        "alignment": alignment(target, teacher),
                    }
                    with output.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    existing[key] = row
                    print(
                        f"DONE {lang}/{method}/s{seed}/{arm} "
                        f"err={row['rel_error']:.6f} cos={row['offdiag_cos']:.4f} "
                        f"acc1={row['alignment']['acc@1']:.4f}", flush=True,
                    )
    if len(existing) != 54:
        raise SystemExit(f"incomplete diagnostic: {len(existing)}/54 adapters")
    print(f"COMPLETE 54/54: {output}")


if __name__ == "__main__":
    main()
