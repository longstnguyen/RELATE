#!/usr/bin/env python
"""Interleaved training-cost benchmark: MLM + point vs. MLM + point + RELATE.

Loads the frozen XLM-R-large retriever and a fresh Yoruba adapter once, then
alternates blocks of point-only and point+RELATE optimizer steps on the same
data stream. Each step is timed with CUDA synchronization, and peak memory is
reset per mode, so load drift on a shared GPU affects both modes equally.
Reports median seconds/step, the ratio, and peak allocated memory per mode.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForMaskedLM, AutoTokenizer

from xir.data.datasets import MonoTextDataset, ParallelDataset, mlm_mask, set_seed
from xir.modeling import xlmr_adapter as A
from xir.modeling.xlmr_retriever import XlmrRetriever
from xir.training.train_adapter_on_retriever_camera import pooled
from xir.training.train_lang_module import info_nce, relational_loss


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-large")
    ap.add_argument("--model-revision", default="c23d21b0620b635a76227c604d44e43a9f0ee389")
    ap.add_argument("--retriever-ckpt", default="runs/ret_xlmrL_v2/retriever_last.pt")
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--mono", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--bs", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--bs-mlm", type=int, default=8)
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--blocks", type=int, default=8, help="blocks per mode")
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--out", default="runs/camera/overhead_bench.json")
    ap.add_argument("--rel-impl", choices=["index", "mul"], default="index",
                    help="index = released masked-index MSE (forces a device sync); "
                         "mul = identical value via multiplicative mask, sync-free")
    a = ap.parse_args()
    set_seed(0)
    dev = torch.device("cuda")
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.model_revision)
    ck = torch.load(a.retriever_ckpt, map_location="cpu", weights_only=False)
    ret = XlmrRetriever(a.model, mode=ck["mode"], dim=ck["dim"], reduction=16,
                        dtype=dtype, revision=a.model_revision)
    ret.add_language("en_XX")
    ret.add_language("yo_NG")
    ret.load_state_dict(ck["state_dict"], strict=False)
    model = ret.backbone.to(dev)
    params = A.freeze_all_but(model, "yo_NG", train_embeddings=False)
    mlm_src = AutoModelForMaskedLM.from_pretrained(a.model, dtype=dtype,
                                                   revision=a.model_revision)
    head = mlm_src.lm_head
    head.decoder.weight = model.get_input_embeddings().weight
    head = head.to(device=dev, dtype=dtype).eval()
    for p in head.parameters():
        p.requires_grad = False
    del mlm_src
    ds = ParallelDataset(a.parallel, tok, max_len=128)
    mono = MonoTextDataset(a.mono, tok, max_len=128)
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=0.01)

    results = {"gpu": torch.cuda.get_device_name(dev), "rel_impl": a.rel_impl,
               "by_batch": {}}
    offmask = {b: (1 - torch.eye(b, device=dev)).to(dtype) for b in a.bs}
    for bs in a.bs:
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=2, drop_last=True)
        mdl = DataLoader(mono, batch_size=a.bs_mlm, shuffle=True, num_workers=2,
                         drop_last=True)
        it, mit = iter(dl), iter(mdl)

        def step(use_rel: bool) -> float:
            nonlocal it, mit
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl); b = next(it)
            try:
                mb = next(mit)
            except StopIteration:
                mit = iter(mdl); mb = next(mit)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                h_en = pooled(model, b["en_input_ids"].to(dev),
                              b["en_attention_mask"].to(dev), "en_XX")
            h_yo = pooled(model, b["yo_input_ids"].to(dev),
                          b["yo_attention_mask"].to(dev), "yo_NG")
            loss = info_nce(h_yo, h_en.to(h_yo.dtype), 0.05)
            mi, ml = mlm_mask(mb["input_ids"], tok)
            A.set_language(model, "yo_NG")
            hh = model(input_ids=mi.to(dev),
                       attention_mask=mb["attention_mask"].to(dev)).last_hidden_state
            loss = loss + F.cross_entropy(head(hh).view(-1, model.config.vocab_size),
                                          ml.to(dev).view(-1), ignore_index=-100)
            if use_rel:
                if a.rel_impl == "index":
                    loss = loss + relational_loss(h_yo, h_en.to(h_yo.dtype))
                else:
                    n = h_yo.size(0)
                    diff = (h_yo @ h_yo.t() - (h_en @ h_en.t()).to(h_yo.dtype)) * offmask[n]
                    loss = loss + diff.pow(2).sum() / (n * (n - 1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            torch.cuda.synchronize()
            return time.perf_counter() - t0

        for _ in range(a.warmup_steps):
            step(False); step(True)
        times = {"point": [], "rel": []}
        peak = {"point": 0.0, "rel": 0.0}
        for k in range(2 * a.blocks):
            mode = "point" if k % 2 == 0 else "rel"
            torch.cuda.reset_peak_memory_stats(dev)
            for _ in range(a.block):
                times[mode].append(step(mode == "rel"))
            peak[mode] = max(peak[mode], torch.cuda.max_memory_allocated(dev) / 2**30)
        med = {m: statistics.median(v) for m, v in times.items()}
        results["by_batch"][str(bs)] = {
            "median_sec_step_point": med["point"],
            "median_sec_step_rel": med["rel"],
            "time_ratio": med["rel"] / med["point"],
            "peak_gib_point": peak["point"],
            "peak_gib_rel": peak["rel"],
            "steps_per_mode": len(times["point"]),
        }
        print(json.dumps({bs: results["by_batch"][str(bs)]}), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
