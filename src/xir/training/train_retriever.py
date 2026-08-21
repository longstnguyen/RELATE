#!/usr/bin/env python
"""Train retrieval head tren English MS MARCO, GIU NGUYEN moi language module.

Day la buoc "day ky nang search bang tieng Anh". Ba dieu bat buoc:

1. Language module + embeddings DONG BANG. Neu chung hoc theo, ta khong con
   modular: module Yoruba lap vao sau se khong khop voi thu ma retrieval head
   mong doi.

2. Chi shared transformer + lop chieu duoc hoc.

3. HE QUA VE THU TU (quan trong): buoc nay LAM DICH khong gian bieu dien tieng
   Anh, vi shared transformer thay doi. Nen module Yoruba phai duoc align voi
   encoder tieng Anh SAU khi train retrieval, chu khong phai voi X-MOD goc.
   Xem --align-target trong train_lang_module va script align_to_retriever.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import TripleDataset, set_seed
from xir.langs import SOURCE_LANG
from xir.modeling import xmod_lang as X
from xir.modeling.retriever import (XmodRetriever, contrastive_loss,
                                    margin_mse_loss, margin_mse_normalized)
from xir.modeling.xlmr_retriever import XlmrRetriever

logger = logging.getLogger("train_ret")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["colbert", "dpr"], default="colbert")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--backbone", choices=["xmod", "xlmr"], default="xmod",
                    help="xlmr = XLM-R goc + adapter tu gan. Dung de kiem tra\n"
                         "tong quat sang ho kien truc XLM-R cua mE5/BGE-M3;\n"
                         "khong goi la matched BGE vi checkpoint/data/objective khac.")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer rieng; facebook/xmod-large-prenorm KHONG co file\n                         tokenizer nen phai dung cua xmod-base (da kiem chung vocab khop)")
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--triples", default="data/raw/msmarco/triples.jsonl")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5, help="lr shared transformer")
    ap.add_argument("--proj-lr", type=float, default=1e-4,
                    help="lr lop chieu W (khoi tao ngau nhien -> can cao hon nhieu)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--q-len", type=int, default=32)
    ap.add_argument("--d-len", type=int, default=180)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--normalize-margin", action="store_true", default=True,
                    help="chuan hoa margin ve z-score truoc khi tinh MSE. BAT BUOC:\n                         margin tho lam kd ap dao contrastive 50:1 va PHA retriever\n                         (v25 acc@1 0.1520 vs v2 0.4260 du nhieu data gap 6 lan).")
    ap.add_argument("--raw-margin", dest="normalize_margin", action="store_false")
    ap.add_argument("--distill-weight", type=float, default=0.0,
                    help="trong so margin-MSE; >0 de bat distillation tu teacher")
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None, metavar="CKPT",
                    help="nap checkpoint va train tiep (de keo dai so step)")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(
        a.tokenizer or a.model,
        revision=a.tokenizer_revision or a.model_revision,
    )

    logger.info("nap retriever mode=%s precision=%s", a.mode, a.precision)
    if a.backbone == "xlmr":
        model = XlmrRetriever(
            a.model, mode=a.mode, dim=a.dim, dtype=dtype,
            revision=a.model_revision,
        ).to(dev)
        model.add_language(SOURCE_LANG)
        from xir.modeling import xlmr_adapter as XA
        XA.set_language(model.backbone, SOURCE_LANG)
        # Nhanh XLM-R: adapter tieng Anh dong bang (no chi la cho giu cho), chi
        # shared transformer + proj hoc — doi xung voi nhanh X-MOD.
        for layer in model.backbone.encoder.layer:
            for p in layer.output.adapters.parameters():
                p.requires_grad = False
        for p in model.backbone.embeddings.parameters():
            p.requires_grad = False
    else:
        model = XmodRetriever(
            a.model, mode=a.mode, dim=a.dim, dtype=dtype,
            revision=a.model_revision,
        ).to(dev)
        X.set_language(model.backbone, SOURCE_LANG)
        X.freeze_language_modules_only(model.backbone)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    logger.info("trainable %.1fM / %.1fM (%.1f%%)", n_tr / 1e6, n_all / 1e6, 100 * n_tr / n_all)

    ds = TripleDataset(a.triples, tok, q_len=a.q_len, d_len=a.d_len)
    logger.info("triples: %d", len(ds))
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=6, drop_last=True,
                    pin_memory=True)

    # Lop chieu W khoi tao NGAU NHIEN, con shared transformer da pretrain. Dung
    # chung mot lr 3e-6 khien W gan nhu khong hoc: do duoc theta chi dich 0.167%
    # sau 18k step, va acc@1 tren tieng Anh chi 0.392 (ColBERT train tot >0.60).
    # Tach lr: W hoc nhanh, backbone hoc cham.
    proj_params = [p for p in model.proj.parameters() if p.requires_grad]
    bb_params = [p for n, p in model.named_parameters()
                 if p.requires_grad and not n.startswith("proj.")]
    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": a.lr},
         {"params": proj_params, "lr": a.proj_lr}],
        weight_decay=0.01,
    )
    params = bb_params + proj_params
    logger.info("lr backbone=%.1e | lr proj=%.1e (%d tensor)", a.lr, a.proj_lr, len(proj_params))
    sched = get_linear_schedule_with_warmup(opt, a.warmup, a.steps)

    # Resume: cho phep KEO DAI training ma khong phai chay lai tu dau.
    # Can thiet vi khong doan truoc duoc bao nhieu step la du — cu train, do
    # acc@1 tren tieng Anh (scripts/diag_english_retriever.py), thieu thi chay tiep.
    start_step = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if a.backbone == "xlmr" and ck.get("adapter_architecture") != "per_language_pre_ln_v2":
            raise SystemExit(
                "khong resume XLM-R adapter v1 (shared pre_ln) bang code v2; "
                "run cu chi la diagnostic, can khoi dong lai."
            )
        model.load_state_dict(ck["state_dict"], strict=True)
        start_step = ck.get("step", 0)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            logger.info("resume day du (co optimizer) tu step %d", start_step)
        else:
            logger.warning("checkpoint khong co optimizer -> chi nap trong so, "
                           "momentum AdamW bat dau lai tu 0")
        model.to(dev)

    it = iter(dl)
    t0 = time.time()
    run_loss = run_acc = run_kd = 0.0
    logger.info("=== train retrieval head (%s), step %d -> %d ===",
                a.mode, start_step, a.steps)
    for step in range(start_step + 1, a.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)
        model.train()
        opt.zero_grad(set_to_none=True)

        q = model.encode(b["q_input_ids"].to(dev), b["q_attention_mask"].to(dev), SOURCE_LANG)
        pm = b["pos_attention_mask"].to(dev)
        nm = b["neg_attention_mask"].to(dev)
        p = model.encode(b["pos_input_ids"].to(dev), pm, SOURCE_LANG)
        n = model.encode(b["neg_input_ids"].to(dev), nm, SOURCE_LANG)

        # Ghep positive + hard negative -> moi query co bs*2 ung vien.
        if a.mode == "colbert":
            docs = torch.cat([p, n], dim=0)
            dmask = torch.cat([pm, nm], dim=0)
            scores = model.score(q, docs, dmask)
        else:
            scores = model.score(q, torch.cat([p, n], dim=0))

        loss = contrastive_loss(scores, a.temp)

        # Margin-MSE: chi bat khi data co teacher score va --distill-weight > 0.
        loss_kd = torch.zeros((), device=dev)
        marg = b.get("margin")
        if a.distill_weight > 0 and marg is not None and float(marg.max()) > -1e8:
            bs_ = q.size(0)
            diag = torch.arange(bs_, device=dev)
            s_pos = scores[diag, diag]
            s_neg = scores[diag, diag + bs_]
            loss_kd = (margin_mse_normalized(s_pos, s_neg, marg.to(dev))
                       if a.normalize_margin else
                       margin_mse_loss(s_pos, s_neg, marg.to(dev)))
            loss = loss + a.distill_weight * loss_kd

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        run_loss += loss.item()
        run_kd += float(loss_kd)
        run_acc += (scores.argmax(1) == torch.arange(q.size(0), device=dev)).float().mean().item()
        if step % a.log_every == 0:
            k = a.log_every
            # Toc do phai tinh tren so step DA CHAY trong lan nay, khong phai step
            # tuyet doi: sau --resume tu step 8000, cong thuc cu lay 8050/(97 giay)
            # va bao "83 step/s" trong khi thuc te la 0.52 -> uoc luong ETA sai 160 lan.
            done = step - start_step
            rate = done / max(time.time() - t0, 1e-9)
            eta_h = (a.steps - step) / rate / 3600 if rate > 0 else float("inf")
            logger.info(
                "step %6d/%d | loss %.4f | kd %.4f | in-batch acc %.3f | lr %.2e | %.2f step/s | ETA %.1fh",
                step, a.steps, run_loss / k, run_kd / k, run_acc / k, sched.get_last_lr()[0],
                rate, eta_h,
            )
            run_loss = run_acc = run_kd = 0.0

        if step % a.save_every == 0 or step == a.steps:
            torch.save(
                {"mode": a.mode, "dim": a.dim, "state_dict": model.state_dict(),
                 "languages": list(getattr(model.backbone.config, "languages", [])), "step": step,
                 "backbone": a.backbone,
                 "model_name": a.model, "model_revision": a.model_revision,
                 "tokenizer_name": a.tokenizer or a.model,
                 "tokenizer_revision": a.tokenizer_revision or a.model_revision,
                 "adapter_architecture": (
                     "per_language_pre_ln_v2" if a.backbone == "xlmr" else None
                 ),
                 "optimizer": opt.state_dict(), "scheduler": sched.state_dict()},
                out / "retriever_last.pt",
            )

    logger.info("XONG sau %.1f phut -> %s", (time.time() - t0) / 60, out)


if __name__ == "__main__":
    main()
