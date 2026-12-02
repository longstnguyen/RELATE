#!/usr/bin/env python
"""Camera-ready (2026-12) post-hoc controls for RELATE.

Copy of ``train_adapter_on_retriever_scale.py`` so that the hashed trainers
behind the submitted artifacts stay byte-identical.  It adds one relational
target, ``moments``, which matches only the mean AND standard deviation of the
teacher batch's off-diagonal cosines (a low-order distributional baseline
requested in review), and logs peak GPU memory for the overhead report.  With
``--rel-target teacher`` the objective is exactly the primary RELATE loss.
These runs are post-hoc sensitivity/control analyses, not confirmatory arms.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import ParallelDataset, set_seed
from xir.modeling import xlmr_adapter as A
from xir.training.train_lang_module import info_nce, relational_loss

logger = logging.getLogger("adapter_camera_ready")

EN = "en_XX"
YO = "yo_NG"


def relational_loss_with_target(h_target, h_teacher, target: str):
    """Full RELATE, cyclic identity falsification, or mean-scale control.

    ``cyclic-shift`` applies the same one-position permutation to the rows and
    columns of the detached teacher Gram matrix.  It therefore preserves the
    matrix's symmetry, diagonal, eigenvalues, and value distribution while
    breaking which sentence owns each relation.  ``torch.roll`` consumes no
    RNG, which keeps the stochastic training stream matched to the true-target
    arm for a fixed seed.
    """
    if target == "teacher":
        return relational_loss(h_target, h_teacher)
    if target not in {"cyclic-shift", "mean-scale", "moments"}:
        raise ValueError(f"unknown relational target: {target}")
    if h_target.ndim != 2 or h_teacher.ndim != 2:
        raise ValueError("relational inputs must be rank-2 [batch, hidden]")
    if h_target.shape != h_teacher.shape:
        raise ValueError(
            f"student/teacher shape mismatch: {h_target.shape} != {h_teacher.shape}"
        )
    if h_target.shape[0] < 2:
        raise ValueError("relational loss requires batch size >= 2")

    student = h_target @ h_target.t()
    teacher = (h_teacher @ h_teacher.t()).detach()
    off_diagonal = ~torch.eye(
        student.shape[0], dtype=torch.bool, device=student.device
    )
    if target == "mean-scale":
        # Isolate angular scale from sentence-indexed and non-indexed pairwise
        # organization.  The only target statistic is the teacher batch's mean
        # off-diagonal cosine; no pair-specific teacher value is exposed.
        return F.mse_loss(
            student[off_diagonal].mean(),
            teacher[off_diagonal].mean(),
        )
    if target == "moments":
        # Low-order distributional control: first and second moments of the
        # teacher's off-diagonal cosines, no pair-specific value exposed.
        s_off, t_off = student[off_diagonal], teacher[off_diagonal]
        return F.mse_loss(s_off.mean(), t_off.mean()) + F.mse_loss(
            s_off.std(), t_off.std()
        )
    shifted_teacher = teacher.roll(shifts=(1, 1), dims=(0, 1))
    return F.mse_loss(student[off_diagonal], shifted_teacher[off_diagonal])


def pooled(model, ids, mask, lang):
    A.set_language(model, lang)
    h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    m = mask.unsqueeze(-1).to(h.dtype)
    return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--retriever-ckpt", default=None,
                    help="nap XlmrRetriever da train thay vi model HF thuan. Dung cho\n                         nhanh \"XLM-R goc + adapter + method minh\" — tuc phai train\n                         retriever tren English MS MARCO truoc roi moi gan module Yoruba.")
    ap.add_argument("--source-language", default=EN,
                    help="ten adapter nguon dong bang trong retriever")
    ap.add_argument("--target-language", default=YO,
                    help="ten adapter dich moi se duoc train")
    ap.add_argument("--adapter-filename", default="adapter_yo.pt",
                    help="ten artifact trong --out; default giu tuong thich legacy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--align-weight", type=float, default=1.0,
                    help="1 cho point-wise/RelAlign; 0 cho MLM-only control")
    ap.add_argument("--rel-weight", type=float, default=1.0)
    ap.add_argument(
        "--rel-target",
        choices=["teacher", "cyclic-shift", "mean-scale", "moments"],
        default="teacher",
        help=(
            "teacher for RELATE; cyclic-shift preserves teacher-Gram "
            "statistics but breaks sentence correspondence; mean-scale "
            "matches only the mean off-diagonal cosine; moments matches "
            "its mean and standard deviation"
        ),
    )
    ap.add_argument("--mlm-weight", type=float, default=0.0,
                    help="MLM tren text Yoruba tho. QUAN TRONG voi BGE-M3: no DA co\n"
                         "alignment 73%% san, nen ep alignment them gan nhu vo nghia.\n"
                         "Cai no thieu la KIEN THUC NGON NGU Yoruba -> MLM moi la\n"
                         "thu co the them gia tri.")
    ap.add_argument("--mono", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--bs-mlm", type=int, default=8)
    ap.add_argument("--reduction", type=int, default=16)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.source_language == a.target_language:
        raise SystemExit("source-language va target-language phai khac nhau")
    if Path(a.adapter_filename).name != a.adapter_filename:
        raise SystemExit("--adapter-filename chi duoc la mot ten file")
    if a.align_weight == 0 and a.rel_weight != 0:
        raise SystemExit("--rel-weight phai bang 0 khi --align-weight=0")
    if a.align_weight == 0 and a.mlm_weight == 0:
        raise SystemExit("objective rong: align-weight va mlm-weight deu bang 0")
    if a.rel_target != "teacher" and a.rel_weight <= 0:
        raise SystemExit("non-teacher --rel-target requires --rel-weight > 0")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    dev = torch.device("cuda")
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.model_revision)
    retriever_step = None

    if a.retriever_ckpt:
        from xir.modeling.xlmr_retriever import XlmrRetriever
        ck = torch.load(a.retriever_ckpt, map_location="cpu", weights_only=False)
        if ck.get("adapter_architecture") != "per_language_pre_ln_v2":
            raise SystemExit(
                "XLM-R retriever checkpoint dung adapter v1 co shared pre_ln; "
                "khong duoc tiep tuc/eval cho paper. Hay retrain bang kien truc v2."
            )
        retriever_step = ck.get("step")
        logger.info("nap retriever da train %s (step %s)", a.retriever_ckpt, ck.get("step"))
        ret = XlmrRetriever(
            a.model, mode=ck["mode"], dim=ck["dim"],
            reduction=a.reduction, dtype=dtype, revision=a.model_revision,
        )
        ret.add_language(a.source_language)
        ret.add_language(a.target_language)
        missing, unexpected = ret.load_state_dict(ck["state_dict"], strict=False)
        # Target adapter vua duoc tao nen duong cua no duoc phep thieu; moi state
        # shared/English khac phai khop tuyet doi.
        bad_missing = [
            k for k in missing if f".adapters.{a.target_language}." not in k
        ]
        if bad_missing or unexpected:
            raise SystemExit(
                f"retriever checkpoint mismatch: missing={bad_missing}, "
                f"unexpected={unexpected}"
            )
        model = ret.backbone.to(dev)
    else:
        logger.info("nap %s", a.model)
        model = AutoModel.from_pretrained(
            a.model, dtype=dtype, revision=a.model_revision
        ).to(dev)
        A.attach_adapters(model, reduction=a.reduction)
        A.add_language(model, a.source_language)
        A.add_language(model, a.target_language)
        model = model.to(dev)
    params = A.freeze_all_but(model, a.target_language, train_embeddings=False)
    logger.info("trainable %.2fM / %.0fM (%.2f%%)",
                sum(p.numel() for p in params) / 1e6,
                sum(p.numel() for p in model.parameters()) / 1e6,
                100 * sum(p.numel() for p in params) / sum(p.numel() for p in model.parameters()))

    use_parallel = a.align_weight > 0
    ds = ParallelDataset(a.parallel, tok, max_len=a.max_len) if use_parallel else None
    held = ParallelDataset(a.parallel, tok, max_len=a.max_len,
                           exclude_src=set(), only_src={"flores_devtest"})
    logger.info("train parallel %d cap | held-out %d cap",
                len(ds) if ds is not None else 0, len(held))
    dl = (
        DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                   pin_memory=True)
        if ds is not None else None
    )
    hdl = DataLoader(held, batch_size=32, shuffle=False, num_workers=2)

    # Retriever chi co AutoModel, nhung MLM control phai dung HEAD PRETRAINED
    # cua dung backbone. Ban cu tao nn.Sequential ngau nhien: adapter phai hoc
    # cung luc voi decoder vocab moi, nen "MLM-only" khong con la MAD-X-style
    # control. Head pretrained duoc dong bang va decoder weight tie vao frozen
    # input embeddings; gradient van di qua head de cap nhat target adapter.
    lm_head = None
    mdl = mit = None
    if a.mlm_weight > 0:
        from transformers import AutoModelForMaskedLM
        from xir.data.datasets import MonoTextDataset
        logger.info("nap frozen pretrained MLM head tu %s", a.model)
        mlm_source, loading = AutoModelForMaskedLM.from_pretrained(
            a.model, dtype=dtype, revision=a.model_revision,
            output_loading_info=True,
        )
        missing_head = [k for k in loading.get("missing_keys", []) if "lm_head" in k]
        if missing_head:
            raise SystemExit(
                f"{a.model} khong co pretrained MLM head ({missing_head[:5]}); "
                "khong duoc dung head random cho MLM control"
            )
        lm_head = mlm_source.lm_head
        if hasattr(lm_head, "decoder"):
            lm_head.decoder.weight = model.get_input_embeddings().weight
        lm_head = lm_head.to(device=dev, dtype=dtype).eval()
        for p_ in lm_head.parameters():
            p_.requires_grad = False
        del mlm_source
        mono = MonoTextDataset(a.mono, tok, max_len=128)
        logger.info("mono Yoruba: %d doan (cho MLM)", len(mono))
        mdl = DataLoader(mono, batch_size=a.bs_mlm, shuffle=True, num_workers=2, drop_last=True)
        mit = iter(mdl)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, a.warmup, a.steps)

    @torch.no_grad()
    def evaluate():
        model.eval()
        ve, vy = [], []
        for b in hdl:
            ve.append(pooled(model, b["en_input_ids"].to(dev), b["en_attention_mask"].to(dev), a.source_language).float().cpu())
            vy.append(pooled(model, b["yo_input_ids"].to(dev), b["yo_attention_mask"].to(dev), a.target_language).float().cpu())
        e, y = torch.cat(ve), torch.cat(vy)
        sim = y @ e.t()
        g = torch.arange(len(e))
        r = (sim > sim.gather(1, g[:, None])).sum(1)
        model.train()
        return (r == 0).float().mean().item(), (r < 10).float().mean().item()

    a1, a10 = evaluate()
    logger.info("  [held-out] step 0 | acc@1 %.4f | acc@10 %.4f  <- moc TRUOC khi train", a1, a10)

    it = iter(dl) if dl is not None else None
    t0 = time.time()
    r_a = r_r = 0.0
    logger.info("=== gan module %s len %s, %d steps ===", a.target_language, a.model, a.steps)
    for step in range(1, a.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        l_a = torch.zeros((), device=dev)
        l_r = torch.zeros((), device=dev)
        loss = torch.zeros((), device=dev)
        if use_parallel:
            try:
                b = next(it)
            except StopIteration:
                it = iter(dl)
                b = next(it)

            e_ids, e_m = b["en_input_ids"].to(dev), b["en_attention_mask"].to(dev)
            y_ids, y_m = b["yo_input_ids"].to(dev), b["yo_attention_mask"].to(dev)
            # Phia tieng Anh: adapter EN gan-dong-nhat va DONG BANG -> chinh la
            # bieu dien cua model goc, dung lam moc co dinh.
            with torch.no_grad():
                h_en = pooled(model, e_ids, e_m, a.source_language)
            h_yo = pooled(model, y_ids, y_m, a.target_language)
            l_a = info_nce(h_yo, h_en.to(h_yo.dtype), a.temp)
            loss = loss + a.align_weight * l_a
        if lm_head is not None:
            from xir.data.datasets import mlm_mask
            try:
                mb = next(mit)
            except StopIteration:
                mit = iter(mdl); mb = next(mit)
            mi, ml = mlm_mask(mb["input_ids"], tok)
            mi, ml, mm = mi.to(dev), ml.to(dev), mb["attention_mask"].to(dev)
            A.set_language(model, a.target_language)
            hh = model(input_ids=mi, attention_mask=mm).last_hidden_state
            loss = loss + a.mlm_weight * F.cross_entropy(
                lm_head(hh).view(-1, model.config.vocab_size), ml.view(-1), ignore_index=-100)
        if a.rel_weight > 0:
            l_r = relational_loss_with_target(
                h_yo, h_en.to(h_yo.dtype), a.rel_target
            )
            loss = loss + a.rel_weight * l_r

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        r_a += l_a.item()
        r_r += float(l_r)
        if step % a.log_every == 0:
            k = a.log_every
            logger.info("step %6d/%d | align %.4f | rel %.4f | lr %.2e | %.2f step/s",
                        step, a.steps, r_a / k, r_r / k, sched.get_last_lr()[0],
                        step / (time.time() - t0))
            r_a = r_r = 0.0
        if step % a.eval_every == 0:
            a1, a10 = evaluate()
            logger.info("  [held-out] step %d | acc@1 %.4f | acc@10 %.4f", step, a1, a10)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(
                {
                    "model": a.model,
                    "model_revision": a.model_revision,
                    "reduction": a.reduction,
                    "adapter_architecture": "per_language_pre_ln_v2",
                    "adapter": A.adapter_state(model, a.target_language),
                    "source_language": a.source_language,
                    "target_language": a.target_language,
                    "step": step,
                    "seed": a.seed,
                    "objective": {
                        "align_weight": a.align_weight,
                        "rel_weight": a.rel_weight,
                        "rel_target": a.rel_target,
                        "mlm_weight": a.mlm_weight,
                    },
                    "retriever_ckpt": a.retriever_ckpt,
                    "retriever_step": retriever_step,
                    "mlm_head": "pretrained_frozen_tied" if lm_head is not None else None,
                },
                out / a.adapter_filename,
            )

    logger.info("XONG sau %.1f phut -> %s", (time.time() - t0) / 60, out)
    peak = torch.cuda.max_memory_allocated(dev) / 2**30
    logger.info("PEAK_GPU_MEM_GIB %.3f | SEC_PER_STEP %.4f", peak,
                (time.time() - t0) / a.steps)
    (out / "runtime.json").write_text(json.dumps({
        "peak_gpu_mem_gib": peak,
        "sec_per_step": (time.time() - t0) / a.steps,
        "steps": a.steps,
        "gpu": torch.cuda.get_device_name(dev),
    }, indent=2))


if __name__ == "__main__":
    main()
