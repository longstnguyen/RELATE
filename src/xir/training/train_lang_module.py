#!/usr/bin/env python
"""Train language module Yoruba cho X-MOD.

Hai che do — day chinh la ablation trung tam cua paper:

  --mode mlm     : chi MLM (cong thuc X-MOD/MAD-X goc).
                   Ky vong: tai hien ket qua am cua Yang et al. (ECIR 2023) —
                   lap module nay vao retrieval head train tren tieng Anh se sap.

  --mode align   : MLM + alignment loss (dong gop cua ta).
                   Ep bieu dien cau tieng Yoruba trung voi bieu dien tieng Anh do
                   mot BAN SAO DONG BANG cua model sinh ra. Vi retrieval head hoc
                   tren khong gian tieng Anh, neu module Yoruba dat vector vao dung
                   cho thi luc swap dot product moi con nghia.

Vi sao can teacher dong bang: embeddings cua X-MOD dung chung cho moi ngon ngu.
Neu vua train embeddings vua lay chinh model do lam moc tieng Anh thi cai moc se
troi theo. Teacher dong bang giu moc co dinh.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, XmodForMaskedLM, get_linear_schedule_with_warmup

from xir.data.datasets import MonoTextDataset, ParallelDataset, mlm_mask, set_seed
from xir.langs import DEFAULT_DONOR, SOURCE_LANG, TARGET_LANG
from xir.modeling import xmod_lang as X

logger = logging.getLogger("train_lang")


def file_sha256(path: str | None) -> str | None:
    if not path:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


def encode_pooled(model, ids, mask, language: str) -> torch.Tensor:
    """Encode voi mot language module cu the, tra ve vector cau da chuan hoa."""
    langs = list(model.config.languages)
    lang_ids = torch.full((ids.size(0),), langs.index(language), device=ids.device, dtype=torch.long)
    base = getattr(model, "roberta", model)
    out = base(input_ids=ids, attention_mask=mask, lang_ids=lang_ids)
    return F.normalize(mean_pool(out.last_hidden_state, mask), dim=-1)


def encode_layers(model, ids, mask, language: str, layers: list[int]) -> list[torch.Tensor]:
    """Tra ve vector cau da chuan hoa o NHIEU layer.

    Vi sao can: language module chen vao MOI layer, nen lech tich luy dan qua
    chieu sau. Neu chi align bieu dien cuoi cung thi ta bat layer cuoi ganh toan
    bo sai lech da doi tu 12 layer truoc do. Align o nhieu do sau ep module dung
    huong ngay tu dau, thay vi sua chua o cuoi.
    """
    langs = list(model.config.languages)
    lang_ids = torch.full((ids.size(0),), langs.index(language), device=ids.device, dtype=torch.long)
    base = getattr(model, "roberta", model)
    out = base(input_ids=ids, attention_mask=mask, lang_ids=lang_ids,
               output_hidden_states=True)
    hs = out.hidden_states  # tuple: embeddings + moi layer
    return [F.normalize(mean_pool(hs[i], mask), dim=-1) for i in layers]


def info_nce(a: torch.Tensor, b: torch.Tensor, temp: float) -> torch.Tensor:
    """InfoNCE doi xung voi in-batch negatives. a[i] khop b[i]."""
    logits = a @ b.t() / temp
    tgt = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.t(), tgt))


def relational_loss(h_yo: torch.Tensor, h_en: torch.Tensor) -> torch.Tensor:
    """Khớp ma trận cosine sentence-level trong minibatch.

    Đây là relational-KD surrogate bổ sung cho InfoNCE point-wise. Nó chỉ ràng
    buộc các cặp câu được sample trong batch; không chứng minh bảo toàn global
    geometry và cũng không trùng token-level ColBERT MaxSim. Mọi diễn giải về
    retrieval phải đến từ matched downstream evaluation.
    """
    s_yo = h_yo @ h_yo.t()
    s_en = h_en @ h_en.t()
    n = s_yo.size(0)
    off = ~torch.eye(n, dtype=torch.bool, device=s_yo.device)
    return F.mse_loss(s_yo[off], s_en[off])


@torch.no_grad()
def eval_alignment(model, teacher, loader, dev) -> dict[str, float]:
    """Do chat luong alignment tren held-out bang bitext retrieval.

    Voi moi cau Yoruba, tim cau tieng Anh dung trong TOAN BO tap held-out.
    Day la chi so truc tiep cua "hai module co dat vector vao cung mot cho khong",
    va vi tap held-out (flores_devtest) chua bao gio duoc train nen no bat duoc
    overfit — dieu rat de xay ra khi chi co ~11k cap parallel.
    """
    model.eval()
    hs_yo, hs_en = [], []
    for b in loader:
        e_ids, e_m = b["en_input_ids"].to(dev), b["en_attention_mask"].to(dev)
        y_ids, y_m = b["yo_input_ids"].to(dev), b["yo_attention_mask"].to(dev)
        ref = teacher if teacher is not None else model
        hs_en.append(encode_pooled(ref, e_ids, e_m, SOURCE_LANG).float().cpu())
        hs_yo.append(encode_pooled(model, y_ids, y_m, TARGET_LANG).float().cpu())
    en = torch.cat(hs_en)
    yo = torch.cat(hs_yo)
    sim = yo @ en.t()
    gold = torch.arange(len(en))
    rank = (sim > sim.gather(1, gold[:, None])).sum(1)
    model.train()
    return {
        "n": float(len(en)),
        "acc@1": (rank == 0).float().mean().item(),
        "acc@10": (rank < 10).float().mean().item(),
        "mrr": (1.0 / (rank.float() + 1)).mean().item(),
        "cos_gold": sim.gather(1, gold[:, None]).mean().item(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["mlm", "align"], required=True)
    ap.add_argument("--out", required=True, help="thu muc runs/<ten>")
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer rieng; facebook/xmod-large-prenorm KHONG co file\n                         tokenizer nen phai dung cua xmod-base (da kiem chung vocab khop)")
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--mono", default="data/raw/mono/yo.jsonl")
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--donor", default=DEFAULT_DONOR)
    ap.add_argument(
        "--init-from-retriever",
        default=None,
        metavar="CKPT",
        help=(
            "Nap shared transformer + embeddings tu mot retriever da train thay vi X-MOD goc. "
            "Protocol task-aware/post-retriever: retriever dong bang dinh nghia he toa do "
            "tieng Anh ma module moi phai khop. Protocol nay khong dung relevance label "
            "ngon ngu dich va khong sua retriever, nhung KHONG duoc goi la task-agnostic. "
            "Bo co nay de chay protocol modular-doc-lap/pretrained-anchor."
        ),
    )
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs-mlm", type=int, default=32)
    ap.add_argument("--bs-align", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--align-len", type=int, default=128)
    ap.add_argument("--align-weight", type=float, default=1.0)
    ap.add_argument("--align-layers", default="last",
                    help="'last' = chi layer cuoi (mac dinh cu). Hoac danh sach vd '4,8,12'.\n"
                         "Align nhieu do sau: module chen vao MOI layer nen lech tich luy\n"
                         "qua chieu sau; chi align dau ra la bat layer cuoi ganh het.")
    ap.add_argument("--rel-weight", type=float, default=0.0,
                    help="trong so relational loss; >0 de bat (sua CLIR)")
    ap.add_argument("--mlm-weight", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--train-embeddings", action="store_true", default=True)
    ap.add_argument("--no-train-embeddings", dest="train_embeddings", action="store_false")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument(
        "--save-initial",
        action="store_true",
        help="luu bundle_step0.pt de held-out PPL co baseline truoc training",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None, metavar="BUNDLE",
                    help="nap bundle da luu va train tiep. Can thiet vi mot so arm "
                         "bi dung som (bundle o step 15000 trong khi arm khac 20000) "
                         "-> ngan sach khong deu, khong so sanh sach duoc.")
    ap.add_argument("--resume-step", type=int, default=0,
                    help="step bat dau khi resume (bundle khong luu so step)")
    # X-MOD KHONG chay duoc voi AMP autocast: trong XmodOutput.lang_adapter,
    #   new_hidden_states = torch.zeros_like(hidden_states)   # fp32 (LayerNorm)
    #   new_hidden_states[lang_mask] = adapted_lang_hidden_states  # fp16 (adapter)
    # -> "Index put requires the source and destination dtypes match".
    # Nen: fp32 (mac dinh, an toan) hoac bf16 cast CA model (dong nhat dtype, khong autocast).
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    provenance = {
        "format": "language_training_provenance_v1",
        "model": a.model,
        "model_revision": a.model_revision,
        "tokenizer": a.tokenizer or a.model,
        "tokenizer_revision": a.tokenizer_revision or a.model_revision,
        "target_language": TARGET_LANG,
        "source_language": SOURCE_LANG,
        "seed": a.seed,
        "fixed_final_step": a.steps,
        "objective": {
            "mode": a.mode,
            "align_weight": a.align_weight,
            "rel_weight": a.rel_weight,
            "mlm_weight": a.mlm_weight,
        },
        "optimizer": {
            "name": "AdamW",
            "lr": a.lr,
            "warmup": a.warmup,
            "weight_decay": 0.01,
        },
        "batch": {"mlm": a.bs_mlm, "align": a.bs_align},
        "donor": a.donor,
        "train_embeddings": a.train_embeddings,
        "init_from_retriever": a.init_from_retriever,
        "retriever_sha256": file_sha256(a.init_from_retriever),
        "mono": a.mono,
        "mono_sha256": file_sha256(a.mono),
        "parallel": a.parallel,
        "parallel_sha256": file_sha256(a.parallel),
        "trainer_sha256": file_sha256(__file__),
        "teacher_mode": "deepcopy_frozen_eval_deterministic",
    }
    (out / "args.json").write_text(
        json.dumps({**vars(a), "provenance": provenance}, indent=2) + "\n",
        encoding="utf-8",
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(
        a.tokenizer or a.model,
        revision=a.tokenizer_revision or a.model_revision,
    )

    LAYERS = None
    if a.align_layers != "last":
        LAYERS = [int(x) for x in a.align_layers.split(",")]

    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    logger.info("nap %s (precision=%s)", a.model, a.precision)
    model = XmodForMaskedLM.from_pretrained(
        a.model, dtype=dtype, revision=a.model_revision
    ).to(dev)

    if a.init_from_retriever:
        # Ghi de shared transformer + embeddings bang trong so cua retriever da train.
        # Giu nguyen lm_head cua X-MOD goc (retriever khong co lm_head).
        ck = torch.load(a.init_from_retriever, map_location="cpu", weights_only=False)
        sd = {
            k[len("backbone.") :]: v
            for k, v in ck["state_dict"].items()
            if k.startswith("backbone.")
        }
        missing, unexpected = model.roberta.load_state_dict(sd, strict=False)
        # XmodRetriever dung AutoModel co pooler, con XmodForMaskedLM tao
        # XmodModel(add_pooling_layer=False). Chi pooler duoc phep du; neu bat ky
        # shared weight nao thieu/sai ten thi dung ngay thay vi train 20k step
        # tren mot backbone chi duoc nap mot phan.
        bad_unexpected = [k for k in unexpected if not k.startswith("pooler.")]
        if missing or bad_unexpected:
            raise SystemExit(
                "retriever->language backbone mismatch: "
                f"missing={missing[:20]} unexpected={bad_unexpected[:20]}"
            )
        logger.info(
            "nap backbone tu %s (step %s): missing=%d unexpected=%d",
            a.init_from_retriever, ck.get("step"), len(missing), len(unexpected),
        )
        model.to(device=dev, dtype=dtype)

    # donor rong / "random" => khoi tao ngau nhien. Day la arm CONTROL khu confound:
    # neu ket qua tot, la nho alignment loss hay nho transfer san co tu Hausa?
    donor = None if a.donor in ("", "none", "None", "random") else a.donor
    X.add_language_module(model, TARGET_LANG, donor=donor)
    model.to(device=dev, dtype=dtype)
    X.freeze_for_language_module_training(
        model, TARGET_LANG, train_embeddings=a.train_embeddings, train_lm_head=True
    )
    X.set_language(model, TARGET_LANG)

    # Teacher dong bang: moc tieng Anh co dinh.
    # Tao o CA HAI mode — mode align dung no trong loss, mode mlm chi dung de do
    # alignment. Neu mode mlm lay chinh model lam moc thi moc se troi theo
    # embeddings dang hoc, hai run se khong con so sanh duoc voi nhau.
    logger.info("tao teacher dong bang (moc tieng Anh co dinh)")
    teacher = copy.deepcopy(model).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # ---- data
    mono = MonoTextDataset(a.mono, tok, max_len=a.max_len)
    logger.info("mono: %d doan", len(mono))
    mono_dl = DataLoader(mono, batch_size=a.bs_mlm, shuffle=True, num_workers=4,
                         drop_last=True, pin_memory=True)
    mono_it = iter(mono_dl)

    par_it = None
    if a.mode == "align":
        par = ParallelDataset(a.parallel, tok, max_len=a.align_len)
        logger.info("parallel train: %d cap (da bo flores_devtest)", len(par))
        par_dl = DataLoader(par, batch_size=a.bs_align, shuffle=True, num_workers=4,
                            drop_last=True, pin_memory=True)
        par_it = iter(par_dl)

    # Held-out de do alignment: flores_devtest, chua bao gio duoc train.
    # Do CA hai mode — mode mlm can so nay lam baseline "khong align thi te den dau".
    held = ParallelDataset(a.parallel, tok, max_len=a.align_len,
                           exclude_src=set(), only_src={"flores_devtest"})
    logger.info("held-out alignment eval: %d cap", len(held))
    held_dl = DataLoader(held, batch_size=64, shuffle=False, num_workers=2)
    provenance["n_mono"] = len(mono)
    provenance["n_parallel_train"] = len(par) if a.mode == "align" else 0
    provenance["n_parallel_heldout"] = len(held)
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    metrics_log: list[dict] = []

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, a.warmup, a.steps)

    def nxt(it, dl):
        try:
            return next(it), it
        except StopIteration:
            it = iter(dl)
            return next(it), it

    def do_eval(step: int) -> dict:
        m = eval_alignment(model, teacher, held_dl, dev)
        m["step"] = step
        metrics_log.append(m)
        (out / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
        logger.info(
            "  [held-out align] step %d | acc@1 %.4f | acc@10 %.4f | mrr %.4f | cos %.4f",
            step, m["acc@1"], m["acc@10"], m["mrr"], m["cos_gold"],
        )
        return m

    def save_checkpoint(path: Path, step: int) -> None:
        checkpoint_provenance = {**provenance, "checkpoint_step": step}
        incoming = path.with_suffix(path.suffix + ".incoming")
        X.save_language_bundle(
            model,
            TARGET_LANG,
            str(incoming),
            include_embeddings=a.train_embeddings,
        )
        bundle = torch.load(incoming, map_location="cpu", weights_only=False)
        bundle["training_provenance"] = checkpoint_provenance
        torch.save(bundle, incoming)
        incoming.replace(path)
        sidecar = path.with_suffix(path.suffix + ".provenance.json")
        sidecar.write_text(
            json.dumps(checkpoint_provenance, indent=2) + "\n",
            encoding="utf-8",
        )

    start_step = 0
    if a.resume:
        raw_resume = torch.load(a.resume, map_location="cpu", weights_only=False)
        if raw_resume.get("mlm_head") is None:
            raise SystemExit(
                "khong resume tu bundle legacy: bundle khong luu MLM head, nen "
                "resume se doi objective am tham. Khoi dong run moi hoac dung "
                "checkpoint format_version=2."
            )
        X.load_language_bundle(model, a.resume, TARGET_LANG)
        model.to(device=dev, dtype=dtype)
        start_step = a.resume_step
        logger.info("resume tu %s, bat dau lai o step %d", a.resume, start_step)
        # Bo qua phan scheduler da di qua de lr khop voi luc dung.
        for _ in range(start_step):
            sched.step()

    logger.info("=== train mode=%s, step %d -> %d ===", a.mode, start_step, a.steps)
    do_eval(start_step)  # moc truoc khi train: module donor thuan tuy
    if start_step == 0 and a.save_initial:
        save_checkpoint(out / "bundle_step0.pt", 0)
    t0 = time.time()
    run_mlm = run_align = run_rel = 0.0
    for step in range(start_step + 1, a.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        batch, mono_it = nxt(mono_it, mono_dl)
        ids, mask = batch["input_ids"], batch["attention_mask"]
        ids, labels = mlm_mask(ids, tok)
        ids, labels, mask = ids.to(dev), labels.to(dev), mask.to(dev)

        X.set_language(model, TARGET_LANG)
        loss_mlm = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss = a.mlm_weight * loss_mlm
        loss_align = torch.zeros((), device=dev)
        loss_rel = torch.zeros((), device=dev)

        if a.mode == "align":
            pb, par_it = nxt(par_it, par_dl)
            e_ids, e_m = pb["en_input_ids"].to(dev), pb["en_attention_mask"].to(dev)
            y_ids, y_m = pb["yo_input_ids"].to(dev), pb["yo_attention_mask"].to(dev)
            # Moc tieng Anh: teacher dong bang -> khong troi khi embeddings hoc.
            if LAYERS is None:
                with torch.no_grad():
                    hs_en = [encode_pooled(teacher, e_ids, e_m, SOURCE_LANG)]
                hs_yo = [encode_pooled(model, y_ids, y_m, TARGET_LANG)]
            else:
                with torch.no_grad():
                    hs_en = encode_layers(teacher, e_ids, e_m, SOURCE_LANG, LAYERS)
                hs_yo = encode_layers(model, y_ids, y_m, TARGET_LANG, LAYERS)

            # Chia deu trong so cho cac do sau: layer cuoi khong duoc uu tien hon,
            # vi muc dich la ep module dung huong NGAY TU DAU chu khong sua o cuoi.
            w = 1.0 / len(hs_yo)
            for hy, he in zip(hs_yo, hs_en):
                he = he.to(hy.dtype)
                loss_align = loss_align + w * info_nce(hy, he, a.temp)
                if a.rel_weight > 0:
                    loss_rel = loss_rel + w * relational_loss(hy, he)
            loss = loss + a.align_weight * loss_align + a.rel_weight * loss_rel

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        run_mlm += loss_mlm.item()
        run_align += float(loss_align)
        run_rel += float(loss_rel)
        if step % a.log_every == 0:
            n = a.log_every
            el = time.time() - t0
            # Tinh tren step DA CHAY lan nay, khong phai step tuyet doi — sau
            # --resume-step 14000 thi cong thuc cu bao toc do cao gap hang chuc lan.
            rate = (step - start_step) / max(el, 1e-9)
            eta_h = (a.steps - step) / rate / 3600 if rate > 0 else float("inf")
            logger.info(
                "step %6d/%d | mlm %.4f (ppl %.1f) | align %.4f | rel %.4f | lr %.2e | %.1f step/s | ETA %.1fh",
                step, a.steps, run_mlm / n, math.exp(min(run_mlm / n, 20)), run_align / n, run_rel / n,
                sched.get_last_lr()[0], rate, eta_h,
            )
            run_mlm = run_align = run_rel = 0.0

        if step % a.eval_every == 0 or step == a.steps:
            do_eval(step)

        if step % a.save_every == 0 or step == a.steps:
            p = out / f"bundle_step{step}.pt"
            save_checkpoint(p, step)
            save_checkpoint(out / "bundle_last.pt", step)

    logger.info("XONG sau %.1f phut -> %s", (time.time() - t0) / 60, out)
    best = max(metrics_log, key=lambda m: m["acc@1"])
    logger.info("alignment tot nhat: acc@1 %.4f o step %d", best["acc@1"], best["step"])


if __name__ == "__main__":
    main()
