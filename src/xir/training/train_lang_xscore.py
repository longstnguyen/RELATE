#!/usr/bin/env python
"""Train language module bang CHUNG CAT DIEM RETRIEVAL xuyen ngon ngu.

Day la method cai tien, sinh ra tu chan doan rang translate-test (0.4908) thang
alignment thong thuong (0.4027).

--------------------------------------------------------------------------------
VAN DE CUA ALIGNMENT CU

  L_align = InfoNCE( yo_module(cau_yo),  en_module(cau_en) )

No toi uu "cap dich phai gan nhau" — tuc STRONG alignment. Nhung retrieval can
WEAK alignment: quan he LIEN QUAN CHU DE giua query va passage. Hai muc tieu nay
xung dot (LAReQA), va do la ly do CLIR sap -27.8% trong khi mono van thang.

--------------------------------------------------------------------------------
METHOD MOI

Khong ep bieu dien giong nhau. Ep HANH VI RETRIEVAL giong nhau:

  s_en = ColBERT( query_en qua en_XX,  passage_en qua en_XX )    <- teacher, dong bang
  s_yo = ColBERT( query_en qua en_XX,  passage_yo qua yo_NG )    <- student
  L_xscore = MSE(s_yo, s_en)

passage_yo la ban dich may cua passage_en (NLLB, sinh offline mot lan).

Ba diem manh:
  1. Toi uu DUNG thu dem di cham diem — diem ColBERT, khong phai vector mean-pool
  2. Tin hieu la quan he query-passage -> chinh la WEAK alignment ma retrieval can
  3. Domain khop: passage MS MARCO, khong phai cau tin tuc FLORES

Va quan trong nhat: MT chi dung LUC TRAIN. Luc inference khong dich mot chu nao,
chi swap module. Tuc ta chung cat translate-test thanh 12.6M tham so va bo duoc
MT khoi duong inference — dieu translate-test khong the lam.
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from xir.data.datasets import mlm_mask, set_seed
from xir.langs import SOURCE_LANG, TARGET_LANG
from xir.modeling import xmod_lang as X
from xir.modeling.retriever import XmodRetriever

logger = logging.getLogger("xscore")


class MTAlignDataset(Dataset):
    """(query_en, passage_en, passage_yo) — passage_yo la ban dich may cua passage_en."""

    def __init__(self, mt_path, query_path, tokenizer, q_len=32, d_len=180, limit=None):
        self.tok, self.q_len, self.d_len = tokenizer, q_len, d_len
        # ban do passage_en -> passage_yo
        mt = {}
        with Path(mt_path).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("src") == "mt_msmarco":
                    mt[r["en"]] = r["yo"]
        self.rows = []
        with Path(query_path).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                yo = mt.get(r["pos"].strip())
                if yo:
                    self.rows.append((r["query"], r["pos"], yo))
                if limit and len(self.rows) >= limit:
                    break
        logger.info("ghep duoc %d bo ba (query, passage_en, passage_yo)", len(self.rows))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        q, pe, py = self.rows[i]
        out = {}
        for name, text, L in [("q", q, self.q_len), ("pe", pe, self.d_len), ("py", py, self.d_len)]:
            e = self.tok(text, truncation=True, max_length=L, padding="max_length",
                         return_tensors="pt")
            out[f"{name}_input_ids"] = e["input_ids"].squeeze(0)
            out[f"{name}_attention_mask"] = e["attention_mask"].squeeze(0)
        return out


class MonoDS(Dataset):
    def __init__(self, path, tokenizer, max_len=256):
        self.tok, self.max_len = tokenizer, max_len
        self.texts = [json.loads(l)["text"].strip() for l in Path(path).open(encoding="utf-8")]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        e = self.tok(self.texts[i], truncation=True, max_length=self.max_len,
                     padding="max_length", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in e.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--retriever", required=True, help="ColBERT da train (teacher, dong bang)")
    ap.add_argument("--mt-data", default="data/proc/mt_align_en-yo.jsonl")
    ap.add_argument("--triples", default="data/proc/msmarco_distill.jsonl")
    ap.add_argument("--mono", default="data/proc/mono_yo_clean.jsonl")
    ap.add_argument("--model", default="facebook/xmod-base")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--donor", default="random")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--bs-mlm", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--xscore-weight", type=float, default=1.0)
    ap.add_argument("--mlm-weight", type=float, default=1.0)
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    set_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    dev = torch.device("cuda")
    dtype = torch.bfloat16 if a.precision == "bf16" else torch.float32
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)

    ck = torch.load(a.retriever, map_location="cpu", weights_only=False)
    logger.info("teacher retriever: mode=%s step=%s", ck["mode"], ck.get("step"))

    # Student: retriever + module ngon ngu moi. Chi module moi duoc hoc.
    student = XmodRetriever(a.model, mode=ck["mode"], dim=ck["dim"], dtype=dtype)
    student.load_state_dict(ck["state_dict"], strict=False)
    X.add_language_module(student.backbone, TARGET_LANG,
                          donor=None if a.donor in ("random", "", "none") else a.donor)
    student = student.to(device=dev, dtype=dtype)

    # Teacher: ban sao dong bang, chi dung module tieng Anh.
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad = False

    # Dong bang tat ca tru module moi + embeddings. Lop chieu W GIU NGUYEN cua
    # teacher — neu no cung hoc thi khong con la "lap module vao head co san".
    for p in student.parameters():
        p.requires_grad = False
    trainable = []
    for layer in student.backbone.encoder.layer:
        for p in layer.output.adapter_modules[TARGET_LANG].parameters():
            p.requires_grad = True
            trainable.append(p)
    for p in student.backbone.embeddings.parameters():
        p.requires_grad = True
        trainable.append(p)
    logger.info("trainable %.1fM (module moi + embeddings)",
                sum(p.numel() for p in trainable) / 1e6)

    # LM head rieng cho MLM (retriever khong co) — lay tu XmodForMaskedLM goc.
    from transformers import XmodForMaskedLM
    mlm_ref = XmodForMaskedLM.from_pretrained(a.model, dtype=dtype)
    lm_head = mlm_ref.lm_head.to(device=dev, dtype=dtype)
    for p in lm_head.parameters():
        p.requires_grad = True
        trainable.append(p)
    del mlm_ref

    ds = MTAlignDataset(a.mt_data, a.triples, tok)
    if len(ds) == 0:
        raise SystemExit("khong ghep duoc bo ba nao — kiem tra mt-data va triples")
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    pin_memory=True)
    mono = MonoDS(a.mono, tok)
    mdl = DataLoader(mono, batch_size=a.bs_mlm, shuffle=True, num_workers=2, drop_last=True)

    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, a.warmup, a.steps)

    def nxt(it, loader):
        try:
            return next(it), it
        except StopIteration:
            it = iter(loader)
            return next(it), it

    it, mit = iter(dl), iter(mdl)
    logger.info("=== chung cat diem retrieval xuyen ngon ngu, %d steps ===", a.steps)
    t0 = time.time()
    r_x = r_m = 0.0
    for step in range(1, a.steps + 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        b, it = nxt(it, dl)

        qi, qm = b["q_input_ids"].to(dev), b["q_attention_mask"].to(dev)
        pei, pem = b["pe_input_ids"].to(dev), b["pe_attention_mask"].to(dev)
        pyi, pym = b["py_input_ids"].to(dev), b["py_attention_mask"].to(dev)

        # Teacher: diem cua he tieng Anh thuan tuy.
        with torch.no_grad():
            tq = teacher.encode(qi, qm, SOURCE_LANG)
            tp = teacher.encode(pei, pem, SOURCE_LANG)
            s_en = (teacher.score(tq, tp, pem)
                    if teacher.mode == "colbert" else teacher.score(tq, tp)).diagonal()

        # Student: CHI passage Yoruba di qua module moi. Query dung ban da encode
        # boi TEACHER.
        #
        # Vi sao khong encode query bang student: embeddings cua X-MOD dung chung
        # cho moi ngon ngu, va o day chung dang duoc train cho Yoruba. Neu encode
        # query tieng Anh bang student thi no chay qua embeddings DA LECH dan ve
        # phia Yoruba. Nhung luc eval, query tieng Anh lai chay qua en_XX voi
        # embeddings GOC (xem run_eval.emb_for) -> train va inference khong khop.
        # Dung tq cua teacher tai hien dung dieu kien luc eval, va bo bot mot
        # luot forward.
        sp = student.encode(pyi, pym, TARGET_LANG)
        s_yo = (student.score(tq, sp, pym)
                if student.mode == "colbert" else student.score(tq, sp)).diagonal()

        loss_x = F.mse_loss(s_yo, s_en.to(s_yo.dtype))
        loss = a.xscore_weight * loss_x

        # MLM giu cho module khong quen ngon ngu.
        mb, mit = nxt(mit, mdl)
        ids, labels = mlm_mask(mb["input_ids"], tok)
        ids, labels, am = ids.to(dev), labels.to(dev), mb["attention_mask"].to(dev)
        langs = list(student.backbone.config.languages)
        lid = torch.full((ids.size(0),), langs.index(TARGET_LANG), device=dev, dtype=torch.long)
        h = student.backbone(input_ids=ids, attention_mask=am, lang_ids=lid).last_hidden_state
        loss_m = F.cross_entropy(lm_head(h).view(-1, lm_head.decoder.out_features),
                                 labels.view(-1), ignore_index=-100)
        loss = loss + a.mlm_weight * loss_m

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        r_x += loss_x.item()
        r_m += loss_m.item()
        if step % a.log_every == 0:
            k = a.log_every
            logger.info("step %6d/%d | xscore %.4f | mlm %.4f (ppl %.1f) | lr %.2e | %.2f step/s",
                        step, a.steps, r_x / k, r_m / k, math.exp(min(r_m / k, 20)),
                        sched.get_last_lr()[0], step / (time.time() - t0))
            r_x = r_m = 0.0

        if step % a.save_every == 0 or step == a.steps:
            X.save_language_bundle(student.backbone, TARGET_LANG,
                                   str(out / "bundle_last.pt"), include_embeddings=True)

    logger.info("XONG sau %.1f phut -> %s", (time.time() - t0) / 60, out)


if __name__ == "__main__":
    main()
