#!/usr/bin/env python
"""Chan doan: alignment con giu duoc bao nhieu sau khi doi sang theta* ?

Cau hoi: vi sao method thang manh o mono (+79%) nhung THUA o CLIR (-27.8%)?

Gia thuyet (van de thu tu, doc §7.2): module yo duoc align vao encoder tieng Anh
tren theta_0 (X-MOD pretrained), nhung luc eval no chay tren theta* (da train
retrieval). Vi theta_0 != theta*, alignment khong con dung.

  - MONO : ca hai phia deu qua phi_yo tren theta*. Meo giong nhau o hai phia nen
           TRIET TIEU trong tich vo huong -> van tot.
  - CLIR : query qua phi_en, doc qua phi_yo. Meo KHONG triet tieu -> sap.

Phep do: bitext retrieval acc@1 tren FLORES-devtest giua phi_en va phi_yo,
do tren theta_0 roi do lai tren theta*. Neu tut manh -> gia thuyet dung.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, XmodModel

from xir.langs import SOURCE_LANG, TARGET_LANG
from xir.modeling import xmod_lang as X


def mean_pool(h, m):
    m = m.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


@torch.no_grad()
def encode(model, texts, tok, lang, dev, max_len=128, bs=64):
    langs = list(model.config.languages)
    lid = langs.index(lang)
    out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i + bs], truncation=True, max_length=max_len,
                padding="max_length", return_tensors="pt").to(dev)
        h = model(input_ids=e["input_ids"], attention_mask=e["attention_mask"],
                  lang_ids=torch.full((e["input_ids"].size(0),), lid, device=dev,
                                      dtype=torch.long)).last_hidden_state
        out.append(F.normalize(mean_pool(h, e["attention_mask"]), dim=-1).float().cpu())
    return torch.cat(out)


def bitext_acc(en_v, yo_v):
    sim = yo_v @ en_v.t()
    gold = torch.arange(len(en_v))
    rank = (sim > sim.gather(1, gold[:, None])).sum(1)
    return {
        "acc@1": (rank == 0).float().mean().item(),
        "acc@10": (rank < 10).float().mean().item(),
        "cos_gold": sim.gather(1, gold[:, None]).mean().item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="runs/lang_align/bundle_last.pt")
    ap.add_argument("--retriever", default="runs/frozen/ret_colbert_final.pt")
    ap.add_argument("--parallel", default="data/raw/parallel/en-yo.jsonl")
    ap.add_argument("--model", default="facebook/xmod-base")
    a = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model)

    pairs = [json.loads(l) for l in Path(a.parallel).open(encoding="utf-8")]
    pairs = [p for p in pairs if p["src"] == "flores_devtest"]
    en = [p["en"] for p in pairs]
    yo = [p["yo"] for p in pairs]
    print(f"held-out: {len(pairs)} cap FLORES-devtest\n")

    def build(theta_from_retriever: bool):
        m = XmodModel.from_pretrained(a.model, dtype=torch.float32)
        if theta_from_retriever:
            ck = torch.load(a.retriever, map_location="cpu", weights_only=False)
            sd = {k[len("backbone."):]: v for k, v in ck["state_dict"].items()
                  if k.startswith("backbone.")}
            miss, unexp = m.load_state_dict(sd, strict=False)
            print(f"  nap theta* tu retriever step {ck.get('step')} "
                  f"(missing={len(miss)}, unexpected={len(unexp)})")
        X.add_language_module(m, TARGET_LANG, donor=None)
        m = m.to(dev)
        emb0 = X.snapshot_embeddings(m)
        bundle = torch.load(a.bundle, map_location="cpu", weights_only=False)
        X.load_language_module_state_dict(m, TARGET_LANG, bundle["adapter"])
        emb_yo = None
        if bundle.get("embeddings"):
            emb_yo = {k: v for k, v in bundle["embeddings"].items()}
        return m.eval(), emb0, emb_yo

    for label, from_ret in [("theta_0  (X-MOD goc, MOC DA ALIGN VAO)", False),
                            ("theta*   (sau retrieval training, MOC LUC EVAL)", True)]:
        print(f"=== {label} ===")
        m, emb0, emb_yo = build(from_ret)
        # phia tieng Anh: embeddings GOC + module en_XX
        X.restore_embeddings(m, emb0)
        v_en = encode(m, en, tok, SOURCE_LANG, dev)
        # phia Yoruba: embeddings cua bundle + module yo_NG
        if emb_yo:
            X.restore_embeddings(m, emb_yo)
        v_yo = encode(m, yo, tok, TARGET_LANG, dev)
        r = bitext_acc(v_en, v_yo)
        print(f"  acc@1 {r['acc@1']:.4f} | acc@10 {r['acc@10']:.4f} | cos {r['cos_gold']:.4f}\n")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
