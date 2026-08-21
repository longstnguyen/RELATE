"""ColBERT tren XLM-R + adapter bottleneck (nhanh kiem tra cung HO KIEN TRUC).

Vi sao ton tai file nay: mE5-base va BGE-M3 dung kien truc/khoi tao thuoc ho
XLM-R, con method chinh chay tren X-MOD. Nhanh nay kiem tra method co chay tren
backbone gan adapter POST-HOC khong, hay chi voi X-MOD von co-pretrain cung
module. No KHONG tu dong tao comparison matched voi BGE-M3: BGE-M3 con khac
checkpoint, retrieval objective, supervision va training data.

Khac biet co y do so voi nhanh X-MOD:
  - embeddings LUON dong bang. XLM-R khong co co che bundle, embeddings khong di
    kem adapter, nen train chung se lam hong moi ngon ngu khac ma khong khoi phuc
    duoc. He qua tot: moi cai thien o nhanh nay CHAC CHAN den tu adapter.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

from xir.modeling import xlmr_adapter as A


class XlmrRetriever(nn.Module):
    def __init__(self, model_name: str = "xlm-roberta-base", mode: str = "colbert",
                 dim: int = 128, reduction: int = 16,
                 dtype: torch.dtype = torch.float32,
                 revision: str | None = None):
        super().__init__()
        if mode not in ("colbert", "dpr"):
            raise ValueError(mode)
        self.mode, self.dim = mode, dim
        self.backbone = AutoModel.from_pretrained(
            model_name, dtype=dtype, revision=revision
        )
        A.attach_adapters(self.backbone, reduction=reduction)
        h = self.backbone.config.hidden_size
        self.proj = nn.Linear(h, dim, bias=False) if mode == "colbert" else nn.Identity()
        self.proj.to(dtype)

    def add_language(self, name: str, donor: str | None = None):
        A.add_language(self.backbone, name, donor)

    def encode(self, ids, mask, language: str):
        A.set_language(self.backbone, language)
        out = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.mode == "colbert":
            v = F.normalize(self.proj(out), dim=-1)
            return v * mask.unsqueeze(-1).to(v.dtype)
        m = mask.unsqueeze(-1).to(out.dtype)
        return F.normalize((out * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)

    def score(self, q, d, d_mask=None):
        if self.mode == "dpr":
            return q @ d.t()
        sim = torch.einsum("qih,djh->qdij", q, d)
        if d_mask is not None:
            sim = sim.masked_fill(~d_mask.bool()[None, :, None, :], -1e4)
        return sim.max(dim=-1).values.sum(dim=-1)
