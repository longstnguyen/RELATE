"""Retrieval head tren X-MOD: ColBERT (late interaction) va DPR (single vector).

Yang et al. (ECIR 2023) do duoc bat doi xung then chot: khi swap language adapter,
ColBERT chi mat 2% con DPR mat 46% (Persian mat 95%). Ho cho rang nguyen nhan la
DPR phai khop bieu dien MUC CAU con ColBERT khop muc TOKEN, va bieu dien muc cau
kho dong nhat xuyen ngon ngu hon. Ta hien thuc ca hai de tai hien va kiem chung.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers import XmodModel


class XmodRetriever(nn.Module):
    """Bi-encoder dung chung trong so cho query va document.

    mode="colbert": chieu tung token -> dim, MaxSim late interaction.
    mode="dpr"    : mean-pool -> mot vector cho ca chuoi.
    """

    def __init__(self, model_name_or_path: str = "facebook/xmod-base", mode: str = "colbert",
                 dim: int = 128, dtype: torch.dtype = torch.float32,
                 revision: str | None = None):
        super().__init__()
        if mode not in ("colbert", "dpr"):
            raise ValueError(mode)
        self.mode = mode
        self.dim = dim
        self.backbone = XmodModel.from_pretrained(
            model_name_or_path, dtype=dtype, revision=revision
        )
        h = self.backbone.config.hidden_size
        self.proj = nn.Linear(h, dim, bias=False) if mode == "colbert" else nn.Identity()
        self.proj.to(dtype)

    @property
    def config(self):
        return self.backbone.config

    def _lang_ids(self, n: int, language: str, device) -> torch.Tensor:
        langs = list(self.backbone.config.languages)
        return torch.full((n,), langs.index(language), device=device, dtype=torch.long)

    def encode(self, ids: torch.Tensor, mask: torch.Tensor, language: str) -> torch.Tensor:
        out = self.backbone(
            input_ids=ids,
            attention_mask=mask,
            lang_ids=self._lang_ids(ids.size(0), language, ids.device),
        ).last_hidden_state
        if self.mode == "colbert":
            v = F.normalize(self.proj(out), dim=-1)
            return v * mask.unsqueeze(-1).to(v.dtype)  # zero-out padding
        m = mask.unsqueeze(-1).to(out.dtype)
        return F.normalize((out * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)

    def score(self, q: torch.Tensor, d: torch.Tensor, d_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Diem giua MOI query va MOI document -> (nq, nd)."""
        if self.mode == "dpr":
            return q @ d.t()
        # ColBERT MaxSim: voi moi token query, lay similarity cao nhat tren token doc,
        # roi cong lai. einsum -> (nq, nd, Lq, Ld).
        sim = torch.einsum("qih,djh->qdij", q, d)
        if d_mask is not None:
            sim = sim.masked_fill(~d_mask.bool()[None, :, None, :], -1e4)
        return sim.max(dim=-1).values.sum(dim=-1)


def contrastive_loss(scores: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    """scores[i, i] la cap dung; moi cot khac la negative (in-batch + hard neg)."""
    tgt = torch.arange(scores.size(0), device=scores.device)
    return F.cross_entropy(scores / temp, tgt)


def margin_mse_loss(s_pos: torch.Tensor, s_neg: torch.Tensor,
                    teacher_margin: torch.Tensor) -> torch.Tensor:
    """Margin-MSE (Hofstatter et al. 2020) — chung cat tu cross-encoder.

    Contrastive chi day tin hieu NHI PHAN: "pos phai hon neg". Teacher cross-encoder
    biet nhieu hon the — no biet hon BAO NHIEU. Cap de phan biet va cap kho phan
    biet mang thong tin khac nhau, va contrastive vut bo toan bo thong tin do.

    Margin-MSE bat student khop dung hieu so diem cua teacher:
        L = MSE( s_pos - s_neg,  teacher_pos - teacher_neg )

    ColBERT-XM ghi ro trong phan Limitations rang thay pairwise cross-entropy bang
    loss chung cat tu cross-encoder "could yield notable performance improvement" —
    day la don bay ho neu ra ma chua dung.
    """
    return F.mse_loss(s_pos - s_neg, teacher_margin.to(s_pos.dtype))


def margin_mse_normalized(s_pos: torch.Tensor, s_neg: torch.Tensor,
                          teacher_margin: torch.Tensor,
                          t_mean: float = 13.28, t_std: float = 5.27) -> torch.Tensor:
    """Margin-MSE da CHUAN HOA — sua loi thang do lam hong retriever.

    Do duoc: voi margin-MSE tho, kd ~ 200 con contrastive ~ 4 (ti le 50:1). Model
    dồn gan het suc vao khop THANG DO TUYET DOI cua teacher (margin trung binh
    13.28, do lech 5.27) thay vi hoc THU HANG — thu duy nhat retrieval can.
    Hau qua do duoc: v25 (3M mau + distill) chi dat acc@1 0.1520 trong khi v2
    (503k mau, khong distill) dat 0.4260. Data nhieu gap 6 lan ma te di 2.8 lan.

    Cach sua: chuan hoa CA HAI phia ve z-score truoc khi tinh MSE. Khi do loss
    chi phat sai lech ve THU TU va do lon TUONG DOI, khong bat student phai tai
    tao bien do tuyet doi cua mot teacher khac kien truc.
    """
    d = s_pos - s_neg
    t = (teacher_margin.to(d.dtype) - t_mean) / t_std
    d = (d - d.mean()) / d.std().clamp(min=1e-6)
    return F.mse_loss(d, t)
