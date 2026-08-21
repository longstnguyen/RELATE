"""Gan adapter bottleneck kieu MAD-X vao XLM-R (khong modular san).

Vi sao can: mE5-base va BGE-M3 deu dua tren XLM-R, con method cua ta chay tren
X-MOD. So sanh truc tiep la LECH BACKBONE. De so cong bang phai lay dung XLM-R,
tu gan adapter vao, roi apply method.

Va no tra loi mot cau hoi lon hon: method chay duoc tren backbone gan adapter
POST-HOC, hay chi chay voi X-MOD von duoc CO-PRETRAIN cung module? Yang et al.
(ECIR 2023) dung dung setup post-hoc nay. Neu method cua ta chay ca o day thi no
tong quat, khong phai meo rieng cho X-MOD.

Kien truc Pfeiffer: adapter chen SAU khoi FFN cua moi layer, truoc residual +
LayerNorm cuoi. Cong thuc giong het XmodAdapter de hai nhanh so sanh duoc:
    h <- h + W_up( act( W_down( LN(h) ) ) )
"""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)


class Bottleneck(nn.Module):
    """Adapter bottleneck. Khoi tao gan-dong-nhat de khong pha model luc gan vao."""

    def __init__(self, hidden: int, reduction: int = 16, init_scale: float = 1e-3,
                 init_mode: str = "near_identity"):
        super().__init__()
        if init_mode not in {"near_identity", "zero_up"}:
            raise ValueError(f"adapter init_mode khong ho tro: {init_mode}")
        b = max(hidden // reduction, 8)
        # LayerNorm la state THEO NGON NGU. Ban v1 dat mot pre_ln chung trong
        # AdapterOutput, roi vua train no voi English retriever vua train lai
        # voi Yoruba adapter. Khi do "frozen adapter" van lam thay doi duong EN
        # va CLIR bi leakage. Dat LN trong tung bottleneck de moi module that su
        # co state rieng va freezing co nghia.
        self.norm = nn.LayerNorm(hidden, eps=1e-5)
        self.down = nn.Linear(hidden, b)
        self.up = nn.Linear(b, hidden)
        self.act = nn.GELU()
        # Khoi tao nho: luc moi gan, adapter gan nhu khong doi gi -> model giu
        # nguyen chat luong, roi hoc dan. Neu khoi tao ngau nhien binh thuong thi
        # forward dau tien da pha hong bieu dien.
        nn.init.normal_(self.down.weight, std=init_scale)
        nn.init.zeros_(self.down.bias)
        if init_mode == "zero_up":
            # Exact no-op at step zero: h + up(...) == h. Unlike zeroing both
            # projections, a zero up-projection still receives gradients on the
            # first update; the down projection starts learning after up moves.
            nn.init.zeros_(self.up.weight)
        else:
            nn.init.normal_(self.up.weight, std=init_scale)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.up(self.act(self.down(self.norm(h))))


class AdapterOutput(nn.Module):
    """Boc `XLMRobertaOutput` goc, chen adapter theo ngon ngu dang chon.

    Giu nguyen module goc lam thuoc tinh de trong so pretrained khong bi mat.
    """

    def __init__(self, orig: nn.Module, hidden: int, reduction: int):
        super().__init__()
        self.orig = orig
        self.adapters = nn.ModuleDict()
        self.hidden = hidden
        self.reduction = reduction
        self.active: str | None = None
        # Phai theo dtype cua module goc. Neu de mac dinh fp32 trong khi model
        # chay bf16 thi LayerNorm bao "expected BFloat16 but found Float".
        p = next(orig.parameters())

    def add(self, name: str, donor: str | None = None,
            init_mode: str = "near_identity"):
        a = Bottleneck(self.hidden, self.reduction, init_mode=init_mode)
        if donor is not None and donor in self.adapters:
            a.load_state_dict(self.adapters[donor].state_dict())
        p = next(self.orig.parameters())
        self.adapters[name] = a.to(device=p.device, dtype=p.dtype)

    def forward(self, hidden_states, input_tensor):
        h = self.orig(hidden_states, input_tensor)
        if self.active is not None and self.active in self.adapters:
            h = h + self.adapters[self.active](h)
        return h


def attach_adapters(model, hidden: int | None = None, reduction: int = 16) -> None:
    """Boc moi layer cua XLM-R bang AdapterOutput. Goi MOT lan cho mot model."""
    base = getattr(model, "roberta", model)
    hidden = hidden or base.config.hidden_size
    n = 0
    for layer in base.encoder.layer:
        if isinstance(layer.output, AdapterOutput):
            continue
        layer.output = AdapterOutput(layer.output, hidden, reduction)
        n += 1
    logger.info("gan adapter vao %d layer (reduction=%d)", n, reduction)


def add_language(model, name: str, donor: str | None = None,
                 init_mode: str = "near_identity") -> None:
    base = getattr(model, "roberta", model)
    for layer in base.encoder.layer:
        layer.output.add(name, donor, init_mode=init_mode)
    n = sum(p.numel() for p in base.encoder.layer[0].output.adapters[name].parameters())
    logger.info("them adapter %s: %d params/layer x %d = %.1fM",
                name, n, len(base.encoder.layer), n * len(base.encoder.layer) / 1e6)


def set_language(model, name: str | None) -> None:
    base = getattr(model, "roberta", model)
    for layer in base.encoder.layer:
        if name is not None and name not in layer.output.adapters:
            raise ValueError(f"chua co adapter {name!r}")
        layer.output.active = name


def freeze_all_but(model, name: str, train_embeddings: bool = False) -> list:
    """Dong bang moi thu tru adapter cua `name`.

    train_embeddings mac dinh False: khac X-MOD, o day embeddings KHONG di kem
    adapter nen train chung se lam hong moi ngon ngu khac ma khong co co che
    bundle de khoi phuc.
    """
    for p in model.parameters():
        p.requires_grad = False
    base = getattr(model, "roberta", model)
    out = []
    for layer in base.encoder.layer:
        for p in layer.output.adapters[name].parameters():
            p.requires_grad = True
            out.append(p)
    if train_embeddings:
        for p in base.embeddings.parameters():
            p.requires_grad = True
            out.append(p)
    return out


def adapter_state(model, name: str) -> dict:
    base = getattr(model, "roberta", model)
    st = {}
    for i, layer in enumerate(base.encoder.layer):
        for k, v in layer.output.adapters[name].state_dict().items():
            st[f"layer.{i}.{k}"] = v.detach().cpu().clone()
    return st


def load_adapter_state(model, name: str, st: dict) -> None:
    base = getattr(model, "roberta", model)
    for i, layer in enumerate(base.encoder.layer):
        sub = {k[len(f"layer.{i}."):]: v for k, v in st.items()
               if k.startswith(f"layer.{i}.")}
        layer.output.adapters[name].load_state_dict(sub)
