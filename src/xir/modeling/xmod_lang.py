"""Them / dong bang language module cua X-MOD.

Day la phan ky thuat cot loi cua Gap B: X-MOD chi co 81 language module, khong co
Yoruba. Ta phai *tao* module moi roi train no bang monolingual text.

Chi tiet quan trong trong `transformers.models.xmod.modeling_xmod`:

    for adapter_idx, lang_key in enumerate(self.adapter_modules.keys()):
        lang_mask = lang_ids == adapter_idx

`lang_ids` index theo VI TRI trong ModuleDict, khong phai theo ten. Nen khi them
ngon ngu ta phai append vao CA `config.languages` LAN `adapter_modules` cua *moi*
layer, cung mot thu tu, neu khong lang_ids se tro nham module.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
from transformers.models.xmod.modeling_xmod import XmodAdapter

logger = logging.getLogger(__name__)


def _encoder(model) -> nn.Module:
    """Lay XmodEncoder du model la XmodModel hay XmodForMaskedLM."""
    base = getattr(model, "roberta", model)
    if hasattr(base, "encoder"):
        return base.encoder
    raise AttributeError(f"khong tim thay encoder trong {type(model).__name__}")


def _embeddings(model) -> nn.Module:
    base = getattr(model, "roberta", model)
    return base.embeddings


def add_language_module(
    model,
    new_lang: str,
    donor: str | None = None,
    noise_std: float = 0.0,
) -> int:
    """Them mot language module moi vao model. Tra ve lang_id cua no.

    Args:
        new_lang: ma ngon ngu moi, vd "yo_NG".
        donor: neu co, copy trong so tu module nay thay vi init ngau nhien.
            Copy tu donor gan ve mat ngu he/chu viet giup hoi tu nhanh hon nhieu
            so voi random init, va giu hidden state gan phan bo ma cac layer
            chung dang mong doi.
        noise_std: nhieu gaussian them vao trong so copy, de pha doi xung.
    """
    cfg = model.config
    if new_lang in cfg.languages:
        logger.warning("%s da ton tai, bo qua", new_lang)
        return cfg.languages.index(new_lang)
    if donor is not None and donor not in cfg.languages:
        raise ValueError(f"donor {donor!r} khong co trong config.languages")

    enc = _encoder(model)
    p = next(model.parameters())

    for layer in enc.layer:
        mods = layer.output.adapter_modules
        new_adapter = XmodAdapter(cfg).to(device=p.device, dtype=p.dtype)
        if donor is not None:
            new_adapter.load_state_dict(mods[donor].state_dict())
            if noise_std > 0:
                with torch.no_grad():
                    for prm in new_adapter.parameters():
                        prm.add_(torch.randn_like(prm) * noise_std)
        # ModuleDict giu thu tu chen -> module moi nam o cuoi, index = len cu.
        mods[new_lang] = new_adapter

    cfg.languages = list(cfg.languages) + [new_lang]
    new_id = len(cfg.languages) - 1

    # Kiem tra bat buoc: index trong ModuleDict phai khop config.languages.
    for layer in enc.layer:
        keys = list(layer.output.adapter_modules.keys())
        if keys != list(cfg.languages):
            raise RuntimeError(
                "adapter_modules lech khoi config.languages -> lang_ids se tro nham module.\n"
                f"  adapter_modules: ...{keys[-3:]}\n  config.languages: ...{list(cfg.languages)[-3:]}"
            )

    n = sum(prm.numel() for prm in enc.layer[0].output.adapter_modules[new_lang].parameters())
    logger.info(
        "them module %s (id=%d, donor=%s): %d params/layer x %d layer = %.1fM",
        new_lang, new_id, donor, n, len(enc.layer), n * len(enc.layer) / 1e6,
    )
    return new_id


def freeze_for_language_module_training(
    model,
    train_lang: str,
    train_embeddings: bool = True,
    train_lm_head: bool = True,
) -> dict[str, int]:
    """Dong bang tat ca tru language module cua `train_lang`.

    Day la setup chuan cua X-MOD khi them ngon ngu post-hoc: shared transformer
    giu nguyen (do la thu mang kien thuc da hoc tu 81 ngon ngu), chi hoc phan
    danh rieng cho ngon ngu moi.

    CANH BAO ve train_embeddings: embeddings cua X-MOD DUNG CHUNG cho ca 81 ngon
    ngu. Train chung cho Yoruba se lam hong luon en_XX — chinh la thu retrieval
    head dua vao, khien thi nghiem swap vo nghia. Neu bat co nay, BAT BUOC phai
    luu/khoi phuc embeddings theo tung ngon ngu bang LanguageBundle (xem ben duoi).
    X-MOD paper cung lam vay: ngon ngu moi co embedding matrix rieng.
    """
    for prm in model.parameters():
        prm.requires_grad = False

    enc = _encoder(model)
    trainable = []
    for layer in enc.layer:
        for prm in layer.output.adapter_modules[train_lang].parameters():
            prm.requires_grad = True
            trainable.append(prm)
        # adapter_layer_norm dung chung giua cac ngon ngu -> giu dong bang.

    if train_embeddings:
        for prm in _embeddings(model).parameters():
            prm.requires_grad = True
            trainable.append(prm)

    if train_lm_head and hasattr(model, "lm_head"):
        for prm in model.lm_head.parameters():
            prm.requires_grad = True
            trainable.append(prm)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    logger.info("trainable %.1fM / %.1fM (%.2f%%)", n_train / 1e6, n_all / 1e6, 100 * n_train / n_all)
    return {"trainable": n_train, "total": n_all}


def freeze_language_modules_only(model) -> None:
    """Dong bang moi language module + embeddings, mo shared transformer.

    Dung khi train retrieval head tren tieng Anh: ta muon phan "biet search" hoc
    duoc, nhung khong duoc lam hong phan "biet tieng gi" — neu khong module Yoruba
    lap vao sau nay se khong con tuong thich.
    """
    for prm in model.parameters():
        prm.requires_grad = True
    for prm in _embeddings(model).parameters():
        prm.requires_grad = False
    for layer in _encoder(model).layer:
        if layer.output.adapter_layer_norm is not None:
            for prm in layer.output.adapter_layer_norm.parameters():
                prm.requires_grad = False
        for prm in layer.output.adapter_modules.parameters():
            prm.requires_grad = False


def set_language(model, language: str) -> None:
    if language not in model.config.languages:
        raise ValueError(
            f"model khong co module cho {language!r}. Co: {list(model.config.languages)[-5:]}..."
        )
    model.config.default_language = language


def language_module_state_dict(model, language: str) -> dict[str, torch.Tensor]:
    """Trich rieng trong so cua mot language module -> luu/lap sang model khac."""
    out = {}
    for i, layer in enumerate(_encoder(model).layer):
        for k, v in layer.output.adapter_modules[language].state_dict().items():
            out[f"layer.{i}.{k}"] = v.detach().cpu().clone()
    return out


def load_language_module_state_dict(model, language: str, state: dict[str, torch.Tensor]) -> None:
    """Nap trong so vao language module (tao truoc bang add_language_module)."""
    enc = _encoder(model)
    for i, layer in enumerate(enc.layer):
        sub = {
            k[len(f"layer.{i}.") :]: v
            for k, v in state.items()
            if k.startswith(f"layer.{i}.")
        }
        if not sub:
            raise KeyError(f"thieu trong so cho layer {i}")
        layer.output.adapter_modules[language].load_state_dict(sub)


# --------------------------------------------------------------------------------------
# LanguageBundle: adapter + embeddings di kem nhau
# --------------------------------------------------------------------------------------
# X-MOD chia se embeddings giua moi ngon ngu, nen mot ngon ngu moi nhu Yoruba khong
# the vua train embeddings vua giu en_XX nguyen ven. Giai phap (theo X-MOD paper):
# coi embeddings la MOT PHAN cua language module. Luc swap thi swap ca cap.


def save_language_bundle(model, language: str, path: str, include_embeddings: bool) -> None:
    """Luu moi state can de tai lap language-training checkpoint.

    ``lm_head.decoder.weight`` duoc tie voi word embeddings trong X-MOD. Vi
    embeddings da nam trong bundle, ta chi can luu dense/layer-norm/output bias
    cua MLM head. Truoc 2026-07-29 bundle bo sot toan bo MLM head: resume se
    am tham quay lai head pretrained, va held-out PPL dung sai head.
    """
    mlm_head = None
    if hasattr(model, "lm_head"):
        mlm_head = {
            k: v.detach().cpu().clone()
            for k, v in model.lm_head.state_dict().items()
            if k not in {"decoder.weight", "decoder.bias"}
        }
    bundle = {
        "format_version": 2,
        "language": language,
        "model_name": getattr(model.config, "_name_or_path", None),
        "model_revision": getattr(model.config, "_commit_hash", None),
        "adapter": language_module_state_dict(model, language),
        "include_embeddings": include_embeddings,
        "embeddings": (
            {k: v.detach().cpu().clone() for k, v in _embeddings(model).state_dict().items()}
            if include_embeddings
            else None
        ),
        "mlm_head": mlm_head,
    }
    torch.save(bundle, path)
    logger.info(
        "luu bundle %s -> %s (embeddings=%s, mlm_head=%s)",
        language, path, include_embeddings, mlm_head is not None,
    )


def load_language_bundle(model, path: str, language: str | None = None) -> str:
    """Nap bundle vao model. Tra ve ma ngon ngu da nap.

    Neu bundle co embeddings, chung se GHI DE embeddings hien tai cua model —
    dung y do, vi luc do ta dang chay o che do "ngon ngu nay", va shared
    transformer thi khong doi.
    """
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    lang = language or bundle["language"]
    if lang not in model.config.languages:
        raise ValueError(f"phai goi add_language_module({lang!r}) truoc khi nap bundle")
    load_language_module_state_dict(model, lang, bundle["adapter"])
    if bundle.get("include_embeddings") and bundle.get("embeddings"):
        p = next(model.parameters())
        _embeddings(model).load_state_dict(
            {k: v.to(device=p.device, dtype=p.dtype) for k, v in bundle["embeddings"].items()}
        )
        logger.info("nap ca embeddings cua %s", lang)
    if bundle.get("mlm_head") is not None and hasattr(model, "lm_head"):
        p = next(model.parameters())
        missing, unexpected = model.lm_head.load_state_dict(
            {
                k: v.to(device=p.device, dtype=p.dtype)
                for k, v in bundle["mlm_head"].items()
            },
            strict=False,
        )
        allowed_missing = {"decoder.weight", "decoder.bias"}
        if set(missing) - allowed_missing or unexpected:
            raise RuntimeError(
                "MLM head trong bundle khong tuong thich: "
                f"missing={missing}, unexpected={unexpected}"
            )
        logger.info("nap MLM head cua %s (decoder weight dung embeddings da tie)", lang)
    set_language(model, lang)
    return lang


def snapshot_embeddings(model) -> dict[str, torch.Tensor]:
    """Chup embeddings goc (cua 81 ngon ngu) de khoi phuc sau khi swap."""
    return {k: v.detach().cpu().clone() for k, v in _embeddings(model).state_dict().items()}


def restore_embeddings(model, snap: dict[str, torch.Tensor]) -> None:
    p = next(model.parameters())
    _embeddings(model).load_state_dict(
        {k: v.to(device=p.device, dtype=p.dtype) for k, v in snap.items()}
    )
