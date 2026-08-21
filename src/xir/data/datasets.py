"""Dataset cho train language module: monolingual (MLM) va parallel (alignment)."""

from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path

import torch
from torch.utils.data import Dataset

# FLORES devtest la eval set cho chat luong alignment -> KHONG duoc train tren no.
HELDOUT_SRC = {"flores_devtest"}


def _normalized_pair_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


class MonoTextDataset(Dataset):
    """Text don ngu cho MLM. Cat thanh doan <= max_len token."""

    def __init__(self, path: str | Path, tokenizer, max_len: int = 256, limit: int | None = None):
        self.tok = tokenizer
        self.max_len = max_len
        self.texts: list[str] = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if limit and len(self.texts) >= limit:
                    break
                t = json.loads(line)["text"].strip()
                if t:
                    self.texts.append(t)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> dict:
        enc = self.tok(
            self.texts[i], truncation=True, max_length=self.max_len, padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}


class ParallelDataset(Dataset):
    """Cap (en, yo) cho alignment loss.

    Tra ve hai batch da tokenize rieng — luc train, phia en chay qua module en_XX
    va phia yo chay qua module yo_NG, roi ep hai bieu dien lai gan nhau.
    """

    def __init__(
        self,
        path: str | Path,
        tokenizer,
        max_len: int = 128,
        exclude_src: set[str] = HELDOUT_SRC,
        only_src: set[str] | None = None,
    ):
        self.tok = tokenizer
        self.max_len = max_len
        self.pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                src = r.get("src", "")
                if src in exclude_src:
                    continue
                if only_src is not None and src not in only_src:
                    continue
                en, yo = r["en"].strip(), r["yo"].strip()
                if en and yo:
                    key = (_normalized_pair_text(en), _normalized_pair_text(yo))
                    if key in seen_pairs:
                        continue
                    seen_pairs.add(key)
                    self.pairs.append((en, yo))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> dict:
        en, yo = self.pairs[i]
        e = self.tok(en, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        y = self.tok(yo, truncation=True, max_length=self.max_len, padding="max_length", return_tensors="pt")
        return {
            "en_input_ids": e["input_ids"].squeeze(0),
            "en_attention_mask": e["attention_mask"].squeeze(0),
            "yo_input_ids": y["input_ids"].squeeze(0),
            "yo_attention_mask": y["attention_mask"].squeeze(0),
        }


class TripleDataset(Dataset):
    """(query, positive, negative) tieng Anh de train retrieval head."""

    def __init__(self, path: str | Path, tokenizer, q_len: int = 32, d_len: int = 180,
                 limit: int | None = None):
        self.tok = tokenizer
        self.q_len, self.d_len = q_len, d_len
        self.rows: list[dict] = []
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if limit and len(self.rows) >= limit:
                    break
                self.rows.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        out = {}
        # margin cua teacher (cross-encoder) neu co -> bat duoc margin-MSE.
        # -1e9 la sentinel "khong co teacher", trainer se bo qua.
        out["margin"] = torch.tensor(float(r.get("margin", -1e9)))
        for name, text, L in [
            ("q", r["query"], self.q_len),
            ("pos", r["pos"], self.d_len),
            ("neg", r["neg"], self.d_len),
        ]:
            e = self.tok(text, truncation=True, max_length=L, padding="max_length", return_tensors="pt")
            out[f"{name}_input_ids"] = e["input_ids"].squeeze(0)
            out[f"{name}_attention_mask"] = e["attention_mask"].squeeze(0)
        return out


def mlm_mask(
    input_ids: torch.Tensor,
    tokenizer,
    mlm_prob: float = 0.15,
    special_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Che token theo cong thuc BERT 80/10/10. Tra ve (input_ids_da_che, labels)."""
    labels = input_ids.clone()
    prob = torch.full(labels.shape, mlm_prob)
    if special_mask is None:
        special_mask = torch.tensor(
            [
                tokenizer.get_special_tokens_mask(v, already_has_special_tokens=True)
                for v in labels.tolist()
            ],
            dtype=torch.bool,
        )
    prob.masked_fill_(special_mask, 0.0)
    prob.masked_fill_(input_ids == tokenizer.pad_token_id, 0.0)
    masked = torch.bernoulli(prob).bool()
    labels[~masked] = -100  # chi tinh loss tren token bi che

    ids = input_ids.clone()
    replace = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked
    ids[replace] = tokenizer.mask_token_id
    randomize = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked & ~replace
    ids[randomize] = torch.randint(len(tokenizer), labels.shape, dtype=torch.long)[randomize]
    return ids, labels


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
