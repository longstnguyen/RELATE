#!/usr/bin/env python
"""Tai toan bo data can cho thi nghiem ve data/raw.

Chay:  python scripts/download_data.py --all
       python scripts/download_data.py --only miracl_yo mono_yo
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write_jsonl(rows, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ---------------------------------------------------------------- MIRACL (eval)
def miracl(langs: list[str]) -> None:
    """Topics + qrels + corpus cho tung ngon ngu MIRACL.

    yo chi co split dev (co qrels) va test-b (khong co qrels public).
    """
    from huggingface_hub import hf_hub_download

    for lg in langs:
        out = RAW / "miracl" / lg
        out.mkdir(parents=True, exist_ok=True)
        for kind, fn in [
            ("topics", f"miracl-v1.0-{lg}/topics/topics.miracl-v1.0-{lg}-dev.tsv"),
            ("qrels", f"miracl-v1.0-{lg}/qrels/qrels.miracl-v1.0-{lg}-dev.tsv"),
            ("topics_testb", f"miracl-v1.0-{lg}/topics/topics.miracl-v1.0-{lg}-test-b.tsv"),
        ]:
            try:
                p = hf_hub_download("miracl/miracl", fn, repo_type="dataset")
                dst = out / f"{kind}.tsv"
                dst.write_bytes(Path(p).read_bytes())
                _log(f"  miracl/{lg}/{kind}: {sum(1 for _ in dst.open())} dong")
            except Exception as e:
                _log(f"  miracl/{lg}/{kind}: BO QUA ({type(e).__name__})")

        # corpus
        from huggingface_hub import HfApi

        api = HfApi()
        files = [
            f
            for f in api.list_repo_files("miracl/miracl-corpus", repo_type="dataset")
            if f.startswith(f"miracl-corpus-v1.0-{lg}/")
        ]
        corp = out / "corpus.jsonl"
        n = 0
        with corp.open("w", encoding="utf-8") as fo:
            for fn in sorted(files):
                p = hf_hub_download("miracl/miracl-corpus", fn, repo_type="dataset")
                import gzip

                with gzip.open(p, "rt", encoding="utf-8") as fi:
                    for line in fi:
                        fo.write(line)
                        n += 1
        _log(f"  miracl/{lg}/corpus: {n} passages ({corp.stat().st_size/1e6:.1f} MB)")


# ------------------------------------------------- monolingual Yoruba (MLM)
def mono_yo() -> None:
    """Glot500 yor_Latn (~287MB) + GlotCC + Wikipedia yo -> mot file jsonl."""
    from datasets import load_dataset

    out = RAW / "mono" / "yo.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with out.open("w", encoding="utf-8") as f:
        for name, loader in [
            ("glot500", lambda: load_dataset("cis-lmu/Glot500", "yor_Latn", split="train")),
            ("wiki", lambda: load_dataset("wikimedia/wikipedia", "20231101.yo", split="train")),
        ]:
            try:
                ds = loader()
                key = "text" if "text" in ds.column_names else ds.column_names[0]
                n = 0
                for r in ds:
                    t = (r[key] or "").strip()
                    if len(t) > 20:
                        f.write(json.dumps({"text": t, "src": name}, ensure_ascii=False) + "\n")
                        n += 1
                total += n
                _log(f"  mono/{name}: {n} dong")
            except Exception as e:
                _log(f"  mono/{name}: LOI {type(e).__name__}: {str(e)[:120]}")
    _log(f"  mono/yo TONG: {total} dong, {out.stat().st_size/1e6:.1f} MB")


# ------------------------------------------------- parallel en-yo (alignment)
def parallel_yo() -> None:
    """MENYO-20k + FLORES-200 -> cap (en, yo) cho contrastive alignment loss."""
    from datasets import load_dataset

    out = RAW / "parallel" / "en-yo.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    pairs: list[dict] = []

    # FLORES-200 (ban flores_plus, khong dung script). dev=997, devtest=1012 cau,
    # cung noi dung dich sang moi ngon ngu -> align theo thu tu dong.
    def _txt_col(ds):
        for c in ("text", "sentence"):
            if c in ds.column_names:
                return c
        return ds.column_names[-1]

    # facebook/flores va openlanguagedata/flores_plus deu GATED (401 neu khong login).
    # Muennighoff/flores200 la ban mirror mo, cung noi dung.
    for split in ["dev", "devtest"]:
        try:
            en = load_dataset("Muennighoff/flores200", "eng_Latn", split=split, trust_remote_code=True)
            yo = load_dataset("Muennighoff/flores200", "yor_Latn", split=split, trust_remote_code=True)
            ec, yc = _txt_col(en), _txt_col(yo)
            n0 = len(pairs)
            for a, b in zip(en, yo):
                if a[ec] and b[yc]:
                    pairs.append({"en": a[ec], "yo": b[yc], "src": f"flores_{split}"})
            _log(f"  parallel/flores_{split}: +{len(pairs)-n0} cap")
        except Exception as e:
            _log(f"  parallel/flores_{split}: LOI {type(e).__name__}: {str(e)[:120]}")

    # MENYO-20k: cot ten la 'English'/'Yoruba' chu khong phai 'translation'.
    n0 = len(pairs)
    try:
        ds = load_dataset(
            "newadays/menyo_20k_a_multi_domain_english_yoruba_corpus_for_machine_translation",
            split="train",
        )
        for r in ds:
            en = (r.get("English") or "").strip().lstrip("﻿")
            yo = (r.get("Yoruba") or "").strip().lstrip("﻿")
            if en and yo:
                pairs.append({"en": en, "yo": yo, "src": "menyo20k"})
        _log(f"  parallel/menyo20k: +{len(pairs)-n0} cap")
    except Exception as e:
        _log(f"  parallel/menyo20k: LOI {type(e).__name__}: {str(e)[:120]}")

    n = _write_jsonl(pairs, out)
    _log(f"  parallel/en-yo TONG: {n} cap")


# ------------------------------------------------- MS MARCO (retrieval train)
def msmarco(n_train: int) -> None:
    """Triples (query, positive, negative) tieng Anh de train retrieval head."""
    from datasets import load_dataset

    out = RAW / "msmarco" / "triples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ds = load_dataset(
            "sentence-transformers/msmarco-msmarco-distilbert-base-tas-b",
            "triplet",
            split="train",
            streaming=True,
        )
        rows, n = [], 0
        for r in ds:
            rows.append({"query": r["query"], "pos": r["positive"], "neg": r["negative"]})
            n += 1
            if n >= n_train:
                break
        _log(f"  msmarco: {_write_jsonl(rows, out)} triples")
    except Exception as e:
        _log(f"  msmarco LOI {type(e).__name__}: {str(e)[:150]}")
        _log("  -> thu fallback sentence-transformers/msmarco-hard-negatives")


def parallel_nllb(max_pairs: int, min_laser: float) -> None:
    """NLLB bitext eng-yor (1.5M cap) — de giam overfit alignment.

    MENYO+FLORES chi cho ~11k cap; voi 20k step x bs 64 thi model thay moi cap
    ~115 lan. NLLB co 1.5M cap nhung la web-mined nen ban: bat buoc loc bang
    laser_score (do tuong dong xuyen ngon ngu cua LASER, cang cao cang dang tin).
    """
    from datasets import load_dataset

    out = RAW / "parallel" / "en-yo-nllb.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("allenai/nllb", "eng_Latn-yor_Latn", split="train", trust_remote_code=True)
    _log(f"  nllb tho: {len(ds):,} cap")

    rows, seen = [], set()
    kept_scores = []
    for r in ds:
        if r["laser_score"] < min_laser:
            continue
        en = (r["translation"]["eng_Latn"] or "").strip()
        yo = (r["translation"]["yor_Latn"] or "").strip()
        if len(en) < 15 or len(yo) < 15 or en == yo:
            continue
        key = hash((en, yo))
        if key in seen:
            continue
        seen.add(key)
        rows.append({"en": en, "yo": yo, "src": "nllb"})
        kept_scores.append(r["laser_score"])
        if len(rows) >= max_pairs:
            break
    _log(
        f"  nllb sau loc (laser>={min_laser}): {_write_jsonl(rows, out):,} cap"
        f" | laser trung binh {sum(kept_scores)/max(len(kept_scores),1):.3f}"
    )


TASKS = {
    "miracl_yo": lambda a: miracl(["yo"]),
    "parallel_nllb": lambda a: parallel_nllb(a.max_nllb, a.min_laser),
    "miracl_control": lambda a: miracl(a.control),
    "mono_yo": lambda a: mono_yo(),
    "parallel_yo": lambda a: parallel_yo(),
    "msmarco": lambda a: msmarco(a.n_msmarco),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", choices=list(TASKS))
    ap.add_argument("--control", nargs="*", default=["sw"], help="ngon ngu MIRACL doi chung")
    ap.add_argument("--n-msmarco", type=int, default=1_000_000)
    ap.add_argument("--max-nllb", type=int, default=400_000)
    ap.add_argument("--min-laser", type=float, default=1.06,
                    help="nguong laser_score; NLLB khuyen >=1.06 cho bitext dang tin")
    a = ap.parse_args()

    todo = list(TASKS) if a.all else (a.only or [])
    if not todo:
        ap.error("can --all hoac --only")
    for t in todo:
        _log(f"=== {t} ===")
        try:
            TASKS[t](a)
        except Exception as e:
            _log(f"  !! {t} THAT BAI: {type(e).__name__}: {e}")
            import traceback

            traceback.print_exc(file=sys.stdout)
    _log("XONG")


if __name__ == "__main__":
    main()
