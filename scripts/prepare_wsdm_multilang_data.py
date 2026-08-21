#!/usr/bin/env python3
"""Prepare pinned matched training data and retrieval benchmarks for vi/id/th/zh.

FLORES dev contributes the same 997 human-translated pairs to every language;
OPUS-100 supplies a deterministic supplement to the Yoruba-matched 10,987
training-pair budget. FLORES devtest is held out. Monolingual text comes from a
pinned Glot500 configuration and excludes exact held-out target sentences.

Evaluation uses human-annotated MIRACL dev for Indonesian/Thai and the
human-annotated MTEB VieQuADRetrieval validation split for Vietnamese.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "runs/queue_state"
PAR_N = 10_987
MONO_N = 982_481
OPUS_SCAN = 200_000

REVISIONS = {
    "flores": "9660f10339cfc46a369a4d95fccb301a739c3fa8",
    "opus": "805090dc28bf78897da9641cdf08b61287580df9",
    "glot": "f7b3e9d11a7e974ec0d021342cd8b41fd67510c1",
    "miracl": "5be20db9509754dadad47689368639fcec739c00",
    "miracl_corpus": "d921ec7e349ce0d28daf30b2da9da5ee698bef0d",
    "viequad": "f956535e394d5f2b4334de447151e3b237ef19d1",
}

SPECS = {
    "vi": {
        "flores": "vie_Latn",
        "glot": "vie_Latn",
        "opus": "en-vi",
        "opus_target": "vi",
        "eval": "viequad",
        "target_module": "vi_NEW",
        "oracle_module": "vi_VN",
    },
    "id": {
        "flores": "ind_Latn",
        "glot": "ind_Latn",
        "opus": "en-id",
        "opus_target": "id",
        "eval": "miracl",
        "target_module": "id_NEW",
        "oracle_module": "id_ID",
    },
    "th": {
        "flores": "tha_Thai",
        "glot": "tha_Thai",
        "opus": "en-th",
        "opus_target": "th",
        "eval": "miracl",
        "target_module": "th_NEW",
        "oracle_module": "th_TH",
    },
    "zh": {
        "flores": "zho_Hans",
        "glot": "zho_Hani",
        "opus": "en-zh",
        "opus_target": "zh",
        "eval": "miracl",
        "target_module": "zh_NEW",
        "oracle_module": "zh_CN",
    },
}


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_key(en: str, target: str) -> tuple[str, str]:
    return norm(en), norm(target)


def stable_pair(row: dict) -> str:
    en, target = pair_key(row["en"], row["yo"])
    return hashlib.sha256((en + "\n" + target).encode()).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming = path.with_suffix(path.suffix + ".incoming")
    count = 0
    with incoming.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    incoming.replace(path)
    return count


def write_meta(path: Path, record: dict) -> None:
    incoming = path.with_suffix(path.suffix + ".incoming")
    incoming.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    incoming.replace(path)


def load_flores(config: str, split: str):
    kwargs = dict(
        split=split,
        revision=REVISIONS["flores"],
        trust_remote_code=True,
    )
    en = load_dataset("Muennighoff/flores200", "eng_Latn", **kwargs)
    target = load_dataset("Muennighoff/flores200", config, **kwargs)
    if len(en) != len(target):
        raise SystemExit(f"FLORES length mismatch: en={len(en)} target={len(target)}")
    rows = []
    for left, right in zip(en, target):
        e, t = left["sentence"].strip(), right["sentence"].strip()
        if e and t:
            rows.append({"en": e, "yo": t, "src": f"flores_{split}"})
    return rows


def prepare_parallel(lang: str, spec: dict) -> tuple[Path, set[str], dict]:
    output = ROOT / f"data/proc/parallel_en-{lang}_matched.jsonl"
    meta_path = output.with_suffix(".meta.json")
    train_flores = load_flores(spec["flores"], "dev")
    heldout = load_flores(spec["flores"], "devtest")
    if len(train_flores) != 997 or len(heldout) != 1012:
        raise SystemExit(
            f"unexpected FLORES counts for {lang}: {len(train_flores)}/{len(heldout)}"
        )

    heldout_keys = {pair_key(row["en"], row["yo"]) for row in heldout}
    seen = {pair_key(row["en"], row["yo"]) for row in train_flores}
    candidates = []
    stream = load_dataset(
        "Helsinki-NLP/opus-100",
        spec["opus"],
        split="train",
        streaming=True,
        trust_remote_code=True,
        revision=REVISIONS["opus"],
    )
    scanned = 0
    for raw in stream:
        scanned += 1
        tr = raw["translation"]
        en = (tr.get("en") or "").strip()
        target = (tr.get(spec["opus_target"]) or "").strip()
        key = pair_key(en, target)
        if (
            len(en) < 16
            or len(target) < 16
            or not key[0]
            or not key[1]
            or key[0] == key[1]
            or key in seen
            or key in heldout_keys
        ):
            if scanned >= OPUS_SCAN and len(candidates) >= PAR_N - len(train_flores):
                break
            continue
        seen.add(key)
        candidates.append({"en": en, "yo": target, "src": "opus100"})
        if scanned >= OPUS_SCAN:
            break
    need = PAR_N - len(train_flores)
    if len(candidates) < need:
        raise SystemExit(f"{lang}: only {len(candidates)} valid OPUS candidates; need {need}")
    supplement = sorted(candidates, key=stable_pair)[:need]
    train = sorted(train_flores, key=stable_pair) + supplement
    train_keys = {pair_key(row["en"], row["yo"]) for row in train}
    overlap = train_keys & heldout_keys
    if len(train) != PAR_N or overlap:
        raise SystemExit(f"{lang}: parallel audit failed n={len(train)} overlap={len(overlap)}")
    rows = train + sorted(heldout, key=stable_pair)
    n_rows = atomic_jsonl(output, rows)
    meta = {
        "format": "wsdm_multilang_parallel_v1",
        "language": lang,
        "target_module": spec["target_module"],
        "oracle_module": spec["oracle_module"],
        "n_train": len(train),
        "n_heldout": len(heldout),
        "n_rows": n_rows,
        "train_source_counts": {"flores_dev": len(train_flores), "opus100": len(supplement)},
        "opus_rows_scanned": scanned,
        "train_heldout_exact_pair_overlap": len(overlap),
        "revisions": {"flores": REVISIONS["flores"], "opus100": REVISIONS["opus"]},
        "sha256": file_sha(output),
    }
    write_meta(meta_path, meta)
    heldout_targets = {norm(row["yo"]) for row in heldout}
    return output, heldout_targets, meta


def prepare_mono(lang: str, spec: dict, heldout_targets: set[str]) -> tuple[Path, dict]:
    output = ROOT / f"data/proc/mono_{lang}_matched.jsonl"
    meta_path = output.with_suffix(".meta.json")
    dataset = load_dataset(
        "cis-lmu/Glot500",
        spec["glot"],
        split="train",
        revision=REVISIONS["glot"],
        trust_remote_code=True,
    )
    incoming = output.with_suffix(output.suffix + ".incoming")
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    count = 0
    scanned = 0
    with incoming.open("w", encoding="utf-8") as handle:
        for raw in dataset:
            scanned += 1
            text = (raw.get("text") or "").replace("\n", " ").strip()
            key = norm(text)
            if len(text) <= 30 or not key or key in heldout_targets or key in seen:
                continue
            seen.add(key)
            handle.write(json.dumps({"text": text, "src": "glot500"}, ensure_ascii=False) + "\n")
            count += 1
            if count == MONO_N:
                break
    if count != MONO_N:
        incoming.unlink(missing_ok=True)
        raise SystemExit(f"{lang}: only {count} clean mono rows; need {MONO_N}")
    incoming.replace(output)
    meta = {
        "format": "wsdm_multilang_mono_v1",
        "language": lang,
        "n_rows": count,
        "rows_scanned": scanned,
        "heldout_exact_text_excluded": True,
        "source": "cis-lmu/Glot500",
        "config": spec["glot"],
        "revision": REVISIONS["glot"],
        "sha256": file_sha(output),
    }
    write_meta(meta_path, meta)
    return output, meta


def prepare_miracl(lang: str) -> dict:
    root = ROOT / "data/raw/generalization" / lang
    root.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    files = api.list_repo_files("miracl/miracl-corpus", repo_type="dataset", revision=REVISIONS["miracl_corpus"])
    corpus_files = sorted(
        name for name in files if name.startswith(f"miracl-corpus-v1.0-{lang}/docs-")
    )
    if not corpus_files:
        raise SystemExit(f"no MIRACL corpus shards for {lang}")
    corpus = root / "corpus.jsonl"
    incoming = corpus.with_suffix(".jsonl.incoming")
    n_docs = 0
    with incoming.open("w", encoding="utf-8") as out:
        for name in corpus_files:
            cached = hf_hub_download(
                "miracl/miracl-corpus", name, repo_type="dataset",
                revision=REVISIONS["miracl_corpus"],
            )
            with gzip.open(cached, "rt", encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    if not row.get("docid"):
                        raise SystemExit(f"{lang}: MIRACL row missing docid")
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_docs += 1
    incoming.replace(corpus)
    base = f"miracl-v1.0-{lang}"
    remote = {
        "topics.tsv": f"{base}/topics/topics.{base}-dev.tsv",
        "qrels.tsv": f"{base}/qrels/qrels.{base}-dev.tsv",
    }
    for local_name, remote_name in remote.items():
        cached = hf_hub_download(
            "miracl/miracl", remote_name, repo_type="dataset",
            revision=REVISIONS["miracl"],
        )
        incoming_file = (root / local_name).with_suffix(Path(local_name).suffix + ".incoming")
        shutil.copyfile(cached, incoming_file)
        incoming_file.replace(root / local_name)
    return {
        "benchmark": "MIRACL-dev",
        "n_docs": n_docs,
        "corpus_sha256": file_sha(corpus),
        "topics_sha256": file_sha(root / "topics.tsv"),
        "qrels_sha256": file_sha(root / "qrels.tsv"),
        "revisions": {
            "miracl": REVISIONS["miracl"],
            "miracl_corpus": REVISIONS["miracl_corpus"],
        },
    }


def prepare_viequad() -> dict:
    lang = "vi"
    root = ROOT / "data/raw/generalization" / lang
    root.mkdir(parents=True, exist_ok=True)
    repo = "mteb/VieQuADRetrieval"
    revision = REVISIONS["viequad"]
    files = {
        "corpus": "corpus/validation-00000-of-00001.parquet",
        "queries": "queries/validation-00000-of-00001.parquet",
        "qrels": "qrels/validation-00000-of-00001.parquet",
    }
    tables = {
        key: pq.read_table(hf_hub_download(repo, name, repo_type="dataset", revision=revision))
        for key, name in files.items()
    }
    corpus_rows = (
        {"docid": str(row["_id"]), "title": row.get("title") or "", "text": row["text"]}
        for row in tables["corpus"].to_pylist()
    )
    atomic_jsonl(root / "corpus.jsonl", corpus_rows)
    topics = root / "topics.tsv"
    incoming = topics.with_suffix(".tsv.incoming")
    with incoming.open("w", encoding="utf-8") as handle:
        for row in tables["queries"].to_pylist():
            handle.write(f"{row['_id']}\t{row['text'].replace(chr(9), ' ')}\n")
    incoming.replace(topics)
    qrels = root / "qrels.tsv"
    incoming = qrels.with_suffix(".tsv.incoming")
    with incoming.open("w", encoding="utf-8") as handle:
        for row in tables["qrels"].to_pylist():
            handle.write(f"{row['query-id']}\tQ0\t{row['corpus-id']}\t{int(row['score'])}\n")
    incoming.replace(qrels)
    return {
        "benchmark": "MTEB-VieQuADRetrieval-validation",
        "n_docs": tables["corpus"].num_rows,
        "n_queries": tables["queries"].num_rows,
        "n_qrels": tables["qrels"].num_rows,
        "corpus_sha256": file_sha(root / "corpus.jsonl"),
        "topics_sha256": file_sha(topics),
        "qrels_sha256": file_sha(qrels),
        "revision": revision,
        "license": "MIT",
        "annotations": "human-annotated Vietnamese QA converted by MTEB to retrieval",
    }


def prepare_language(lang: str, force: bool) -> None:
    spec = SPECS[lang]
    meta_path = ROOT / f"data/proc/wsdm_multilang_{lang}.meta.json"
    expected = [
        ROOT / f"data/proc/parallel_en-{lang}_matched.jsonl",
        ROOT / f"data/proc/mono_{lang}_matched.jsonl",
        ROOT / "data/raw/generalization" / lang / "corpus.jsonl",
        ROOT / "data/raw/generalization" / lang / "topics.tsv",
        ROOT / "data/raw/generalization" / lang / "qrels.tsv",
    ]
    if not force and meta_path.is_file() and all(path.is_file() for path in expected):
        print(f"{lang}: skip complete preparation", flush=True)
        return
    print(f"{lang}: prepare matched parallel", flush=True)
    parallel, heldout, parallel_meta = prepare_parallel(lang, spec)
    print(f"{lang}: prepare matched mono", flush=True)
    mono, mono_meta = prepare_mono(lang, spec, heldout)
    print(f"{lang}: prepare evaluation benchmark", flush=True)
    eval_meta = prepare_viequad() if spec["eval"] == "viequad" else prepare_miracl(lang)
    record = {
        "format": "wsdm_multilang_preparation_v1",
        "language": lang,
        "spec": spec,
        "parallel": parallel_meta,
        "mono": mono_meta,
        "evaluation": eval_meta,
        "parallel_path": str(parallel.relative_to(ROOT)),
        "mono_path": str(mono.relative_to(ROOT)),
    }
    write_meta(meta_path, record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=["all", *SPECS], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    languages = list(SPECS) if args.lang == "all" else [args.lang]
    for lang in languages:
        prepare_language(lang, args.force)


if __name__ == "__main__":
    main()
