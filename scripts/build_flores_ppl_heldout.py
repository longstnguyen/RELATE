#!/usr/bin/env python3
"""Extract a deterministic, exactly decontaminated FLORES PPL split."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--parallel", required=True)
    ap.add_argument("--mono-train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min-texts", type=int, default=1000)
    a = ap.parse_args()
    par, mono, out = Path(a.parallel), Path(a.mono_train), Path(a.out)
    train = {digest(json.loads(line)["text"]) for line in mono.open(encoding="utf-8")}
    rows, dropped, seen = [], 0, set()
    with par.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("src") != "flores_devtest":
                continue
            text = row["yo"].strip()
            key = digest(text)
            if key in train:
                dropped += 1
            elif key not in seen and text:
                seen.add(key)
                rows.append({
                    "text": text,
                    "sha256_normalized": key,
                    "src": f"flores_devtest_{a.lang}_exact_decontaminated_v2",
                })
    if dropped:
        raise SystemExit(f"{a.lang}: {dropped} FLORES-devtest train overlaps")
    if len(rows) < a.min_texts:
        raise SystemExit(f"{a.lang}: only {len(rows)} clean texts")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "protocol": f"xir_ppl_{a.lang}_flores_exact_clean_v2",
        "language": a.lang,
        "report_only": True,
        "checkpoint_or_method_selection_allowed": False,
        "normalization": "NFKC + casefold + whitespace collapse",
        "size": len(rows),
        "exact_train_overlaps": dropped,
        "inputs": {
            "parallel": str(par), "parallel_sha256": file_hash(par),
            "mono_train": str(mono), "mono_train_sha256": file_hash(mono),
        },
        "output": str(out), "output_sha256": file_hash(out),
    }
    Path(a.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
