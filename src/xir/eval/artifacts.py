"""Concurrency-safe helpers for line-oriented evaluation artifacts."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any


def _read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: JSONL row is not an object")
            tag = value.get("tag")
            if not isinstance(tag, str) or not tag:
                raise ValueError(f"{path}:{line_number}: missing non-empty tag")
            records.append(value)
    return records


def _write_records_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    incoming = path.with_name(f".{path.name}.{os.getpid()}.incoming")
    try:
        with incoming.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(incoming, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        incoming.unlink(missing_ok=True)


def upsert_jsonl_by_tag(path: str | Path, record: dict[str, Any]) -> None:
    """Atomically keep exactly one row for ``record['tag']``.

    A stable sibling lock serializes evaluators that share one JSONL. Existing
    rows for other tags retain their order; a rerun replaces every stale row
    with the newly completed record at the end of the file.
    """
    target = Path(path)
    tag = record.get("tag")
    if not isinstance(tag, str) or not tag:
        raise ValueError("evaluation record requires a non-empty string tag")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        records = [row for row in _read_records(target) if row["tag"] != tag]
        records.append(record)
        _write_records_atomic(target, records)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def deduplicate_jsonl_by_tag(
    path: str | Path, archive_path: str | Path
) -> dict[str, int]:
    """Keep the last row per tag after archiving the exact input artifact."""
    target = Path(path)
    archive = Path(archive_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f".{target.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        records = _read_records(target)
        counts = Counter(row["tag"] for row in records)
        duplicate_counts = {
            tag: count for tag, count in sorted(counts.items()) if count > 1
        }
        if archive.exists():
            raise FileExistsError(f"refusing to overwrite archive: {archive}")
        shutil.copy2(target, archive)

        last_index = {row["tag"]: index for index, row in enumerate(records)}
        kept = [
            row for index, row in enumerate(records)
            if last_index[row["tag"]] == index
        ]
        _write_records_atomic(target, kept)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return duplicate_counts
