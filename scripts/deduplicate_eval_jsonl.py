#!/usr/bin/env python
"""Archive an evaluation JSONL and retain only its last row per tag."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xir.eval.artifacts import deduplicate_jsonl_by_tag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()

    duplicates = deduplicate_jsonl_by_tag(
        Path(args.path), Path(args.archive)
    )
    print(json.dumps({"duplicate_tags": duplicates}, sort_keys=True))


if __name__ == "__main__":
    main()
