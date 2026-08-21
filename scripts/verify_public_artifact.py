#!/usr/bin/env python3
"""Offline structural verification for the clean RELATE release."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = (
    ROOT
    / "template"
    / "realign-wsdm27"
    / "data"
    / "results_snapshot.json"
)
TABLE_DIR = ROOT / "template" / "realign-wsdm27" / "tables"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def main() -> None:
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    require(
        snapshot["schema"] == "realign-wsdm27-results-snapshot-v4",
        "unexpected snapshot schema",
    )
    require(not snapshot["pending"], "the frozen snapshot contains pending cells")

    headline = snapshot["headline"]
    require(headline["planned_seed_directions"] == 24, "expected 24 planned cells")
    require(
        headline["revalidated_seed_directions"] == 24,
        "expected 24 revalidated cells",
    )
    require(
        headline["positive_revalidated_seed_directions"] == 24,
        "expected 24 positive primary directions",
    )
    require(
        headline["pending_seed_directions"] == 0,
        "expected zero pending primary directions",
    )

    core = snapshot["core"]
    require(len(core) == 8, "expected eight language--backbone settings")
    for row in core:
        require(row["audited_seeds"] == 3, f"{row}: expected three audited seeds")
        require(row["positive_seeds"] == 3, f"{row}: expected 3/3 directions")
        require(
            len(row["seed_inference"]) == 3,
            f"{row}: expected three paired-inference records",
        )

    require(len(snapshot["heldout_ppl"]) == 8, "expected eight held-out PPL rows")
    require(
        len(snapshot["qrels_free_controls"]) == 8,
        "expected eight qrels-free control rows",
    )
    require(
        len(snapshot["recipe_compatibility"]) == 15,
        "expected fifteen compatibility rows",
    )

    expected_tables = {
        "causal_core.tex",
        "dataset_statistics.tex",
        "geometry_diagnostic.tex",
        "heldout_ppl.tex",
        "mechanism_falsification.tex",
        "qrels_free_controls.tex",
        "recipe_compatibility.tex",
        "recipe_compatibility_ciral.tex",
        "training_configuration.tex",
    }
    present_tables = {path.name for path in TABLE_DIR.glob("*.tex")}
    require(
        expected_tables <= present_tables,
        f"missing generated tables: {sorted(expected_tables - present_tables)}",
    )

    print(
        "PASS: clean artifact is complete "
        "(24/24 primary directions; 8 settings; 0 pending; "
        f"{len(snapshot['sources'])} provenance hashes)."
    )


if __name__ == "__main__":
    main()
