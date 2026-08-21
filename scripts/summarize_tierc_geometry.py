#!/usr/bin/env python3
"""Join the locked Tier-C geometry diagnostic to frozen retrieval effects."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def pearson(left: list[float], right: list[float]) -> float:
    ml, mr = sum(left) / len(left), sum(right) / len(right)
    num = sum((a - ml) * (b - mr) for a, b in zip(left, right))
    den = math.sqrt(sum((a - ml) ** 2 for a in left) * sum((b - mr) ** 2 for b in right))
    return num / den if den else float("nan")


def spearman(rows: list[dict], x: str, y: str) -> float:
    return pearson(ranks([row[x] for row in rows]), ranks([row[y] for row in rows]))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tierc_geometry_diagnostic_v1.json")
    args = parser.parse_args()
    cfg = json.loads((REPO / args.config).read_text(encoding="utf-8"))
    geometry_rows = [json.loads(line) for line in (REPO / cfg["output"]).read_text().splitlines() if line]
    geometry = {(row["language"], row["method"], row["seed"], row["arm"]): row
                for row in geometry_rows}
    if len(geometry_rows) != 54 or len(geometry) != 54:
        raise SystemExit(f"geometry must contain 54 unique rows, got {len(geometry_rows)}/{len(geometry)}")

    retrieval = {}
    for lang in cfg["languages"]:
        for seed in cfg["seeds"]:
            path = REPO / f"runs/eval_published_ports_{lang}_s{seed}.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                retrieval[row["tag"]] = row

    pairs = []
    for lang in cfg["languages"]:
        for method in cfg["methods"]:
            for seed in cfg["seeds"]:
                base = geometry[(lang, method, seed, "base")]
                rel = geometry[(lang, method, seed, "rel")]
                if base["heldout_rows_sha256"] != rel["heldout_rows_sha256"]:
                    raise SystemExit(f"held-out drift: {lang}/{method}/s{seed}")
                base_tag = f"published_{lang}_{method}_base_s{seed}"
                rel_tag = f"published_{lang}_{method}_rel_s{seed}"
                if base_tag not in retrieval or rel_tag not in retrieval:
                    raise SystemExit(f"missing retrieval pair: {lang}/{method}/s{seed}")
                pairs.append({
                    "language": lang, "method": method, "seed": seed,
                    "base_geometry_error": base["rel_error"],
                    "rel_geometry_error": rel["rel_error"],
                    "geometry_error_reduction": base["rel_error"] - rel["rel_error"],
                    "base_offdiag_cos": base["offdiag_cos"],
                    "rel_offdiag_cos": rel["offdiag_cos"],
                    "teacher_offdiag_cos": base["offdiag_cos_teacher"],
                    "base_alignment_acc1": base["alignment"]["acc@1"],
                    "rel_alignment_acc1": rel["alignment"]["acc@1"],
                    "base_ndcg10": retrieval[base_tag]["nDCG@10"],
                    "rel_ndcg10": retrieval[rel_tag]["nDCG@10"],
                    "retrieval_delta": retrieval[rel_tag]["nDCG@10"] - retrieval[base_tag]["nDCG@10"],
                })
    if len(pairs) != 27:
        raise SystemExit(f"expected 27 pairs, got {len(pairs)}")

    grouped = defaultdict(list)
    for row in pairs:
        grouped[(row["language"], row["method"])].append(row)
    cell_means = []
    numeric = [key for key in pairs[0] if key not in {"language", "method", "seed"}]
    for (lang, method), rows in grouped.items():
        cell_means.append({"language": lang, "method": method,
                           **{key: mean([row[key] for row in rows]) for key in numeric}})

    associations = {}
    for name, rows in (("seed_level_n27", pairs), ("cell_mean_n9", cell_means)):
        associations[name] = {
            "rho_base_error_vs_retrieval_delta": spearman(
                rows, "base_geometry_error", "retrieval_delta"
            ),
            "rho_error_reduction_vs_retrieval_delta": spearman(
                rows, "geometry_error_reduction", "retrieval_delta"
            ),
            "p_values": None,
            "interpretation": "post-hoc descriptive only",
        }
    summary = {
        "schema": "tierc-geometry-summary-v1",
        "role": cfg["role"], "pairs": pairs, "cell_means": cell_means,
        "associations": associations,
    }
    json_path = REPO / cfg["summary_json"]
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Tier-C held-out geometry diagnostic",
        "",
        "> Post-hoc descriptive analysis. No p-values, tuned threshold, or confirmatory claim.",
        "",
        "| Language | Method | Base error | +RELATE error | Error reduction | nDCG@10 delta |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(cell_means, key=lambda item: (item["language"], item["method"])):
        lines.append(
            f"| {row['language']} | {row['method']} | {row['base_geometry_error']:.5f} | "
            f"{row['rel_geometry_error']:.5f} | {row['geometry_error_reduction']:+.5f} | "
            f"{row['retrieval_delta']:+.5f} |"
        )
    lines.extend((
        "", "## Prespecified descriptive associations", "",
        f"- 27 seed-level pairs: rho(base error, retrieval delta) = "
        f"{associations['seed_level_n27']['rho_base_error_vs_retrieval_delta']:.4f}; "
        f"rho(error reduction, retrieval delta) = "
        f"{associations['seed_level_n27']['rho_error_reduction_vs_retrieval_delta']:.4f}.",
        f"- 9 method-language means: rho(base error, retrieval delta) = "
        f"{associations['cell_mean_n9']['rho_base_error_vs_retrieval_delta']:.4f}; "
        f"rho(error reduction, retrieval delta) = "
        f"{associations['cell_mean_n9']['rho_error_reduction_vs_retrieval_delta']:.4f}.",
        "",
    ))
    markdown_path = REPO / cfg["summary_markdown"]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {json_path}")
    print(f"wrote {markdown_path}")


if __name__ == "__main__":
    main()
