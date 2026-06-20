"""Aggregate prediction JSONL into summary metrics.

Groups by (method, budget, category) and computes:
  mean_f1, exact_match_rate, mean_evidence_source_coverage,
  mean_evidence_verbatim_coverage, num_questions, empty_answer_rate

Outputs a CSV and a markdown table.

Usage:
  python eval/aggregate.py \
    --predictions results/predictions/smoke_qwen7b.jsonl \
    --out-csv results/csv/smoke_qwen7b_summary.csv \
    --out-md results/smoke_qwen7b_summary.md
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_mean(values: list[float]) -> float:
    """Mean, excluding sentinel -1.0 values (metric not applicable)."""
    valid = [v for v in values if v >= 0]
    return _mean(valid) if valid else -1.0


def aggregate(predictions_path: str, out_csv: str, out_md: str) -> None:
    rows = []
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        print("No predictions to aggregate.", file=sys.stderr)
        return

    # Group by (method, budget, category).
    groups: dict[tuple, list] = defaultdict(list)
    overall: dict[tuple, list] = defaultdict(list)  # (method, budget) -> all rows
    for r in rows:
        key = (r["method"], r["budget"], r.get("category", 0))
        groups[key].append(r)
        overall[(r["method"], r["budget"])].append(r)

    summaries = []

    def _summarize(key_method, key_budget, key_cat, group):
        n = len(group)
        return {
            "method": key_method,
            "budget": key_budget,
            "category": key_cat,
            "num_questions": n,
            "mean_f1": round(_mean([r["f1"] for r in group]), 4),
            "exact_match_rate": round(_mean([1.0 if r["exact_match"] else 0.0 for r in group]), 4),
            "mean_evidence_source_coverage": round(
                _safe_mean([r.get("evidence_source_coverage", -1.0) for r in group]), 4
            ),
            "mean_evidence_verbatim_coverage": round(
                _safe_mean([r.get("evidence_verbatim_coverage", -1.0) for r in group]), 4
            ),
            "empty_answer_rate": round(_mean([1.0 if r.get("empty_answer") else 0.0 for r in group]), 4),
        }

    for (method, budget, cat), group in sorted(groups.items()):
        summaries.append(_summarize(method, budget, cat, group))

    # Add "all" category aggregate.
    for (method, budget), group in sorted(overall.items()):
        s = _summarize(method, budget, "all", group)
        summaries.append(s)

    summaries.sort(key=lambda s: (s["method"], s["budget"], str(s["category"])))

    # Write CSV.
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "method", "budget", "category", "num_questions",
        "mean_f1", "exact_match_rate",
        "mean_evidence_source_coverage", "mean_evidence_verbatim_coverage",
        "empty_answer_rate",
    ]
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for s in summaries:
            f.write(",".join(str(s[c]) for c in cols) + "\n")

    # Write markdown.
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# LoCoMo Benchmark Results\n\n")
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join("---" for _ in cols) + " |"
        f.write(header + "\n" + sep + "\n")
        for s in summaries:
            row = "| " + " | ".join(str(s[c]) for c in cols) + " |"
            f.write(row + "\n")

    print(f"Wrote {len(summaries)} summary rows to {out_csv} and {out_md}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--out-csv", required=True)
    p.add_argument("--out-md", required=True)
    args = p.parse_args()
    aggregate(args.predictions, args.out_csv, args.out_md)
