"""Generate benchmark result plots (plan.md Section 12.7).

Required outputs:
  f1_vs_budget.png
  evidence_verbatim_vs_budget.png
  evidence_source_vs_budget.png
  f1_by_category.png  (grouped bars at budget=2000)

Usage:
  python scripts/make_plots.py \
    --summary results/csv/phase1_llama70b_summary.csv \
    --out-dir results/plots
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float_or_none(val: str) -> float | None:
    try:
        v = float(val)
        return v if v >= 0 else None
    except (ValueError, TypeError):
        return None


METHOD_COLORS = {
    "recency": "#1f77b4",
    "uniform": "#ff7f0e",
    "summary": "#2ca02c",
    "salience": "#d62728",
}

METHOD_ORDER = ["recency", "uniform", "summary", "salience"]


def _methods_in_data(rows: list[dict]) -> list[str]:
    seen = {r["method"] for r in rows}
    return [m for m in METHOD_ORDER if m in seen] + sorted(seen - set(METHOD_ORDER))


def _plot_line(rows, metric, title, ylabel, out_path, highlight_method="salience"):
    import matplotlib.pyplot as plt

    all_rows = [r for r in rows if r["category"] == "all"]
    methods = _methods_in_data(all_rows)
    budgets_set = sorted({int(r["budget"]) for r in all_rows})

    fig, ax = plt.subplots(figsize=(7, 4))

    for method in methods:
        method_rows = sorted(
            [r for r in all_rows if r["method"] == method],
            key=lambda r: int(r["budget"]),
        )
        xs = [int(r["budget"]) for r in method_rows]
        ys = [_float_or_none(r[metric]) for r in method_rows]
        valid = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not valid:
            continue
        vx, vy = zip(*valid)
        lw = 2.5 if method == highlight_method else 1.5
        ls = "-" if method == highlight_method else "--"
        color = METHOD_COLORS.get(method, "gray")
        ax.plot(vx, vy, marker="o", label=method, color=color, linewidth=lw, linestyle=ls)

    ax.set_xlabel("Memory budget (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(budgets_set)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def _plot_category_bars(rows, metric, title, ylabel, out_path, budget=2000):
    import matplotlib.pyplot as plt
    import numpy as np

    cat_rows = [r for r in rows if r["category"] not in ("all", "0") and int(r["budget"]) == budget]
    methods = _methods_in_data(cat_rows)
    categories = sorted({r["category"] for r in cat_rows}, key=lambda c: int(c) if c.isdigit() else 99)

    CAT_NAMES = {"1": "multi_hop", "2": "temporal", "3": "inference", "4": "open_domain", "5": "adversarial"}

    x = np.arange(len(categories))
    width = 0.8 / max(len(methods), 1)

    fig, ax = plt.subplots(figsize=(9, 4))
    for i, method in enumerate(methods):
        vals = []
        for cat in categories:
            match = [r for r in cat_rows if r["method"] == method and r["category"] == cat]
            v = _float_or_none(match[0][metric]) if match else None
            vals.append(v if v is not None else 0.0)
        offset = (i - len(methods) / 2 + 0.5) * width
        color = METHOD_COLORS.get(method, "gray")
        ax.bar(x + offset, vals, width=width * 0.9, label=method, color=color, alpha=0.85)

    cat_labels = [CAT_NAMES.get(c, c) for c in categories]
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} (budget={budget})")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")


def make_plots(summary_csv: str, out_dir: str, bar_budget: int = 2000) -> None:
    rows = _load_csv(summary_csv)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _plot_line(
        rows, "mean_f1", "F1 vs Memory Budget", "Mean F1",
        out / "f1_vs_budget.png",
    )
    _plot_line(
        rows, "mean_evidence_verbatim_coverage",
        "Evidence Verbatim Coverage vs Budget", "Verbatim Coverage",
        out / "evidence_verbatim_vs_budget.png",
    )
    _plot_line(
        rows, "mean_evidence_source_coverage",
        "Evidence Source Coverage vs Budget", "Source Coverage",
        out / "evidence_source_vs_budget.png",
    )
    _plot_category_bars(
        rows, "mean_f1", "F1 by Category", "Mean F1",
        out / "f1_by_category.png",
        budget=bar_budget,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bar-budget", type=int, default=2000)
    args = p.parse_args()
    make_plots(args.summary, args.out_dir, args.bar_budget)
