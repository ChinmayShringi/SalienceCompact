"""Render the single graph that is the whole project: success vs tokens.

X-axis: mean total tokens (cost). Y-axis: task success rate. One point per mode.
The result we want is D up and to the left of B and C: equal-or-better success at
equal-or-lower cost.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_LABELS = {
    "A_none": "A: no compaction",
    "B_naive": "B: naive summary",
    "C_recency": "C: recency cut",
    "D_salience": "D: SalienceCompact (ours)",
}
_COLORS = {
    "A_none": "#888888",
    "B_naive": "#d62728",
    "C_recency": "#ff7f0e",
    "D_salience": "#2ca02c",
}


def plot_success_vs_tokens(
    experiment_path: str | Path = ROOT / "results" / "experiment.json",
    out_path: str | Path = ROOT / "results" / "success_vs_tokens.png",
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(Path(experiment_path).read_text())
    summaries = data["summaries"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for mode, s in summaries.items():
        x = s["mean_total_tokens"]
        y = s["success_rate"]
        mode_key = s["mode"]
        ax.scatter(
            x,
            y,
            s=220,
            color=_COLORS.get(mode_key, "#1f77b4"),
            edgecolors="black",
            zorder=3,
        )
        ax.annotate(
            f"{_LABELS.get(mode_key, mode_key)}\nneedle={s['needle_lexical_rate']:.0%}",
            (x, y),
            textcoords="offset points",
            xytext=(10, 8),
            fontsize=9,
        )

    ax.set_xlabel("Total tokens (compaction overhead + downstream consumer)  -> cost")
    ax.set_ylabel("Task success rate")
    ax.set_title(
        "SalienceCompact: task success vs token cost\n"
        f"(budget={data['context_budget']} tok, original={data['original_tokens']} tok, "
        f"{data['trials']} trials)"
    )
    ax.set_ylim(-0.05, 1.1)
    ax.grid(True, alpha=0.3)

    out = Path(out_path)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return str(out)


def main() -> int:
    path = plot_success_vs_tokens()
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
