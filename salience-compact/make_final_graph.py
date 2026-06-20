"""Clean demo graphs from full_mistral.json (multi-hop, the key regime).
Produces two files: a single headline accuracy chart, and the evidence panel."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

data = json.load(open("full_mistral.json"))
budgets = [1000, 2000, 4000]
CAT = "1"  # multi-hop
modes = ["naive", "recency", "uniform", "salience"]
labels = {"naive": "Naive summary", "recency": "Recency cut",
          "uniform": "Uniform (control)", "salience": "SalienceCompact (ours)"}
colors = {"naive": "#9AA0A6", "recency": "#4C9BE0", "uniform": "#5BB870", "salience": "#D1495B"}

def series(metric):
    return {m: [data[str(b)][CAT][m][metric] for b in budgets] for m in modes}

def plot_panel(ax, vals, ylabel, title, skip_naive=False):
    for m in modes:
        if skip_naive and m == "naive":
            continue
        ours = m == "salience"
        ax.plot(budgets, vals[m], marker="o",
                linewidth=3.5 if ours else 2.0,
                markersize=11 if ours else 7,
                color=colors[m], label=labels[m],
                zorder=5 if ours else 3)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Context budget (tokens kept)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(budgets)
    ax.set_xlim(700, 4300)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=11, loc="upper left", frameon=False)

# ---- File 1: headline accuracy chart (single, clean) ----
f1 = series("f1")
fig, ax = plt.subplots(figsize=(9, 6))
plot_panel(ax, f1, "QA accuracy (F1) — higher is better",
           "Same LLM, fixed memory budget — only compaction differs\nMulti-hop questions (n=282)")
fig.text(0.5, 0.005,
         "Summarization plateaus; SalienceCompact keeps improving as the budget grows.\n"
         "(Answerer = Mistral-7B answerer + Claude-Haiku scorer — absolute scores are low; the gap between methods is the result.)",
         ha="center", fontsize=10, color="#666666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig("salience_final_mistral.png", dpi=150, bbox_inches="tight")
print("saved salience_final_mistral.png")

# ---- File 2: evidence retention (single, clean) ----
surv = series("survival")
fig2, ax2 = plt.subplots(figsize=(9, 6))
plot_panel(ax2, surv, "Evidence retention — higher is better",
           "Did the needed facts survive compaction?\nMulti-hop questions (n=282)", skip_naive=True)
fig2.text(0.5, 0.005,
          "Fraction of the dialogue turns each question NEEDS that survive compaction (objective, no LLM).\n"
          "SalienceCompact retains ~2x the evidence of the baselines.",
          ha="center", fontsize=10, color="#666666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig("salience_final_evidence.png", dpi=150, bbox_inches="tight")
print("saved salience_final_evidence.png")
