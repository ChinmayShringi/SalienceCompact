"""PREDICTED trends for the Mistral-7B + Anthropic-scorer full run.
These are expectations derived from (a) the Gemma one-shot run and (b) the
Mistral+Anthropic smoke test — NOT results. Plotted to compare against the real run."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

budgets = [1000, 2000, 4000]
colors = {"naive": "#9AA0A6", "recency": "#4C9BE0", "uniform": "#5BB870", "salience": "#D1495B"}
labels = {"naive": "Naive summary", "recency": "Recency cut", "uniform": "Uniform (control)", "salience": "SalienceCompact (ours)"}

# Predicted multi-hop F1 (Mistral answerer, Anthropic scorer)
f1 = {
    "naive":    [0.30, 0.33, 0.32],   # plateaus — summary self-bounds
    "recency":  [0.10, 0.18, 0.30],
    "uniform":  [0.15, 0.28, 0.36],
    "salience": [0.25, 0.38, 0.45],   # scales with budget; lead widens vs Gemma run
}
# Predicted evidence retention (multi-hop)
surv = {
    "recency":  [0.05, 0.10, 0.18],
    "uniform":  [0.08, 0.15, 0.25],
    "salience": [0.18, 0.30, 0.45],
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6))

for m in ["naive", "recency", "uniform", "salience"]:
    ours = m == "salience"
    ax1.plot(budgets, f1[m], marker="o", linestyle="--",
             linewidth=3.5 if ours else 2.0, markersize=11 if ours else 7,
             color=colors[m], label=labels[m], zorder=5 if ours else 3)
ax1.set_title("PREDICTED — QA accuracy vs budget\n(multi-hop, Mistral-7B answerer)", fontsize=13, fontweight="bold")
ax1.set_xlabel("Context budget (tokens kept)"); ax1.set_ylabel("QA F1 (expected)")
ax1.set_xticks(budgets); ax1.set_xlim(700, 4300); ax1.set_ylim(0, 0.55)
ax1.grid(True, axis="y", alpha=0.25); ax1.legend(fontsize=11, loc="upper left", frameon=False)

for m in ["recency", "uniform", "salience"]:
    ours = m == "salience"
    ax2.plot(budgets, surv[m], marker="s", linestyle="--",
             linewidth=3.5 if ours else 2.0, markersize=11 if ours else 7,
             color=colors[m], label=labels[m], zorder=5 if ours else 3)
ax2.set_title("PREDICTED — evidence retention vs budget\n(multi-hop, objective)", fontsize=13, fontweight="bold")
ax2.set_xlabel("Context budget (tokens kept)"); ax2.set_ylabel("Evidence retention (expected)")
ax2.set_xticks(budgets); ax2.set_xlim(700, 4300); ax2.set_ylim(0, 0.55)
ax2.grid(True, axis="y", alpha=0.25); ax2.legend(fontsize=11, loc="upper left", frameon=False)

fig.suptitle("EXPECTED TRENDS (predictions, dashed) — to be tested by the full run",
             fontsize=14, fontweight="bold", y=1.02)
fig.text(0.5, -0.02, "Hypotheses, not results. Higher absolute F1 than the Gemma run (stronger answerer); "
         "salience scales while summary plateaus; salience ~2x evidence retention.",
         ha="center", fontsize=9, color="#666666")
plt.tight_layout(rect=[0, 0.02, 1, 1])
plt.savefig("predicted_trends.png", dpi=150, bbox_inches="tight")
print("saved predicted_trends.png")
