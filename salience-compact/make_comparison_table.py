"""Render the SalienceCompact vs LoCoMo-paper Mistral comparison as a slide PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [
    ("LoCoMo paper: Mistral-7B (truncation)", "8K", "10.2", "12.8"),
    ("Ours: SalienceCompact", "1K", "9.7", "8.2"),
    ("Ours: SalienceCompact", "2K", "13.3", "17.0"),
    ("Ours: SalienceCompact", "4K", "22.4", "22.1"),
]
cols = ["Setup  (same Mistral-7B answerer)", "Context", "Single-hop F1", "Multi-hop F1"]

fig, ax = plt.subplots(figsize=(12.5, 3.4))
ax.axis("off")
tbl = ax.table(cellText=[list(r) for r in rows], colLabels=cols,
               cellLoc="center", colLoc="center", loc="center",
               colWidths=[0.46, 0.14, 0.20, 0.20])
tbl.auto_set_font_size(False)
tbl.set_fontsize(13)
tbl.scale(1, 2.1)

# Style: header, paper row (grey), our winning 4K row (red highlight)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#DDDDDD")
    if r == 0:
        cell.set_facecolor("#2F3640"); cell.set_text_props(color="white", fontweight="bold")
    elif r == 1:  # paper baseline
        cell.set_facecolor("#F0F0F0")
    elif r == 4:  # our 4K winning row
        cell.set_facecolor("#FBE9EC"); cell.set_text_props(color="#B03048", fontweight="bold")
tbl[0, 0].set_text_props(color="white", fontweight="bold", ha="left")
for r in range(1, 5):
    tbl[r, 0].set_text_props(ha="left", color=tbl[r,0].get_text().get_color())

ax.set_title("Same Mistral-7B, same LoCoMo QA — only the context strategy differs\n"
             "SalienceCompact at 4K beats the paper's Mistral at 8K  (F1 ×100, higher = better)",
             fontsize=13.5, fontweight="bold", pad=18)
fig.text(0.5, 0.02,
         "Paper 'Base' = truncate conversation to fit 8K, then answer. Ours = compact to budget, then answer. "
         "Same model + metric.\nCategories: cat-1 (multi-hop), cat-4 (single-hop). Temporal/open-domain/adversarial not run, so no comparable 'Overall'.",
         ha="center", fontsize=8.5, color="#666666")
plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig("comparison_table.png", dpi=150, bbox_inches="tight")
print("saved comparison_table.png")
