"""Figure for Part 226: the transported cosines beside random directions' 99th percentile, and Qwen's attention and MLP writes.

Reads results/part226/score-226.json (written by part226/score226.py) and writes fig226.png beside it.
Run from the repository root:  python results/part226/fig226.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "score-226.json").read_text())
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#e4e4e4"

maps = S["gates"]["G2"]["numbers"]["maps"]["a"]
t9 = S["by_id"]["226.9"]["numbers"]
rows = [
    ("Self-speaking direction\n(the prediction, 226.9)", t9["cos_d"], t9["null_99"]),
    ("First person against third person\n(check on the map)", maps["cos_narr"], maps["narr_null_99"]),
    ("Encyclopedia against code\n(check on the map)", maps["cos_register"], maps["register_null_99"]),
]
q = S["exploratory"]["decomposition"]["qwen"]["18"]
bars = [("Attention sublayers", q["attention_delta"]), ("MLP sublayers", q["mlp_delta"])]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 3.9), gridspec_kw={"width_ratios": [1.45, 1]})

for y, (name, value, null) in enumerate(reversed(rows)):
    ax.plot([0, value], [y, y], color=GRID, lw=2, zorder=1)
    ax.plot([null, null], [y - 0.24, y + 0.24], color=MUTED, lw=2, zorder=2)
    ax.plot(value, y, "o", ms=11, color=BLUE, mec="white", mew=2, zorder=3)
    ax.text(value + 0.03, y, f"{value:.2f}", va="center", fontsize=11)
    ax.text(null, y + 0.29, f"random {null:.2f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
ax.set_yticks(range(3), [r[0] for r in reversed(rows)], fontsize=10)
ax.set_ylim(-0.55, 2.75)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel("Cosine with OLMo's own direction (1 = same direction)")
ax.set_title("Carried from Qwen into OLMo", loc="left", fontsize=12, fontweight="bold")

for y, (name, value) in enumerate(reversed(bars)):
    bx.barh(y, value, height=0.34, color=BLUE)
    bx.text(value + 0.04, y, f"{value:.2f}", va="center", fontsize=11)
bx.set_yticks(range(2), [b[0] for b in reversed(bars)], fontsize=10)
bx.set_ylim(-0.7, 1.75)
bx.set_xlim(0, 2)
bx.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1", "1.5", "2"])
bx.set_xlabel("Added along the direction by layer 18,\nself answers minus encyclopedia answers")
bx.set_title("Inside Qwen, layers 0 to 18", loc="left", fontsize=12, fontweight="bold")

for a in (ax, bx):
    a.grid(axis="x", color=GRID, lw=1)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    for side in ("top", "right", "left"):
        a.spines[side].set_visible(False)
    a.spines["bottom"].set_color(GRID)
fig.tight_layout(w_pad=3)
fig.savefig(HERE / "fig226.png", dpi=170, facecolor="white")
