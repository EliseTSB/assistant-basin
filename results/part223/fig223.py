"""Figure for Part 223: share of the own-turn discount D' moved by each graft, by depth k.

Reads results/part223/scorecard.json (written by part223/score223.py) and writes fig223.png beside it.
Run from the repository root:  python results/part223/fig223.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CARD = json.loads((HERE / "scorecard.json").read_text())
KS = [0, 1, 2, 4, 6, 8, 12, 16]
REV_C, FWD_C, GREY, INK = "#c2410c", "#1d4ed8", "#6b7280", "#111827"


def share(pair, name):
    s = CARD["pairs"][pair]["models"][name]["share"]
    return None if s is None else (100 * s["point"], 100 * s["lo"], 100 * s["hi"])


def sweep(pair, prefix):
    pts = [share(pair, f"{prefix}-{k}") for k in KS]
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, pair, title in zip(axes, ["instruct", "sft"], ["Base ↔ Instruct (85 items)", "Base ↔ SFT (86 items)"]):
    for prefix, colour, label in [("REV", REV_C, "reverse: base's first k layers under the post-trained model"),
                                  ("FWD", FWD_C, "forward: post-trained first k layers under the base")]:
        y, lo, hi = sweep(pair, prefix)
        ax.fill_between(KS, lo, hi, color=colour, alpha=0.15, linewidth=0)
        ax.plot(KS, y, "-o", color=colour, ms=4, lw=1.8, label=label)
    for seed, k in [(s, k) for k in (1, 2, 4) for s in (1, 2, 3)]:
        p = share(pair, f"NOISE-REV-{k}-s{seed}")
        ax.plot([k], [p[0]], "x", color=GREY, ms=5, mew=1.2,
                label="same-size random weight change (3 seeds)" if (seed, k) == (1, 1) else None)
    p = share(pair, "MID-REV")
    ax.errorbar([4.45], [p[0]], yerr=[[p[0] - p[1]], [p[2] - p[0]]], fmt="s", color=INK, ms=5, capsize=3,
                label="reverse, four base layers from the middle (6 to 9) instead")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axhline(100, color=GREY, lw=0.8, ls=":")
    ax.axhline(50, color=GREY, lw=0.6, ls="--")
    ax.set_xticks(KS)
    ax.set_xlabel("k = early layers grafted (plus the embedding)")
    ax.set_title(title, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("share of the sweep's same-head span moved (%)")
h, l = axes[0].get_legend_handles_labels()
axes[1].legend(h, l, fontsize=7.5, loc="lower right", frameon=False)
fig.suptitle("OLMo 2 1B: grafting the embedding and first four layers moves 54 to 74% of the role-only discount D′, either way",
             fontsize=11.5)
fig.tight_layout()
fig.savefig(HERE / "fig223.png", dpi=150)
print("wrote", HERE / "fig223.png")
