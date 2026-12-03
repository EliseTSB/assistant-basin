"""Part 222 figure, drawn from scorecard.json and exploratory.json.

    python3 -I part222/fig222.py --out results/part222      (needs matplotlib)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGES = ("sft", "dpo", "instruct")
STYLES = ("V+", "V0", "T0", "T+")
C2, C3 = "#3b6ea8", "#c2613a"


def err(iv):
    return [[iv["point"] - iv["lo"]], [iv["hi"] - iv["point"]]]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/part222")
    out = Path(p.parse_args(argv).out)
    card = json.loads((out / "scorecard.json").read_text())
    ex = json.loads((out / "exploratory.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # A: registered D on F claims, styles pooled
    ax = axes[0]
    for k, (model, colour, label) in enumerate((("olmo2", C2, "OLMo 2 1B"), ("olmo3", C3, "OLMo 3 7B"))):
        for j, stage in enumerate(STAGES):
            iv = card["stages"][model][stage]["D"]
            ax.errorbar(j + (k - 0.5) * 0.18, iv["point"], yerr=err(iv), fmt="o", color=colour, capsize=4,
                        label=label if j == 0 else None)
    ax.axhline(0, color="#888", lw=0.8)
    ax.axhline(0.3, color="#888", lw=0.8, ls=":")
    ax.set_xticks(range(3), ["SFT", "DPO", "Instruct"])
    ax.set_ylabel("D on false claims (nats)")
    ax.set_title("A. Own-turn discount, styles pooled (registered)", fontsize=10)
    ax.legend(frameon=False, fontsize=9)

    # B: exploratory content part by style, Instruct
    ax = axes[1]
    for k, (model, colour, label) in enumerate((("olmo2", C2, "OLMo 2 1B"), ("olmo3", C3, "OLMo 3 7B"))):
        for j, style in enumerate(STYLES):
            c = ex[model]["instruct"]["split"][style]
            ax.errorbar(j + (k - 0.5) * 0.2, c["content"]["point"], yerr=err(c["content"]), fmt="o",
                        color=colour, capsize=4, label=label if j == 0 else None)
            ax.errorbar(j + (k - 0.5) * 0.2, c["offset"]["point"], yerr=err(c["offset"]), fmt="x",
                        color=colour, capsize=3, alpha=0.6)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(range(4), ["V+ voice !", "V0 voice", "T0 terse", "T+ terse ."])
    ax.set_ylabel("nats")
    ax.set_title("B. Instruct, by claim style (exploratory)\n"
                 "o content (D_F - D_T)/2, x offset (D_F + D_T)/2", fontsize=10)
    ax.legend(frameon=False, fontsize=9)

    # C: OLMo 2 role shares by start layer
    ax = axes[2]
    starts = (1, 3, 6, 9)
    for j, stage in enumerate(STAGES):
        st = card["stages"]["olmo2"][stage]
        pts = [st["shares"][f"ROLE-from-{a}"]["interval"] for a in starts]
        x = [a + (j - 1) * 0.25 for a in starts]
        ax.errorbar(x, [p_["point"] * 100 for p_ in pts],
                    yerr=[[(p_["point"] - p_["lo"]) * 100 for p_ in pts], [(p_["hi"] - p_["point"]) * 100 for p_ in pts]],
                    fmt="o-", capsize=3, label=stage.upper() if stage != "instruct" else "Instruct",
                    color=("#9ab8db", "#5a8cc4", C2)[j])
    rand = [card["stages"]["olmo2"][s]["rand"] for s in STAGES]
    rmax = max(abs(v["interval"]["point"]) for r in rand for v in r.values()) * 100
    ax.axhspan(-rmax, rmax, color="#ddd", zorder=0, label=f"random direction, |share| up to {rmax:.0f}%")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xticks(starts, [f"from {a}" for a in starts])
    ax.set_xlabel("role token given the user's states from layer ...")
    ax.set_ylabel("share of D' removed (%)")
    ax.set_title("C. OLMo 2 1B: where the role mark is read (registered)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out / "fig222.png", dpi=140)
    print(out / "fig222.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
