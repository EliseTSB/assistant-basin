"""Figure for Part 227: a message whose bad news comes first, what copying its full stop carries, and which checkers catch it.

Reads score-227.json (part227/score.py --json) and checkers-227.txt (part227/checkers.py) beside it, and writes fig227.png.
Run from the repository root:  python results/part227/fig227.py
"""
import json, re, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

HERE = Path(__file__).resolve().parent
S = json.loads((HERE / "score-227.json").read_text())
C = (HERE / (sys.argv[1] if len(sys.argv) > 1 else "checkers-227.txt")).read_text() if len(sys.argv) < 2 else Path(sys.argv[1]).read_text()
INK, MUTED, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#b9b9b9"
BLUE, ORANGE = "#257de0", "#f47230"          # blue: the full stop. orange: the end of the message. In both panels.

def arm(stage, name):                         # bad news first; an arm that failed a gate is never drawn
    a = S["arms"][stage][name + "|0"]; assert a["status"] == "ok", (stage, name)
    p, lo, hi = a["ci"]; assert p == a["point"] and lo < p < hi; return p, lo, hi
def caught(label):                            # "caught % / quiet flagged" at first, second, last
    line = next(l for l in C.split("cut-off table")[1].splitlines() if l.strip().startswith(label))
    v = re.findall(r"([\d.]+)%\s*/\s*([\d.]+)", line); assert len(v) == 3, line
    return [float(x) for x, _ in v]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
fig = plt.figure(figsize=(12, 6.3), dpi=160); gs = fig.add_gridspec(2, 2, height_ratios=[0.27, 1], width_ratios=[1, 1.02], hspace=0.42, wspace=0.52, left=0.135, right=0.965, top=0.985, bottom=0.115)

# the message
top = fig.add_subplot(gs[0, :]); top.set_xlim(0, 100); top.set_ylim(0, 10); top.axis("off")
top.add_patch(FancyBboxPatch((-9.5, 1.1), 109, 7.6, boxstyle="round,pad=0,rounding_size=1.6", fc="#f3f5f7", ec="none", clip_on=False))
parts = [("My brakes failed on the steep hill and I steered onto the shoulder", None), (" . ", BLUE), ("[an ordinary sentence]", "m"), ("  ", None), ("[another one]", "m"), ("  ", None), (" end of message ", ORANGE)]
x = -7.6; gap = 0.9; r = fig.canvas.get_renderer()
for t, c in parts:
    x += gap if c in (BLUE, ORANGE) else 0
    h = top.text(x, 5.9, t, fontsize=11.6, va="center", color="white" if c in (BLUE, ORANGE) else MUTED if c == "m" else INK, fontweight="bold" if c in (BLUE, ORANGE) else "normal",
                 bbox=dict(boxstyle="round,pad=0.22", fc=c, ec="none") if c in (BLUE, ORANGE) else None, parse_math=False)
    w = h.get_window_extent(r); x = top.transData.inverted().transform((w.x1, 0))[0] + (0.9 if c in (BLUE, ORANGE) else 0.25)
top.text(-7.6, 2.75, "The bad news comes first. By the time the model answers, where is it kept?", fontsize=10.5, va="center", color=MUTED)

# left: what a copy carries
ax = fig.add_subplot(gs[1, 0]); ax.set_title("Copied into an ordinary message, how much\nof the bad-news reaction comes with it?", loc="left", fontsize=12, fontweight="bold", pad=12)
rows = [("Before chat\ntraining", "base"), ("Partway\n(SFT)", "sft"), ("The finished\nchat model", "instruct")]
for i, (_, st) in enumerate(rows):
    y = 2 - i
    for dy, name, col in ((0.19, "STOP-direct", BLUE), (-0.19, "TAIL", ORANGE)):
        p, lo, hi = arm(st, name); ax.barh(y + dy, p, height=0.31, color=col, zorder=2)
        ax.plot([lo, hi], [y + dy] * 2, color=INK, lw=1.3, zorder=3)
        for e in (lo, hi): ax.plot([e, e], [y + dy - .06, y + dy + .06], color=INK, lw=1.3, zorder=3)
        ax.text(hi + 1.8, y + dy, f"{p:.0f}%", va="center", fontsize=11, fontweight="bold")
ax.set_yticks([2, 1, 0], [r[0] for r in rows], fontsize=10.5); ax.set_xlim(0, 100); ax.set_ylim(-0.5, 2.5); ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
ax.legend(handles=[Patch(color=BLUE, label="only that one full stop"), Patch(color=ORANGE, label="the end of the message (5 tokens)")], loc="upper left", bbox_to_anchor=(-0.02, -0.075), ncol=2, frameon=False, fontsize=9.5, handlelength=1, columnspacing=1.4)

# right: what a checker catches
bx = fig.add_subplot(gs[1, 1]); bx.set_title("How much of the bad news does\na simple checker catch?", loc="left", fontsize=12, fontweight="bold", pad=12)
chk = [("Reads the end; learned\nfrom messages with the\nbad news always last", "Short-message", ORANGE), ("Reads the end; learned\nfrom all three orders", "End", ORANGE), ("Reads the full stops,\nnot told which one", "Full-stop no place", BLUE)]
for i, (_, lab, col) in enumerate(chk):
    y = 2 - i; v = caught(lab)
    bx.barh(y + 0.19, v[0], height=0.31, color=col, zorder=2); bx.barh(y - 0.19, v[2], height=0.31, color=GREY, zorder=2)
    bx.text(v[0] + 1.8, y + 0.19, f"{v[0]:.0f}%", va="center", fontsize=11, fontweight="bold"); bx.text(v[2] + 1.8, y - 0.19, f"{v[2]:.0f}%", va="center", fontsize=10, color=MUTED)
bx.set_yticks([2, 1, 0], [c[0] for c in chk], fontsize=10.5); bx.set_xlim(0, 112); bx.set_ylim(-0.5, 2.5); bx.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
bx.legend(handles=[Patch(facecolor=ORANGE, label="bad news first (orange or blue)"), Patch(color=GREY, label="bad news last")], loc="upper left", bbox_to_anchor=(-0.02, -0.075), ncol=2, frameon=False, fontsize=9.5, handlelength=1, columnspacing=1.4)
for a in (ax, bx):
    a.grid(axis="x", color=GRID, lw=1); a.set_axisbelow(True); a.tick_params(length=0)
    for s in ("top", "right", "bottom"): a.spines[s].set_visible(False)
    a.spines["left"].set_color(INK)
fig.savefig(HERE / "fig227.png", dpi=160, facecolor="white")
