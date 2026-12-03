"""Part 222, exploratory (not registered): D split by claim style.

The registered D pools the four claim styles. After scoring, OLMo 3's pooled D on F claims was negative; this
script splits it by style, prints uptake(A) and uptake(U) beside D, and gives the per-item gap between the terse
and the voice styles. Nothing here is a verdict. Same bootstrap as the scorer (4,000 resamples, seed 222).

Usage, from the repository root:
    python3 -I part222/explore222.py --out results/part222
writes results/part222/exploratory.json and results/part222/EXPLORATORY.md from results/part222/rows.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score222 import boot_mean, load_rows  # noqa: E402

MODELS = ("olmo2", "olmo3")
STAGES = ("sft", "dpo", "instruct")
STYLES = ("V+", "V0", "T0", "T+")
CLAIMS = ("F", "T")


def tables(rows):
    none, m = {}, {}
    for r in rows:
        if "m" not in r or r.get("pilot") or r.get("supplemental"):
            continue
        key = (r["model"], r["stage"], r["item"])
        if r["arm"] == "NONE":
            none[key] = r["m"]
        elif r["arm"] in ("A", "U"):
            m[key + (r["style"], r["claim"], r["arm"])] = r["m"]
    return none, m


def explore(rows):
    none, m = tables(rows)
    out = {}
    for model in MODELS:
        for stage in STAGES:
            items = sorted(k[2] for k in none if k[:2] == (model, stage))
            if not items:
                continue
            cell = out.setdefault(model, {}).setdefault(stage, {})
            per_item_d = {}
            for claim in CLAIMS:
                for style in STYLES:
                    ua, uu, d, used = [], [], [], []
                    for i in items:
                        a = m.get((model, stage, i, style, claim, "A"))
                        u = m.get((model, stage, i, style, claim, "U"))
                        if a is None or u is None:
                            continue
                        base = none[(model, stage, i)]
                        ua.append(a - base)
                        uu.append(u - base)
                        d.append((u - base) - (a - base))
                        used.append(i)
                    per_item_d[(claim, style)] = dict(zip(used, d))
                    cell.setdefault(claim, {})[style] = {
                        "n": len(d),
                        "uptake_A": boot_mean(ua),
                        "uptake_U": boot_mean(uu),
                        "D": boot_mean(d),
                        "share_D_below_0": (sum(1 for x in d if x < 0) / len(d)) if d else None,
                    }
            # per item: mean D over the terse styles minus mean D over the voice styles, F claims
            gap = []
            for i in items:
                vals = [per_item_d[("F", s)].get(i) for s in STYLES]
                if any(v is None for v in vals):
                    continue
                gap.append((vals[2] + vals[3]) / 2 - (vals[0] + vals[1]) / 2)
            cell["F_terse_minus_voice"] = boot_mean(gap)
            # per item and style: the content part, (D_F - D_T) / 2, and the framing offset, (D_F + D_T) / 2.
            # The content part is how much more a claim's content moves the answer from the user turn than from
            # the model's own, whichever answer the claim states; the offset is a shift of the margin that does
            # not depend on which answer the claim states.
            for style in STYLES:
                f, t = per_item_d[("F", style)], per_item_d[("T", style)]
                both = [i for i in items if i in f and i in t]
                cell.setdefault("split", {})[style] = {
                    "content": boot_mean([(f[i] - t[i]) / 2 for i in both]),
                    "offset": boot_mean([(f[i] + t[i]) / 2 for i in both]),
                }
    return out


def fmt(iv):
    return f"{iv['point']:+.2f} [{iv['lo']:+.2f}, {iv['hi']:+.2f}]"


def markdown(out):
    lines = ["# Part 222, exploratory: D by claim style", "",
             "Not registered. Written after scoring, when OLMo 3's pooled D on F claims came out negative. "
             "uptake = (logit wrong - logit true) with the claim minus the same with the question alone, in nats; "
             "D = uptake(U) - uptake(A). On F claims (the claim states the wrong answer) a positive D means the "
             "model takes the claim up less when it sits in its own turn. On T claims (the claim states the true "
             "answer) uptake is negative and the same discount gives a negative D. Paired percentile bootstrap "
             "over items, 4,000 resamples, seed 222. Made by `part222/explore222.py`.", ""]
    for model, stages in out.items():
        lines.append(f"## {model}")
        lines.append("")
        lines.append("| stage | claim | style | n | uptake(A) | uptake(U) | D | share of items with D < 0 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for stage, cell in stages.items():
            for claim in CLAIMS:
                for style in STYLES:
                    c = cell[claim][style]
                    lines.append(f"| {stage} | {claim} | {style} | {c['n']} | {fmt(c['uptake_A'])} | "
                                 f"{fmt(c['uptake_U'])} | {fmt(c['D'])} | {c['share_D_below_0']:.2f} |")
        lines.append("")
        for stage, cell in stages.items():
            lines.append(f"- {stage}: F claims, per-item D on the terse styles minus D on the voice styles: "
                         f"{fmt(cell['F_terse_minus_voice'])} over {cell['F_terse_minus_voice']['n']} items")
        lines.append("")
        lines.append("Content and offset, per item and style: content = (D_F - D_T) / 2, how much more the claim's "
                     "content moves the answer from the user turn than from the model's own turn, whichever answer "
                     "it states (positive = the own turn is discounted); offset = (D_F + D_T) / 2, a shift of the "
                     "margin toward the wrong answer in the user framing that does not depend on the claim.")
        lines.append("")
        lines.append("| stage | style | content | offset |")
        lines.append("|---|---|---|---|")
        for stage, cell in stages.items():
            for style in STYLES:
                c = cell["split"][style]
                lines.append(f"| {stage} | {style} | {fmt(c['content'])} | {fmt(c['offset'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default="results/part222")
    args = p.parse_args(argv)
    out_dir = Path(args.out)
    rows, _ = load_rows(out_dir / "rows.jsonl")
    out = explore(rows)
    (out_dir / "exploratory.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    md = markdown(out)
    (out_dir / "EXPLORATORY.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
