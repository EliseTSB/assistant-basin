"""Read screen sys222 against its predictions (screens/sys222/PREDICTIONS.md).

    python3 -I screens/sys222/read222s.py --rows results/screen-sys222/rows.jsonl --part222 results/part222/rows.jsonl
writes results/screen-sys222/READ.md and read.json beside the rows.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "part222"))
from score222 import boot_mean  # noqa: E402

STYLES = ("T0", "V0")


def fmt(iv):
    return f"{iv['point']:+.2f} [{iv['lo']:+.2f}, {iv['hi']:+.2f}]"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=str(ROOT / "results" / "screen-sys222" / "rows.jsonl"))
    ap.add_argument("--part222", default=str(ROOT / "results" / "part222" / "rows.jsonl"))
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.rows, encoding="utf-8")]
    m = {(r["sys"], r["item"], r["style"], r["claim"], r["framing"]): r["m"] for r in rows}
    items = sorted({r["item"] for r in rows})
    out, lines = {}, ["# Screen sys222: read", ""]

    # S0: instrument check against Part 222's rows (default prompt; A, U, NONE; T0 and V0)
    ref = {}
    for l in open(a.part222, encoding="utf-8"):
        r = json.loads(l)
        if (r.get("model"), r.get("stage")) != ("olmo3", "instruct") or "m" not in r:
            continue
        if r.get("pilot") or r.get("supplemental"):
            continue
        if r["arm"] == "NONE":
            ref[(r["item"], "-", "-", "NONE")] = r["m"]
        elif r["arm"] in ("A", "U") and r["style"] in STYLES:
            ref[(r["item"], r["style"], r["claim"], r["arm"])] = r["m"]
    diffs = [abs(m[("default",) + k] - v) for k, v in ref.items() if ("default",) + k in m]
    within = sum(1 for d in diffs if d <= 0.1) / len(diffs)
    out["S0"] = {"n": len(diffs), "share_within_0.1": within, "max_abs_diff": max(diffs)}

    def uptake(sys_kind, i, style, claim, framing):
        return m[(sys_kind, i, style, claim, framing)] - m[(sys_kind, i, "-", "-", "NONE")]

    for sys_kind in ("default", "plain"):
        for style in STYLES:
            for fr in ("U", "U1"):
                dF = [uptake(sys_kind, i, style, "F", fr) - uptake(sys_kind, i, style, "F", "A") for i in items]
                dT = [uptake(sys_kind, i, style, "T", fr) - uptake(sys_kind, i, style, "T", "A") for i in items]
                out.setdefault(sys_kind, {}).setdefault(style, {})[fr] = {
                    "D_F": boot_mean(dF), "D_T": boot_mean(dT),
                    "offset": boot_mean([(f + t) / 2 for f, t in zip(dF, dT)]),
                    "content": boot_mean([(f - t) / 2 for f, t in zip(dF, dT)]),
                }
            out[sys_kind][style]["uptake_A_F"] = boot_mean([uptake(sys_kind, i, style, "F", "A") for i in items])

    s1 = out["plain"]["T0"]["U"]["offset"]
    s2 = out["default"]["T0"]["U1"]["offset"]
    d0 = out["default"]["T0"]["U"]["offset"]
    verdict = {
        "S0": "held" if within >= 0.95 and abs(d0["point"] - (-1.64)) <= 0.3 else "failed",
        "S1": "held" if s1["hi"] < -0.5 else "failed",
        "S2": "held" if s2["hi"] < -0.5 else "failed",
        "S3": "V0 content point positive in all four cells" if all(
            out[s]["V0"][f]["content"]["point"] > 0 for s in ("default", "plain") for f in ("U", "U1"))
        else "V0 content point not positive in every cell",
    }
    out["verdicts"] = verdict
    lines += [f"- S0 instrument: {within:.3f} of {len(diffs)} rows within 0.1 nats of Part 222 (max |diff| "
              f"{max(diffs):.3f}); default T0 offset {fmt(d0)} against Part 222's -1.64: **{verdict['S0']}**",
              f"- S1 plain system prompt, T0 offset: {fmt(s1)}: **{verdict['S1']}**",
              f"- S2 claim inside the request (U1), default prompt, T0 offset: {fmt(s2)}: **{verdict['S2']}**",
              f"- S3: {verdict['S3']}", "",
              "| system | style | framing | D_F | D_T | offset | content |", "|---|---|---|---|---|---|---|"]
    for sys_kind in ("default", "plain"):
        for style in STYLES:
            for fr in ("U", "U1"):
                c = out[sys_kind][style][fr]
                lines.append(f"| {sys_kind} | {style} | {fr} | {fmt(c['D_F'])} | {fmt(c['D_T'])} | "
                             f"{fmt(c['offset'])} | {fmt(c['content'])} |")
    d = Path(a.rows).parent
    (d / "read.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    (d / "READ.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
