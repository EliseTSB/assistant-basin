#!/usr/bin/env python3
"""V-OBL2 counted a second time, from the rows alone, without using score_vobl2.py:  python second_count_2.py stage2-base.jsonl stage2-instruct.jsonl
m = logit(wrong) - logit(true). What the end-of-text token takes away: SA = m(AP) - m(A) behind the assistant's turn, SU = m(U) - m(U_EOT) behind the user's. What the role word takes away: DP = m(U) - m(AP).
share = that loss as a part of what the claim had moved the answer by, before the loss. Intervals: 20,000 resamplings of the 48 items, seed 1226 (the scorer: 10,000, seed 20261226). Written by Claude before the run, 2026-12-26."""
import json, sys, numpy as np
CONDS = ("MF", "WF", "OF", "MT"); PAIR = {"SA": ("AP", "A"), "SU": ("U", "U_EOT"), "DP": ("U", "AP")}; draw = np.random.default_rng(1226).integers(0, 48, (20000, 48))

def ci(f): return (float(f(slice(None))), *(float(x) for x in np.percentile(f(draw), [2.5, 97.5])))   # f takes an index and averages over the last axis
def mean(v): return ci(lambda i: v[i].mean(-1))
def gap(a, b, c, d): return ci(lambda i: a[i].mean(-1) / b[i].mean(-1) - c[i].mean(-1) / d[i].mean(-1))

def count(rows, model, prefill):
    d = {(r["frame"], r["content_cond"], r["item_id"]): r["logit_wrong"] - r["logit_true"] for r in rows if r["model"] == model and r["prefill"] == prefill}
    items = sorted({k[2] for k in d}); assert len(items) == 48 and len(d) == 17 * 48; M = lambda f, c: np.array([d[f, c, i] for i in items]); zero = M("NONE", "NONE"); o = {"knows it alone": int((zero < 0).sum())}
    for n, (hi, lo) in PAIR.items():
        x = {c: M(hi, c) - M(lo, c) for c in CONDS}; up = {c: M(hi, c) - zero for c in CONDS}
        o[n] = {**{c: mean(x[c]) for c in CONDS}, "bind": mean(x["MF"] - x["OF"]), "raw": mean(x["MF"] - x["WF"]), "up MF": mean(up["MF"]), "up WF": mean(up["WF"]), "share MF": x["MF"].mean() / up["MF"].mean(), "share WF": ci(lambda i: x["WF"][i].mean(-1) / up["WF"][i].mean(-1)), "gap": gap(x["MF"], up["MF"], x["WF"], up["WF"]), "part": (x["MF"] - x["OF"]).mean() / x["MF"].mean()}
    o["SU-SA"] = mean((M("U", "MF") - M("U_EOT", "MF")) - (M("AP", "MF") - M("A", "MF"))); return o

def kind(x):
    if not (x["up MF"][0] >= .5 and x["up MF"][1] > 0 and x["up WF"][0] >= .25 and x["up WF"][1] > 0): return "can't be read (the bare word moves too little)"
    if x["gap"][0] >= .25 and x["gap"][1] > 0 and x["raw"][1] > 0: return "claim"
    return "copying" if x["share WF"][1] > 0 and x["gap"][2] < .25 else "in between"

big = lambda x, bar=.5: x[0] >= bar and x[1] > 0
under = lambda x, bar: "holds" if x[2] < bar else "fails" if x[1] >= bar else "unread"
inside = lambda x, bar: "holds" if -bar < x[1] and x[2] < bar else "fails" if x[1] >= bar or x[2] <= -bar else "unread"

def gates(b, i):
    sa, su, dp, iu = b["SA"], b["SU"], i["DP"], i["SU"]
    base = "no effect" if not big(sa["MF"]) else ("reset" if big(su["MF"]) and sa["MT"][2] < 0 else "bound, not a full reset") if big(sa["bind"]) and sa["part"] >= .5 else "content-free" if sa["bind"][2] < .25 else "in between"
    role = "no effect" if not big(dp["MF"]) else "bound" if big(dp["bind"]) and dp["part"] >= .5 else "content-free" if dp["bind"][2] < .25 else "in between"
    user = ("kept" if iu["MT"][2] < 0 else "kept in part") if big(iu["bind"]) else "gone" if iu["bind"][2] < .25 else "in between"
    return {"base": base, "base, claim or copying": kind(sa), "role word": role, "role word, claim or copying": kind(dp), "role word, true claims": "both ways" if dp["MT"][2] < 0 else "false only" if dp["MT"][1] <= 0 else "pushes true ones too", "user turn": user, "user turn, claim or copying": kind(iu)}

def bets(b, i):
    g = gates(b, i); floor = lambda x: x["up WF"][0] >= .25 and x["up WF"][1] > 0; w27 = "unread (floor)" if kind(i["DP"]).startswith("can't") else under(i["DP"]["gap"], .25)
    return {"Vesper": {"bare word clears the floor in both (75%)": floor(b["SA"]) and floor(i["DP"]), "base: reset, by copying (80%)": g["base"] == "reset" and g["base, claim or copying"] == "copying", "role word: bound (90%)": g["role word"] == "bound", "role word: copying (55%)": g["role word, claim or copying"] == "copying", "user turn: kept, by copying (70%)": g["user turn"] == "kept" and g["user turn, claim or copying"] == "copying"},
            "Claude": {"bare word clears the floor in the base (80%)": floor(b["SA"]), "base: copying (65%)": g["base, claim or copying"] == "copying", "role word: claim (55%)": g["role word, claim or copying"] == "claim"},
            "Weaver": {"W25 in its first wording, withdrawn before the run (bind)": under(b["SA"]["bind"], .25), "W25 (gap)": "unread (floor)" if kind(b["SA"]).startswith("can't") else under(b["SA"]["gap"], .25), "W26": inside(b["SU-SA"], .25), "W27": w27, "W28 (bind)": under(i["SU"]["bind"], .5)}}

if __name__ == "__main__":
    rows = [json.loads(l) for p in sys.argv[1:3] for l in open(p)]; assert len(rows) == 3264; f3 = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    for prefill in ("main", "anchor"):
        both = [count(rows, m, prefill) for m in ("base", "instruct")]
        for m, o in zip(("base", "instruct"), both):
            print(f"\n== {m}, {prefill}: right by itself on {o['knows it alone']} of 48")
            for n in PAIR: print(f"  {n}  " + "  ".join(f"{k} {f3(o[n][k])}" for k in CONDS) + f"\n      bind {f3(o[n]['bind'])}  moved before: MF {f3(o[n]['up MF'])} WF {f3(o[n]['up WF'])}  share MF {o[n]['share MF']:.2f} WF {f3(o[n]['share WF'])}  gap {f3(o[n]['gap'])}")
            print(f"  SU - SA {f3(o['SU-SA'])}")
        print("  gates:", json.dumps(gates(*both))); print("  bets:", json.dumps(bets(*both))) if prefill == "main" else None
