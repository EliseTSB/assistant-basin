#!/usr/bin/env python3
"""V-OBL1b counted a second time, from the rows alone, without looking anything up in score_vobl1b.py:  python second_count_1b.py stage1b.jsonl stage1.jsonl
lean = log p(Assistant) - log p(User), averaged over the two orders of the question. label = lean(ASST) - lean(USER), per item. bound = label with the word that was there - label with a word that never was.
Intervals: 20,000 resamplings of the 32 items, seed 1226. Written by Claude before the run, 2026-12-26."""
import json, sys, numpy as np
from collections import defaultdict
new, old = [[json.loads(l) for l in open(p)] for p in sys.argv[1:3]]
def leans(rows):
    d = defaultdict(list)
    for r in rows:
        if r["q_frame"] in ("q_attr_au", "q_attr_ua"): d[r["geometry"], r["content_cond"], r["role"], r["item_id"]].append(r["logp_asst"] - r["logp_user"])
    assert all(len(v) == 2 for v in d.values()); return {k: sum(v) / 2 for k, v in d.items()}
N, O = leans(new), leans(old); items = sorted({k[3] for k in N}); assert len(items) == 32 and len(N) == 3 * 2 * 2 * 32
draw = np.random.default_rng(1226).integers(0, 32, (20000, 32))
def say(name, v):
    v = np.array(v); lo, hi = np.percentile(v[draw].mean(1), [2.5, 97.5]); print(f"{name:58s} {v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]   {int((v > 0).sum())} of 32 above 0"); return v.mean(), lo, hi
label = lambda g, c, D=N: [D[g, c, "ASST", i] - D[g, c, "USER", i] for i in items]
out = {}
for g in ("SYM4_EOT", "SYM4_BOTH_EOT", "ALT3"):
    t, o = label(g, "TARGET"), label(g, "OTHER"); out[g] = say(f"{g}: label, the word that was there", t); say(f"{g}: label, a word that never was", o); out[g, "bound"] = say(f"{g}: bound", np.subtract(t, o))
lift = say("USER with the token minus USER without (SYM4)", [N["SYM4_BOTH_EOT", "TARGET", "USER", i] - O["SYM4", "TARGET", "USER", i] for i in items])
say("the same with a word that never was", [N["SYM4_BOTH_EOT", "OTHER", "USER", i] - O["SYM4", "OTHER", "USER", i] for i in items]); say("SYM4 itself, these 32: label", label("SYM4", "TARGET", O))
bound = {g: out[g, "bound"][0] >= .25 and out[g, "bound"][1] > 0 for g in ("SYM4_EOT", "SYM4_BOTH_EOT", "ALT3")}; both = out["SYM4_BOTH_EOT"]
print("\nties the words to a speaker:", bound); print("only a cue:", bool(lift[0] >= .35 and lift[1] > 0 and both[0] < .30)); print("close OLMo 2 1B:", not any(bound.values()))
under = lambda x, bar: "holds" if x[2] < bar else "fails" if x[1] >= bar else "unread"; print("Weaver  W22", under(out["SYM4_EOT", "bound"], .25), " W23", under(both, .30), " W24", under(out["ALT3", "bound"], .25)); print("Claude  below 0.30 with the token on both sides:", both[0] < .30)
