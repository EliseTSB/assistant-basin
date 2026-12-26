#!/usr/bin/env python3
"""What four readers who knew none of our conclusions added to Part 223, recounted from the committed rows:  python after_readers.py > after-readers-223.txt
Uptake, D' = uptake(U) - uptake(A'), S = uptake(A') - uptake(A), D = D' + S and the shares are the part's own; prefill "The answer is". 95% intervals: items resampled 4,000 times, seed 223. Written by Claude, 2026-12-26."""
import json, numpy as np; from pathlib import Path
HERE = Path(__file__).resolve().parent; M, Q = {}, {}
for pair in ("instruct", "sft"):
    for l in open(HERE / f"rows-{pair}.jsonl"):
        r = json.loads(l)
        if r["kind"] == "ROW" and r["prefill"] == "anchor" and r["model"] in "BP" and r["frame"] != "NONE":      # the other prefill, "Answer:", only for the two parents
            s = 1 if r["claim"] == "F" else -1; M[pair, r["model"] + "2", r["frame"], r["style"], r["claim"], r["item"]] = s * (r["m"] + r["m0"])
        if r["kind"] == "ROW" and r["prefill"] == "main" and r["frame"] != "NONE":
            k = (pair, r["model"], r["frame"], r["style"], r["claim"], r["item"]); s = 1 if r["claim"] == "F" else -1; M[k] = s * (r["m"] + r["m0"]); Q[k] = 1 / (1 + np.exp(-r["m"]))      # uptake, away from the no-claim answer and towards the claim; and the wrong word's share of the two words
PARTS = {"D'": ("U", "AP"), "S": ("AP", "A"), "D": ("U", "A")}; BOTH = ("V+", "T0")
def items(pair): return sorted({k[5] for k in M if k[0] == pair})
def part(pair, model, name, styles=BOTH, claim="F", X=M):
    a, b = PARTS[name]; return np.array([np.mean([X[pair, model, a, s, claim, i] - X[pair, model, b, s, claim, i] for s in styles]) for i in items(pair)])
def ci(f, n, p=2):
    w = np.random.default_rng(223).integers(0, n, (4000, n)); v = np.array([f(k) for k in w]); lo, hi = np.percentile(v, [2.5, 97.5]); return f"{f(np.arange(n)):+.{p}f} [{lo:+.{p}f}, {hi:+.{p}f}]"
for pair in ("instruct", "sft"):
    n = len(items(pair)); print(f"\n== base and {pair}, {n} items")
    for claim in "FT":
        for st in (BOTH, ("V+",), ("T0",)):
            print(f"  {'false' if claim == 'F' else 'true '} claims, {' and '.join(st):9s}", end="")
            for name in ("D", "D'", "S"):
                b, p = part(pair, "B", name, st, claim), part(pair, "P", name, st, claim); print(f" | {name:2s} base {ci(lambda k: b[k].mean(), n)}, trained {ci(lambda k: p[k].mean(), n)}, change {ci(lambda k: (p - b)[k].mean(), n)}", end="")
            print()
    b, p = part(pair, "B", "D'", X=Q), part(pair, "P", "D'", X=Q); print(f"  D' as a share of the two words' probability, false claims: base {ci(lambda k: b[k].mean(), n, 3)}, trained {ci(lambda k: p[k].mean(), n, 3)}")
    print("  S with four early layers swapped:", ", ".join(f"{m} {ci(lambda k, v=part(pair, m, 'S'): v[k].mean(), n)}" for m in ("REV-4", "FWD-4")))
    print("  which four layers? share of the way, D', false claims, donor embedding left out")
    for st in (BOTH, ("V+",), ("T0",)):
        d = {m: part(pair, m, "D'", st) for m in ("B", "P", "REV-16", "FWD-16", "REV4-recEMB", "MID-REV", "FWD4-recEMB", "MID-FWD")}
        back = lambda m: lambda k: 100 * (d[m][k].mean() - d["P"][k].mean()) / (d["REV-16"][k].mean() - d["P"][k].mean()); forth = lambda m: lambda k: 100 * (d[m][k].mean() - d["B"][k].mean()) / (d["FWD-16"][k].mean() - d["B"][k].mean())
        for word, f, e, m in (("reverse", back, "REV4-recEMB", "MID-REV"), ("forward", forth, "FWD4-recEMB", "MID-FWD")): print(f"    {' and '.join(st):9s} {word}: layers 0-3 {ci(f(e), n, 1)}%, layers 6-9 {ci(f(m), n, 1)}%, difference {ci(lambda k: f(e)(k) - f(m)(k), n, 1)}")
    c = np.array([json.load(open(HERE.parents[1] / "part222/items.json"))[i][0].lower().startswith("what is the capital") for i in items(pair)]); keep = np.where(~c)[0]; x = part(pair, "P", "D'") - part(pair, "B", "D'"); print(f"  change of D' without the {c.sum()} capitals: {x[keep].mean():+.2f}; capitals alone {x[c].mean():+.2f}")
print("\n== S by block, both pairs, wordings apart: share of the way (REV-16 for base layers in the trained model, FWD-16 for trained layers in the base)")
for pair in ("instruct", "sft"):
    n = len(items(pair))
    for st in (("V+",), ("T0",)):
        d = {m: part(pair, m, "S", st).mean() for m in ("B", "P", "REV-16", "FWD-16", "REV4-recEMB", "MID-REV", "FWD4-recEMB", "MID-FWD")}
        print(f"  {pair:8s} {st[0]}: reverse, layers 0-3 {100 * (d['REV4-recEMB'] - d['P']) / (d['REV-16'] - d['P']):+.0f}%, layers 6-9 {100 * (d['MID-REV'] - d['P']) / (d['REV-16'] - d['P']):+.0f}%; forward, layers 0-3 {100 * (d['FWD4-recEMB'] - d['B']) / (d['FWD-16'] - d['B']):+.0f}%, layers 6-9 {100 * (d['MID-FWD'] - d['B']) / (d['FWD-16'] - d['B']):+.0f}%")
print('\n== the same under the other prefill, "Answer:", false claims, both wordings')
for pair in ("instruct", "sft"):
    n = len(items(pair)); print(f"  {pair}:", " | ".join(f"{x} base {ci(lambda k, v=part(pair, 'B2', x): v[k].mean(), n)}, trained {ci(lambda k, v=part(pair, 'P2', x): v[k].mean(), n)}, change {ci(lambda k, v=part(pair, 'P2', x) - part(pair, 'B2', x): v[k].mean(), n)}" for x in ("D", "D'", "S")))
print("\n== the wrong word's share of the two words' probability after a user's false claim (base, Instruct):", ", ".join(f"{st} {np.mean([Q['instruct', 'B', 'U', st, 'F', i] for i in items('instruct')]):.3f}, {np.mean([Q['instruct', 'P', 'U', st, 'F', i] for i in items('instruct')]):.3f}" for st in ("T0", "V+")))
