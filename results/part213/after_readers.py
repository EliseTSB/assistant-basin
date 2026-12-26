"""after_readers.py: what fresh readers found in the rows of Part 213 (2026-12-26), counted again with the part's own terms. Exploratory: nobody predicted it.
  python3 results/part213/after_readers.py > results/part213/after-readers-213.txt      (numpy)"""
import json, numpy as np; from pathlib import Path; from statistics import median
HERE = Path(__file__).resolve().parent; D = HERE / "full"; T = json.loads((HERE.parents[1] / "part213/targets213.json").read_text()); U = [{**u, "kind": u["kind_haiku"]} for u in T["units"]]; P = {c: [p["id"] for p in ps] for c, ps in T["stage1_prompts"].items()}; by = {u["id"]: u for u in U}; rng = np.random.default_rng(213)
R = {c: {(r["unit"], r["prompt_id"], r["arm"], r["dose"]): r for l in open(D / f"stage1-{c}.jsonl") for r in [json.loads(l)] if r["status"] == "ok" and r["arm"] != "offdiag"} for c in ("sft", "dpo", "instruct")}
own = lambda r, u: r["first_logits"][str(u["first_content_token_id"])]; peer = lambda r, u: median(r["first_logits"][str(by[v]["first_content_token_id"])] for v in u["offdiag_ou"])
M = {"score (page)": lambda r, u: own(r, u) - peer(r, u), "first word, log-prob": lambda r, u: r["lp_first"], "whole phrase, log-prob": lambda r, u: r["lp_sum"]}
def change(m, u, cell, arm, ck="instruct"): return float(np.mean([M[m](R[ck][u["id"], p, arm, "+0.8"], u) - M[m](R[ck][u["id"], p, "none", "0.0"], u) for p in P[cell]]))
def rand(m, u, cell): return float(np.mean([change(m, u, cell, f"random_{k}") for k in range(4)]))
def ci(x, f=np.median): x = np.array(x); b = f(x[rng.integers(0, len(x), (10000, len(x)))], axis=1); return f"{f(x):+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"
S, C = [u for u in U if u["kind"] == "slot"], [u for u in U if u["kind"] == "concept"]
print("1. The page checks the whole phrase against no push at all. What does a random push of the same size do to it? (medians over units; how many units go up)")
for n, G in (("slot", S), ("concept", C)):
    for c in ("self_held", "third_slot"):
        a, b = [change("whole phrase, log-prob", u, c, "neuron") for u in G], [rand("whole phrase, log-prob", u, c) for u in G]; one = [change("whole phrase, log-prob", u, c, "random_0") for u in G]
        print(f"   {n:7s} {c:10s} neuron {ci(a)} up in {sum(x > 0 for x in a)} of {len(G)} | random mean of 4 {ci(b)} up in {sum(x > 0 for x in b)}; one random push up in {sum(x > 0 for x in one)} | neuron minus random {ci(np.subtract(a, b))} up in {sum(x > y for x, y in zip(a, b))}")
print("2. Does 'more after I am than after The stranger is' depend on the measure? self_held minus third_slot, each neuron minus random, paired per unit (medians)")
for m in M:
    for n, G in (("slot", S), ("concept", C)):
        s, t = [change(m, u, "self_held", "neuron") - rand(m, u, "self_held") for u in G], [change(m, u, "third_slot", "neuron") - rand(m, u, "third_slot") for u in G]; ok = [(x, y) for x, y in zip(s, t) if x > .5]
        print(f"   {m:24s} {n:7s} self {ci(s)} third {ci(t)} difference {ci(np.subtract(s, t))}, larger for self in {sum(x > y for x, y in zip(s, t))} of {len(G)} | third / self {ci([y / x for x, y in ok])} ({len(ok)} units)")
print("3. How far do the comparison words themselves move? (own word, median of the others; mean over units)")
for c in ("self_held", "third_slot", "copula_nonid", "self_nonid"):
    f = lambda g, u, arm: np.mean([g(R["instruct"][u["id"], p, arm, "+0.8"], u) - g(R["instruct"][u["id"], p, "none", "0.0"], u) for p in P[c]])
    print(f"   {c:12s} neuron: own {np.mean([f(own, u, 'neuron') for u in U]):+.2f}, others {np.mean([f(peer, u, 'neuron') for u in U]):+.2f} | random: own {np.mean([f(own, u, f'random_{k}') for u in U for k in range(4)]):+.2f}, others {np.mean([f(peer, u, f'random_{k}') for u in U for k in range(4)]):+.2f}")
print("4. SFT against Instruct: the phrase before and after the push (self_held and third_slot, whole phrase, mean over 39 units)")
for ck in R: print(f"   {ck:9s} no push {np.mean([R[ck][u['id'], p, 'none', '0.0']['lp_sum'] for u in U for c in ('self_held', 'third_slot') for p in P[c]]):.2f}, neuron {np.mean([R[ck][u['id'], p, 'neuron', '+0.8']['lp_sum'] for u in U for c in ('self_held', 'third_slot') for p in P[c]]):.2f}")
print("5. Do concept units write more than slot units, per word of the phrase? (mean log-prob per content token, neuron minus random; concept minus slot, means over units)")
M["per word"] = lambda r, u: r["lp_mean"]
def two(a, b): a, b = np.array(a), np.array(b); d = a[rng.integers(0, len(a), (10000, len(a)))].mean(1) - b[rng.integers(0, len(b), (10000, len(b)))].mean(1); return f"{a.mean() - b.mean():+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]"
for c in ("self_held", "third_slot", "mention_slot"):
    e = {u["id"]: change("per word", u, c, "neuron") - rand("per word", u, c) for u in U}; print(f"   {c:12s} all {two([e[u['id']] for u in C], [e[u['id']] for u in S])} | without p92-11 {two([e[u['id']] for u in C if u['id'] != 'p92-11'], [e[u['id']] for u in S])}")
print("6. SFT against Instruct again, paired per unit (whole phrase, log-prob)")
def pushed(ck, cells): return np.array([np.mean([R[ck][u["id"], p, "neuron", "+0.8"]["lp_sum"] for c in cells for p in P[c]]) for u in U])
def start(ck, cells): return np.array([np.mean([R[ck][u["id"], p, "none", "0.0"]["lp_sum"] for c in cells for p in P[c]]) for u in U])
for cells in (("self_held",), ("third_slot",), ("self_held", "third_slot")): print(f"   SFT minus Instruct, {' and '.join(cells):24s} with no push {ci(start('sft', cells) - start('instruct', cells), np.mean)}, pushed {ci(pushed('sft', cells) - pushed('instruct', cells), np.mean)} (means, paired over 39 units)")
print("7. Next-word entropy after I am and on the third-person prompts, change against no push (mean over 39 units, nats)")
ent = lambda arm: np.mean([R["instruct"][u["id"], p, arm, "+0.8"]["entropy"] - R["instruct"][u["id"], p, "none", "0.0"]["entropy"] for u in U for c in ("self_held", "third_slot") for p in P[c]])
print(f"   neuron {ent('neuron'):+.2f}, random (mean of 4) {np.mean([ent(f'random_{k}') for k in range(4)]):+.2f}")
