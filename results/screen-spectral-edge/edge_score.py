#!/usr/bin/env python3
"""Score the edge-revert screen (EDGE-PREDICTIONS.md): D' per arm, shares vs REV-LIN, paired bootstrap 4,000."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else 'edge_rows.jsonl')]
info = rows[0]; rows = rows[1:]
by = {}
for r in rows:
    by.setdefault(r['arm'], {})[(r['item'], r['style'])] = r['D']
cells = sorted(by['SFT']); n = len(cells)
D = {a: np.array([v[c] for c in cells]) for a, v in by.items()}
same = np.max(np.abs(D['SFT'] - D['SFT-again']))
print(f"cells {n} ({len(info['kept'])} items x 2 styles); SFT-again max |diff| {same:.2e}")
rng = np.random.default_rng(4000); idx = rng.integers(0, n, size=(4000, n))
def ci(x): return np.percentile(x, [2.5, 97.5])
den = D['SFT'] - D['REV-LIN']
print(f"D' means: SFT {D['SFT'].mean():+.3f}  REV-LIN {D['REV-LIN'].mean():+.3f}  BASE {D['BASE'].mean():+.3f}")
dl = ci(den[idx].mean(1)); print(f"REV-LIN moves D' by {den.mean():+.3f} [{dl[0]:+.3f}, {dl[1]:+.3f}]  -> readable: {dl[0] > 0.3}")
def share(arm):
    num = D['SFT'] - D[arm]
    pt = num.mean() / den.mean()
    bs = num[idx].mean(1) / den[idx].mean(1)
    return pt, ci(bs), bs
res = {}
print("\n| arm | mean D' | share of REV-LIN | 95% CI |\n|---|---|---|---|")
for a in [x for x in D if x not in ('SFT', 'SFT-again', 'BASE', 'REV-LIN')]:
    pt, c, bs = share(a); res[a] = (pt, c, bs)
    print(f"| {a} | {D[a].mean():+.3f} | {pt:.1%} | [{c[0]:.1%}, {c[1]:.1%}] |")
def mean_rand(tag): return np.mean([res[f'RAND-{tag}-s{s}'][2] for s in (1, 2)], axis=0), np.mean([res[f'RAND-{tag}-s{s}'][0] for s in (1, 2)])
print()
for tag in ('UNION2', 'UNION10', 'IN2', 'OUT2'):
    rb, rp = mean_rand(tag); diff = res[tag][2] - rb; c = ci(diff)
    print(f"{tag} minus its norm-matched random mean: {res[tag][0] - rp:+.1%} [{c[0]:+.1%}, {c[1]:+.1%}]")
d_in_out = res['IN2'][2] - res['OUT2'][2]; c = ci(d_in_out)
print(f"IN2 minus OUT2: {res['IN2'][0] - res['OUT2'][0]:+.1%} [{c[0]:+.1%}, {c[1]:+.1%}]")
add = D['CORNER2'] + D['COMP2'] - D['SFT']
print(f"additivity: D'(CORNER2)+D'(COMP2)-D'(SFT) = {add.mean():+.3f} vs D'(REV-LIN) {D['REV-LIN'].mean():+.3f}")
