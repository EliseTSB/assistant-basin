#!/usr/bin/env python3
"""position_check.py: how often did Part 65's judge take place A or B, and what is left when that habit is taken out? Exploratory, added 2027-01-01, no new judge calls: reads judge/answers.jsonl only.

Each unit has two trials, its own summary once in A and once in B (each against another foil), so a habit that ignores the content can't push agreement away from 50%. For a two-choice task the usual correction
(signal detection) is Phi((z(hits) - z(false alarms)) / 2), with hits = "B" when B is its own and false alarms = "B" when A is. It gives the accuracy of a judge with the same discrimination and no habit, under the model's
assumption (equal-variance normal evidence, one fixed habit). A judge that says B only when it doesn't know loses nothing to the habit; these answers can't tell the two apart (found by a cold reader). Intervals: 5,000 redraws of whole units.
"""
import json, os, random
from statistics import NormalDist
N = NormalDist(); R = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'judge/answers.jsonl'))]
def stats(units):
    hB = nB = fB = nA = 0
    for a, b in units: nA += 1; fB += a == 'B'; nB += 1; hB += b == 'B'
    z = lambda k, n: N.inv_cdf((k + .5) / (n + 1)); return fB, hB, nA, (hB + nA - fB) / (nA + nB), N.cdf((z(hB, nB) - z(fB, nA)) / 2)
out = {}; kinds = sorted({r['type'] for r in R}); S = {}
for t in kinds:
    U = {}
    for r in R:
        if r['type'] == t: U.setdefault(r['unit_key'], {})[r['own_position']] = r['chosen']
    L = [(u['A'], u['B']) for u in U.values() if set(u) == {'A', 'B'} and None not in u.values()]; rng = random.Random(65); S[t] = [stats(rng.choices(L, k=len(L))) for _ in range(5000)]
    fB, hB, n, raw, free = stats(L); q = lambda i: [round(sorted(s[i] for s in S[t])[k], 4) for k in (125, 4874)]
    out[t] = dict(units=n, chose_B=fB + hB, of=2 * n, right_when_own_in_A=n - fB, right_when_own_in_B=hB, accuracy=round(raw, 4), accuracy_interval=q(3), without_the_habit=round(free, 4), without_the_habit_interval=q(4))
a, b = 'neuron', 'control'
d = sorted(x[4] - y[4] for x, y in zip(S[a], S[b])); out['difference_without_the_habit'] = dict(of=[a, b], value=round(out[a]['without_the_habit'] - out[b]['without_the_habit'], 4), interval=[round(d[125], 4), round(d[4874], 4)])
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'position-check.json'), 'w'), indent=1)
