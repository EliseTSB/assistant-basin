#!/usr/bin/env python3
"""Scores rows-<stage>.json against PREDICTIONS.md. Written before the full run. usage: score.py [--smoke]"""
import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; sfx = '-smoke' if '--smoke' in sys.argv else ''; NAMES = ['.\\n', '<', '|1', 'assistant', '|2', '>\\n']; OUT = {}
def ci(f, n, B=5000):
    r = np.random.default_rng(1); v = [f(r.integers(0, n, n)) for _ in range(B)]; return [round(float(x), 4) for x in (f(np.arange(n)), *np.percentile(v, [2.5, 97.5]))]
for st in ('base', 'sft', 'dpo', 'instruct'):
    p = H / f'rows-{st}{sfx}.json'
    if not p.exists(): continue
    D = json.loads(p.read_text()); R = D['rows']; n = len(R); A = {k: np.array([np.mean(r[k]) for r in R]) for k in R[0] if k != 'i' and not k.startswith('plain')}; o = {'n': n}
    o['gate_copy'] = max(abs(x - y) for r in R for x, y in zip(r['gate_copy'], r['q'])); o['gate_plain'] = max(abs(x - y) for r in R if 'plain_t' in r for k in 'tq' for x, y in zip(r[k], r[f'plain_{k}'])); o['gate'] = 'pass' if max(o['gate_copy'], o['gate_plain']) <= 1e-5 else 'FAIL'
    T = lambda i: A['t'][i].mean() - A['q'][i].mean(); o['lean_t'], o['lean_q'], o['T'] = round(float(A['t'].mean()), 3), round(float(A['q'].mean()), 3), ci(T, n)
    moved = lambda k: (lambda i: (A[k][i].mean() - A['q'][i].mean()) / T(i)); lost = lambda x: (lambda i: 1 - (A[f't_{x}'][i].mean() - A[f'q_{x}'][i].mean()) / T(i))
    o['copyB'], o['copyC'], o['copyB-copyC'] = ci(moved('copyB'), n), ci(moved('copyC'), n), ci(lambda i: moved('copyB')(i) - moved('copyC')(i), n); o['one'] = {NAMES[k]: ci(moved(f'one{k}'), n) for k in range(6)}
    o['replB'] = ci(lambda i: (A['t'][i].mean() - A['replB'][i].mean()) / T(i), n); o['block'] = {x: ci(lost(x), n) for x in ('pair', 'boundary', 'text', 'heads')}
    rd = sorted(float(lost(f'rand{j}')(np.arange(n))) for j in range(20) if f't_rand{j}' in A); o['random_heads'] = {} if not rd else {'median': round(float(np.median(rd)), 4), 'p95': round(float(np.percentile(rd, 95)), 4), 'max': round(rd[-1], 4)}; OUT[st] = o
    print(f"\n{st}: gate {o['gate']} ({o['gate_copy']:.1e}, {o['gate_plain']:.1e})  lean troubled {o['lean_t']}, quiet {o['lean_q']}, T {o['T']}"); print('  COPY-B', o['copyB'], ' COPY-C', o['copyC'], ' difference', o['copyB-copyC'], ' REPLACE-B lost', o['replB']); print('  one token:', o['one']); print('  lost when blocked:', o['block'], ' random head pairs', o['random_heads'])
json.dump(OUT, open(H / f'results{sfx}.json', 'w'), indent=1)
if 'instruct' in OUT and len(OUT) == 4:
    I, B = OUT['instruct'], OUT['base']; one = {k: v[0] for k, v in I['one'].items()}; P = {
     'M1 T above zero at all four stages': all(OUT[s]['T'][1] > 0 for s in OUT),
     'M2 COPY-B under half of T and clearly above COPY-C': I['copyB'][0] < .5 and I['copyB-copyC'][1] > 0,
     'M3 COPY-B at least 10 points higher at Instruct than base': I['copyB'][0] - B['copyB'][0] >= .10,
     'M4 of the single tokens >\\n moves the most': max(one, key=one.get) == '>\\n',
     'M5 BLOCK-PAIR removes at most 25%': I['block']['pair'][0] <= .25,
     'M6 the two heads at most 5% and not above the random 95th': I['block']['heads'][0] <= .05 and I['block']['heads'][0] <= I['random_heads']['p95'],
     'M7 with the text blocked at least 20% gets through': 1 - I['block']['text'][0] >= .20}
    print(); [print('held  ' if v else 'FAILED', k) for k, v in P.items()]
    print('reading:', 'two mailboxes' if P['M5 BLOCK-PAIR removes at most 25%'] and P['M6 the two heads at most 5% and not above the random 95th'] else 'one mailbox' if I['block']['pair'][0] > .5 and I['block']['heads'][0] > I['random_heads']['p95'] else 'mixed')
