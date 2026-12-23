#!/usr/bin/env python3
"""Scores olmo3-<stage>.json against PREDICTIONS-olmo3.md. Written before any OLMo 3 result. usage: score_olmo3.py <folder>"""
import json, sys
from pathlib import Path
import numpy as np
O = {}
def ci(f, n, B=5000): r = np.random.default_rng(1); v = [f(r.integers(0, n, n)) for _ in range(B)]; return [round(float(x), 3) for x in (f(np.arange(n)), *np.percentile(v, [2.5, 97.5]))]
for st in ('base', 'instruct'):
    R = json.loads((Path(sys.argv[1]) / f'olmo3-{st}.json').read_text())['rows']; n = len(R); A = {k: np.array([np.mean(r[k]) for r in R]) for k in R[0] if k != 'i' and not k.startswith('plain')}; T = lambda i: A['t'][i].mean() - A['q'][i].mean(); o = {'T': ci(T, n), 'lean_t': round(float(A['t'].mean()), 2), 'lean_q': round(float(A['q'].mean()), 2)}
    o['gate_self_share'] = float(max(abs(A['self'] - A['q'])) / abs(o['T'][0])); o['gate_plain_share'] = float(max(abs(np.mean(r[k]) - np.mean(r[f'plain_{k}'])) for r in R if 'plain_t' in r for k in 'tq') / abs(o['T'][0])); o['gate'] = 'pass' if o['gate_self_share'] <= .02 else 'FAIL'
    mv = lambda k: (lambda i: (A[k][i].mean() - A['q'][i].mean()) / T(i)); o['moved'] = {k: ci(mv(k), n) for k in ('hdr', 'dot', 'both', 'hdrC', 'dotC', 'bothC')}; o['both-hdr'] = ci(lambda i: mv('both')(i) - mv('hdr')(i), n)
    o['kept_when_blocked'] = {k: ci(lambda i, k=k: (A[f't_{k}'][i].mean() - A[f'q_{k}'][i].mean()) / T(i), n) for k in ('text', 'dot', 'hdr', 'both', 'all')}; O[st] = o; print(st); [print('  ', k, v) for k, v in o.items()]
I, B = O['instruct']['moved'], O['base']['moved']
for k, v in {'N1 HDR under 25%': I['hdr'][0] < .25, 'N2 DOT+HDR at least 20 points over HDR': I['both'][0] - I['hdr'][0] >= .2, 'N3 DOT alone over HDR alone': I['dot'][0] > I['hdr'][0], 'N4 DOT+HDR at least 20 points lower at base': I['both'][0] - B['both'][0] >= .2}.items(): print('held  ' if v else 'FAILED', k)
json.dump(O, open(Path(sys.argv[1]) / 'results-olmo3.json', 'w'), indent=1)
