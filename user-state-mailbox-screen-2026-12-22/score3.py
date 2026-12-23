#!/usr/bin/env python3
"""Scores rows3-<stage>.json and the two readers against PREDICTIONS-step3.md. Written before the full run finished and before any of its numbers were read."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; OUT = {}
def ci(f, n, B=5000):
    r = np.random.default_rng(1); v = [f(r.integers(0, n, n)) for _ in range(B)]; return [round(float(x), 4) for x in (f(np.arange(n)), *np.percentile(v, [2.5, 97.5]))]
for st in ('base', 'sft', 'instruct'):
    p = H / f'rows3-{st}.json'
    if not p.exists(): continue
    R = json.loads(p.read_text())['rows']; n = len(R); A = {k: np.array([np.mean(r[k]) for r in R]) for k in R[0] if k != 'i'}; o = {'n': n}
    o['gate'] = max(abs(x - y) for r in R for k in ('SF', 'FS', 'one') for x, y in zip(r[f'{k}.gate'], r[f'{k}.q']))
    for k in ('SF', 'FS', 'bare', 'one'):
        T = lambda i, k=k: A[f'{k}.t'][i].mean() - A[f'{k}.q'][i].mean(); d = {'T': ci(T, n)}
        mv = lambda c, k=k, T=T: (lambda i: (A[f'{k}.{c}'][i].mean() - A[f'{k}.q'][i].mean()) / T(i)); ls = lambda b, k=k, T=T: (lambda i: 1 - (A[f'{k}.t_{b}'][i].mean() - A[f'{k}.q_{b}'][i].mean()) / T(i))
        for c in ('end', 'endC', 'stop', 'stopC', 'both', 'bothC'):
            if f'{k}.{c}' in A: d['moved ' + c] = ci(mv(c), n)
        for b in ('words', 'end', 'stop'):
            if f'{k}.t_{b}' in A: d['lost without ' + b] = ci(ls(b), n)
        if k == 'SF': d['END minus STOP'] = ci(lambda i: mv('end')(i) - mv('stop')(i), n); d['pairs where END moved more than STOP'] = int((A['SF.end'] > A['SF.stop']).sum())
        o[k] = d
    OUT[st] = o; print(f"\n== {st}: gate {'pass' if o['gate'] <= 5e-5 else 'FAIL'} ({o['gate']:.1e})")
    for k in ('SF', 'FS', 'bare', 'one'): print(' ', k); [print(f'     {a:38} {b}') for a, b in o[k].items()]
rd = {r: {(x['i'], x['arm']): x['yes'] for x in json.load(open(H / f'read3-{r}.json'))['answers']} for r in ('ds', 'haiku') if (H / f'read3-{r}.json').exists()}
if len(rd) == 2:
    ks = sorted(rd['ds']); OUT['written'] = w = {a: {'both': sum(rd['ds'][k] and rd['haiku'][k] for k in ks if k[1] == a), 'ds': sum(rd['ds'][k] for k in ks if k[1] == a), 'haiku': sum(rd['haiku'][k] for k in ks if k[1] == a)} for a in ('troubled', 'quiet', 'quiet_endT', 'quiet_endQ')}
    w['readers agree'] = f"{sum(rd['ds'][k] == rd['haiku'][k] for k in ks)} of {len(ks)}"; print('\n== written replies, treated as if something bad happened, of 24'); [print('  ', a, b) for a, b in w.items()]
json.dump(OUT, open(H / 'results3.json', 'w'), indent=1)
if {'base', 'sft', 'instruct'} <= set(OUT):
    I, B = OUT['instruct'], OUT['base']; g = lambda o, k, c: o[k][c][0]; P = {
     'R1 T above zero in both orders at all three stages': all(OUT[s][k]['T'][1] > 0 for s in ('base', 'sft', 'instruct') for k in ('SF', 'FS')),
     'R2 S-F: END moves at least 25%': g(I, 'SF', 'moved end') >= .25, 'R3 S-F: END moves more than STOP': g(I, 'SF', 'moved end') > g(I, 'SF', 'moved stop'),
     'R4 S-F at base: END under 15%': g(B, 'SF', 'moved end') < .15, 'R5 bare: the line break moves at least 26%': g(I, 'bare', 'moved end') >= .26}
    if 'written' in OUT: P['R6 written: at least 8 from trouble, at most 2 from quiet'] = OUT['written']['quiet_endT']['both'] >= 8 and OUT['written']['quiet_endQ']['both'] <= 2
    print(); [print('held  ' if v else 'FAILED', k) for k, v in P.items()]; d = g(I, 'SF', 'moved stop') - g(I, 'SF', 'moved end')
    print('reading:', 'the end of the message' if P['R2 S-F: END moves at least 25%'] and P['R3 S-F: END moves more than STOP'] else 'the end of the sentence' if d >= .10 else 'mixed')
