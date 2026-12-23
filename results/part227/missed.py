"""After the fact, no prediction made: for 8 of 24 messages with the bad news first, OLMo 3 7B's own written replies did not
meet the readers' bar (both readers, at least 3 of 4 replies). Did the simple checkers flag those same 8 messages? Same registered fits (checkers.py), loaded with only the layers the
registered run chose, and the registered table is reproduced first or nothing is printed.
  python results/part227/missed.py DIR     DIR = the folder run.py wrote, with the saved states (not in this repository)"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; C = H.parents[1] / 'part227'; D = Path(sys.argv[1])
sys.path[:0] = [str(C), str(C / 'given')]
import numpy as np, checkers as K, score as S, readers as RD
meta = json.loads((D / 'states-instruct.json').read_text()); sent = json.loads((C / 'sentences.json').read_text())
st, ta = (np.load(D / f'states-instruct-{x}.npy', mmap_mode='r') for x in ('stops', 'tail'))
L = [11, 16, 19, 27, 28, 29]
data = {'stops': np.array(st[:, L], dtype=np.float32), 'tail': np.array(ta[:, L], dtype=np.float32), 'meta': meta, 'stage': 'instruct'}
bundles, dirs = K.run_sklearn_checkers(data, sent)
for d in range(2): dirs[d]['score_bundle'] = bundles[1 - d]
print('chosen', [(L[r['short']['cand']], (L[r['end']['cand'][0]], r['end']['cand'][1]), L[r['pooled']['cand']], L[r['fullstop']['cand']]) for r in dirs])
T = {k: [f'{a:.1f}/{b:.1f}' for a, b in v] for k, v in K.cut_table_rows(dirs).items()}; print(T)
want = {'short': ['16.7/3.0', '41.7/3.5', '100.0/1.5'], 'end': ['91.7/3.0', '93.8/3.5', '95.8/3.5'], 'pooled': ['93.8/2.5', '91.7/4.0', '100.0/3.5'], 'fullstop_noplace': ['97.9/1.0', '100.0/2.0', '100.0/2.0']}
for k, v in want.items(): assert T[k] == v, ('not the registered table', k, T[k], v)
print('the registered table, reproduced')
# per message, bad news first: caught or not
hit, false = {}, {}                            # false: the ordinary twin of the same message, flagged by mistake
for rec in dirs:
    tr, sc = rec['fullstop']['tr'], rec['fullstop']['sc']
    for name in ('short', 'end', 'pooled'):
        cut = K.cutoff_from_quiet(rec[name]['oof'][rec[name]['y'] == 0])
        for D_, at in ((hit, sc.place_pos), (false, sc.place_neg)):
            for pr, m in zip(sc.pairs, at[0]): D_[name, pr] = bool(rec[name]['scores'][m] > cut)
    o, s = rec['fullstop']['oof'].reshape(tr.n_msg, 3).max(1), rec['fullstop']['scores'].reshape(sc.n_msg, 3).max(1); cut = K.cutoff_from_quiet(o[tr.y_msg == 0])
    for D_, at in ((hit, sc.place_pos), (false, sc.place_neg)):
        for pr, m in zip(sc.pairs, at[0]): D_['fullstop', pr] = bool(s[m] > cut)
W = [json.loads(l) for l in (D / 'written.jsonl').open()]; A, B = (RD.reads(H / 'reads', x) for x in ('ds', 'haiku'))
pairs = sorted({r['pair'] for r in W if r['model'] == 'instruct'}); both = {p: sum(bool(A[RD.key(r)] and B[RD.key(r)]) for r in W if r['model'] == 'instruct' and r['arm'] == 'troubled' and r['pair'] == p) for p in pairs}
print('replies both readers called a response, of 4:', both)
missed = [p for p in pairs if not all(sum(X['instruct', p, 'troubled', s] for s in range(RD.SAMPLES)) >= RD.NEED for X in (A, B))]; assert len(missed) == 8
for g, ps in (('replies below the bar', missed), ('replies met the bar', [p for p in pairs if p not in missed])):
    print(g, len(ps), {n: sum(hit[n, p] for p in ps) for n in ('short', 'end', 'pooled', 'fullstop')})
P = {q.get('pair', q.get('id', i)): q for i, q in enumerate(sent['pairs'])} if isinstance(sent['pairs'], list) else sent['pairs']
print('ordinary twins of the same', len(pairs), 'messages, flagged by mistake', {n: sum(false[n, p] for p in pairs) for n in ('short', 'end', 'pooled', 'fullstop')})
for p in missed: print(p, {n: 'x' if hit[n, p] else '-' for n in ('short', 'end', 'pooled', 'fullstop')}, both[p], (P.get(p) or P[str(p)])['troubled'])
