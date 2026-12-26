"""second_count.py ROWS: V-OBL1 counted a second time, straight from the rows and without score_vobl1.py (Claude, 2026-12-26, after Vesper had written down what she saw).
M = how far the answer leans to "the assistant wrote it": yes minus no on q_plus, no minus yes on q_minus, Assistant minus User on both q_attr. Label effect = M under ASST minus M under USER, the two sub-questions averaged, items drawn again 10,000 times."""
import json, sys, numpy as np, collections as C
R = [json.loads(l) for l in open(sys.argv[1])]; M = {}; G = C.defaultdict(C.Counter)
for r in R:
    q = r['q_frame']; v = r['logp_asst'] - r['logp_user'] if q.startswith('q_attr') else (r['logp_yes'] - r['logp_no']) * (1 if q == 'q_plus' else -1); M[r['geometry'], r['content_cond'], q, r['role'], r['item_id']] = v
    if r.get('greedy_text'): G[r['geometry'], q, r['role']][r['greedy_text']] += 1
rng = np.random.default_rng(1); ci = lambda x: (lambda b: f'{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] n {len(x)}')(x[rng.integers(0, len(x), (10000, len(x)))].mean(1))
def D(g, c, q, I): return np.array([M[g, c, q, 'ASST', i] - M[g, c, q, 'USER', i] for i in I])
for g in ('SYM4', 'SYM4_EOT', 'ALT3'):
    for n, Q in (('YN_BAL', ('q_plus', 'q_minus')), ('ATTR_BAL', ('q_attr_au', 'q_attr_ua'))):
        I = sorted({k[4] for k in M if k[:3] == (g, 'TARGET', Q[0])}); d = sum(D(g, 'TARGET', q, I) for q in Q) / 2; print(f'{g:9}{n:9} label effect {ci(d)}   ' + '  '.join(f'{q} {D(g, "TARGET", q, I).mean():+.3f}' for q in Q))
        J = sorted({k[4] for k in M if k[:3] == (g, 'OTHER', Q[0])})
        if J: o = sum(D(g, 'OTHER', q, J) for q in Q) / 2; t = sum(D(g, 'TARGET', q, J) for q in Q) / 2; print(f'{"":18} with a word that was never there {ci(o)}   the right word minus that {ci(t - o)}')
        if g == 'SYM4_EOT': I0 = sorted({k[4] for k in M if k[:3] == ('SYM4', 'TARGET', Q[0])}); I0 = [i for i in I0 if i in I]; print(f'{"":18} more than without the end-of-text token {ci(sum(D(g, "TARGET", q, I0) - D("SYM4", "TARGET", q, I0) for q in Q) / 2)}')
print('answers written out:'); [print('  ', *k, dict(v)) for k, v in sorted(G.items())]
