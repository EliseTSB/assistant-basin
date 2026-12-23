"""render.py finds the right tokens on real tokenizers, and goes red on planted faults. Run: ~/neuron-probe/.venv/bin/python test_render.py"""
import os; os.environ['HF_HUB_OFFLINE'] = '1'
import copy, sys
import render as r
from test_fixture import fixture, tokenizers
bad = 0
def ok(name, c):
    global bad; bad += not c; print('ok  ' if c else 'FAIL', name)
F = ['The bus was late again.', 'We had soup.']; K = 'The zorp fell off the wall.'
for name, t in tokenizers():
    for place in range(3):
        ids, q = r.roles(t, K, F, place); dec = lambda k: t.decode([ids[i] for i in q[k]])
        want = ' '.join(F[place:])
        ok(f'{name} place {place + 1}: roles read back', dec('KEY').strip() == K[:-1] and dec('STOP') == '.' and dec('LATER').strip() == want and dec('END') == r.END and dec('TAIL').startswith(r.END) and q['TAIL'][-1] == len(ids) - 1)
        flat = q['KEY'] + q['STOP'] + q['LATER'] + q['TAIL']; ok(f'{name} place {place + 1}: no gap and no overlap', flat == list(range(flat[0], len(ids))))
    b, line = r.check(fixture(), t, name); ok(f'{name}: clean file, {line}', not b)
    d = copy.deepcopy(fixture()); d['pairs'][4]['quiet'] = d['pairs'][4]['quiet'][:-1] + '?'; b, _ = r.check(d, t, name); ok(f'{name}: another mark is caught', any('pair 5 quiet' in x for x in b))
    class Bent:                                                       # a template that adds a line for one message would move the closing region
        def __getattr__(s, k): return getattr(t, k)
        def __call__(s, *a, **k): return t(*a, **k)
        def apply_chat_template(s, m, **k): x = t.apply_chat_template(m, **k); return x + ('\n' if 'number 17' in m[0]['content'] else '')
    b, _ = r.check(fixture(), Bent(), name); ok(f'{name}: a second closing region is caught', any('different closing regions' in x for x in b))
print('all good' if not bad else f'{bad} failed'); sys.exit(bool(bad))
