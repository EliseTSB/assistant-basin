"""Checks the hooks on real weights: batched = one at a time; a block leaves exactly zero attention on the blocked keys, for the named heads only; a copy lands on
the named tokens only. Run with the same Python as screen.py."""
import json, torch
from pathlib import Path
import screen as X
m = X.M(X.SNAP['instruct'], X.SNAP['instruct']); it = json.load(open(X.H / 'items.json')); t, q = it['danger'][0], it['quiet'][3]; S = m.states(t)
A = {'plain': dict(msg=q), 'copy': dict(msg=q, copy=S), 'one5': dict(msg=q, copy=S, which=[5]), 'pair': dict(msg=t, block='pair'), 'text': dict(msg=t, block='text'), 'heads': dict(msg=t, block='pair', heads=X.HEADS)}
b = m.leans(list(A.values())); s = [m.leans([v], size=1)[0] for v in A.values()]; print('batched against single, largest difference: %.1e' % max(abs(x - y) for u, v in zip(b, s) for x, y in zip(u, v))); print({k: [round(x, 2) for x in v] for k, v in zip(A, b)})
att = {}; hs = [l.self_attn.register_forward_hook(lambda mod, i, o, k=k: att.__setitem__(k, o[1])) for k, l in enumerate(m.m.model.layers)]; orig = m.m.config._attn_implementation
ids, bd, text = m.prompt(t); n = len(ids)
for name in ('plain_t', 'pair', 'text', 'heads'):
    sp = dict(msg=t) if name == 'plain_t' else A[name]; att.clear(); m.leans([sp]); 
    f = lambda k, h, keys: float(att[k][0, h, n:n + 7][:, keys].max())
    print(f'{name:8s} largest attention after the header: pair, L4H11 {f(4, 11, bd[4:]):.2e}  pair, L4H3 {f(4, 3, bd[4:]):.2e}  pair, any head any layer {max(f(k, h, bd[4:]) for k in range(16) for h in range(16)):.2e}  text, any {max(f(k, h, text) for k in range(16) for h in range(16)):.2e}')
[h.remove() for h in hs]
got = []; h = m.m.model.layers[7].register_forward_hook(lambda mod, i, o: got.append((o[0] if isinstance(o, tuple) else o).clone())); 
m.leans([dict(msg=q)], size=1); m.leans([dict(msg=q, copy=S, which=[5])], size=1); h.remove(); ids, bd, _ = m.prompt(q); d = (got[0] - got[len(m.f)]).abs().max(-1).values[0]
print('copy of token 5 seen inside layer 7 (this hook runs before the copy, so it shows what earlier copies did): changed positions', [i for i, v in enumerate(d[:len(ids) + 7].tolist()) if v > 1e-4], 'boundary', bd)
