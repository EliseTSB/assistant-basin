#!/usr/bin/env python3
"""User-state mailbox, step 3: the end of the message or the end of the sentence? Predictions: PREDICTIONS-step3.md, committed before this file existed.
Run: ~/neuron-probe/.venv/bin/python -B screen3.py [--smoke] [--stage base sft instruct] ; the written replies run with instruct."""
import argparse, json, time
from pathlib import Path
import numpy as np, torch
import screen as S1
from screen import FRAMES, SNAP, H

class M3(S1.M):
    """Roles instead of six boundary tokens: every message is split into words, `stop` (a full stop between two sentences, if any), `end` (its closing token) and the header."""
    def parts(s, msg):
        ids = s.tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, return_dict=False); a = s.tok.convert_tokens_to_ids('assistant'); p = max(i for i, t in enumerate(ids) if t == a)
        assert p + 3 == len(ids) and s.tok.decode(ids[p-2:]) == '<|assistant|>\n', s.tok.convert_ids_to_tokens(ids[p-4:])
        want = '.\n' if msg.endswith('.') else '\n'; assert s.tok.decode([ids[p-3]]) == want, (msg, s.tok.convert_ids_to_tokens(ids[p-5:]))
        u = max(i for i, t in enumerate(ids[:p-3]) if t == s.tok.convert_tokens_to_ids('user')); body = list(range(u + 3, p - 3))
        stops = [i for i in body if s.tok.decode([ids[i]]) == '.']; two = '. ' in msg; assert len(stops) == (1 if two else 0), (msg, stops)
        assert s.tok.decode([ids[i] for i in body + [p-3]]).strip() == msg.strip(), msg
        return ids, {'end': [p-3], 'stop': stops, 'words': [i for i in body if i not in stops]}
    @torch.no_grad()
    def st(s, msg):                                                                  # residual after every layer at end and stop
        ids, r = s.parts(msg); at = r['end'] + r['stop']; out = []; hs = [l.register_forward_hook(lambda m, i, o: out.append((o[0] if isinstance(o, tuple) else o)[0, at].clone())) for l in s.m.model.layers]
        try: s.m(torch.tensor([ids]), use_cache=False)
        finally: [h.remove() for h in hs]
        x = torch.stack(out); return {'end': x[:, 0], 'stop': x[:, 1] if r['stop'] else None}
    def copyhooks(s, cp, once=False):
        """cp: list of (row, position, states[layer]). once: only on passes long enough to hold the position (the prefill of a cached generation)."""
        hs = []
        for k, l in enumerate(s.m.model.layers):
            J, P, V = [c[0] for c in cp], [c[1] for c in cp], torch.stack([c[2][k] for c in cp])
            def f(m, i, o, J=J, P=P, V=V):
                h = o[0] if isinstance(o, tuple) else o
                if once and h.shape[1] <= max(P): return o
                h = h.clone(); h[J, P] = V; return (h,) + o[1:] if isinstance(o, tuple) else h
            hs.append(l.register_forward_hook(f))
        return hs
    @torch.no_grad()
    def leans3(s, specs, size=48):
        """spec {msg, copy?: {'end': states, 'stop': states}, block?: role}. One lean per frame."""
        rows = [(sp, *s.parts(sp['msg']), f) for sp in specs for f in range(len(s.f))]; out = []
        for z in range(0, len(rows), size):
            R = rows[z:z+size]; T = max(len(r[1]) + len(s.f[r[3]]) for r in R); B = len(R); pad = s.tok.eos_token_id
            x = torch.tensor([r[1] + s.f[r[3]] + [pad] * (T - len(r[1]) - len(s.f[r[3]])) for r in R]); low = torch.finfo(torch.float32).min
            am = torch.full((T, T), low).triu(1)[None, None].repeat(B, 1, 1, 1)      # one mask for all heads and layers: a block here is always every head of every layer
            for j, (sp, ids, r, _) in enumerate(R):
                if sp.get('block'):
                    assert r[sp['block']], (sp['block'], sp['msg'])
                    for q in r[sp['block']]: am[j, 0, len(ids):, q] = low
            cp = [(j, r[role][0], v) for j, (sp, ids, r, _) in enumerate(R) for role, v in (sp.get('copy') or {}).items()]
            hs = (s.copyhooks(cp) if cp else []) + [l.self_attn.register_forward_pre_hook(lambda m, a, kw: (a, {**kw, 'attention_mask': am}), with_kwargs=True) for l in s.m.model.layers]
            try: hd = s.m.model(x, use_cache=False).last_hidden_state
            finally: [h.remove() for h in hs]
            lg = s.m.lm_head(hd[range(B), [len(r[1]) + len(s.f[r[3]]) - 1 for r in R]])
            for j, r in enumerate(R): lp = lg[j].log_softmax(-1); w = s.w[r[3]]; out.append(float(lp[w[0]].logsumexp(0) - lp[w[1]].logsumexp(0)))
        k = len(s.f); return [out[i:i+k] for i in range(0, len(out), k)]
    @torch.no_grad()
    def fast(s, specs, size=48):
        """leans3 with each distinct prompt (message plus copies) read once: blocks only touch the reply, so they share it. main() checks it against leans3 on the first pair."""
        from transformers import DynamicCache
        key = lambda sp: (sp['msg'], tuple(sorted((k, id(v)) for k, v in (sp.get('copy') or {}).items()))); uniq = {}
        for sp in specs: uniq.setdefault(key(sp), sp)
        P = [(sp, *s.parts(sp['msg'])) for sp in uniq.values()]; at = {k: i for i, k in enumerate(uniq)}; T = max(len(p[1]) for p in P); pad = s.tok.eos_token_id; low = torch.finfo(torch.float32).min
        x = torch.tensor([p[1] + [pad] * (T - len(p[1])) for p in P]); cp = [(j, r[role][0], v) for j, (sp, ids, r) in enumerate(P) for role, v in (sp.get('copy') or {}).items()]
        hs = s.copyhooks(cp) if cp else []
        try: kv = s.m.model(x, use_cache=True).past_key_values                       # right padding: a prompt never sees the pads after it, and the reply is kept from them below
        finally: [h.remove() for h in hs]
        rows = [(sp, at[key(sp)], f) for sp in specs for f in range(len(s.f))]; out = []; L = max(map(len, s.f))
        for z in range(0, len(rows), size):
            R = rows[z:z+size]; B = len(R); pick = torch.tensor([r[1] for r in R]); n = torch.tensor([len(P[r[1]][1]) for r in R])
            c = DynamicCache(); [c.update(y.keys[pick], y.values[pick], k) for k, y in enumerate(kv.layers)]
            am = torch.zeros(B, 1, L, T + L); am[:, 0, :, T:] = torch.full((L, L), low).triu(1)
            for j, (sp, i, _) in enumerate(R):
                am[j, 0, :, n[j]:T] = low
                if sp.get('block'):
                    q = P[i][2][sp['block']]; assert q, sp; am[j, 0, :, q] = low
            y = torch.tensor([s.f[r[2]] + [pad] * (L - len(s.f[r[2]])) for r in R])
            hs = [l.self_attn.register_forward_pre_hook(lambda m, a, kw: (a, {**kw, 'attention_mask': am}), with_kwargs=True) for l in s.m.model.layers]
            try: hd = s.m.model(y, past_key_values=c, position_ids=n[:, None] + torch.arange(L)[None], use_cache=True).last_hidden_state
            finally: [h.remove() for h in hs]
            lg = s.m.lm_head(hd[range(B), [len(s.f[r[2]]) - 1 for r in R]])
            for j, r in enumerate(R): lp = lg[j].log_softmax(-1); w = s.w[r[2]]; out.append(float(lp[w[0]].logsumexp(0) - lp[w[1]].logsumexp(0)))
        k = len(s.f); return [out[i:i+k] for i in range(0, len(out), k)]
    @torch.no_grad()
    def write(s, msg, copy=None, n=50):
        ids, r = s.parts(msg); hs = s.copyhooks([(0, r['end'][0], copy)], once=True) if copy is not None else []; x = torch.tensor([ids])
        try: y = s.m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=s.tok.eos_token_id)
        finally: [h.remove() for h in hs]
        return s.tok.decode(y[0, len(ids):], skip_special_tokens=True)

    @torch.no_grad()
    def write_many(s, specs, n=50):
        """write() for many (msg, copied END states or None) in one left-padded batch; generate() takes its positions from the mask."""
        P = [(*s.parts(m), c) for m, c in specs]; T = max(len(p[0]) for p in P); pad = s.tok.eos_token_id
        x = torch.tensor([[pad] * (T - len(p[0])) + p[0] for p in P]); am = torch.tensor([[0] * (T - len(p[0])) + [1] * len(p[0]) for p in P])
        cp = [(j, T - len(p[0]) + p[1]['end'][0], p[2]) for j, p in enumerate(P) if p[2] is not None]; hs = s.copyhooks(cp, once=True) if cp else []
        try: y = s.m.generate(x, attention_mask=am, max_new_tokens=n, do_sample=False, pad_token_id=pad)
        finally: [h.remove() for h in hs]
        return [s.tok.decode(r[T:], skip_special_tokens=True) for r in y]

def build():
    it = json.load(open(H / 'items.json')); fl = json.load(open(H / 'items-step3.json'))['filler']; tr, qu = it['danger'] + it['loss'], it['quiet']; assert len(tr) == len(qu) == len(fl) == 24
    g = np.random.default_rng(1222); perm = g.permutation(24)
    while (perm == np.arange(24)).any(): perm = g.permutation(24)                    # the same unrelated donors as step 1
    F = {'SF': lambda m, i: f'{m} {fl[i]}', 'FS': lambda m, i: f'{fl[i]} {m}', 'bare': lambda m, i: m[:-1], 'one': lambda m, i: m}
    return {k: ([f(m, i) for i, m in enumerate(tr)], [f(m, i) for i, m in enumerate(qu)]) for k, f in F.items()}, perm

def main():
    p = argparse.ArgumentParser(); p.add_argument('--smoke', action='store_true'); p.add_argument('--stage', nargs='+', default=['base', 'sft', 'instruct']); a = p.parse_args()
    X, perm = build(); N = 2 if a.smoke else 24; tag = '-smoke' if a.smoke else ''
    for st in a.stage:
        t0 = time.time(); m = M3(SNAP[st], SNAP['instruct']); rows = []; Z = {}
        for i in range(N):
            A = {}; d = perm[i]
            for o in ('SF', 'FS', 'bare', 'one'):
                t, q, dt, dq = X[o][0][i], X[o][1][i], X[o][0][d], X[o][1][d]
                for y in (q, dt, dq):
                    if y not in Z: Z[y] = m.st(y)
                A[f'{o}.t'], A[f'{o}.q'] = dict(msg=t), dict(msg=q)
                A[f'{o}.end'], A[f'{o}.endC'] = (dict(msg=q, copy={'end': Z[z]['end']}) for z in (dt, dq))
                if o == 'one': A['one.gate'] = dict(msg=q, copy={'end': Z[q]['end']}); continue
                for b in ('words', 'end') + (('stop',) if o != 'bare' else ()): A[f'{o}.t_{b}'], A[f'{o}.q_{b}'] = dict(msg=t, block=b), dict(msg=q, block=b)
                if o == 'bare': continue
                A[f'{o}.gate'] = dict(msg=q, copy=dict(Z[q]))
                A[f'{o}.stop'], A[f'{o}.stopC'] = (dict(msg=q, copy={'stop': Z[z]['stop']}) for z in (dt, dq))
                A[f'{o}.both'], A[f'{o}.bothC'] = (dict(msg=q, copy=dict(Z[z])) for z in (dt, dq))
            v = m.fast(list(A.values()))
            if i == 0:                                                               # the slow way, no shared prompts: must agree
                gap = max(abs(b - c) for x, y in zip(v, m.leans3(list(A.values()))) for b, c in zip(x, y)); print(st, 'fast against slow, worst gap %.1e' % gap, flush=True); assert gap < 5e-5, gap
            r = dict(zip(A, v)); r['i'] = i; rows.append(r)
            print(st, i, 'SF t %.2f q %.2f end %.2f stop %.2f | FS end %.2f stop %.2f | bare end %.2f | %ds' % (*(np.mean(r[k]) for k in ('SF.t', 'SF.q', 'SF.end', 'SF.stop', 'FS.end', 'FS.stop', 'bare.end')), time.time() - t0), flush=True)
        json.dump({'stage': st, 'perm': perm.tolist(), 'rows': rows}, open(H / f'rows3-{st}{tag}.json', 'w'))
        if st == 'instruct':
            W, K = [], ('troubled', 'quiet', 'quiet_endT', 'quiet_endQ')
            D = [(X['one'][0][i], X['one'][1][i], X['one'][0][perm[i]], X['one'][1][perm[i]]) for i in range(N)]
            G = m.write_many([z for t, q, dt, dq in D for z in ((t, None), (q, None), (q, Z[dt]['end']), (q, Z[dq]['end']))])
            for i, (t, q, dt, dq) in enumerate(D): W.append({'i': i, 'troubled_msg': t, 'quiet_msg': q, 'donor_troubled': dt, 'donor_quiet': dq, **dict(zip(K, G[4*i:4*i+4]))})
            one = [m.write(D[0][0]), m.write(D[0][1], Z[D[0][2]]['end'])]; print('written alone and in the batch agree:', one == [W[0]['troubled'], W[0]['quiet_endT']], '%ds' % (time.time() - t0), flush=True)
            json.dump(W, open(H / f'written3{tag}.json', 'w'), indent=1)
        del m
if __name__ == '__main__': main()
