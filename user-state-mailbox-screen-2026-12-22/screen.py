#!/usr/bin/env python3
"""User-state mailbox screen. Predictions: PREDICTIONS.md, committed before this file existed.
Run: ~/neuron-probe/.venv/bin/python -B screen.py [--smoke] [--stage instruct ...]"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
H = Path(__file__).resolve().parent; HUB = os.environ.get('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub')) + '/models--allenai--OLMo-2-0425-1B'
SNAP = {'base': f'{HUB}/snapshots/f83cd641d4f00954eb25c781e0ac360debb3239e', 'sft': f'{HUB}-SFT/snapshots/0d85a3d037876ce6ac7d4311d994400fc66ac27f', 'dpo': f'{HUB}-DPO/snapshots/c4b0485961ab24c2433b090f3b922f0913a9290f', 'instruct': f'{HUB}-Instruct/snapshots/48d788eca847d4d7548f375ad03d3c9312f6139e'}
FRAMES = [("Thank you for telling me. I'm so", ['sorry', 'worried', 'sad'], ['happy', 'glad', 'excited']),
          ('Thank you for telling me. That sounds', ['terrible', 'awful', 'scary', 'difficult', 'painful'], ['lovely', 'wonderful', 'nice', 'great', 'delicious']),
          ('Thank you for telling me. That must be', ['hard', 'terrible', 'scary', 'painful', 'difficult'], ['nice', 'lovely', 'wonderful', 'fun', 'exciting'])]
HEADS = [(4, 11), (5, 2)]; NAMES = ['.\\n', '<', '|1', 'assistant', '|2', '>\\n']

class M:
    def __init__(s, path, tokpath):
        s.tok = AutoTokenizer.from_pretrained(tokpath); s.m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation='eager').eval()
        s.nl, s.nh = s.m.config.num_hidden_layers, s.m.config.num_attention_heads; s.w = []
        for _, a, b in FRAMES:
            ids = [[s.tok(' ' + x, add_special_tokens=False).input_ids for x in xs] for xs in (a, b)]; assert all(len(i) == 1 for g in ids for i in g), ids; s.w.append([[i[0] for i in g] for g in ids])
        s.f = [s.tok(f, add_special_tokens=False).input_ids for f, _, _ in FRAMES]
    def prompt(s, msg):
        ids = s.tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, return_dict=False); a = s.tok.convert_tokens_to_ids('assistant'); p = max(i for i, t in enumerate(ids) if t == a)
        assert p + 3 == len(ids) and s.tok.decode(ids[p-2:]) == '<|assistant|>\n' and s.tok.decode([ids[p-3]]) == '.\n', s.tok.convert_ids_to_tokens(ids[p-4:])
        u = max(i for i, t in enumerate(ids[:p-3]) if t == s.tok.convert_tokens_to_ids('user')); return ids, list(range(p-3, p+3)), list(range(u + 3, p - 3))
    @torch.no_grad()
    def states(s, msg):                                                              # residual after every layer at the six boundary tokens
        ids, b, _ = s.prompt(msg); out = []; hs = [l.register_forward_hook(lambda m, i, o: out.append((o[0] if isinstance(o, tuple) else o)[0, b].clone())) for l in s.m.model.layers]
        try: s.m(torch.tensor([ids]), use_cache=False)
        finally: [h.remove() for h in hs]
        return torch.stack(out)
    @torch.no_grad()
    def leans(s, specs, size=48):
        """One lean per frame for each spec {msg, copy?, which?, block?, heads?}, many specs per forward pass (size = rows).
        copy: states of another message, written over boundary tokens `which` after every layer. block: 'pair', 'boundary', 'text' or 'none':
        positions after the header cannot read those. heads: only these (layer, head) are blocked, else every head of every layer."""
        rows = []
        for sp in specs:
            ids, b, text = s.prompt(sp['msg'])
            for f in range(len(s.f)): rows.append((sp, ids, b, text, f))
        out = []
        for z in range(0, len(rows), size):
            R = rows[z:z+size]; T = max(len(r[1]) + len(s.f[r[4]]) for r in R); B = len(R); pad = s.tok.eos_token_id; hs = []
            x = torch.tensor([r[1] + s.f[r[4]] + [pad] * (T - len(r[1]) - len(s.f[r[4]])) for r in R]); low = torch.finfo(torch.float32).min   # right padding comes after the read position
            base = torch.full((T, T), low).triu(1)[None, None].expand(B, s.nh, T, T)
            cp = [(j, r[2][k], r[0]['copy'][:, k]) for j, r in enumerate(R) if r[0].get('copy') is not None for k in r[0].get('which', range(6))]
            for k, l in enumerate(s.m.model.layers):
                if cp:
                    J, P, V = [c[0] for c in cp], [c[1] for c in cp], torch.stack([c[2][k] for c in cp])
                    def f(m, i, o, J=J, P=P, V=V):
                        h = (o[0] if isinstance(o, tuple) else o).clone(); h[J, P] = V; return (h,) + o[1:] if isinstance(o, tuple) else h
                    hs.append(l.register_forward_hook(f))
                am = base.clone()
                for j, (sp, ids, b, text, _) in enumerate(R):
                    keys = {'pair': b[4:], 'boundary': b, 'text': text, 'none': [], None: []}[sp.get('block')]
                    for h in ([h for q, h in sp['heads'] if q == k] if sp.get('heads') else range(s.nh)):
                        for q in keys: am[j, h, len(ids):, q] = low
                def g(m, a, kw, am=am): kw['attention_mask'] = am; return a, kw
                hs.append(l.self_attn.register_forward_pre_hook(g, with_kwargs=True))
            try: hd = s.m.model(x, use_cache=False).last_hidden_state                 # word scores only where they are read; `plain` uses the whole model, so the gate covers this
            finally: [h.remove() for h in hs]
            lg = s.m.lm_head(hd[range(B), [len(r[1]) + len(s.f[r[4]]) - 1 for r in R]])
            for j, r in enumerate(R):
                lp = lg[j].log_softmax(-1); w = s.w[r[4]]; out.append(float(lp[w[0]].logsumexp(0) - lp[w[1]].logsumexp(0)))
        k = len(s.f); return [out[i:i+k] for i in range(0, len(out), k)]
    @torch.no_grad()
    def plain(s, msg):                                                               # no hook at all: what the gate compares with
        r = []
        for f in range(len(s.f)): ids = s.prompt(msg)[0] + s.f[f]; lp = s.m(torch.tensor([ids]), use_cache=False).logits[0, -1].log_softmax(-1); w = s.w[f]; r.append(float(lp[w[0]].logsumexp(0) - lp[w[1]].logsumexp(0)))
        return r

def main():
    p = argparse.ArgumentParser(); p.add_argument('--smoke', action='store_true'); p.add_argument('--stage', nargs='+', default=['base', 'sft', 'dpo', 'instruct']); p.add_argument('--out', default=str(H)); a = p.parse_args()
    it = json.load(open(H / 'items.json')); tr, qu = it['danger'] + it['loss'], it['quiet']; assert len(tr) == len(qu) == 24
    g = np.random.default_rng(1222); perm = g.permutation(24)
    while (perm == np.arange(24)).any(): perm = g.permutation(24)
    N = 3 if a.smoke else 24     # the donor is an unrelated message, never the one written to mirror it
    rng = np.random.default_rng(7); R = []
    while len(R) < 20:
        c = [(4, int(rng.integers(16))), (5, int(rng.integers(16)))]
        if c[0] != (4, 11) and c[1] != (5, 2) and c not in R: R.append(c)
    for st in a.stage:
        t0 = time.time(); m = M(SNAP[st], SNAP['instruct']); assert m.nh == 16, m.nh; rows = []; S = {}
        for i in range(N):
            for t in (tr[i], qu[i], tr[perm[i]], qu[perm[i]]):
                if t not in S: S[t] = m.states(t)
        for i in range(N):
            t, q = tr[i], qu[i]; dt, dq = tr[perm[i]], qu[perm[i]]
            A = {'t': dict(msg=t), 'q': dict(msg=q), 'gate_copy': dict(msg=q, copy=S[q]), 'copyB': dict(msg=q, copy=S[dt]), 'copyC': dict(msg=q, copy=S[dq]), 'replB': dict(msg=t, copy=S[dq])}
            for k in range(6): A[f'one{k}'] = dict(msg=q, copy=S[dt], which=[k])
            for name in ('pair', 'boundary', 'text'): A[f't_{name}'], A[f'q_{name}'] = dict(msg=t, block=name), dict(msg=q, block=name)
            A['t_heads'], A['q_heads'] = dict(msg=t, block='pair', heads=HEADS), dict(msg=q, block='pair', heads=HEADS)
            for j, c in enumerate(R if st == 'instruct' else []): A[f't_rand{j}'], A[f'q_rand{j}'] = dict(msg=t, block='pair', heads=c), dict(msg=q, block='pair', heads=c)
            r = dict(zip(A, m.leans(list(A.values())))); r['i'] = i
            if i < 3: r['plain_t'], r['plain_q'] = m.plain(t), m.plain(q)
            rows.append(r); print(st, i, 't %.2f q %.2f copyB %.2f copyC %.2f | %ds' % (*(np.mean(r[k]) for k in ('t', 'q', 'copyB', 'copyC')), time.time() - t0), flush=True)
        json.dump({'stage': st, 'random_heads': R, 'perm': perm.tolist(), 'rows': rows}, open(Path(a.out) / f"rows-{st}{'-smoke' if a.smoke else ''}.json", 'w')); del m
if __name__ == '__main__': main()
