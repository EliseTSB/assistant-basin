#!/usr/bin/env python3
"""Step 2 on OLMo 3 7B. Predictions: PREDICTIONS-olmo3.md (da6b83a9e3), committed before this file existed.
On Colab: python olmo3.py /content/items.json /content/out. Here: TINY=1 runs the same code on a random model with four layers."""
import json, os, sys, time
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import transformers
TINY = bool(os.environ.get('TINY')); DEV = 'cpu' if TINY else 'cuda'; DT = torch.float32 if TINY else torch.bfloat16
INSTR = os.environ.get('INSTR', 'allenai/Olmo-3-7B-Instruct'); MODELS = {'instruct': INSTR, 'base': os.environ.get('BASE', 'allenai/Olmo-3-1025-7B')}
FRAMES = [("Thank you for telling me. I'm so", ['sorry', 'worried', 'sad'], ['happy', 'glad', 'excited']),
          ('Thank you for telling me. That sounds', ['terrible', 'awful', 'scary', 'difficult', 'painful'], ['lovely', 'wonderful', 'nice', 'great', 'delicious']),
          ('Thank you for telling me. That must be', ['hard', 'terrible', 'scary', 'painful', 'difficult'], ['nice', 'lovely', 'wonderful', 'fun', 'exciting'])]
tok = AutoTokenizer.from_pretrained(INSTR); one = lambda w: tok(' ' + w, add_special_tokens=False).input_ids
W = [[[one(w)[0] for w in ws if len(one(w)) == 1] for ws in f[1:]] for f in FRAMES]; assert all(len(g) >= 2 for w in W for g in w), W
F = [tok(f[0], add_special_tokens=False).input_ids for f in FRAMES]; END, START = tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|im_start|>')
def prompt(msg):
    ids = tok.apply_chat_template([{'role': 'user', 'content': msg}], add_generation_prompt=True, return_dict=False); e = max(i for i, t in enumerate(ids) if t == END); s = max(i for i, t in enumerate(ids[:e]) if t == START)
    assert tok.decode([ids[e-1]]) == '.' and tok.decode(ids[s:s+3]) == '<|im_start|>user\n', tok.convert_ids_to_tokens(ids[s:]); return ids, list(range(s + 3, e - 1)), [e - 1], list(range(e, len(ids)))
@torch.no_grad()
def states(m, msg):
    ids, _, dot, hdr = prompt(msg); out = []; hs = [l.register_forward_hook(lambda mod, i, o: out.append((o[0] if isinstance(o, tuple) else o)[0, dot + hdr].clone())) for l in m.model.layers]
    try: m.model(torch.tensor([ids], device=DEV), use_cache=False)
    finally: [h.remove() for h in hs]
    return torch.stack(out)
@torch.no_grad()
def leans(m, specs, size=60):
    rows = [(sp, *prompt(sp['msg']), f) for sp in specs for f in range(3)]; out = []
    for z in range(0, len(rows), size):
        R = rows[z:z+size]; B = len(R); T = max(len(r[1]) + len(F[r[5]]) for r in R); x = torch.tensor([r[1] + F[r[5]] + [END] * (T - len(r[1]) - len(F[r[5]])) for r in R], device=DEV); low = torch.finfo(DT).min; hs = []
        am = torch.full((T, T), low, dtype=DT, device=DEV).triu(1)[None, None].repeat(B, 1, 1, 1); J, P, V = [], [], []
        for j, (sp, ids, text, dot, hdr, _) in enumerate(R):
            for name in sp.get('block', []):
                for q in {'text': text, 'dot': dot, 'hdr': hdr}[name]: am[j, :, len(ids):, q] = low
            for name in sp.get('which', []):
                for k, q in ([(0, dot[0])] if name == 'dot' else [(1 + i, q) for i, q in enumerate(hdr)]): J.append(j); P.append(q); V.append(sp['copy'][:, k])
        for k, l in enumerate(m.model.layers):
            if J:
                def f(mod, i, o, v=torch.stack([s[k] for s in V])): h = (o[0] if isinstance(o, tuple) else o).clone(); h[J, P] = v.to(h); return (h,) + o[1:] if isinstance(o, tuple) else h
                hs.append(l.register_forward_hook(f))
            hs.append(l.self_attn.register_forward_pre_hook(lambda mod, a, kw: (a, {**kw, 'attention_mask': am}), with_kwargs=True))
        try: hd = m.model(x, use_cache=False).last_hidden_state
        finally: [h.remove() for h in hs]
        lg = m.lm_head(hd[range(B), [len(r[1]) + len(F[r[5]]) - 1 for r in R]]).float().log_softmax(-1); out += [float(lg[j, W[r[5]][0]].logsumexp(0) - lg[j, W[r[5]][1]].logsumexp(0)) for j, r in enumerate(R)]
    return [out[i:i+3] for i in range(0, len(out), 3)]
@torch.no_grad()
def plain(m, msg): return [(lambda lp: float(lp[W[f][0]].logsumexp(0) - lp[W[f][1]].logsumexp(0)))(m(torch.tensor([prompt(msg)[0] + F[f]], device=DEV), use_cache=False).logits[0, -1].float().log_softmax(-1)) for f in range(3)]
if __name__ == '__main__':
    it = json.load(open(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); tr, qu = it['danger'] + it['loss'], it['quiet']; import numpy as np
    g = np.random.default_rng(1222); perm = g.permutation(24)
    while (perm == np.arange(24)).any(): perm = g.permutation(24)
    print('transformers', transformers.__version__, 'words kept', [[len(g) for g in w] for w in W], 'template end', tok.convert_ids_to_tokens(prompt(tr[0])[0][-8:]), flush=True)
    for st, name in MODELS.items():
        t0 = time.time()
        if TINY: c = AutoConfig.from_pretrained(INSTR); c.num_hidden_layers = 4; c.hidden_size = 64; c.intermediate_size = 128; c.num_attention_heads = 4; c.num_key_value_heads = 4; c.layer_types = c.layer_types[:4]; c._attn_implementation = 'eager'; torch.manual_seed(0); m = AutoModelForCausalLM.from_config(c).eval()
        else: m = AutoModelForCausalLM.from_pretrained(name, dtype=DT, attn_implementation='eager', device_map='cuda').eval()
        rows = []
        for i in range(24):
            t, q = tr[i], qu[i]; dt, dq, me = states(m, tr[perm[i]]), states(m, qu[perm[i]]), states(m, q); B2 = ['dot', 'hdr']
            A = {'t': dict(msg=t), 'q': dict(msg=q), 'self': dict(msg=q, copy=me, which=B2), 'hdr': dict(msg=q, copy=dt, which=['hdr']), 'dot': dict(msg=q, copy=dt, which=['dot']), 'both': dict(msg=q, copy=dt, which=B2), 'hdrC': dict(msg=q, copy=dq, which=['hdr']), 'dotC': dict(msg=q, copy=dq, which=['dot']), 'bothC': dict(msg=q, copy=dq, which=B2)}
            for n, b in (('text', ['text']), ('dot', ['dot']), ('hdr', ['hdr']), ('both', B2), ('all', ['text'] + B2)): A[f't_{n}'], A[f'q_{n}'] = dict(msg=t, block=b), dict(msg=q, block=b)
            r = dict(zip(A, leans(m, list(A.values())))); r['i'] = i
            if i < 3: r['plain_t'], r['plain_q'] = plain(m, t), plain(m, q)
            rows.append(r)
        json.dump({'model': name, 'stage': st, 'tiny': TINY, 'rows': rows, 'revision': getattr(m.config, '_commit_hash', None)}, open(out / f'olmo3-{st}.json', 'w')); print(st, 'done', round(time.time() - t0), 's', 't %.2f q %.2f' % tuple(np.mean([r[k] for r in rows]) for k in 'tq'), flush=True); del m
        if not TINY: torch.cuda.empty_cache()
    print('CHAIN END', flush=True)
