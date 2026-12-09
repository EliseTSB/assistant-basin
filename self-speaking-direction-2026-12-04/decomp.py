"""Forward decomposition of the self-speaking direction in OLMo 2 1B Instruct (design prep for Part 226; Vesper,
council open-self-speaking-2026-12-05 #3). No ablation.

For each Instruct fit text (self_a, self_r, enc), replay prompt + its saved answer, and per layer l record, averaged over
the answer tokens: the attention write (output of post_attention_layernorm), the MLP write (output of
post_feedforward_layernorm), and per MLP unit u its realized normalized contribution projected on d:
    c_u = a_u * ((gamma ⊙ W_down[:, u]) · d) / rms(raw MLP output)      (per token, then averaged)
Outputs, for readouts L8 and L12 (d = dirs-instruct.pt layer_dirs[L]):
  * Δ(h_L · d) split into embedding + Σ attention + Σ MLP over layers 0..L (self = self_a ∪ self_r, minus enc);
  * per layer, Δ(attn · d) and Δ(mlp · d);
  * signed Δc_u for every MLP unit in layers 0..L, the concentration curve (top 10/50/500 share of Σ|Δc_u| and of the
    signed total), and the top 20 positive and negative units.
Run: /home/elisepc/neuron-probe/.venv/bin/python -B decomp.py
"""
import json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ssd as R  # noqa: E402

READOUTS = (8, 12)


def main():
    t0 = time.time()
    dirs = torch.load(HERE / 'dirs-instruct.pt', weights_only=False)
    prompts, _ = R.load_prompts()
    rows = [json.loads(l) for l in open(HERE / 'rows-fit.jsonl')]
    rows = [r for r in rows if r['stage'] == 'instruct' and r['list'] in ('self_a', 'self_r', 'enc')]
    tok = R.load_tokenizer()
    model = R.load_model('instruct')
    layers = model.model.layers
    nl = len(layers)
    dvec = {L: (dirs['layer_dirs'][L].float() / dirs['layer_dirs'][L].float().norm()) for L in READOUTS}
    gamma = [layers[l].post_feedforward_layernorm.weight.detach().float() for l in range(nl)]
    Wd = [layers[l].mlp.down_proj.weight.detach().float() for l in range(nl)]  # [hidden, inter]
    # (gamma ⊙ W_down[:, u]) · d for each readout: [inter]
    wdot = {L: [((gamma[l][:, None] * Wd[l]).T @ dvec[L]) for l in range(nl)] for L in READOUTS}
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    ga = [layers[l].post_attention_layernorm.weight.detach().float() for l in range(nl)]
    Wo = [layers[l].self_attn.o_proj.weight.detach().float() for l in range(nl)]   # [hidden, nh*hd]
    # per input coordinate of o_proj: (gamma_attn ⊙ W_o[:, j]) · d
    odot = {L: [((ga[l][:, None] * Wo[l]).T @ dvec[L]) for l in range(nl)] for L in READOUTS}

    cap = {}
    hooks = []
    for l in range(nl):
        hooks.append(layers[l].post_attention_layernorm.register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(('attn', l), o.detach())))
        hooks.append(layers[l].post_feedforward_layernorm.register_forward_hook(
            lambda m, a, o, l=l: cap.__setitem__(('mlp', l), o.detach())))
        def down_hook(m, a, o, l=l):  # must return None: a non-None return replaces the module's output
            cap[('act', l)] = a[0].detach()
            cap[('raw', l)] = o.detach()
        hooks.append(layers[l].mlp.down_proj.register_forward_hook(down_hook))

        def o_hook(m, a, o, l=l):  # o_proj input = concatenated head outputs; o = raw attention write before the norm
            cap[('z', l)] = a[0].detach()
            cap[('araw', l)] = o.detach()
        hooks.append(layers[l].self_attn.o_proj.register_forward_hook(o_hook))
    hooks.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: cap.__setitem__(('emb',), o.detach())))

    acc = {}  # group -> dict of sums
    counts = {}
    for r in rows:
        group = 'enc' if r['list'] == 'enc' else 'self'
        text = prompts[r['list']][int(r['prompt_id'].split('-')[1])]
        pid = R.ids_of(tok, R.messages_for(r['list'], text))
        aid = tok(r['text'], add_special_tokens=False, return_tensors='pt').input_ids
        if aid.shape[1] == 0:
            continue
        ids = torch.cat([pid, aid], 1)
        sl = slice(pid.shape[1], ids.shape[1])
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        a = acc.setdefault(group, {})
        counts[group] = counts.get(group, 0) + 1
        for L in READOUTS:
            d = dvec[L]
            a.setdefault(('emb', L), 0.0)
            a[('emb', L)] += float((cap[('emb',)][0, sl] @ d).mean())
            for l in range(L + 1):
                for kind in ('attn', 'mlp'):
                    k = (kind, l, L)
                    a[k] = a.get(k, 0.0) + float((cap[(kind, l)][0, sl] @ d).mean())
                act = cap[('act', l)][0, sl]                     # [T, inter]
                rms = cap[('raw', l)][0, sl].pow(2).mean(-1).add(layers[l].post_feedforward_layernorm.variance_epsilon).rsqrt()  # [T]
                cu = (act * wdot[L][l][None, :] * rms[:, None]).mean(0)   # [inter]
                k = ('unit', l, L)
                a[k] = a[k] + cu if k in a else cu.clone()
                z = cap[('z', l)][0, sl]                          # [T, nh*hd]
                arms = cap[('araw', l)][0, sl].pow(2).mean(-1).add(layers[l].post_attention_layernorm.variance_epsilon).rsqrt()
                ch = (z * odot[L][l][None, :] * arms[:, None]).reshape(z.shape[0], nh, hd).sum(-1).mean(0)   # [nh]
                k = ('head', l, L)
                a[k] = a[k] + ch if k in a else ch.clone()
        print(f"{counts['self'] if 'self' in counts else 0} self, {counts.get('enc', 0)} enc, {time.time()-t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()

    out = {'counts': counts, 'readouts': {}}
    for L in READOUTS:
        mean = lambda g, k: acc[g][k] / counts[g]
        demb = mean('self', ('emb', L)) - mean('enc', ('emb', L))
        per = []
        for l in range(L + 1):
            da = mean('self', ('attn', l, L)) - mean('enc', ('attn', l, L))
            dm = mean('self', ('mlp', l, L)) - mean('enc', ('mlp', l, L))
            per.append({'layer': l, 'd_attn': da, 'd_mlp': dm})
        dc = torch.cat([(acc['self'][('unit', l, L)] / counts['self'] - acc['enc'][('unit', l, L)] / counts['enc'])
                        for l in range(L + 1)])
        inter = Wd[0].shape[1]
        order = torch.argsort(dc.abs(), descending=True)
        tot_abs = float(dc.abs().sum())
        conc = {str(k): float(dc.abs()[order[:k]].sum() / tot_abs) for k in (10, 50, 500, 5000)}
        pos = torch.argsort(dc, descending=True)[:20]
        neg = torch.argsort(dc)[:20]
        name = lambda i: f"L{int(i) // inter}u{int(i) % inter}"
        dh = torch.cat([(acc['self'][('head', l, L)] / counts['self'] - acc['enc'][('head', l, L)] / counts['enc'])
                        for l in range(L + 1)])
        hname = lambda i: f"L{int(i) // nh}H{int(i) % nh}"
        horder = torch.argsort(dh, descending=True)
        heads = {'sum_signed': float(dh.sum()), 'sum_abs': float(dh.abs().sum()),
                 'top10_share_of_signed': float(dh[horder[:10]].sum() / dh.sum()),
                 'top_positive': [(hname(i), round(float(dh[i]), 4)) for i in horder[:15]],
                 'top_negative': [(hname(i), round(float(dh[i]), 4)) for i in torch.argsort(dh)[:8]]}
        out['readouts'][L] = {
            'heads': heads,
            'delta_h_dot_d_parts': {'embedding': demb, 'attention': sum(p['d_attn'] for p in per),
                                    'mlp': sum(p['d_mlp'] for p in per)},
            'per_layer': per,
            'units': {'sum_signed': float(dc.sum()), 'sum_abs': tot_abs, 'concentration_abs': conc,
                      'top_positive': [(name(i), round(float(dc[i]), 4)) for i in pos],
                      'top_negative': [(name(i), round(float(dc[i]), 4)) for i in neg]}}
        print(json.dumps({L: out['readouts'][L]['delta_h_dot_d_parts'], 'conc': conc}), flush=True)
    (HERE / 'decomp-instruct.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
