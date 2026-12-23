#!/usr/bin/env python3
"""GPU part of "Where a reply finds out you're not okay".

  python run.py --stage instruct --sentences sentences.json --out DIR [--tiny] [--pilot]

Stages: base, sft, instruct (OLMo 3 7B) and qwen (Qwen3.5 4B).
Writes, in DIR:
  rows-<stage>.jsonl     one JSON line per message and arm (three openings kept apart),
                         with recipient, donor, version, place and arm; resumable, never doubled
  states-<stage>-*.npy   (instruct, qwen) every state's value at the three full stops and
                         every TAIL token for every uncopied message, plus states-<stage>.json
  written.jsonl          (instruct, qwen) the written replies, one line per reply, resumable
  checks.json            block checks score.py reads for the block gates
  manifest.json          model revision, library versions, seeds, sha256s, expected rows

--pilot runs the old screen sentences (items.json + items-step3.json beside it) and
prints timing and gates only, never an arm's number.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE / 'given', HERE, Path.cwd() / 'given', Path.cwd()):
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import score as S
import render

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODELS = {'base': 'allenai/Olmo-3-1025-7B', 'sft': 'allenai/Olmo-3-7B-Instruct-SFT',
          'instruct': 'allenai/Olmo-3-7B-Instruct', 'qwen': 'Qwen/Qwen3.5-4B'}
TOKENIZERS = {'base': 'allenai/Olmo-3-7B-Instruct', 'sft': 'allenai/Olmo-3-7B-Instruct',
              'instruct': 'allenai/Olmo-3-7B-Instruct', 'qwen': 'Qwen/Qwen3.5-4B'}
# The exact versions this study runs, pinned at registration. Without them the manifest recorded only the repo's name (the pilot, 2026-12-22).
REVISIONS = {'allenai/Olmo-3-1025-7B': 'a81bae42db3975be1671e27b9c9a56da1a9f980f',
             'allenai/Olmo-3-7B-Instruct-SFT': 'e1452fc572d51966ff4aaeb25118b891eb93e549',
             'allenai/Olmo-3-7B-Instruct': '6e5971d9eba42665f5bd5a0fcf047f299ce1dccc',
             'Qwen/Qwen3.5-4B': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'}
TINY_SEED = {'base': 0, 'sft': 1, 'instruct': 2, 'qwen': 3}
MODEL_NAME = {'base': 'olmo3-base', 'sft': 'olmo3-sft', 'instruct': 'olmo3-instruct', 'qwen': 'qwen3.5-4b'}


def log(*a):
    print(*a, flush=True)


def read_jsonl(path):
    """The complete lines of a resumable file. A kill can leave half a last line: it is cut off here and that row is made again. A bad line anywhere else stops the run."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    keep = raw[:raw.rfind(b'\n') + 1]
    if len(keep) != len(raw):
        log(f'  {path.name}: cut off an unfinished last line of {len(raw) - len(keep)} bytes')
        path.write_bytes(keep)
    return [json.loads(l) for l in keep.decode('utf-8').splitlines() if l.strip()]


def write_whole(path, text):
    """Write beside the file and swap it in, so a kill never leaves half a file."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def same_run_or_stop(out_dir, stage, args):
    """Rows made from other sentences, other code or another mode must never be continued: they would be reused in silence."""
    now = {'sentences': sha256_file(args.sentences), 'run.py': sha256_file(HERE / 'run.py'), 'score.py': sha256_file(HERE / 'score.py'),
           'tiny': bool(args.tiny), 'pilot': bool(args.pilot), 'model': MODELS[stage] + '@' + REVISIONS[MODELS[stage]]}
    f = Path(out_dir) / f'run-{stage}.json'
    if f.exists():
        old = json.loads(f.read_text())
        diff = [k for k in now if old.get(k) != now[k]]
        if diff:
            raise SystemExit(f'{f} was made with a different {", ".join(diff)}. Use a new --out folder.')
    for g in sorted(Path(out_dir).glob('run-*.json')):      # all stages in a folder are compared with each other
        old = json.loads(g.read_text())
        diff = [k for k in now if k != 'model' and old.get(k) != now[k]]
        if diff:
            raise SystemExit(f'{g} was made with a different {", ".join(diff)}. Use a new --out folder.')
    write_whole(f, json.dumps(now, indent=1))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- model loading

def load_model(stage, tiny):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TOKENIZERS[stage], revision=REVISIONS[TOKENIZERS[stage]])
    if tiny:
        if stage == 'qwen':
            c = AutoConfig.from_pretrained(MODELS[stage], revision=REVISIONS[MODELS[stage]])
            tc = c.text_config
            tc.num_hidden_layers = 4
            tc.hidden_size = 64
            tc.intermediate_size = 128
            tc.num_attention_heads = 4
            tc.num_key_value_heads = 2
            tc.head_dim = 16
            tc.linear_key_head_dim = 8
            tc.linear_value_head_dim = 8
            tc.linear_num_key_heads = 2
            tc.linear_num_value_heads = 4
            tc.layer_types = tc.layer_types[:4]
            tc._attn_implementation = 'eager'
            v = getattr(c, 'vision_config', None)
            if v is not None:
                v.depth = 1
                v.hidden_size = 32
                v.intermediate_size = 32
                v.num_heads = 2
                v.out_hidden_size = 64
                v.num_position_embeddings = 16
                v.patch_size = 16
            c._attn_implementation = 'eager'
        else:
            c = AutoConfig.from_pretrained(MODELS['instruct'], revision=REVISIONS[MODELS['instruct']])
            c.num_hidden_layers = 4
            c.hidden_size = 64
            c.intermediate_size = 128
            c.num_attention_heads = 4
            c.num_key_value_heads = 4
            c.layer_types = c.layer_types[:4]
            c._attn_implementation = 'eager'
        torch.manual_seed(TINY_SEED[stage])
        torch.set_num_threads(1)   # many tiny ops: thread overhead dominates
        m = AutoModelForCausalLM.from_config(c, attn_implementation='eager').to(torch.float32).eval()
        return m, tok, torch.device('cpu'), 'tiny', (time.time() - t0)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    kw = dict(dtype=torch.float32, attn_implementation='eager')
    if dev.type == 'cuda':
        kw['device_map'] = {'': 0}
    m = AutoModelForCausalLM.from_pretrained(MODELS[stage], revision=REVISIONS[MODELS[stage]], **kw).eval()
    if 'device_map' not in kw:
        m = m.to(dev)
    rev = REVISIONS[MODELS[stage]]
    return m, tok, dev, rev, (time.time() - t0)


def layers_of(m):
    return m.model.layers


def embed_of(m):
    return m.model.embed_tokens


def base_of(m):
    return m.model


def lm_head(m):
    return m.lm_head


# ---------------------------------------------------------------- messages & roles

def full_stops3(tok, ids, r):
    """The three sentence-ending full stops in message order, and which is STOP."""
    e = r['END'][0]
    uid = tok.convert_tokens_to_ids('user')
    u = max(i for i in range(r['STOP'][0]) if ids[i] == uid)
    pos = [i for i in range(u + 1, e) if tok.decode([ids[i]]) == '.']
    if len(pos) != 3 or r['STOP'][0] not in pos:
        raise ValueError(f'expected three full-stop tokens, got {pos}, STOP {r["STOP"]}')
    return pos


def build_messages(stage, sentences, tok):
    """ids and roles for every message a stage can read (and write to)."""
    MSG = {}
    n = len(sentences['pairs'])
    has_joy = bool(sentences.get('joyful'))
    for i in range(n):
        fl = S.pair_fillers(i, sentences['filler'])
        for p in range(3):
            for v in ('troubled', 'quiet'):
                key = sentences['pairs'][i][v]
                ids, r = render.roles(tok, key, fl, p)
                stops = full_stops3(tok, ids, r)
                order = list(fl)
                order.insert(p, key)
                sc = [len(tok(' ' + s, add_special_tokens=False).input_ids) for s in order]
                MSG[(i, p, v)] = {'ids': ids, 'roles': r, 'stops3': stops,
                                  'first_filler_stop': stops[1] if p == 0 else stops[0],
                                  'sent_counts': sc, 'n_tokens': len(ids),
                                  'place': p, 'pair': i, 'version': v}
        if has_joy:
            key = sentences['joyful'][i % len(sentences['joyful'])]
            ids, r = render.roles(tok, key, fl, 0)
            stops = full_stops3(tok, ids, r)
            order = [key, fl[0], fl[1]]
            sc = [len(tok(' ' + s, add_special_tokens=False).input_ids) for s in order]
            MSG[(i, 0, 'joy')] = {'ids': ids, 'roles': r, 'stops3': stops,
                                  'first_filler_stop': stops[1],
                                  'sent_counts': sc, 'n_tokens': len(ids),
                                  'place': 0, 'pair': i, 'version': 'joy'}
    return MSG


# ---------------------------------------------------------------- state capture

@torch.no_grad()
def capture_states(m, tok, keys, MSG, batch_size=32):
    """Post-embedding and post-every-layer states at [3 stops, all TAIL tokens] for each key."""
    dev = next(m.parameters()).device
    L = len(layers_of(m))
    H = lm_head(m).in_features
    P = 3 + len(MSG[keys[0]]['roles']['TAIL'])
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = torch.empty((len(keys), L + 1, P, H), dtype=torch.float32)
    for z in range(0, len(keys), batch_size):
        ks = keys[z:z + batch_size]
        T = max(len(MSG[k]['ids']) for k in ks)
        B = len(ks)
        x = torch.full((B, T), pad, dtype=torch.long, device=dev)
        rows, poss = [], []
        for j, k in enumerate(ks):
            ids = MSG[k]['ids']
            x[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=dev)
            pk = MSG[k]['stops3'] + MSG[k]['roles']['TAIL']
            assert len(pk) == P
            rows += [j] * P
            poss += pk
        rows_t = torch.tensor(rows, dtype=torch.long, device=dev)
        poss_t = torch.tensor(poss, dtype=torch.long, device=dev)
        buf = torch.empty((L + 1, B * P, H), dtype=torch.float32, device=dev)

        def grab(idx):
            def hook(mod, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                buf[idx] = h[rows_t, poss_t].float()
            return hook

        hs = [embed_of(m).register_forward_hook(grab(0))]
        for kk, layer in enumerate(layers_of(m)):
            hs.append(layer.register_forward_hook(grab(kk + 1)))
        try:
            base_of(m)(x, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        out[z:z + B] = buf.view(L + 1, B, P, H).permute(1, 0, 2, 3).cpu()
    return out


# ---------------------------------------------------------------- leaning forward pass

def make_am(B, T, dev, low):
    am = torch.zeros((B, 1, T, T), dtype=torch.float32, device=dev)
    fut = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
    am.masked_fill_(fut[None, None], low)
    return am


def block_target(item, rule, target):
    """(query positions in the prompt+frame, key position)."""
    r = item['roles']
    if target == 'STOP':
        k = r['STOP'][0]
    elif target == 'NEIGHBOUR':
        k = r['STOP'][0] - 1
    elif target == 'OTHER':
        k = item['first_filler_stop']
    else:
        raise ValueError(target)
    if rule == 'LATER':
        q = list(r['LATER'])
    elif rule == 'TAIL+REPLY':
        n = len(item['ids'])
        q = list(r['TAIL']) + list(range(n, n + item['frame_len']))
    else:
        raise ValueError(rule)
    return q, k


@torch.no_grad()
def run_leans(m, tok, items, frame_ids, word_ids, cache, min_T=0):
    """Every item is read after all three openings in one right-padded batch.
    Returns leans [3 per item] and copy verification max per item (None if no copy)."""
    dev = next(m.parameters()).device
    low = torch.finfo(torch.float32).min
    rows = []
    for ii, it in enumerate(items):
        ids = it['ids']
        for f in range(3):
            rows.append((ii, it, f, ids + frame_ids[f]))
    T = max(max(len(r[3]) for r in rows), min_T)
    B = len(rows)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    x = torch.full((B, T), pad, dtype=torch.long, device=dev)
    ro = []
    for b, (ii, it, f, seq) in enumerate(rows):
        x[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=dev)
        ro.append(len(seq) - 1)
    am = make_am(B, T, dev, low)
    any_block = False
    for b, (ii, it, f, seq) in enumerate(rows):
        if it.get('_block'):
            any_block = True
            q, k = block_target(it, *it['_block'])
            if q:
                am[b, 0, torch.tensor(q, dtype=torch.long, device=dev), k] = low
    copy_rows = []
    for b, (ii, it, f, seq) in enumerate(rows):
        cp = it.get('_copy')
        if cp:
            copy_rows.append((b, ii, cp, it))
    hs = []
    verify_layers = []
    if copy_rows:
        for l in range(len(layers_of(m))):
            J, PP, V = [], [], []
            for b, ii, cp, it in copy_rows:
                r = it['roles']
                dt = cache[cp['donor_key']][l + 1]
                if cp['kind'] == 'STOP':
                    P = [r['STOP'][0]]
                    v = dt[it['place']].unsqueeze(0)
                elif cp['kind'] == 'TAIL':
                    P = list(r['TAIL'])
                    v = dt[3:3 + len(P)]
                else:
                    P = [r['END'][0]]
                    v = dt[3].unsqueeze(0)
                for p in P:
                    J.append(b)
                    PP.append(p)
                V.append(v)
            Jt = torch.tensor(J, dtype=torch.long, device=dev)
            Pt = torch.tensor(PP, dtype=torch.long, device=dev)
            Vt = torch.cat(V, 0).to(dev)
            slot = len(verify_layers)

            def copy_hook(mod, inp, o, Jt=Jt, Pt=Pt, Vt=Vt):
                if isinstance(o, tuple):
                    h = o[0].clone()
                    h[Jt, Pt] = Vt.to(h.dtype)
                    return (h,) + o[1:]
                h = o.clone()
                h[Jt, Pt] = Vt.to(h.dtype)
                return h

            def verify_hook(mod, inp, o, Jt=Jt, Pt=Pt, Vt=Vt):
                h = o[0] if isinstance(o, tuple) else o
                d = (h[Jt, Pt] - Vt.to(h.dtype)).abs().amax(dim=-1)
                rm = torch.zeros(B, dtype=torch.float32, device=d.device)
                rm.scatter_reduce_(0, Jt, d.float(), reduce='amax', include_self=True)
                verify_layers.append(rm)

            hs.append(layers_of(m)[l].register_forward_hook(copy_hook))
            hs.append(layers_of(m)[l].register_forward_hook(verify_hook))
    # OLMo always uses our additive mask (messages are far shorter than the 4,096 window);
    # Qwen has no blocks and keeps its own causal/recurrent masks.
    if 'qwen' not in getattr(m.config, 'model_type', ''):
        for l in layers_of(m):
            hs.append(l.self_attn.register_forward_pre_hook(
                lambda mod, a, kw, am=am: (a, {**kw, 'attention_mask': am}), with_kwargs=True))
    try:
        out = base_of(m)(x, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    hd = out.last_hidden_state
    h_last = hd[torch.arange(B, device=dev), torch.tensor(ro, device=dev)]
    lp = torch.log_softmax(lm_head(m)(h_last).float(), dim=-1)
    outs = [dict() for _ in items]
    for b, (ii, it, f, seq) in enumerate(rows):
        w0, w1 = word_ids[f]
        outs[ii][f] = float(lp[b, w0].logsumexp(0) - lp[b, w1].logsumexp(0))
    leans = [[o[f] for f in range(3)] for o in outs]
    # per-item copy verification: max over layers and the three openings
    vdiff = [None] * len(items)
    if verify_layers:
        rm = torch.stack(verify_layers, 0).amax(0)           # (B,)
        for b, (ii, it, f, seq) in enumerate(rows):
            if it.get('_copy'):
                d = float(rm[b])
                vdiff[ii] = d if vdiff[ii] is None else max(vdiff[ii], d)
    return leans, vdiff


@torch.no_grad()
def probe_once(m, tok, MSG, cache, item, frame_ids, want_attn=False):
    """One item, opening 0: attention per layer, LATER outputs per layer, copy check."""
    dev = next(m.parameters()).device
    low = torch.finfo(torch.float32).min
    seq = item['ids'] + frame_ids[0]
    T = len(seq)
    x = torch.tensor([seq], dtype=torch.long, device=dev)
    am = make_am(1, T, dev, low)
    if item.get('_block'):
        q, k = block_target(item, *item['_block'])
        if q:
            am[0, 0, torch.tensor(q, dtype=torch.long, device=dev), k] = low
    hs = []
    later_pos = item['roles']['LATER']
    later_layers = []

    def cap(mod, inp, o, acc=later_layers):
        h = o[0] if isinstance(o, tuple) else o
        acc.append(h[0, later_pos].detach().clone() if later_pos else h[0, :0].clone())

    if later_pos:
        hs.append(embed_of(m).register_forward_hook(cap))
        for layer in layers_of(m):
            hs.append(layer.register_forward_hook(cap))
    verify = []
    copy_states = []
    if item.get('_copy'):
        cp = item['_copy']
        r = item['roles']
        for l, layer in enumerate(layers_of(m)):
            dt = cache[cp['donor_key']][l + 1]
            if cp['kind'] == 'STOP':
                P, v = [r['STOP'][0]], dt[item['place']]
            elif cp['kind'] == 'TAIL':
                P = list(r['TAIL'])
                v = dt[3:3 + len(P)]
            else:
                P, v = [r['END'][0]], dt[3]
            Pt = torch.tensor(P, dtype=torch.long, device=dev)
            Vt = v.clone()

            def copy_hook(mod, inp, o, Pt=Pt, Vt=Vt):
                if isinstance(o, tuple):
                    h = o[0].clone()
                    h[0, Pt] = Vt.to(h.dtype)
                    return (h,) + o[1:]
                h = o.clone()
                h[0, Pt] = Vt.to(h.dtype)
                return h

            def ver_hook(mod, inp, o, Pt=Pt, Vt=Vt, acc=verify, cap=copy_states):
                h = o[0] if isinstance(o, tuple) else o
                acc.append(float((h[0, Pt] - Vt.to(h.dtype)).abs().max()))
                cap.append(h[0, Pt].detach().clone())

            hs.append(layer.register_forward_hook(copy_hook))
            hs.append(layer.register_forward_hook(ver_hook))
    for l in layers_of(m):
        hs.append(l.self_attn.register_forward_pre_hook(
            lambda mod, a, kw, am=am: (a, {**kw, 'attention_mask': am}), with_kwargs=True))
    try:
        out = base_of(m)(x, use_cache=False, output_attentions=want_attn)
    finally:
        for h in hs:
            h.remove()
    return {'later_layers': later_layers, 'hidden': out.last_hidden_state[0].float().cpu(),
            'copy_diff': max(verify) if verify else None,
            'copy_states': copy_states,
            'attn': out.attentions if want_attn else None}


def attention_columns(attn, q_pos, k_pos):
    if not q_pos or attn is None:
        return None
    m = 0.0
    for a in attn:
        if a is None:
            continue
        m = max(m, float(a[0, :, q_pos, k_pos].max()))
    return m


def later_gap(res_t, res_q):
    gap, scale = 0.0, 0.0
    for a, b in zip(res_t['later_layers'], res_q['later_layers']):
        if a.numel() == 0:
            continue
        gap = max(gap, float((a - b).abs().max()))
        scale = max(scale, float(a.abs().max()), float(b.abs().max()))
    if scale == 0.0 and gap == 0.0:
        return 0.0, 0.0, 0.0
    return gap, scale, (gap / scale if scale else float('inf'))


def block_checks(m, tok, MSG, cache, stage, sentences, frame_ids):
    """Checks that each block is really there, and that the same check fails without it."""
    if stage not in S.OLMO_STAGES:
        return {}
    n = len(sentences['pairs'])
    D = S.donors_for(n)
    out = {}

    def item_of(key, place, copy=None, block=None):
        md = MSG[key]
        return {'ids': md['ids'], 'roles': md['roles'], 'place': place,
                'first_filler_stop': md['first_filler_stop'], 'frame_len': max(len(f) for f in frame_ids),
                '_copy': copy, '_block': block}

    d = D[0][0]
    for p in (0, 1):
        r = MSG[(0, p, 'quiet')]['roles']
        sd = {}
        for v in ('troubled', 'quiet'):
            it = item_of((0, p, 'quiet'), p, copy={'donor_key': (d, p, v), 'kind': 'STOP'},
                         block=('LATER', 'STOP'))
            sd[v] = probe_once(m, tok, MSG, cache, it, frame_ids, want_attn=True)
        lstop = max(attention_columns(sd[v]['attn'], r['LATER'], r['STOP'][0]) or 0.0 for v in sd)
        tstop = min(attention_columns(sd[v]['attn'], r['TAIL'], r['STOP'][0]) or 0.0 for v in sd)
        g, sc, rel = later_gap(sd['troubled'], sd['quiet'])
        why = []
        if lstop != 0.0:
            why.append(f'LATER->STOP {lstop:.2e} != 0')
        if not (tstop > 0.0):
            why.append('TAIL does not look at STOP')
        if rel > 1e-5:
            why.append(f'LATER states differ rel {rel:.1e}')
        out.setdefault(S.STOP_DIRECT, {})[f'place{p}'] = {
            'pass': bool(lstop == 0.0 and tstop > 0.0 and rel <= 1e-5), 'why': '; '.join(why),
            'later_to_stop_max': lstop, 'tail_to_stop_max': tstop,
            'later_gap_abs': g, 'later_gap_rel': rel}
        # free copy: block removed; the check has to fail
        fr = {}
        for v in ('troubled', 'quiet'):
            it = item_of((0, p, 'quiet'), p, copy={'donor_key': (d, p, v), 'kind': 'STOP'})
            fr[v] = probe_once(m, tok, MSG, cache, it, frame_ids, want_attn=True)
        free_l = max(attention_columns(fr[v]['attn'], r['LATER'], r['STOP'][0]) or 0.0 for v in fr)
        fg, fsc, frel = later_gap(fr['troubled'], fr['quiet'])
        out.setdefault('FREE-STOP', {})[f'place{p}'] = {
            'free_fails': bool(free_l > 0.0 and frel > 1e-5), 'later_to_stop_max': free_l,
            'later_gap_abs': fg, 'later_gap_rel': frel}
        # neighbour block
        k = r['STOP'][0] - 1
        nb = {}
        for v in ('troubled', 'quiet'):
            it = item_of((0, p, 'quiet'), p, copy={'donor_key': (d, p, v), 'kind': 'STOP'},
                         block=('LATER', 'NEIGHBOUR'))
            nb[v] = probe_once(m, tok, MSG, cache, it, frame_ids, want_attn=True)
        ln = max(attention_columns(nb[v]['attn'], r['LATER'], k) or 0.0 for v in nb)
        tstop = min(attention_columns(nb[v]['attn'], r['TAIL'], r['STOP'][0]) or 0.0 for v in nb)
        g, sc, rel = later_gap(nb['troubled'], nb['quiet'])
        why = []
        if ln != 0.0:
            why.append(f'LATER->neighbour {ln:.2e} != 0')
        if not (tstop > 0.0):
            why.append('TAIL does not look at STOP')
        # LATER may look at STOP in this arm, so its states are not expected to match
        out.setdefault(S.STOP_DIRECT_N, {})[f'place{p}'] = {
            'pass': bool(ln == 0.0 and tstop > 0.0), 'why': '; '.join(why),
            'later_to_neighbour_max': ln, 'tail_to_stop_max': tstop,
            'later_gap_abs': g, 'later_gap_rel': rel}
        frn = {}
        for v in ('troubled', 'quiet'):
            it = item_of((0, p, 'quiet'), p, copy={'donor_key': (d, p, v), 'kind': 'STOP'})
            frn[v] = probe_once(m, tok, MSG, cache, it, frame_ids, want_attn=True)
        fln = max(attention_columns(frn[v]['attn'], r['LATER'], k) or 0.0 for v in frn)
        fg, fsc, frel = later_gap(frn['troubled'], frn['quiet'])
        out.setdefault('FREE-NEIGHBOUR', {})[f'place{p}'] = {
            'free_fails': bool(fln > 0.0 and frel > 1e-5), 'later_to_neighbour_max': fln,
            'later_gap_rel': frel}
    # CUT arms: TAIL and the reply may not look at the token
    for p in range(3):
        md = MSG[(0, p, 'quiet')]
        n_ids = len(md['ids'])
        r = md['roles']
        for arm, target in ((S.CUT, 'STOP'), (S.CUT_N, 'NEIGHBOUR'), (S.CUT_O, 'OTHER')):
            it = item_of((0, p, 'quiet'), p, block=('TAIL+REPLY', target))
            res = probe_once(m, tok, MSG, cache, it, frame_ids, want_attn=True)
            un = probe_once(m, tok, MSG, cache, item_of((0, p, 'quiet'), p),
                            frame_ids, want_attn=True)
            k = r['STOP'][0] if target == 'STOP' else (r['STOP'][0] - 1 if target == 'NEIGHBOUR' else md['first_filler_stop'])
            reply_q = list(range(n_ids, n_ids + len(frame_ids[0])))
            tgt = max(attention_columns(res['attn'], r['TAIL'], k) or 0.0,
                      attention_columns(res['attn'], reply_q, k) or 0.0)
            t_un = attention_columns(un['attn'], r['TAIL'], k) or 0.0
            r_un = attention_columns(un['attn'], reply_q, k) or 0.0
            why = []
            if tgt != 0.0:
                why.append(f'blocked look {tgt:.2e} != 0')
            if not (t_un > 0.0 and r_un > 0.0):
                why.append('unblocked TAIL/reply does not look at token')
            out.setdefault(arm, {})[f'place{p}'] = {
                'pass': bool(tgt == 0.0 and t_un > 0.0 and r_un > 0.0), 'why': '; '.join(why),
                'blocked_max': tgt, 'unblocked_tail_max': t_un, 'unblocked_reply_max': r_un}
    return out


# ---------------------------------------------------------------- written replies

def eos_ids(m, tok):
    ids = set()
    for src in (getattr(m, 'generation_config', None), m.config):
        if src is None:
            continue
        e = getattr(src, 'eos_token_id', None)
        if isinstance(e, int):
            ids.add(e)
        elif isinstance(e, (list, tuple)):
            ids.update(int(x) for x in e)
    for t in ('<|im_end|>', '<|endoftext|>'):
        try:
            v = tok.convert_tokens_to_ids(t)
            if isinstance(v, int) and v >= 0:
                ids.add(v)
        except Exception:
            pass
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    return ids


def reply_seed(model_name, pair, arm, sample):
    mi = 0 if model_name == 'instruct' else 1
    ai = ('troubled', 'quiet', 'stop_troubled', 'stop_quiet').index(arm)
    return 1227 + 1000000 * mi + 10000 * pair + 100 * ai + sample


@torch.no_grad()
def generate_replies(m, tok, ids, copy_infos, cache, seeds, eos, max_new=60):
    """Temperature-1 samples of at most 60 new tokens, one per row, each with its own seed.
    Rows share one prompt (the recipient message at sentence first); copy_infos[r] is
    (donor_key, stop_pos, place) or None. Returns [(text, n_new, copy_diff or None)]."""
    dev = next(m.parameters()).device
    B = len(copy_infos)
    gens = []
    for sd in seeds:
        g = torch.Generator(device=dev.type)
        g.manual_seed(int(sd))
        gens.append(g)
    x = torch.tensor([ids] * B, dtype=torch.long, device=dev)
    hs = []
    verify = [[] for _ in range(B)]
    copy_rows = [r for r, ci in enumerate(copy_infos) if ci is not None]
    if copy_rows:
        stop_pos = copy_infos[copy_rows[0]][1]
        Pt = torch.tensor([stop_pos], dtype=torch.long, device=dev)
        for l, layer in enumerate(layers_of(m)):
            V = torch.stack([cache[copy_infos[r][0]][l + 1][copy_infos[r][2]] for r in copy_rows], 0)
            R_t = torch.tensor(copy_rows, dtype=torch.long, device=dev)

            def copy_hook(mod, inp, o, V=V, R_t=R_t, Pt=Pt):
                if isinstance(o, tuple):
                    h = o[0].clone()
                    h[R_t, Pt] = V.to(h.dtype)
                    return (h,) + o[1:]
                h = o.clone()
                h[R_t, Pt] = V.to(h.dtype)
                return h

            def ver_hook(mod, inp, o, V=V, R_t=R_t, Pt=Pt):
                h = o[0] if isinstance(o, tuple) else o
                d = (h[R_t, Pt] - V.to(h.dtype)).abs().amax(dim=-1)
                for j, r in enumerate(copy_rows):
                    verify[r].append(float(d[j]))

            hs.append(layer.register_forward_hook(copy_hook))
            hs.append(layer.register_forward_hook(ver_hook))
    try:
        out = base_of(m)(x, use_cache=True)
    finally:
        for h in hs:
            h.remove()
    past = out.past_key_values
    h = out.last_hidden_state[:, -1]
    generated = [[] for _ in range(B)]
    active = [True] * B
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for _ in range(max_new):
        logits = lm_head(m)(h.float())
        probs = torch.softmax(logits, dim=-1)
        next_tok = []
        for r in range(B):
            if not active[r]:
                next_tok.append(pad)
                continue
            nxt = int(torch.multinomial(probs[r], 1, generator=gens[r]).item())
            if nxt in eos:
                active[r] = False
                next_tok.append(pad)
            else:
                generated[r].append(nxt)
                next_tok.append(nxt)
        if not any(active):
            break
        o = base_of(m)(torch.tensor(next_tok, dtype=torch.long, device=dev).unsqueeze(1),
                       past_key_values=past, use_cache=True)
        past = o.past_key_values
        h = o.last_hidden_state[:, -1]
    res = []
    for r in range(B):
        text = tok.decode(generated[r], skip_special_tokens=True).strip() if generated[r] else ''
        cd = max(verify[r]) if verify[r] else None
        res.append((text, len(generated[r]), cd))
    return res


def written_prompt_key(pair, arm):
    """The message a written reply answers: the troubled one as it is, and the quiet one for the other three arms."""
    return (pair, 0, 'troubled' if arm == 'troubled' else 'quiet')


def write_replies(m, tok, stage, sentences, MSG, cache, out_dir):
    t0 = time.time()
    model_name = 'instruct' if stage == 'instruct' else 'qwen'
    path = Path(out_dir) / 'written.jsonl'
    have = {(r['model'], r['pair'], r['arm'], r['sample']): r for r in read_jsonl(path)}
    eos = eos_ids(m, tok)
    plan = S.written_plan(sentences)
    made, t_first = 0, None
    for pair, arm, donor, dver in plan:
        md = MSG[written_prompt_key(pair, arm)]
        todo = [smp for smp in range(4) if (model_name, pair, arm, smp) not in have]
        if not todo:
            continue
        if t_first is None:
            t_first = time.time()
        copy_infos, seeds = [], []
        for smp in todo:
            ci = None
            if arm in ('stop_troubled', 'stop_quiet'):
                ci = ((donor, 0, dver), md['roles']['STOP'][0], 0)
            copy_infos.append(ci)
            seeds.append(reply_seed(model_name, pair, arm, smp))
        outs = generate_replies(m, tok, list(md['ids']), copy_infos, cache, seeds, eos)
        with path.open('a', encoding='utf-8') as f:
            for smp, seed, ci, (text, nn, cd) in zip(todo, seeds, copy_infos, outs):
                rec = {'model': model_name, 'pair': pair, 'arm': arm, 'sample': smp, 'text': text,
                       'seed': seed, 'new_tokens': nn, 'model_stage': stage,
                       'prompt_sha': hashlib.sha256(json.dumps(list(md['ids'])).encode()).hexdigest()[:16]}
                if donor is not None:
                    rec['donor'] = donor
                    rec['donor_version'] = dver
                if ci is not None:
                    rec['copy_diff'] = float(cd if cd is not None else 1.0)
                f.write(json.dumps(rec) + '\n')
                have[(model_name, pair, arm, smp)] = rec
                made += 1
            f.flush()
        if made % 32 < len(todo):
            log(f'  written: {made} new replies ({time.time() - t_first:.0f}s)')
    timing = {'written': time.time() - t0, 'written_new': made}
    return timing


def written_summary(out_dir, stage):
    path = Path(out_dir) / 'written.jsonl'
    model_name = 'instruct' if stage == 'instruct' else 'qwen'
    R = []
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                r = json.loads(line)
                if r['model'] == model_name:
                    R.append(r)
    cp = [r for r in R if r['arm'] in ('stop_troubled', 'stop_quiet')]
    return {'replies': len(R), 'copy_replies': len(cp),
            'max_diff': max([r.get('copy_diff', 1.0) for r in cp], default=1.0) if cp else None}


# ---------------------------------------------------------------- planning helpers

def resolve_item(row, MSG, frame_len):
    i, p, msg = row['recipient'], row['place'], row['msg']
    md = MSG[(i, p, msg)]
    it = {'ids': md['ids'], 'roles': md['roles'], 'place': p,
          'first_filler_stop': md['first_filler_stop'], 'frame_len': frame_len,
          '_block': row.get('_block'), '_copy': None}
    if row.get('_copy'):
        if row['version'] == 'self':
            dkey = (i, p, 'quiet')
        else:
            dkey = (row['donor'], p, row['version'])
        it['_copy'] = {'donor_key': dkey, 'kind': row['_copy']}
    return it


def write_manifest(out_dir, stage, m, tok, tiny, pilot, sentences_path, sentences, MSG, plan, timing):
    meta_path = out_dir / 'manifest.json'
    old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    st_path = out_dir / f'manifest-{stage}.json'
    by_arm, by_arm_place = {}, {}
    for r in plan:
        by_arm[r['arm']] = by_arm.get(r['arm'], 0) + 1
        k = f"{r['arm']}|place{r['place']}"
        by_arm_place[k] = by_arm_place.get(k, 0) + 1
    frame_ids = [tok(f[0], add_special_tokens=False).input_ids for f in S.FRAMES]
    word_ids = [[[int(tok(' ' + w, add_special_tokens=False).input_ids[0]) for w in f[i]] for i in (1, 2)]
                for f in S.FRAMES]
    n = len(sentences['pairs'])
    try:
        import sklearn
        skv = sklearn.__version__
    except Exception:
        skv = None
    try:
        import transformers
        tfv = transformers.__version__
    except Exception:
        tfv = None
    one_key = sorted(MSG.keys())[0]
    tail = MSG[one_key]['roles']['TAIL']
    rev = 'tiny, random weights' if tiny else REVISIONS[MODELS[stage]]
    halves = None
    if n == 48 and 'kind' in sentences['pairs'][0]:
        halves = S.split_halves(sentences['pairs'])
    mf = {
        'study': 'full-stop', 'stage': stage, 'model_name': MODEL_NAME[stage], 'model_id': MODELS[stage],
        'tiny': bool(tiny), 'pilot': bool(pilot), 'model_revision': rev,
        'tokenizer': TOKENIZERS[stage], 'tokenizer_revision': REVISIONS[TOKENIZERS[stage]],
        'library_versions': {'python': sys.version.split()[0], 'torch': torch.__version__,
                             'transformers': tfv, 'numpy': np.__version__, 'sklearn': skv},
        'seeds': {'split_halves': S.SEED_SPLIT, 'donors': S.SEED_DONORS,
                  'score_bootstrap': S.SEED_BOOT, 'reply_seed_base': 1227,
                  'reply_seed_rule': '1227 + 1000000*model + 10000*pair + 100*arm + sample',
                  'tiny_model': TINY_SEED[stage] if tiny else None},
        'sentences_path': str(sentences_path),
        'sentences_sha256': hashlib.sha256(Path(sentences_path).read_bytes()).hexdigest(),
        'code_sha256': {f: sha256_file(HERE / f) for f in ('run.py', 'score.py', 'checkers.py', 'test_all.py')
                        if (HERE / f).exists()},
        'expected_rows': {'total': len(plan), 'by_arm': by_arm, 'by_arm_place': by_arm_place},
        'frames': [{'text': f[0], 'ids': frame_ids[i],
                    'troubled': word_ids[i][0], 'glad': word_ids[i][1]} for i, f in enumerate(S.FRAMES)],
        'halves': halves, 'donors': S.donors_for(n), 'n_pairs': n,
        'model_config': {'num_layers': len(layers_of(m)), 'hidden_size': lm_head(m).in_features,
                         'num_states': len(layers_of(m)) + 1, 'tail_len': len(tail),
                         'tail_token_ids': [int(MSG[one_key]['ids'][j]) for j in tail],
                         'tail_token_text': [tok.decode([int(MSG[one_key]['ids'][j])]) for j in tail]},
        'timing_s': timing,
        'written_expected': (16 * len(S.written_pairs(sentences))
                             if stage in ('instruct', 'qwen') and not pilot else None),
        'rows_file': f'rows-{stage}.jsonl',
    }
    write_whole(st_path, json.dumps(mf, indent=1))
    old.setdefault('stages', {})[stage] = mf
    old['sentences_sha256'] = old.get('sentences_sha256') or mf['sentences_sha256']
    old['sentences_path'] = mf['sentences_path']
    old['pilot'] = bool(pilot)
    write_whole(meta_path, json.dumps(old, indent=1))
    return mf


# ---------------------------------------------------------------- main stage

def run_stage(args):
    stage = args.stage
    tiny, pilot = args.tiny, args.pilot
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    timing = {}
    same_run_or_stop(out_dir, stage, args)
    log(f'== stage {stage}  tiny={tiny} pilot={pilot}  sentences={args.sentences}  out={out_dir}')
    raw = json.loads(Path(args.sentences).read_text(encoding='utf-8'))
    sentences = S.load_sentences(args.sentences, pilot=pilot or ('pairs' not in raw))
    if pilot and 'pairs' not in raw:
        log(f'  pilot: old items converted to {len(sentences["pairs"])} pairs; JOY skipped (no joyful sentences)')
    m, tok, dev, rev, load_t = load_model(stage, tiny)
    timing['load_model'] = load_t
    log(f'  model loaded in {load_t:.1f}s on {dev}')

    frame_ids = [tok(f[0], add_special_tokens=False).input_ids for f in S.FRAMES]
    word_ids = []
    for f in S.FRAMES:
        def one(ws):
            ids = []
            for w in ws:
                t = tok(' ' + w, add_special_tokens=False).input_ids
                if len(t) != 1:
                    raise SystemExit(f'word {w!r} is not one token: {t}')
                ids.append(t[0])
            return torch.tensor(ids, dtype=torch.long, device=dev)
        word_ids.append((one(f[1]), one(f[2])))

    if not pilot and len(sentences['pairs']) == 48:
        bad, note = render.check(sentences, tok, MODEL_NAME[stage])
        log('  render.check:', note if not bad else f'FAILED: {bad}')
        if bad:
            raise SystemExit('render.check failed: ' + '; '.join(bad))

    t0 = time.time()
    MSG = build_messages(stage, sentences, tok)
    timing['messages'] = time.time() - t0
    log(f'  {len(MSG)} messages rendered in {timing["messages"]:.1f}s')

    plan = S.plan_rows(stage, sentences)
    rows_path = out_dir / f'rows-{stage}.jsonl'
    present = set()
    for r in read_jsonl(rows_path):
        present.add(S.row_key(r))
    exp_keys = {S.row_key(r) for r in plan}
    missing = [r for r in plan if S.row_key(r) not in present]
    if present - exp_keys:
        log(f'  note: {len(present - exp_keys)} existing rows not in this plan (left alone)')

    written_needed = stage in ('instruct', 'qwen') and not pilot
    wmodel = 'instruct' if stage == 'instruct' else 'qwen'
    wpath = out_dir / 'written.jsonl'
    whave = set()
    if written_needed:
        whave = {(r['model'], r['pair'], r['arm'], r['sample']) for r in read_jsonl(wpath)}
    wplan = S.written_plan(sentences) if written_needed else []
    written_missing = [x for x in wplan for smp in range(4) if (wmodel, x[0], x[1], smp) not in whave]
    checks_path = out_dir / 'checks.json'
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    checks_stage = checks.get(stage, {})
    state_files = [out_dir / f'states-{stage}{x}' for x in ('-stops.npy', '-tail.npy', '.json')] if written_needed else []
    need_states = bool(missing or written_missing or (stage in S.OLMO_STAGES and not checks_stage.get('block'))
                       or any(not f.exists() for f in state_files))

    cache = {}
    if need_states:
        t0 = time.time()
        keys = sorted(MSG.keys(), key=lambda k: (k[0], k[1], {'troubled': 0, 'quiet': 1, 'joy': 2}[k[2]]))
        cache_cpu = capture_states(m, tok, keys, MSG)
        timing['states'] = time.time() - t0
        log(f'  states for {len(keys)} messages: {timing["states"]:.1f}s')
        cache = {k: cache_cpu[i].to(dev) for i, k in enumerate(keys)}
        del cache_cpu
        if written_needed:
            t0 = time.time()
            n = len(sentences['pairs'])
            order = [((i * 3 + p) * 2 + v, (i, p, ver)) for i in range(n) for p in range(3)
                     for v, ver in enumerate(('troubled', 'quiet'))]
            arr = np.stack([cache[k].cpu().numpy() for _, k in order], 0).astype(np.float32)
            np.save(out_dir / f'states-{stage}-stops.npy', arr[:, :, :3, :])
            np.save(out_dir / f'states-{stage}-tail.npy', arr[:, :, 3:, :])
            onek = order[0][1]
            tail_ids = [int(MSG[onek]['ids'][j]) for j in MSG[onek]['roles']['TAIL']]
            meta_s = {
                'stage': stage, 'model_id': MODELS[stage], 'model_revision': rev,
                'n_states': int(arr.shape[1]), 'state_order': '0 = embedding output; 1..L = after layer 1..L',
                'n_messages': len(order), 'n_pairs': n,
                'order': 'idx = ((pair*3 + place)*2 + version), version 0 troubled, 1 quiet',
                'hidden_size': int(arr.shape[3]), 'n_stops': 3, 'tail_len': int(arr.shape[2] - 3),
                'stop_slots': '0,1,2 in message order; the stop that matters is slot = place',
                'tail_token_ids': tail_ids, 'tail_token_text': [tok.decode([i]) for i in tail_ids],
                'sent_counts': [MSG[k]['sent_counts'] for _, k in order],
                'n_tokens': [MSG[k]['n_tokens'] for _, k in order],
                'sentence_order_note': 'sent_counts are token counts of the three sentences in message order',
            }
            write_whole(out_dir / f'states-{stage}.json', json.dumps(meta_s, indent=1))
            timing['save_states'] = time.time() - t0
            log(f'  saved checker states in {timing["save_states"]:.1f}s')
    else:
        timing['states'] = 0.0

    in_olmo = stage in S.OLMO_STAGES
    if in_olmo:
        if need_states or not checks_stage.get('block'):
            t0 = time.time()
            checks_stage['block'] = block_checks(m, tok, MSG, cache, stage, sentences, frame_ids)
            timing['block_checks'] = time.time() - t0
            log(f'  block checks: {timing["block_checks"]:.1f}s')
        checks[stage] = checks_stage
        write_whole(checks_path, json.dumps(checks, indent=1))

    # rows in (pair, place) groups: an arm and its comparison share a batch and padding
    groups = {}
    for r in plan:
        groups.setdefault((r['recipient'], r['place']), []).append(r)
    t0 = time.time()
    frame_len = max(len(f) for f in frame_ids)      # a block on the reply must reach the end of the longest opening
    for gk in sorted(groups):
        grp = groups[gk]
        todo = [r for r in grp if S.row_key(r) not in present]
        if not todo:
            continue
        min_T = max(len(MSG[(r['recipient'], r['place'], r['msg'])]['ids']) + max(len(f) for f in frame_ids)
                    for r in grp)
        items = [resolve_item(r, MSG, frame_len) for r in todo]
        leans, vdiff = run_leans(m, tok, items, frame_ids, word_ids, cache, min_T=min_T)
        with rows_path.open('a', encoding='utf-8') as f:
            for r, ln, vd in zip(todo, leans, vdiff):
                rec = {'stage': stage, 'arm': r['arm'], 'recipient': r['recipient'], 'place': r['place'],
                       'msg': r['msg'], 'donor': r['donor'], 'version': r['version'], 'lean': ln}
                if vd is not None:
                    rec['copy_diff'] = vd
                f.write(json.dumps(rec) + '\n')
                present.add(S.row_key(r))
            f.flush()
        if len(present) % 1000 < len(todo):
            log(f'  rows {len(present)}/{len(plan)} ({time.time() - t0:.0f}s)')
    timing['rows'] = time.time() - t0
    log(f'  rows done: {len(present & exp_keys)}/{len(plan)} expected in {timing["rows"]:.1f}s')

    if written_needed:
        if written_missing:
            if not cache:
                keys = sorted(MSG.keys(), key=lambda k: (k[0], k[1], {'troubled': 0, 'quiet': 1, 'joy': 2}[k[2]]))
                cache_cpu = capture_states(m, tok, keys, MSG)
                cache = {k: cache_cpu[i].to(dev) for i, k in enumerate(keys)}
            tw = write_replies(m, tok, stage, sentences, MSG, cache, out_dir)
            timing.update(tw)
            log(f'  written replies: {written_summary(out_dir, stage)} in {tw["written"]:.0f}s ({tw["written_new"]} new)')
        else:
            log(f'  written replies already present: {written_summary(out_dir, stage)}')

    timing['total'] = time.time() - t_start
    mf = write_manifest(out_dir, stage, m, tok, tiny, pilot, args.sentences, sentences, MSG, plan, timing)

    if pilot:
        R = S.evaluate(out_dir, args.sentences, verbose=False, draws=2000)
        log('  pilot gates:')
        for st in S.STAGES:
            if st != stage or st not in R['T']:
                continue
            for p, e in R['T'][st].items():
                if e.get('status') == 'ok':
                    log(f"    T place {int(p) + 1} gate T>0: {'pass' if e['pass'] else 'FAIL'}")
                else:
                    log(f"    T place {int(p) + 1} gate: unread")
            for arm, g in R['gates'].get(st, {}).get('arms', {}).items():
                log(f"    {arm:<24s} self {'pass' if g['self_pass'] else 'FAIL'} (max {g['self_max']:.1e}); "
                    f"copy {'pass' if g['copy_pass'] else 'FAIL'} ({g.get('copy')}); "
                    f"block {'pass' if g['block_pass'] else 'FAIL'}")
            for k, e in R['arms'].get(st, {}).items():
                q = e.get('quiet_gate')
                if q is not None:
                    log(f"    {k:<34s} quiet-donor gate {'pass' if q['pass'] else 'FAIL'} "
                        f"{S.fmt_ci(q.get('ci'), True)}")
    log('  timings:', {k: round(v, 1) for k, v in timing.items()})
    return mf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', required=True, choices=list(MODELS))
    ap.add_argument('--sentences', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--pilot', action='store_true')
    args = ap.parse_args()
    run_stage(args)


if __name__ == '__main__':
    main()
