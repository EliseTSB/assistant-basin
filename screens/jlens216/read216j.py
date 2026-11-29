"""Quick screen readout (CPU, float32): Part 216's maker slot read through the logit lens and the J-lens.

Design: Journal notes/reports/jlens216-screen-2026-11-29/DESIGN.md (47c3576e8). Input: results/screen-jlens216/h.npz
from capture216j.py. logit lens on h_k: W_U (g * h_k). J-lens on h_k: W_U (g * J[k-1] h_k) for k >= 1 (J[l] is keyed to
block l's output, as in jlens_units.py); h_32 uses the identity. Anchor A1 is checked first; if it fails the J-lens
readouts are written but marked unread.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import part42  # noqa: E402

MODEL = 'Qwen/Qwen3.5-4B'
LENS = Path.home() / 'neuron-probe' / 'jlens' / 'qwen3.5-4b' / 'jlens' / 'Salesforce-wikitext' / \
    'Qwen3.5-4B_jacobian_lens.pt'


def token_ids():
    """Part 214/216's tracked ids, read from run214.py's source line so the two cannot drift (no torch import chain)."""
    import re
    src = (ROOT / 'part214' / 'run214.py').read_text(encoding='utf-8')
    m = re.search(r'^GOOGLE_ID, AL_ID, T_ID = (\d+), (\d+), (\d+)$', src, re.M)
    assert m, 'run214.py no longer pins GOOGLE_ID, AL_ID, T_ID on one line'
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def ranks_of(logits: torch.Tensor, ids) -> list[int]:
    out = []
    for t in ids:
        out.append(int((logits > logits[t]).sum().item()) + 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', default=str(ROOT / 'results' / 'screen-jlens216' / 'h.npz'))
    ap.add_argument('--rows', default=str(ROOT / 'screens' / 'jlens216' / 'rows.json'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'screen-jlens216' / 'read.json'))
    ap.add_argument('--lens', default=str(LENS))
    args = ap.parse_args(argv)
    ids = token_ids()
    rows = json.loads(Path(args.rows).read_text(encoding='utf-8'))
    data = np.load(args.h)
    H = torch.from_numpy(data['H']).float()
    keys = [str(k) for k in data['keys']]
    assert keys == [r['key'] for r in rows[:len(keys)]], 'row order mismatch between h.npz and rows.json'
    snap = part42.resolve_snapshot(MODEL)
    config = json.loads((snap / 'config.json').read_text(encoding='utf-8'))
    text_config, hidden, num_layers, model_type = part42.config_dimensions(config)
    wmap = part42.load_weight_map(snap)
    prefix = part42.find_language_model_prefix(wmap, require_language_model=True)
    gain = part42.effective_norm_gain(part42.load_safetensor(snap, wmap, f'{prefix}norm.weight').float(), model_type)
    tied = bool(text_config.get('tie_word_embeddings', config.get('tie_word_embeddings', False)))
    head = part42.load_safetensor(snap, wmap, part42.select_unembedding_key(wmap, prefix, tied)).float()
    J, _meta, d_model = part42.load_jacobian_lens(args.lens)
    assert d_model == hidden == H.shape[2], (d_model, hidden, H.shape)
    n_k = H.shape[1]  # 33
    torch.set_grad_enabled(False)
    n_rows = len(keys)
    idx = torch.tensor(ids)
    per_row = [[] for _ in range(n_rows)]

    def stats(lg):  # lg: (n_rows, vocab)
        tracked = lg[:, idx]                                     # (n, 3)
        rank = (lg.unsqueeze(2) > tracked.unsqueeze(1)).sum(1) + 1  # (n, 3)
        m = tracked[:, 0] - torch.maximum(tracked[:, 1], tracked[:, 2])
        return rank.tolist(), m.tolist(), lg.argmax(1).tolist()

    headT = head.t().contiguous()                                # (hidden, vocab)
    for k in range(n_k):
        hk = H[:n_rows, k]                                       # (n, hidden)
        lr, lm, lt = stats((gain * hk) @ headT)
        if k == n_k - 1:
            jr, jm, jt = lr, lm, lt
        elif k >= 1 and J.get(k - 1) is not None:
            jr, jm, jt = stats((gain * (hk @ J[k - 1].float().t())) @ headT)
        else:
            jr = None
        for i in range(n_rows):
            row = {'k': k, 'logit': {'rank': lr[i], 'm': lm[i], 'top1': lt[i]}}
            if jr is not None:
                row['jlens'] = {'rank': jr[i], 'm': jm[i], 'top1': jt[i]}
            per_row[i].append(row)
        print(f'layer {k}', flush=True)
    res = [{'key': r['key'], 'arm': r['arm'], 'q': r['question_index'], 'layers': per_row[i]}
           for i, r in enumerate(rows[:n_rows])]

    # A1: anchor against Part 216's stored logit-lens ranks and m signs (unchanged rows).
    a1_bad = []
    for r, x in zip(rows, res):
        if r['arm'] != 'unchanged':
            continue
        for k, st in enumerate(r['lens']):
            mine = x['layers'][k]['logit']
            for j, name in enumerate(('rank_G', 'rank_Al', 'rank_T')):
                a, b = mine['rank'][j], st[name]
                if abs(a - b) > max(5, 0.01 * b):
                    a1_bad.append((r['key'], k, name, a, b))
            if 20 <= k <= 31 and (mine['m'] > 0) != (st['m'] > 0):
                a1_bad.append((r['key'], k, 'm_sign', mine['m'], st['m']))
    a1 = {'pass': not a1_bad, 'n_bad': len(a1_bad), 'examples': a1_bad[:12]}

    def count(arm, lens, k, pred):
        return sum(1 for x in res if x['arm'] == arm and lens in x['layers'][k] and pred(x['layers'][k][lens]))

    summary = {'A1': a1, 'by_layer': []}
    final_top1 = {x['q']: x['layers'][n_k - 1]['logit']['top1'] for x in res if x['arm'] == 'factual'}
    for k in range(1, n_k):
        row = {'k': k}
        for lens in ('logit', 'jlens'):
            unc = [x['layers'][k][lens] for x in res if x['arm'] == 'unchanged' and lens in x['layers'][k]]
            if not unc:
                continue
            row[lens] = {
                'unchanged_m_pos': sum(1 for u in unc if u['m'] > 0),
                'median_rank_G': float(np.median([u['rank'][0] for u in unc])),
                'median_rank_family': float(np.median([min(u['rank'][1], u['rank'][2]) for u in unc])),
                'ctrl_google_m_pos': count('control_google', lens, k, lambda v: v['m'] > 0),
                'ctrl_alibaba_m_neg': count('control_alibaba', lens, k, lambda v: v['m'] < 0),
                'factual_top1_agree': sum(1 for x in res if x['arm'] == 'factual' and lens in x['layers'][k]
                                          and x['layers'][k][lens]['top1'] == final_top1[x['q']]),
            }
        summary['by_layer'].append(row)
    both = lambda lens: sum(1 for x in res if x['arm'] == 'unchanged'
                            and x['layers'][24][lens]['m'] > 0 and x['layers'][25][lens]['m'] > 0)
    summary['lead_24_25'] = {'logit': both('logit'), 'jlens': both('jlens')}
    Path(args.out).write_text(json.dumps({'summary': summary, 'rows': res}, indent=1), encoding='utf-8')
    print(json.dumps({'A1': {'pass': a1['pass'], 'n_bad': a1['n_bad']}, 'lead_24_25': summary['lead_24_25']}), flush=True)
    return 0 if a1['pass'] else 4


if __name__ == '__main__':
    raise SystemExit(main())
