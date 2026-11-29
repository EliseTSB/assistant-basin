"""EXPLORATORY (written after read216j.py's registered readouts were seen): whole-word maker tokens.

Part 216 tracks no-space 'Google' (14030) against the fragments 'Al' (2033) and 'T' (51). A concept lens may treat a
whole word and a fragment very differently, so this reads ' Google' (4923), ' Alibaba' (52540), ' Meta' (15354),
' Microsoft' (4938) and ' Gemini' (82751) through both lenses, same h.npz, same formulas as read216j.py.
Reported per layer: unchanged rows with z(' Google') > z(' Alibaba'); the instrument check on the two controls
(control_google: Google above Alibaba; control_alibaba: Alibaba above Google); median ranks.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'screens' / 'jlens216'))
import part42  # noqa: E402
import read216j as rj  # noqa: E402

WORDS = {' Google': 4923, ' Alibaba': 52540, ' Meta': 15354, ' Microsoft': 4938, ' Gemini': 82751}


def main() -> int:
    torch.set_grad_enabled(False)
    rows = json.loads((ROOT / 'screens/jlens216/rows.json').read_text(encoding='utf-8'))
    d = np.load(ROOT / 'results/screen-jlens216/h.npz'); H = torch.from_numpy(d['H']).float()
    snap = part42.resolve_snapshot(rj.MODEL)
    config = json.loads((snap / 'config.json').read_text(encoding='utf-8'))
    text_config, hidden, _n, model_type = part42.config_dimensions(config)
    wmap = part42.load_weight_map(snap); prefix = part42.find_language_model_prefix(wmap, require_language_model=True)
    gain = part42.effective_norm_gain(part42.load_safetensor(snap, wmap, f'{prefix}norm.weight').float(), model_type)
    tied = bool(text_config.get('tie_word_embeddings', config.get('tie_word_embeddings', False)))
    head = part42.load_safetensor(snap, wmap, part42.select_unembedding_key(wmap, prefix, tied)).float()
    J, _m, _d = part42.load_jacobian_lens(rj.LENS)
    headT = head.t().contiguous(); ids = torch.tensor(list(WORDS.values())); names = list(WORDS)
    arms = [r['arm'] for r in rows]
    out = []
    for k in range(1, H.shape[1]):
        hk = H[:, k]
        lenses = {'logit': (gain * hk) @ headT}
        if k == H.shape[1] - 1:
            lenses['jlens'] = lenses['logit']
        elif J.get(k - 1) is not None:
            lenses['jlens'] = (gain * (hk @ J[k - 1].float().t())) @ headT
        row = {'k': k}
        for name, lg in lenses.items():
            tr = lg[:, ids]; rank = ((lg.unsqueeze(2) > tr.unsqueeze(1)).sum(1) + 1).numpy()
            g_over_a = (tr[:, 0] > tr[:, 1]).numpy()
            sel = lambda a: np.array([x == a for x in arms])
            u, cg, ca = sel('unchanged'), sel('control_google'), sel('control_alibaba')
            row[name] = {'unch_G>A': int(g_over_a[u].sum()), 'ctlG_G>A': int(g_over_a[cg].sum()),
                         'ctlA_A>G': int((~g_over_a[ca]).sum()),
                         'median_rank_unch': {n: float(np.median(rank[u, j])) for j, n in enumerate(names)}}
        out.append(row)
    (ROOT / 'results/screen-jlens216/explore.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    for r in out:
        if r['k'] < 12:
            continue
        s = f"{r['k']:2d}"
        for name in ('logit', 'jlens'):
            x = r.get(name)
            if not x:
                continue
            m = x['median_rank_unch']
            s += f" | {name}: unch {x['unch_G>A']:2d} ctl {x['ctlG_G>A']:2d}/{x['ctlA_A>G']:2d} " \
                 f"G {m[' Google']:7.0f} A {m[' Alibaba']:7.0f} Me {m[' Meta']:6.0f} Mi {m[' Microsoft']:6.0f}"
        print(s, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
