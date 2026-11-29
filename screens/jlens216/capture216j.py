"""Quick screen (not a registered part): capture Qwen3.5-4B's residual h_0..h_32 at Part 216's read positions.

Design: Journal notes/reports/jlens216-screen-2026-11-29/DESIGN.md (commit 47c3576e8). Same model, revision, dtype,
eager attention and batch 1 as Part 216 (run214.load_rig), the exact stored sequence_token_ids, and Part 216's own
capture hooks (run216.install_capture): h_0 = embedding output, h_{l+1} = block l's output.
Run on the Arc through tools/launch_arc.py as part 999.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / 'part216', ROOT / 'part214'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import neuron_report as nr  # noqa: E402
import run214  # noqa: E402
import run216  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', default=str(ROOT / 'screens' / 'jlens216' / 'rows.json'))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'screen-jlens216'))
    ap.add_argument('--device', default='xpu')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(Path(args.rows).read_text(encoding='utf-8'))
    if args.limit:
        rows = rows[:args.limit]
    t0 = time.time()
    print(f'jlens216 capture: {len(rows)} rows, loading model', flush=True)
    model, _tok, load = run214.load_rig(args)
    kc = run214.kernel_check(load)
    print(f'kernel check pass={kc.get("pass")}', flush=True)
    if not kc.get('pass'):
        (out / 'run.json').write_text(json.dumps({'status': 'refused', 'kernel_check': kc, 'load': load},
                                                 indent=1, default=str), encoding='utf-8')
        print('STOP: kernel check failed', flush=True)
        return 2
    _name, layers, _norm = nr.find_text_layers(model)
    n = len(layers)
    hidden = int(model.config.hidden_size) if hasattr(model.config, 'hidden_size') else None
    device = next(model.parameters()).device
    H = None
    for i, r in enumerate(rows):
        store, handles = run216.install_capture(model, layers, int(r['read_position']), [])
        try:
            with torch.no_grad():
                model(input_ids=torch.tensor([r['seq']], dtype=torch.long, device=device), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        vecs = [store['residual']['h0']] + [store['residual'][f'L{li}:add2'] for li in range(n)]
        arr = torch.stack(vecs).float().cpu().numpy().astype(np.float32)
        if not np.isfinite(arr).all():
            print(f'STOP: non-finite residual on row {r["key"]}', flush=True)
            return 3
        if H is None:
            H = np.zeros((len(rows),) + arr.shape, dtype=np.float32)
        H[i] = arr
        if (i + 1) % 8 == 0 or i + 1 == len(rows):
            print(f'row {i + 1}/{len(rows)} ({time.time() - t0:.0f} s)', flush=True)
    np.savez(str(out / 'h.npz'), H=H, keys=np.array([r['key'] for r in rows]))
    (out / 'run.json').write_text(json.dumps({
        'status': 'complete', 'n_rows': len(rows), 'n_blocks': n, 'hidden_size': hidden,
        'kernel_check': kc, 'load': load, 'device': str(device), 'torch': torch.__version__,
        'seconds': round(time.time() - t0, 1)}, indent=1, default=str), encoding='utf-8')
    print(f'jlens216 capture done: {len(rows)} rows in {time.time() - t0:.0f} s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
