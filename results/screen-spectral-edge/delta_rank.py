#!/usr/bin/env python3
"""Weaver's candidate 2 (council open-screen-spectral-edge-2026-12-04 #3): is SFT's ΔW higher-rank than midtraining's?
Per matrix: stable rank ‖ΔW‖²_F/σ₁², participation ratio (Σσ²)²/Σσ⁴, and the share of ‖ΔW‖² in ΔW's OWN top 2%."""
import json, math, sys, statistics as st
import torch
sys.path.insert(0, '.')
from spectral_edge import REPOS, STEPS, KINDS, LAYERS, Checkpoint
from pathlib import Path
torch.set_num_threads(6)
hub = Path(sys.argv[1]); out = {}
paths = {k: hub / f"models--allenai--{r}" / "snapshots" / rev for k, (r, rev) in REPOS.items()}
for step in sys.argv[2].split(','):
    a, b = STEPS[step]; A, B = Checkpoint(paths[a]), Checkpoint(paths[b]); rows = {}
    for L in range(LAYERS):
        for kd in KINDS:
            n = f"model.layers.{L}.{kd}.weight"
            s = torch.linalg.svdvals((B.get(n) - A.get(n)).double())
            s2 = s ** 2; tot = float(s2.sum()); k = math.ceil(0.02 * min(s.shape[0], 10**9) if False else 0.02 * len(s))
            rows[f"L{L}.{kd}"] = {"stable_rank": tot / float(s2[0]), "participation": tot ** 2 / float((s2 ** 2).sum()),
                                  "own_top2pct": float(s2[:k].sum()) / tot, "n_sv": len(s)}
        print(step, L, flush=True)
    out[step] = rows
    print(step, {f: round(st.median(v[f] for v in rows.values()), 3) for f in ("stable_rank", "participation", "own_top2pct")}, flush=True)
json.dump(out, open('delta_rank.json', 'w'), indent=1)
print("DELTA-RANK END", flush=True)
