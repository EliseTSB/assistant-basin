#!/usr/bin/env python3
"""Vesper's weight-decay check (council open-screen-spectral-edge-2026-12-04 #4), on all 112 matrices per step.
cos(ΔW, W); R_orth = corner ratio of ΔW with its component along W removed; R_off = corner ratio counting only the
off-diagonal entries of U_kᵀ ΔW V_k (immune to any rescaling of W's own top singular values), chance k(k-1)/(mn)."""
import json, math, sys, statistics as st
import torch
sys.path.insert(0, '.')
from spectral_edge import REPOS, STEPS, KINDS, LAYERS, Checkpoint
from pathlib import Path
torch.set_num_threads(6)
hub = Path(sys.argv[1]); out = {}
paths = {k: hub / f"models--allenai--{r}" / "snapshots" / rev for k, (r, rev) in REPOS.items()}
for step in STEPS:
    a, b = STEPS[step]; A, B = Checkpoint(paths[a]), Checkpoint(paths[b]); rows = {}
    for L in range(LAYERS):
        for kd in KINDS:
            n = f"model.layers.{L}.{kd}.weight"
            W = A.get(n).double(); dW = B.get(n).double() - W
            m, nn = W.shape; k = math.ceil(0.02 * min(m, nn))
            U, S, Vh = torch.linalg.svd(W, full_matrices=False); Uk, Vk = U[:, :k], Vh[:k].T
            cos = float((dW * W).sum() / (dW.norm() * W.norm()))
            orth = dW - (dW * W).sum() / (W * W).sum() * W
            C = Uk.T @ orth @ Vk
            r_orth = float((C ** 2).sum() / (orth ** 2).sum()) / (k * k / (m * nn))
            Craw = Uk.T @ dW @ Vk
            off = float((Craw ** 2).sum() - (torch.diagonal(Craw) ** 2).sum())
            r_off = off / float((dW ** 2).sum()) / (k * (k - 1) / (m * nn))
            rows[f"L{L}.{kd}"] = {"cos": cos, "norm_ratio": float((W + dW).norm() / W.norm()), "R_orth": r_orth, "R_off": r_off,
                                  "diag_share_of_corner": float((torch.diagonal(Craw) ** 2).sum() / (Craw ** 2).sum())}
        print(step, L, flush=True)
    out[step] = rows
    print(step, {f: round(st.median(v[f] for v in rows.values()), 4) for f in ("cos", "norm_ratio", "R_orth", "R_off", "diag_share_of_corner")}, flush=True)
json.dump(out, open('decay_check.json', 'w'), indent=1)
print("DECAY-CHECK END", flush=True)
