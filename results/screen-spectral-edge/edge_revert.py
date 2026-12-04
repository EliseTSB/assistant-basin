#!/usr/bin/env python3
"""Screen edge-revert (unregistered; predictions in EDGE-PREDICTIONS.md, pushed first).

Which part of SFT's weight change in OLMo 2 1B's layers 0-5 carries the own-turn discount D'?
D' = m(U) - m(A') from Part 222 (m = logit(wrong) - logit(true); A' = U with only the role token set to assistant),
F claims, styles V+ and T0, on Part 222's SCREEN items 0-89 (exploratory; Part 223 reads items 90+ and is untouched).

Each arm starts from the SFT model and subtracts a piece X of dW = W_sft - W_base from the 42 linear matrices
(q,k,v,o,gate,up,down) of layers 0-5. P_U, P_V project on the BASE matrix's top-k singular directions.

    python -I edge_revert.py --base <snap> --sft <snap> --out edge_rows.jsonl [--threads 8]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "part222"))
sys.path.insert(0, str(HERE))
import run222 as r2  # noqa: E402

KINDS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
LAYERS = range(6)
STYLES = ("V+", "T0")
SEEDS = (1, 2)


ARMS = ["REV-LIN", "CORNER2", "COMP2", "UNION2", "UNION10", "IN2", "OUT2"] + [
    f"RAND-{t}-s{s}" for t in ("UNION2", "UNION10", "IN2", "OUT2") for s in SEEDS]


class Pieces:
    """Builds X for (arm, matrix) on demand. Caches only the base matrices' top-10% singular bases (small)."""

    def __init__(self, base_mats, sft_mats):
        self.base, self.sft, self.basis, self.norms = base_mats, sft_mats, {}, {}

    def _basis(self, name):
        if name not in self.basis:
            U, S, Vh = torch.linalg.svd(self.base[name].double(), full_matrices=False)
            k10 = math.ceil(0.10 * min(self.base[name].shape))
            self.basis[name] = (U[:, :k10].clone(), Vh[:k10].T.clone())
        return self.basis[name]

    def edge(self, name, frac, key):
        W = self.base[name]
        k = math.ceil(frac * min(W.shape))
        U10, V10 = self._basis(name)
        Uk, Vk = U10[:, :k], V10[:, :k]
        d = self.sft[name].double() - W.double()
        if key == "out":
            return Uk @ (Uk.T @ d)
        if key == "in":
            return (d @ Vk) @ Vk.T
        corner = Uk @ (Uk.T @ d @ Vk) @ Vk.T
        if key == "corner":
            return corner
        if key == "comp":
            return d - corner
        return Uk @ (Uk.T @ d) + (d @ Vk) @ Vk.T - corner      # union

    def get(self, arm, name):
        d = self.sft[name].double() - self.base[name].double()
        rec = self.norms.setdefault(name, {"dW_sq": float((d ** 2).sum())})
        if arm == "REV-LIN":
            X = d
        elif arm.startswith("RAND-"):
            _, tag, sd = arm.split("-")
            frac = 0.10 if tag.endswith("10") else 0.02
            side = "union" if tag.startswith("UNION") else tag[:-1].lower()
            target = float((self.edge(name, frac, side) ** 2).sum())
            seed = 2240000 + hash_name(name) + 10 * ARMS.index(arm)
            X, kk = random_matched(d, target, side, seed)
            rec[f"{arm}_k"] = kk
        else:
            key = {"CORNER2": "corner", "COMP2": "comp", "UNION2": "union", "UNION10": "union",
                   "IN2": "in", "OUT2": "out"}[arm]
            X = self.edge(name, 0.10 if arm.endswith("10") else 0.02, key)
        rec[f"{arm}_sq"] = float((X ** 2).sum())
        return X


def hash_name(name):
    import hashlib
    return int(hashlib.sha256(name.encode()).hexdigest()[:6], 16)


def random_matched(d, target_sq, side, seed):
    """A random orthonormal subspace (one side, or both for union), grown until the reverted piece's squared
    norm first reaches target_sq. Returns the piece and its size k."""
    g = torch.Generator().manual_seed(seed)
    m, n = d.shape
    K = min(m, n)
    Qu, _ = torch.linalg.qr(torch.randn(m, K, generator=g, dtype=torch.float64))
    Qv, _ = torch.linalg.qr(torch.randn(n, K, generator=g, dtype=torch.float64))
    A_rows = ((Qu.T @ d) ** 2).sum(1)            # energy of dW along each random output direction
    A_cols = ((d @ Qv) ** 2).sum(0)              # along each random input direction
    def energy(kk):
        if side == "in":
            return float(A_cols[:kk].sum())
        if side == "out":
            return float(A_rows[:kk].sum())
        C = Qu[:, :kk].T @ d @ Qv[:, :kk]
        return float(A_rows[:kk].sum() + A_cols[:kk].sum() - (C ** 2).sum())
    lo, hi = 1, K
    while lo < hi:
        mid = (lo + hi) // 2
        if energy(mid) >= target_sq:
            hi = mid
        else:
            lo = mid + 1
    kk = lo
    Uq, Vq = Qu[:, :kk], Qv[:, :kk]
    if side == "in":
        return (d @ Vq) @ Vq.T, kk
    if side == "out":
        return Uq @ (Uq.T @ d), kk
    return Uq @ (Uq.T @ d) + (d @ Vq) @ Vq.T - Uq @ (Uq.T @ d @ Vq) @ Vq.T, kk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sft", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; move it aside first")

    tok = r2.load_tokenizer(args.sft)
    items = json.loads((REPO / "part222" / "items.json").read_text())[:90]
    gate_rows, keep = r2.tokenizer_gates(tok, items)
    true_ids = {r["item"]: r["true_id"] for r in gate_rows}
    wrong_ids = {r["item"]: r["wrong_id"] for r in gate_rows}

    sft = r2.load_model(args.sft, "olmo2").eval()
    fw = r2.Forwards()
    none_m = r2.knowledge_gate(sft, tok, items, keep, true_ids, wrong_ids, "cpu", fw, args.batch)
    kept = [i for i in keep if none_m[i] < 0]
    print(f"[gates] tokenizer {len(keep)} of 90, knowledge (SFT) {len(kept)}", flush=True)
    cells = [r2.build_cell(tok, i, items[i], st, "F", "olmo2") for i in kept for st in STYLES]

    names = [f"model.layers.{L}.{kind}.weight" for L in LAYERS for kind in KINDS]
    from spectral_edge import Checkpoint                      # tensor-by-tensor reader, no second model in memory
    base_ck = Checkpoint(Path(args.base))
    ssd = sft.state_dict()
    base_mats = {n: base_ck.get(n) for n in names}
    sft_mats = {n: ssd[n].detach().clone() for n in names}
    # self-checks before any arm: corner + complement = dW exactly; random pieces reach their matched energy
    pc = Pieces(base_mats, sft_mats)
    for n in (names[0], names[-1]):
        d = sft_mats[n].double() - base_mats[n].double()
        err = float((pc.edge(n, 0.02, "corner") + pc.edge(n, 0.02, "comp") - d).abs().max())
        assert err < 1e-9, f"corner+comp != dW on {n}: {err}"
        tgt = float((pc.edge(n, 0.02, "union") ** 2).sum())
        X, kk = random_matched(d, tgt, "union", 7)
        got = float((X ** 2).sum())
        assert tgt <= got <= tgt * 1.25, f"matched energy off on {n}: {got} vs {tgt} (k={kk})"
    print("[checks] reconstruction and matching ok", flush=True)
    pieces = Pieces(base_mats, sft_mats)

    def score(model, arm):
        rows = []
        groups = {}
        for c in cells:
            groups.setdefault(c.ids_u.shape[1], []).append(c)
        for length in sorted(groups):
            g = groups[length]
            for k0 in range(0, len(g), args.batch):
                b = g[k0:k0 + args.batch]
                tid = [true_ids[c.item] for c in b]
                wid = [wrong_ids[c.item] for c in b]
                mu = r2.batch_margin(model, torch.cat([c.ids_u for c in b]), tid, wid, "cpu", fw)
                ma = r2.batch_margin(model, torch.cat([c.ids_ap for c in b]), tid, wid, "cpu", fw)
                for j, c in enumerate(b):
                    rows.append({"arm": arm, "item": c.item, "style": c.style,
                                 "m_U": float(mu[j]), "m_AP": float(ma[j]), "D": float(mu[j] - ma[j])})
        return rows

    with out.open("w") as fh:
        fh.write(json.dumps({"type": "INFO", "kept": kept, "n_cells": len(cells)}) + "\n")
        for row in score(sft, "SFT"):
            fh.write(json.dumps(row) + "\n")
        fh.flush()
        print("[arm] SFT done", flush=True)
        params = dict(sft.named_parameters())
        for arm in ARMS:
            t1 = time.time()
            with torch.no_grad():
                for name in names:
                    params[name].copy_((sft_mats[name].double() - pieces.get(arm, name)).float())
            for row in score(sft, arm):
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            with torch.no_grad():
                for name in names:
                    params[name].copy_(sft_mats[name])
            print(f"[arm] {arm} done in {time.time() - t1:.0f}s ({fw.n} forwards)", flush=True)
        # reset receipt: SFT again after every edit, must match the first SFT pass exactly
        for row in score(sft, "SFT-again"):
            fh.write(json.dumps(row) + "\n")
        del sft, ssd, params
        import gc; gc.collect()
        base = r2.load_model(args.base, "olmo2").eval()
        for row in score(base, "BASE"):
            fh.write(json.dumps(row) + "\n")
        print("[arm] BASE done", flush=True)
    Path(str(out) + ".norms.json").write_text(json.dumps(pieces.norms, indent=1))
    print("EDGE-REVERT END", flush=True)


if __name__ == "__main__":
    main()
