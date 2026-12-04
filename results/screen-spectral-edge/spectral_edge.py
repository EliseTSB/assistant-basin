#!/usr/bin/env python3
"""Screen spectral-edge: share of each OLMo 2 1B training step's weight change that lands in the
previous model's top singular directions. Predictions: PREDICTIONS.md (pushed before this ran).

    python -I spectral_edge.py --hub /mnt/e/neuron-probe/hf/hub --out results.json [--threads 6]

Reads tensors one at a time (safetensors, sharded safetensors, or pytorch_model.bin by mmap), float32, CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

REPOS = {
    "base": ("OLMo-2-0425-1B", "f83cd641d4f00954eb25c781e0ac360debb3239e"),
    "sft": ("OLMo-2-0425-1B-SFT", "0d85a3d037876ce6ac7d4311d994400fc66ac27f"),
    "dpo": ("OLMo-2-0425-1B-DPO", "c4b0485961ab24c2433b090f3b922f0913a9290f"),
    "instruct": ("OLMo-2-0425-1B-Instruct", "48d788eca847d4d7548f375ad03d3c9312f6139e"),
    "mid12k": ("OLMo-2-0425-1B", "1c3599f7b4042ce2a39c5777ff4047f2a84f871e"),
    "pre1430k": ("OLMo-2-0425-1B", "22738a97eabcd7523be1a56eaa1745bc60e9781c"),
    "pre1907k": ("OLMo-2-0425-1B", "9d3e43659f00c17e6da23cf32333afd1fc39fa1a"),
}
STEPS = {  # name: (before, after)
    "D1_base_sft": ("base", "sft"),
    "D2_sft_dpo": ("sft", "dpo"),
    "D3_dpo_instruct": ("dpo", "instruct"),
    "D_mid": ("mid12k", "base"),
    "D_pre": ("pre1430k", "pre1907k"),
}
KINDS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
LAYERS = 16
FRACS = (0.02, 0.10)


class Checkpoint:
    """Lazy tensor access for one snapshot directory."""

    def __init__(self, path: Path):
        self.path = path
        self._st = {}
        self._bin = None
        idx = path / "model.safetensors.index.json"
        if idx.exists():
            self.map = json.loads(idx.read_text())["weight_map"]
        elif (path / "model.safetensors").exists():
            self.map = None
        elif (path / "pytorch_model.bin").exists():
            self._bin = torch.load(path / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
            self.map = None
        else:
            raise SystemExit(f"no weights in {path}")

    def get(self, name: str) -> torch.Tensor:
        if self._bin is not None:
            return self._bin[name].to(torch.float32).clone()
        from safetensors import safe_open
        file = self.map[name] if self.map else "model.safetensors"
        if file not in self._st:
            self._st[file] = safe_open(str(self.path / file), framework="pt")
        return self._st[file].get_tensor(name).to(torch.float32).clone()


def fractions(W: torch.Tensor, dW: torch.Tensor, U: torch.Tensor, Vh: torch.Tensor) -> dict:
    m, n = W.shape
    total = float((dW.double() ** 2).sum())
    out = {"dW_fro": math.sqrt(total), "W_fro": float(torch.linalg.norm(W)), "rel": math.sqrt(total) / float(torch.linalg.norm(W))}
    for frac in FRACS:
        k = math.ceil(frac * min(m, n))
        Uk, Vk = U[:, :k], Vh[:k, :].T
        corner = float(((Uk.T @ dW @ Vk).double() ** 2).sum())
        left = float(((Uk.T @ dW).double() ** 2).sum())
        right = float(((dW @ Vk).double() ** 2).sum())
        c_corner, c_left, c_right = k * k / (m * n), k / m, k / n
        tag = f"{int(frac * 100)}pct"
        out[tag] = {"k": k, "corner": corner / total, "corner_chance": c_corner, "R": corner / total / c_corner,
                    "out_side": left / total, "out_R": left / total / c_left,
                    "in_side": right / total, "in_R": right / total / c_right}
    return out


def null_check(ckpt: Checkpoint, draws: int = 20) -> dict:
    """Random Gaussian dW against real reference matrices of each shape: R must be ~1."""
    res = {}
    gen = torch.Generator().manual_seed(20261204)
    for kind in ("self_attn.q_proj", "mlp.gate_proj", "mlp.down_proj"):
        W = ckpt.get(f"model.layers.0.{kind}.weight")
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        Rs = []
        for _ in range(draws):
            dW = torch.randn(W.shape, generator=gen)
            Rs.append(fractions(W, dW, U, Vh)["2pct"]["R"])
        Rs.sort()
        res[f"{kind} {tuple(W.shape)}"] = {"median_R": Rs[len(Rs) // 2], "min": Rs[0], "max": Rs[-1]}
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hub", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--steps", default=",".join(STEPS))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    hub = Path(args.hub)
    paths = {k: hub / f"models--allenai--{r}" / "snapshots" / rev for k, (r, rev) in REPOS.items()}
    for k, p in paths.items():
        if not p.is_dir():
            raise SystemExit(f"missing snapshot {k}: {p}")
    out_path = Path(args.out)
    result = json.loads(out_path.read_text()) if out_path.exists() else {"repos": REPOS, "steps": {}}

    if "null" not in result:
        result["null"] = null_check(Checkpoint(paths["base"]))
        print("null check", json.dumps(result["null"]), flush=True)
        for v in result["null"].values():
            if not 0.7 <= v["median_R"] <= 1.3:
                raise SystemExit(f"NULL CHECK FAILED: {result['null']}")
        out_path.write_text(json.dumps(result, indent=1))

    for step in args.steps.split(","):
        before, after = STEPS[step]
        rows = result["steps"].setdefault(step, {})
        A, B = Checkpoint(paths[before]), Checkpoint(paths[after])
        t0 = time.time()
        for layer in range(LAYERS):
            for kind in KINDS:
                key = f"L{layer}.{kind}"
                if key in rows:
                    continue
                name = f"model.layers.{layer}.{kind}.weight"
                W, W2 = A.get(name), B.get(name)
                if W.shape != W2.shape:
                    raise SystemExit(f"shape mismatch {step} {name}")
                dW = W2 - W
                if float(dW.abs().max()) == 0.0:
                    rows[key] = {"zero": True}
                    continue
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                rows[key] = fractions(W, dW, U, Vh)
            out_path.write_text(json.dumps(result, indent=1))
            print(f"{step} layer {layer} done ({time.time() - t0:.0f}s)", flush=True)
        print(f"STEP-END {step}", flush=True)
    print("SPECTRAL-EDGE END", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
