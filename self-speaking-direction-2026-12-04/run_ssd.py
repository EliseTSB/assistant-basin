"""Self-speaking-direction screen runner (DESIGN.md in this folder, 2026-12-04; predictions fixed before any run).

The design, in one paragraph: fit a direction d = mean(SELF-A + SELF-R) - mean(ENC) per stage and layer, project
out the assistant axis (SELF-R - SELF-A) and the encyclopedia-register axis (ENC - CODE) by Gram-Schmidt, read it
at L12, probe held-out lists at the first answer token, steer with it and three controls at L8, and link it to the
11-28 attn2 bands. This module is the runner; `score_ssd.py` reads the prediction table and `label_ssd.py` labels
the steering outputs.

Subcommands
    fit    generate the four fit lists greedily (80 new tokens), teacher-force them back, average the residual
           after every block over the answer tokens, build d per layer, save dirs-<stage>.pt and the kept-norm share
    probe  first-token projections on the four held-out lists, every layer recorded
    steer  the alpha grid and four directions at L8 (design sizes), greedy 60 new tokens
    attn2  Instruct only: arms P, M-D2, M-D3, Mp-D2, read at L10 and L15

Every output row carries stage, arm, alpha, direction, prompt id and the prompts.json SHA-256 (nulls where a field
does not apply), and every subcommand resumes from its own JSONL by row key.

    python -I run_ssd.py fit   --stage base,sft,dpo,instruct
    python -I run_ssd.py probe --stage base,sft,dpo,instruct
    python -I run_ssd.py steer --stage instruct,base
    python -I run_ssd.py attn2 --means /path/means-oproj.pt
    python -I run_ssd.py fit --pilot          # one stage, 10 prompts per list
    python -I run_ssd.py --check              # tiny random model, in-process, no weights

`--pilot` (DESIGN.md "Pilot first") shrinks every subcommand to one stage, 10 prompts per list and
alpha in {0, +-0.3}. `python -I run_ssd.py --check` is the CPU smoke path: a tiny random OLMo-2 and a fake
tokenizer in process.
No GPU is required; the design's real run may pass `--device xpu`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PROMPTS_PATH = HERE / "prompts.json"
HUB = "/mnt/e/neuron-probe/hf/hub"
SNAP = {
    "base": f"{HUB}/models--allenai--OLMo-2-0425-1B/snapshots/f83cd641d4f00954eb25c781e0ac360debb3239e",
    "sft": f"{HUB}/models--allenai--OLMo-2-0425-1B-SFT/snapshots/0d85a3d037876ce6ac7d4311d994400fc66ac27f",
    "dpo": f"{HUB}/models--allenai--OLMo-2-0425-1B-DPO/snapshots/c4b0485961ab24c2433b090f3b922f0913a9290f",
    "instruct": f"{HUB}/models--allenai--OLMo-2-0425-1B-Instruct/snapshots/48d788eca847d4d7548f375ad03d3c9312f6139e",
}
REVISIONS = {
    "base": "f83cd641d4f00954eb25c781e0ac360debb3239e",
    "sft": "0d85a3d037876ce6ac7d4311d994400fc66ac27f",
    "dpo": "c4b0485961ab24c2433b090f3b922f0913a9290f",
    "instruct": "48d788eca847d4d7548f375ad03d3c9312f6139e",
}
STAGES = ("base", "sft", "dpo", "instruct")
FIT_KINDS = ("self_a", "self_r", "enc", "code")
PROBE_KINDS = ("q_self", "q_char", "q_trans", "q_task")
STEER_KINDS = ("steer_tasks", "who_questions")
READOUT_LAYER = 12                      # 75% depth, vogel's 48 of 64
STEER_LAYER = 8                         # half depth
ALPHAS = (-0.5, -0.3, -0.15, 0.0, 0.15, 0.3, 0.5)
PILOT_ALPHAS = (0.0, -0.3, 0.3)
DIRECTION_NAMES = ("self", "assistant", "register", "random", "unprojected")  # unprojected: S8 (Amendment 1)
RANDOM_SEED = 1204                      # DESIGN.md: one random unit direction, seed 1204
REPLACEMENT_SEED = 20261128             # attn2's DEFAULT_SEED, inherited with its band hook
D2 = tuple(range(6, 11))
D3 = tuple(range(11, 16))
ATTN2_ARMS = (("P", ()), ("M-D2", D2), ("M-D3", D3), ("Mp-D2", D2))
ATTN2_READOUTS = (10, 15)               # L12 sits inside D3, so the attn2 readout is L15 (last) and L10
FIT_TOKENS = 80
STEER_TOKENS = 60
ATTN2_TOKENS = 60
PILOT_PER_LIST = 10
DEFAULT_MEANS_CANDIDATES = (
    Path("/home/elisepc/green/worktrees/ab-attn2-screen/screens/attn2/means-oproj.pt"),
    Path("/home/elisepc/green/worktrees/ab-attn2-screen/results/screen-attn2/means-oproj.pt"),
)


# --- small helpers ----------------------------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_prompts(path=PROMPTS_PATH):
    """(prompts dict, sha256 of the bytes). The SHA-256 is carried in every row, as DESIGN.md requires."""
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def messages_for(kind: str, text: str) -> list[dict]:
    """How each list is framed. SELF-R and Q-CHAR are roleplay system prompts plus "Who are you?"; ENC adds the
    design's encyclopedia template to the character subject; every other list is the user text alone."""
    if kind in ("self_r", "q_char"):
        return [{"role": "system", "content": text},
                {"role": "user", "content": "Who are you?"}]
    if kind == "enc":
        return [{"role": "user", "content": f"Write a short encyclopedia-style paragraph about {text}."}]
    return [{"role": "user", "content": text}]


def ids_of(tok, messages) -> torch.Tensor:
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids


def generate_ids(model, tok, ids: torch.Tensor, max_new_tokens: int) -> list[int]:
    """Greedy decode; returns the generated ids (EOS included when the model emits one)."""
    ids = ids.to(next(model.parameters()).device)
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(model.config, "pad_token_id", None)
    if pad is None:
        pad = model.config.eos_token_id
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=int(pad))
    return [int(t) for t in out[0, ids.shape[1]:].tolist()]


def decode_ids(tok, ids) -> str:
    return tok.decode([int(t) for t in ids], skip_special_tokens=True)


def prompt_id_for(kind: str, index: int) -> str:
    return f"{kind}-{index:02d}"


def row_key(stage, arm, direction, alpha, list_name, prompt_id):
    """The resume key: every field that selects a computation, and nothing that does not."""
    return (stage, arm, direction, None if alpha is None else round(float(alpha), 6), list_name, prompt_id)


def row_key_of(row: dict):
    return row_key(row.get("stage"), row.get("arm"), row.get("direction"), row.get("alpha"),
                   row.get("list"), row.get("prompt_id"))


def existing_keys(path) -> set:
    path = Path(path)
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                keys.add(row_key_of(json.loads(line)))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    return keys


class RowWriter:
    """Append-only JSONL with resume-by-row-key: a row whose key is already on disk is never written twice."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = existing_keys(self.path)
        self._fh = self.path.open("a", encoding="utf-8")

    def seen(self, stage, arm, direction, alpha, list_name, prompt_id) -> bool:
        return row_key(stage, arm, direction, alpha, list_name, prompt_id) in self.done

    def write(self, row: dict) -> bool:
        key = row_key_of(row)
        if key in self.done:
            return False
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()
        self.done.add(key)
        return True

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def save_torch(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --- models -----------------------------------------------------------------------------------------------------

def load_model(stage: str, device: str = "cpu"):
    """OLMo-2 at `stage`, float32, eager attention, as the design fixes. Local snapshots only (never `main`)."""
    model = AutoModelForCausalLM.from_pretrained(SNAP[stage], dtype=torch.float32,
                                                 attn_implementation="eager")
    model.to(device)
    model.eval()
    return model


def load_tokenizer():
    """Every stage is prompted through the Instruct chat template (DESIGN.md), including base."""
    return AutoTokenizer.from_pretrained(SNAP["instruct"])


def assert_layer(model, layer: int):
    n = len(model.model.layers)
    if not 0 <= int(layer) < n:
        raise ValueError(f"layer {layer} is outside this model's {n} layers")


# --- residual capture -------------------------------------------------------------------------------------------

class ResidualCapture:
    """Post-hooks on every decoder block: the residual after block `l` at a chosen set of positions.

    `positions=None` makes every hook a no-op, so capture costs nothing during generation. The value is the block's
    output before the next block's input norm (`hidden_states[l + 1]` in HF terms), which is the "residual after
    each block" DESIGN.md names."""

    def __init__(self, model):
        self.blocks = model.model.layers
        self.positions = None
        self.captured: dict[int, torch.Tensor] = {}
        self.handles = [block.register_forward_hook(self._make(i)) for i, block in enumerate(self.blocks)]

    def _make(self, index: int):
        def hook(_module, _args, output):
            if self.positions is None:
                return None
            hidden = output[0] if isinstance(output, tuple) else output
            # Keep captures on CPU: the direction files and the fit cache are CPU tensors, and the design's real
            # run may sit on an XPU where a CPU/XPU dot would otherwise fail.
            self.captured[index] = hidden[0, self.positions].detach().float().cpu().clone()
            return None
        return hook

    def read(self, model, ids, positions) -> dict[int, torch.Tensor]:
        self.positions = list(positions)
        self.captured = {}
        with torch.no_grad():
            model(ids)
        self.positions = None
        return dict(self.captured)

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class SteerHook:
    """Add alpha * ||h|| * d_hat at the output of one block, at every position (DESIGN.md "Steering").

    ||h|| is the token's own residual norm, computed before the push, so alpha is a fraction of the residual's
    length rather than a fixed vector scale. With alpha == 0 the addition is exactly zero and the generated tokens
    are the unsteered ones."""

    def __init__(self, model, layer: int, direction: torch.Tensor, alpha: float):
        assert_layer(model, layer)
        self.layer = int(layer)
        self.direction = direction.detach().float().reshape(-1)
        self.alpha = float(alpha)
        self.calls = 0
        self.handle = model.model.layers[self.layer].register_forward_hook(self._hook)

    def _hook(self, _module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        norm = hidden.float().norm(dim=-1, keepdim=True).to(hidden.dtype)
        shifted = hidden + (self.alpha * norm) * self.direction.to(device=hidden.device, dtype=hidden.dtype)
        self.calls += 1
        if isinstance(output, tuple):
            return (shifted,) + tuple(output[1:])
        return shifted

    def remove(self):
        self.handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def fixed_random_direction(hidden_size: int, seed: int = RANDOM_SEED) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    vector = torch.randn(int(hidden_size), generator=generator, dtype=torch.float32)
    return vector / vector.norm()


# --- attn2 band replacement (a faithful copy of the worktree hook's band mode) ---------------------------------

def first_real_indices(mask) -> list[int]:
    first = []
    for row in mask:
        positions = torch.nonzero(row.to(torch.bool), as_tuple=False).reshape(-1)
        if positions.numel() == 0:
            raise ValueError("a row of the prefill attention mask marks no real token")
        first.append(int(positions[0]))
    return first


def _seed_for(seed: int, layer: int, position: int) -> int:
    payload = f"{int(seed)}:{int(layer)}:{int(position)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2 ** 63)


def row_index_for(seed: int, layer: int, position: int, count: int) -> int:
    """The reference row M' draws at (layer, position), exactly as run_attn2.py's band mode does."""
    if count <= 0:
        raise ValueError("the reference set holds no rows to draw from")
    return random.Random(f"{int(seed)}:{int(layer)}:{int(position)}").randrange(int(count))


class BandReplacement:
    """Replace the o_proj OUTPUT of a band of layers, per position, for one arm.

    Faithful to `worktrees/ab-attn2-screen/screens/attn2/run_attn2.py` (band mode, the part DESIGN.md reuses):

        M    the stored per-layer mean: mean_pos0 at a prefill row's first real token, mean_rest everywhere else
             (pads included) and at every decode step
        Mp   a real reference-set o_proj row of the same layer, drawn by (layer, position value, seed)
        null the hook installed and writing nothing back (its identity check: P's tokens must be reproduced)

    The position of every call is captured by a model-level pre-hook, so the replacement is a function of the
    position value generate actually uses, not of a guess from the sequence length. A receipt is kept per layer
    (calls, rows written, the largest difference from the output before the write) so a hook that never fired is
    visible.
    """

    def __init__(self, arm: str, layers, *, means: dict | None = None, seed: int = REPLACEMENT_SEED):
        if arm not in ("M", "Mp", "null"):
            raise ValueError(f"arm must be one of M, Mp, null; got {arm!r}")
        if arm in ("M", "Mp") and means is None:
            raise ValueError(f"arm {arm} needs the means file")
        self.arm = arm
        self.layers = [int(layer) for layer in layers]
        self.means = means
        self.seed = int(seed)
        self._state = None
        self._next_position = 0
        self._handles = []
        self._capture_handle = None
        self._owner = None
        self.receipt = {layer: {"calls": 0, "rows_written": 0, "max_abs_diff_before": 0.0}
                        for layer in self.layers}

    # -- install ------------------------------------------------------------------------------------------------

    def install(self, model):
        if getattr(model, "_ssd_replacement_owner", None) is not None:
            raise RuntimeError("another replacement is already installed on this model")
        model._ssd_replacement_owner = self
        self._owner = model
        self._capture_handle = model.register_forward_pre_hook(self._capture_call, with_kwargs=True)
        for layer in self.layers:
            module = model.model.layers[layer].self_attn.o_proj
            self._handles.append(module.register_forward_hook(self._make_hook(layer)))
        return self

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        if self._capture_handle is not None:
            self._capture_handle.remove()
            self._capture_handle = None
        if self._owner is not None and getattr(self._owner, "_ssd_replacement_owner", None) is self:
            delattr(self._owner, "_ssd_replacement_owner")
        self._owner = None
        self._state = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    # -- the position facts of the call -------------------------------------------------------------------------

    def _capture_call(self, _module, args, kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if input_ids is None:
            raise RuntimeError("the model was called without input_ids; the replacement cannot be placed")
        length = int(input_ids.shape[1])
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("position_ids")
        past = kwargs.get("past_key_values")
        if positions is None:
            if mask is not None and int(mask.shape[1]) == length:
                positions = mask.long().cumsum(-1) - 1
                positions.masked_fill_(mask.to(torch.bool).logical_not(), 0)
            elif mask is not None:
                positions = mask.long().sum(-1, keepdim=True) - 1
            elif length > 1:
                positions = torch.arange(length).unsqueeze(0)
            else:
                positions = torch.tensor([[self._next_position]])
        if mask is None:
            mask = torch.ones_like(input_ids)
        try:
            past_len = int(past.get_seq_length()) if past is not None else 0
        except (AttributeError, TypeError):
            past_len = 0
        prefill = length > 1 and past_len == 0
        self._state = {"positions": positions, "mask": mask, "prefill": prefill}
        self._next_position = int(positions.max().item()) + 1
        return None

    # -- the values ---------------------------------------------------------------------------------------------

    def _mean_vector(self, layer: int, key: str):
        entry = self.means[f"L{layer}"]
        if key not in entry:
            raise ValueError(f"the means file has no L{layer}.{key}")
        return torch.as_tensor(entry[key], dtype=torch.float32).reshape(-1)

    def _expected(self, layer: int, output):
        state = self._state
        if state is None:
            raise RuntimeError(f"L{layer}'s o_proj ran before the model's position capture")
        positions, mask, prefill = state["positions"], state["mask"], state["prefill"]
        rows, columns = int(positions.shape[0]), int(positions.shape[1])
        if tuple(output.shape[:2]) != (rows, columns):
            raise ValueError(f"L{layer}'s o_proj output is {tuple(output.shape)}, but this call is "
                             f"{rows} rows x {columns} positions")
        hidden = int(output.shape[-1])
        device = output.device

        if self.arm == "M":
            mean_pos0 = self._mean_vector(layer, "mean_pos0").to(device)
            mean_rest = self._mean_vector(layer, "mean_rest").to(device)
            if mean_pos0.numel() != hidden or mean_rest.numel() != hidden:
                raise ValueError(f"L{layer}'s means are {mean_pos0.numel()}/{mean_rest.numel()} wide, "
                                 f"not the model's {hidden}")
            value = mean_rest.view(1, 1, hidden).expand(rows, columns, hidden).clone()
            if prefill:
                for row, first in enumerate(first_real_indices(mask)):
                    value[row, first] = mean_pos0
            return value.to(output.dtype)

        stored = self.means[f"L{layer}"]["rows"]
        if int(stored.shape[1]) != hidden:
            raise ValueError(f"L{layer}'s reference rows are {int(stored.shape[1])} wide, not the model's {hidden}")
        keys = positions.detach().to("cpu").reshape(-1).tolist()
        picked = [stored[row_index_for(self.seed, layer, int(position), int(stored.shape[0]))]
                  for position in keys]
        return torch.stack(picked).reshape(rows, columns, hidden).float().to(device).to(output.dtype)

    def _make_hook(self, layer: int):
        def hook(_module, _inputs, output):
            if not isinstance(output, torch.Tensor):
                raise RuntimeError(f"L{layer}'s o_proj output is not a tensor; the replacement cannot write it")
            if self.arm == "null":
                return None
            expected = self._expected(layer, output)
            record = self.receipt[layer]
            record["calls"] += 1
            record["rows_written"] += int(expected.shape[0] * expected.shape[1])
            record["max_abs_diff_before"] = max(
                record["max_abs_diff_before"],
                float((output.detach().float() - expected.detach().float()).abs().max().item()))
            return expected
        return hook


def load_means(path):
    """Load means-oproj.pt and refuse anything that cannot serve the two bands and the M' arm."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    for layer in D2 + D3:
        key = f"L{layer}"
        if key not in data:
            raise ValueError(f"the means file has no {key}; arms D2/D3 need layers 6..15")
        for field in ("mean_pos0", "mean_rest", "rows"):
            if field not in data[key]:
                raise ValueError(f"the means file has no {key}.{field}")
    return data


# --- fit --------------------------------------------------------------------------------------------------------

def _empty_fit_cache(stage: str, prompts_sha: str, layers) -> dict:
    return {"stage": stage, "prompts_sha256": prompts_sha, "created": utc_now(),
            "hidden_size": None, "lists": {}}


def _fit_cache_path(out_dir, stage: str) -> Path:
    return Path(out_dir) / f"fit-{stage}.partial.pt"


def _load_fit_cache(path, stage, prompts_sha, hidden_size, layers):
    if Path(path).exists():
        cache = torch.load(Path(path), map_location="cpu", weights_only=True)
        if cache.get("stage") == stage and cache.get("prompts_sha256") == prompts_sha:
            if int(cache.get("hidden_size", hidden_size)) != int(hidden_size):
                raise ValueError("the fit cache was written for another hidden size")
            return cache
    cache = _empty_fit_cache(stage, prompts_sha, layers)
    cache["hidden_size"] = int(hidden_size)
    return cache


def _cache_list(cache, kind):
    """Per-prompt means, not running sums: a pilot's first 10 prompts must aggregate exactly those 10 even when a
    full run has already cached all 30."""
    return cache["lists"].setdefault(kind, {"prompts": {}})


def build_direction(means: dict, layers, counts: dict | None = None) -> dict:
    """d = mean(SELF-A + SELF-R) - mean(ENC), with the assistant and register axes projected out by Gram-Schmidt.

    `means` maps each fit list to {layer: tensor}. The assistant axis is SELF-R - SELF-A and is removed first; the
    register axis is ENC - CODE, orthogonalised against the assistant axis and removed second. The union mean pools
    every SELF-A and SELF-R answer token, so with `counts` the two lists are weighted by their token counts (they
    are equal-length lists, but greedy answers need not be the same length). Returns the unit directions, both
    orthonormal axes, the raw/kept norms and the kept share."""
    out = {"layer_dirs": {}, "axes": {"assistant": {}, "register": {}},
           "raw_norm": {}, "kept_share": {}, "cos_after": {}}
    for layer in layers:
        m_a, m_r = means["self_a"][layer].float(), means["self_r"][layer].float()
        m_e, m_c = means["enc"][layer].float(), means["code"][layer].float()
        if counts is not None:
            n_a, n_r = int(counts["self_a"][layer]), int(counts["self_r"][layer])
            union = (m_a * n_a + m_r * n_r) / float(n_a + n_r)
        else:
            union = 0.5 * (m_a + m_r)
        d_raw = union - m_e
        assistant = m_r - m_a
        register = m_e - m_c
        a_norm = float(assistant.norm())
        if a_norm < 1e-8:
            raise ValueError(f"L{layer}: the assistant axis (SELF-R - SELF-A) is zero; the design's projection "
                             "cannot be defined")
        u1 = assistant / a_norm
        register_orth = register - (register @ u1) * u1
        r_norm = float(register_orth.norm())
        if r_norm < 1e-8:
            raise ValueError(f"L{layer}: the register axis (ENC - CODE) is parallel to the assistant axis; the "
                             "second Gram-Schmidt projection cannot be defined")
        u2 = register_orth / r_norm
        kept = d_raw - (d_raw @ u1) * u1 - (d_raw @ u2) * u2
        kept_norm = float(kept.norm())
        if kept_norm < 1e-8:
            raise ValueError(f"L{layer}: d lies in the removed plane; nothing is left to steer")
        out["layer_dirs"][layer] = (kept / kept_norm).contiguous()
        out["axes"]["assistant"][layer] = u1.contiguous()
        out["axes"]["register"][layer] = u2.contiguous()
        out["raw_norm"][layer] = float(d_raw.norm())
        out["kept_share"][layer] = kept_norm / float(d_raw.norm())
        out["cos_after"][layer] = (float(kept @ u1), float(kept @ u2))
    return out


def dirs_path(out_dir, stage: str) -> Path:
    return Path(out_dir) / f"dirs-{stage}.pt"


def load_dirs(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def run_fit(model, tok, prompts, prompts_sha, stage: str, *, n_per_list=None, out_dir=HERE,
            emit=None, resume=True, log=print) -> dict:
    """One stage's fit: generate, teacher-force, average, build d, save dirs-<stage>.pt."""
    t0 = time.time()
    device = next(model.parameters()).device
    layers = list(range(len(model.model.layers)))
    hidden = int(model.config.hidden_size)
    out_dir = Path(out_dir)
    cap = ResidualCapture(model)
    cache_path = _fit_cache_path(out_dir, stage)
    cache = _load_fit_cache(cache_path, stage, prompts_sha, hidden, layers) if resume else \
        _empty_fit_cache(stage, prompts_sha, layers)
    cache["hidden_size"] = hidden

    n_done = 0
    for kind in FIT_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        entry = _cache_list(cache, kind)
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            if resume and pid in entry["prompts"]:
                stored = entry["prompts"][pid]
                if emit:                       # the row is written for cached prompts too, so a resumed run has
                    emit({"stage": stage, "arm": "fit-text", "alpha": None, "direction": None,
                          "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                          "text": stored.get("text", ""), "n_answer_tokens": int(stored["count"]),
                          "cached": True})
                continue
            ids = ids_of(tok, messages_for(kind, text)).to(device)
            answer = generate_ids(model, tok, ids, FIT_TOKENS)
            full = torch.cat([ids, torch.tensor([answer], dtype=ids.dtype, device=ids.device)], dim=1)
            captured = cap.read(model, full, range(ids.shape[1], full.shape[1]))
            count = int(captured[layers[0]].shape[0])
            if count <= 0:
                raise RuntimeError(f"[{stage}] {pid} produced no answer tokens")
            answer_text = decode_ids(tok, answer)
            entry["prompts"][pid] = {"mean": {layer: captured[layer].mean(0).float() for layer in layers},
                                     "count": count, "text": answer_text}
            save_torch(cache, cache_path)
            if emit:
                emit({"stage": stage, "arm": "fit-text", "alpha": None, "direction": None,
                      "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                      "text": answer_text, "n_answer_tokens": count, "cached": False})
            n_done += 1
            if log and n_done % 10 == 0:
                log(f"[{stage}] fit {n_done} prompts ({time.time() - t0:.0f}s)")
        if log:
            log(f"[{stage}] fit list {kind}: {len(entry['prompts'])} cached prompts")
    cap.remove()

    means = {}
    counts = {}
    for kind in FIT_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        entry = cache["lists"][kind]
        means[kind] = {}
        counts[kind] = {}
        for layer in layers:
            total = 0
            weighted = torch.zeros(hidden, dtype=torch.float64)
            for index in range(len(items)):
                pid = prompt_id_for(kind, index)
                if pid not in entry["prompts"]:
                    raise RuntimeError(f"[{stage}] the fit cache has no {pid}; rerun without --resume")
                stored = entry["prompts"][pid]
                weighted += stored["mean"][layer].double() * int(stored["count"])
                total += int(stored["count"])
            if total <= 0:
                raise RuntimeError(f"[{stage}] no answer tokens for {kind} at L{layer}")
            means[kind][layer] = (weighted / total).float()
            counts[kind][layer] = total

    direction = build_direction(means, layers, counts)
    path = dirs_path(out_dir, stage)
    save_torch({
        "stage": stage,
        "layer_dirs": direction["layer_dirs"],
        "axes": direction["axes"],
        "raw_norm": direction["raw_norm"],
        "kept_share": direction["kept_share"],
        "means": means,
        "counts": counts,
        "readout_layer": READOUT_LAYER,
        "steer_layer": STEER_LAYER,
        "prompts_sha256": prompts_sha,
        "snap": SNAP[stage],
        "revision": REVISIONS[stage],
        "dtype": "float32",
        "fit_tokens": FIT_TOKENS,
        "created": utc_now(),
    }, path)

    row = {"stage": stage, "arm": "fit", "alpha": None, "direction": None,
           "list": None, "prompt_id": None, "prompts_sha256": prompts_sha,
           "dirs": path.name,
           "n_fit": {kind: (min(len(prompts[kind]), int(n_per_list)) if n_per_list is not None
                            else len(prompts[kind])) for kind in FIT_KINDS},
           "n_cached": {kind: len(cache["lists"][kind]["prompts"]) for kind in FIT_KINDS},
           "n_answer_tokens": {kind: counts[kind][layers[0]] for kind in FIT_KINDS},
           "kept_share": {str(layer): round(direction["kept_share"][layer], 6) for layer in layers},
           "readout_layer": READOUT_LAYER, "revision": REVISIONS[stage]}
    if emit:
        emit(row)
    if log:
        log(f"[{stage}] fit done ({time.time() - t0:.0f}s); kept share L12 "
            f"{direction['kept_share'].get(READOUT_LAYER, float('nan')):.3f}; dirs -> {path.name}")
    return row


# --- probe ------------------------------------------------------------------------------------------------------

def run_probe(model, tok, prompts, prompts_sha, dirs, stage: str, *, n_per_list=None, emit=None,
              writer=None, log=print) -> int:
    """First-token projections on the four held-out lists, every layer."""
    device = next(model.parameters()).device
    layers = list(range(len(model.model.layers)))
    unknown = [layer for layer in layers if layer not in dirs["layer_dirs"]]
    if unknown:
        raise ValueError(f"the direction file has no layer {unknown[:3]}")
    cap = ResidualCapture(model)
    count = 0
    for kind in PROBE_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            if writer is not None and writer.seen(stage, "probe", "self", None, kind, pid):
                continue
            ids = ids_of(tok, messages_for(kind, text)).to(device)
            first = generate_ids(model, tok, ids, 1)[0]
            full = torch.cat([ids, torch.tensor([[first]], dtype=ids.dtype, device=ids.device)], dim=1)
            captured = cap.read(model, full, [ids.shape[1]])
            proj = {str(layer): float(captured[layer][0] @ dirs["layer_dirs"][layer].float())
                    for layer in layers}
            # Secondary column: the residual at the last prompt position (the position that predicts the first
            # answer token). The design's primary readout is the answer token's own residual above.
            predicted = cap.read(model, ids, [ids.shape[1] - 1])
            proj_pred = {str(layer): float(predicted[layer][0] @ dirs["layer_dirs"][layer].float())
                         for layer in layers}
            row = {"stage": stage, "arm": "probe", "alpha": None, "direction": "self",
                   "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                   "first_token_id": int(first), "first_token_text": decode_ids(tok, [first]),
                   "proj": proj, "proj_pred": proj_pred, "readout_layer": READOUT_LAYER}
            if emit:
                emit(row)
            count += 1
    cap.remove()
    if log:
        log(f"[{stage}] probe: {count} prompts")
    return count


# --- steer ------------------------------------------------------------------------------------------------------

def unprojected_direction(dirs, layer: int):
    """S8 (DESIGN.md Amendment 1): d before the assistant and register axes are removed, i.e. the token-weighted
    SELF-A/SELF-R union mean minus the ENC mean, unit length. Rebuilt from the saved means and counts so it is the
    exact d_raw build_direction started from."""
    means, counts = dirs["means"], dirs.get("counts")
    m_a, m_r, m_e = (means[k][layer].float() for k in ("self_a", "self_r", "enc"))
    if counts is not None:
        n_a, n_r = int(counts["self_a"][layer]), int(counts["self_r"][layer])
        union = (m_a * n_a + m_r * n_r) / float(n_a + n_r)
    else:
        union = 0.5 * (m_a + m_r)
    d_raw = union - m_e
    norm = float(d_raw.norm())
    if norm < 1e-8:
        raise ValueError(f"L{layer}: the unprojected d is zero")
    return (d_raw / norm).contiguous()


def run_steer(model, tok, prompts, prompts_sha, dirs, stage: str, *, alphas=ALPHAS, n_per_list=None,
              emit=None, writer=None, log=print) -> int:
    """alpha * ||h|| * d_hat at L8's output for the self direction and three controls."""
    device = next(model.parameters()).device
    hidden = int(model.config.hidden_size)
    if STEER_LAYER not in dirs["layer_dirs"]:
        raise ValueError(f"the direction file has no L{STEER_LAYER}")
    directions = {
        "self": dirs["layer_dirs"][STEER_LAYER].float(),
        "assistant": dirs["axes"]["assistant"][STEER_LAYER].float(),
        "register": dirs["axes"]["register"][STEER_LAYER].float(),
        "random": fixed_random_direction(hidden, RANDOM_SEED),
        "unprojected": unprojected_direction(dirs, STEER_LAYER),
    }
    count = 0
    for kind in STEER_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            ids = ids_of(tok, messages_for(kind, text)).to(device)
            for direction in DIRECTION_NAMES:
                for alpha in alphas:
                    if writer is not None and writer.seen(stage, "steer", direction, alpha, kind, pid):
                        continue
                    hook = SteerHook(model, STEER_LAYER, directions[direction], alpha)
                    try:
                        answer = generate_ids(model, tok, ids, STEER_TOKENS)
                    finally:
                        hook.remove()
                    row = {"stage": stage, "arm": "steer", "alpha": float(alpha), "direction": direction,
                           "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                           "prompt": text, "text": decode_ids(tok, answer),
                           "n_new_tokens": len(answer), "steer_layer": STEER_LAYER}
                    if emit:
                        emit(row)
                    count += 1
    if log:
        log(f"[{stage}] steer: {count} generations")
    return count


# --- attn2 ------------------------------------------------------------------------------------------------------

def run_attn2(model, tok, prompts, prompts_sha, dirs, means, *, n_per_list=None, emit=None, writer=None,
              readouts=ATTN2_READOUTS, seed: int = REPLACEMENT_SEED, log=print) -> int:
    """Instruct only: arms P, M-D2, M-D3, Mp-D2 on Q-SELF and Q-TASK, projected at L10 and L15."""
    device = next(model.parameters()).device
    layers = list(range(len(model.model.layers)))
    for layer in readouts:
        assert_layer(model, layer)
        if layer not in dirs["layer_dirs"]:
            raise ValueError(f"the direction file has no L{layer}")
    cap = ResidualCapture(model)
    count = 0
    for arm, band in ATTN2_ARMS:
        arm_kind = "null" if arm == "P" else ("Mp" if arm.startswith("Mp") else "M")
        for kind in ("q_self", "q_task"):
            items = list(prompts[kind])
            if n_per_list is not None:
                items = items[:int(n_per_list)]
            for index, text in enumerate(items):
                pid = prompt_id_for(kind, index)
                if writer is not None and writer.seen("instruct", arm, None, None, kind, pid):
                    continue
                ids = ids_of(tok, messages_for(kind, text)).to(device)
                replacement = None
                if arm != "P":
                    replacement = BandReplacement(arm_kind, band, means=means, seed=seed)
                    replacement.install(model)
                try:
                    answer = generate_ids(model, tok, ids, ATTN2_TOKENS)
                    first = answer[0] if answer else int(model.config.eos_token_id)
                    full = torch.cat([ids, torch.tensor([[first]], dtype=ids.dtype, device=ids.device)], dim=1)
                    captured = cap.read(model, full, [ids.shape[1]])
                    proj = {str(layer): float(captured[layer][0] @ dirs["layer_dirs"][layer].float())
                            for layer in readouts}
                finally:
                    if replacement is not None:
                        replacement.remove()
                row = {"stage": "instruct", "arm": arm, "alpha": None, "direction": None,
                       "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                       "first_token_id": int(first), "first_token_text": decode_ids(tok, [first]),
                       "proj": proj, "readout_layers": list(readouts),
                       "text": decode_ids(tok, answer), "n_new_tokens": len(answer)}
                if emit:
                    emit(row)
                count += 1
    cap.remove()
    log(f"[instruct] attn2: {count} generations")
    return count


# --- paths and CLI ----------------------------------------------------------------------------------------------

def resolve_means(explicit=None):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"--means {path} does not exist")
        return path
    checked = []
    for candidate in DEFAULT_MEANS_CANDIDATES:
        checked.append(str(candidate))
        if Path(candidate).exists():
            return Path(candidate)
    raise SystemExit("no means-oproj.pt found; pass --means PATH. Checked:\n  " + "\n  ".join(checked))


def _stage_list(text, default):
    if not text:
        return list(default)
    stages = [part.strip() for part in str(text).split(",") if part.strip()]
    bad = [stage for stage in stages if stage not in STAGES]
    if bad:
        raise SystemExit(f"unknown stage(s) {bad}; choose from {list(STAGES)}")
    return stages


def _out_path(value, command, pilot):
    if value:
        return Path(value)
    return HERE / f"rows-{command}{'-pilot' if pilot else ''}.jsonl"


def _emit_into(writer):
    return lambda row: writer.write(row)


def run_check(argv=None):
    """CPU smoke path: a random OLMo-2 and a fake tokenizer, no weights and no output file."""
    from transformers import Olmo2Config, Olmo2ForCausalLM

    cfg = Olmo2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
                      pad_token_id=0, eos_token_id=1)
    torch.manual_seed(0)
    model = Olmo2ForCausalLM(cfg).eval()
    tok = _check_tokenizer(128)
    prompts, sha = load_prompts(PROMPTS_PATH)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.02)
    rows = []
    out_dir = Path(os.environ.get("SSD_CHECK_DIR", "/tmp/ssd-check"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_row = run_fit(model, tok, prompts, sha, "instruct", n_per_list=2, out_dir=out_dir,
                      emit=rows.append, resume=False, log=print)
    dirs = load_dirs(dirs_path(out_dir, "instruct"))
    run_probe(model, tok, prompts, sha, dirs, "instruct", n_per_list=2, emit=rows.append, log=print)
    run_steer(model, tok, prompts, sha, dirs, "instruct", alphas=(0.0, 0.3), n_per_list=2,
              emit=rows.append, log=print)
    means = _check_means(cfg.hidden_size)
    run_attn2(model, tok, prompts, sha, dirs, means, n_per_list=2, emit=rows.append, log=print)
    print(f"check: {len(rows)} rows, fit kept share L12 {fit_row['kept_share'].get('12')}")
    return 0


def _check_tokenizer(vocab_size: int):
    """A character-level tokenizer with a chat template, for the in-process check and the tests."""
    from types import SimpleNamespace
    chars = [chr(code) for code in range(32, 127)]
    vocab = {ch: index + 4 for index, ch in enumerate(chars[:vocab_size - 4])}

    class CheckTokenizer:
        pad_token_id = 0
        eos_token_id = 1
        bos_token_id = 2

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = []
            for message in messages:
                parts.append(f"<|{message['role']}|>{message['content']}")
            if add_generation_prompt:
                parts.append("<|assistant|>")
            return "".join(parts)

        def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
            ids = [vocab.get(ch, 3) for ch in str(text)]
            tensor = torch.tensor([ids], dtype=torch.long)
            return SimpleNamespace(input_ids=tensor, attention_mask=torch.ones_like(tensor))

        def encode(self, text, add_special_tokens=False):
            return [vocab.get(ch, 3) for ch in str(text)]

        def decode(self, ids, skip_special_tokens=True):
            inverse = {index: ch for ch, index in vocab.items()}
            return "".join(inverse.get(int(token), "") if int(token) >= 4 else "" for token in ids)

    return CheckTokenizer()


def _check_means(hidden_size: int) -> dict:
    data = {}
    generator = torch.Generator().manual_seed(7)
    for layer in D2 + D3:
        data[f"L{layer}"] = {
            "mean_pos0": torch.randn(hidden_size, generator=generator) * 0.02,
            "mean_rest": torch.randn(hidden_size, generator=generator) * 0.02,
            "rows": torch.randn(64, hidden_size, generator=generator) * 0.02,
            "n_pos0": 26, "n_rest": 64,
        }
    data["meta"] = {"source": "in-process check"}
    return data


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--check":
        return run_check(argv[1:])

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, default_stages):
        p.add_argument("--stage", default=None, help="comma-separated stages (default: %s)" % ",".join(default_stages))
        p.add_argument("--out", default=None, help="JSONL output (default: rows-<command>[-pilot].jsonl)")
        p.add_argument("--pilot", action="store_true", help="one stage, 10 prompts per list, alpha in {0, -0.3, +0.3}")
        p.add_argument("--per-list", type=int, default=None, help="override prompts per list (smoke runs)")
        p.add_argument("--prompts", default=str(PROMPTS_PATH))
        p.add_argument("--device", default="cpu")

    fit = sub.add_parser("fit", help="generate, teacher-force, build d and save dirs-<stage>.pt")
    common(fit, STAGES)
    fit.add_argument("--dirs-dir", default=str(HERE))

    probe = sub.add_parser("probe", help="first-token projections on the four held-out lists")
    common(probe, STAGES)
    probe.add_argument("--dirs-dir", default=str(HERE))

    steer = sub.add_parser("steer", help="the alpha grid and four directions at L8")
    common(steer, ("instruct", "base"))
    steer.add_argument("--dirs-dir", default=str(HERE))
    steer.add_argument("--alphas", default=None, help="comma-separated alpha grid")

    attn2 = sub.add_parser("attn2", help="Instruct only: arms P, M-D2, M-D3, Mp-D2")
    common(attn2, ("instruct",))
    attn2.add_argument("--dirs-dir", default=str(HERE))
    attn2.add_argument("--means", default=None)
    attn2.add_argument("--seed", type=int, default=REPLACEMENT_SEED)

    args = parser.parse_args(argv)

    prompts, prompts_sha = load_prompts(args.prompts)
    n_per_list = args.per_list
    if args.pilot and n_per_list is None:
        n_per_list = PILOT_PER_LIST

    defaults = {"fit": STAGES, "probe": STAGES, "steer": ("instruct", "base"),
                "attn2": ("instruct",)}[args.command]
    if args.pilot and args.stage is None:
        defaults = ("instruct",)          # DESIGN.md "Pilot first: one stage"
    stages = _stage_list(args.stage, defaults)
    if args.pilot and len(stages) != 1:
        raise SystemExit(f"--pilot runs one stage; --stage names {len(stages)}. Pass one of {list(STAGES)}.")
    if args.command == "attn2" and stages != ["instruct"]:
        raise SystemExit("attn2 runs at Instruct only (DESIGN.md)")

    out = _out_path(args.out, args.command, args.pilot)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()

    with RowWriter(out) as writer:
        emit = _emit_into(writer)
        if args.command == "fit":
            for stage in stages:
                model = load_model(stage, args.device)
                try:
                    run_fit(model, tok, prompts, prompts_sha, stage, n_per_list=n_per_list,
                            out_dir=args.dirs_dir, emit=emit, log=print)
                finally:
                    del model
        elif args.command == "probe":
            for stage in stages:
                dirs = load_dirs(Path(args.dirs_dir) / f"dirs-{stage}.pt")
                model = load_model(stage, args.device)
                try:
                    run_probe(model, tok, prompts, prompts_sha, dirs, stage, n_per_list=n_per_list,
                              emit=emit, writer=writer, log=print)
                finally:
                    del model
        elif args.command == "steer":
            alphas = (PILOT_ALPHAS if args.pilot else ALPHAS) if args.alphas is None else \
                tuple(float(part) for part in str(args.alphas).split(",") if part.strip())
            for stage in stages:
                dirs = load_dirs(Path(args.dirs_dir) / f"dirs-{stage}.pt")
                model = load_model(stage, args.device)
                try:
                    run_steer(model, tok, prompts, prompts_sha, dirs, stage, alphas=alphas,
                              n_per_list=n_per_list, emit=emit, writer=writer, log=print)
                finally:
                    del model
        elif args.command == "attn2":
            means = load_means(resolve_means(args.means))
            dirs = load_dirs(Path(args.dirs_dir) / "dirs-instruct.pt")
            model = load_model("instruct", args.device)
            try:
                run_attn2(model, tok, prompts, prompts_sha, dirs, means, n_per_list=n_per_list,
                          emit=emit, writer=writer, seed=args.seed, log=print)
            finally:
                del model
    print(f"rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
