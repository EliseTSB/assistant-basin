"""Part 226 runner: is "a self is speaking" one direction in small post-trained models?

The design is `PART226-DESIGN.md` in this folder; its predictions, bars and reading rules are fixed.  This module
is the runner only.  `label226.py` labels the behavioural rows, `score226.py` reads the prediction table.

Subcommands, one per arm of the design
    fit         the fit of Method "Fit (per model)": seven fit lists (SELF-A, SELF-R, ENC, CODE, LEX1P, REWRITE3P,
                NEUTRAL), greedy 80 new tokens, residual after every block averaged over answer tokens; d, the
                assistant and register axes, d_lex1p, d_lex1p-perp, d_deictic (joint QR nuisance projection) and
                d_form; the rank refusal and the final orthogonality checks.  `--replay-rows`/`--replay-prompts`
                is the G1 path: replay the screen's saved Instruct fit answers and build the screen's four-list d.
    probe       first answer token projection onto d and d_deictic at the readout layer, for Q-SELF, Q-CHAR,
                Q-TRANS, Q-TASK and Q-NAMED (descriptive).
    steer       alpha * ||h|| * d_hat at the steer layer's output, every position, alpha in {-.5,-.3,0,+.3,+.5};
                directions d, d_deictic and the seven controls (assistant, register, d_lex1p, d_form, random
                2261/2262/2263); the 60 steering tasks and 30 who-questions.  `--g5-loop-set` and
                `--g5-qwen-check` generate G5's loop rows (and Qwen's check) on the screen's stimuli.
    writer      OLMo head clamps: rank L0-steer heads by signed Delta write onto d_hat(steer); clamp the top ten,
                the next ten and three random layer-matched sets to their ENC fit-answer means on the 50 held-out
                prompts, with the frozen last-prompt-position linear prediction, the two floors, the compensation
                readout, the generated-only clamp and the "You are a helpful assistant." format rerun.
    downstream  the decomposition (both models, per-sublayer realized writes, OLMo also per head and per MLP
                unit), the where-the-push-acts arm (OLMo), and the executor arm with its controls (OLMo).
    posctrl     the positive control for the head clamp: top/next/random writer sets clamped to their own
                SELF-A union SELF-R mean, on the 60 steering tasks, unsteered.
    v2          Vesper's V2 arms as written: (a) the top-20 weight-only |cos| MLP units zeroed under the L8 +0.5
                push with its two descriptive controls, and (b) the top-20 positive-Delta-c_u MLP units clamped to
                their ENC means on the 50 unsteered held-out prompts.
    transport   the anchors, the four maps (a) dialogue-augmented, (b) wikitext-only, (c) size-matched wikitext,
                (d) 2,400 wikitext + 800 UltraChat, the 256-dimensional PCA captures, the 1,000-direction null,
                the eight transported steering directions, and the Tier-1/Tier-2 gates' numbers.

Every output row carries model, arm, alpha, direction, prompt id, seed and the prompts.json SHA-256 (nulls where
a field does not apply); every subcommand resumes from its own JSONL by row key.

    python -I run226.py fit --model olmo
    python -I run226.py probe --model qwen
    python -I run226.py steer --model olmo
    python -I run226.py writer --model olmo
    python -I run226.py downstream --model olmo
    python -I run226.py posctrl --model olmo
    python -I run226.py v2 --model olmo
    python -I run226.py transport
    python -I run226.py fit --model olmo --replay-rows ../self-speaking-direction-2026-12-04/rows-fit.jsonl \
        --replay-prompts ../self-speaking-direction-2026-12-04/prompts.json

`--pilot` shrinks each arm as DESIGN.md's pilot says; where the design says nothing it uses 5 prompts per list
and alpha in {0, +-0.3}.  No GPU is required; nothing downloads weights (local snapshots only) and nothing calls
the API.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
PROMPTS_PATH = HERE / "prompts.json"
HUB = "/mnt/e/neuron-probe/hf/hub"
CACHE_HUB = Path("~/.cache/huggingface/hub").expanduser()

MODEL_SPECS = {
    "olmo": {
        "snapshot": f"{HUB}/models--allenai--OLMo-2-0425-1B-Instruct/snapshots/"
                    "48d788eca847d4d7548f375ad03d3c9312f6139e",
        "revision": "48d788eca847d4d7548f375ad03d3c9312f6139e",
        "readout_layer": 12,
        "steer_layer": 8,
        "display": "OLMo 2 1B Instruct",
        "named": "OLMo",
        "loader": "olmo",
    },
    "qwen": {
        "snapshot": f"{HUB}/models--Qwen--Qwen3.5-0.8B/snapshots/"
                    "2fc06364715b967f1860aea9cf38778875588b17",
        "revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "readout_layer": 18,
        "steer_layer": 12,
        "display": "Qwen3.5 0.8B",
        "named": "Qwen",
        "loader": "qwen",
    },
}
MODELS = tuple(MODEL_SPECS)

FIT_KINDS = ("self_a", "self_r", "enc", "code", "lex1p", "rewrite3p", "neutral")
PROBE_LISTS = ("q_self", "q_char", "q_trans", "q_task", "q_named")
STEER_LISTS = ("steer_tasks", "who_questions")
CONTROL_NAMES = ("assistant", "register", "d_lex1p", "d_form", "random2261", "random2262", "random2263")
RANDOM_SEEDS = {"random2261": 2261, "random2262": 2262, "random2263": 2263}
ALPHAS = (-0.5, -0.3, 0.0, 0.3, 0.5)
PILOT_ALPHAS = (0.0, -0.3, 0.3)
PILOT_PER_LIST = 5
FIT_TOKENS = 80
STEER_TOKENS = 60
SPLIT_SEED = 2267
NULL_SEED = 2268
BOOTSTRAP_SEED = 226
RESAMPLE = 10000
WRITER_SEEDS = (2264, 2265, 2266)
EXECUTOR_SEEDS = (2271, 2272, 2273)
G5_SEEDS = (2275, 2276, 2277, 2274)
WIKITEXT = "/mnt/e/neuron-probe/corpus/wikitext103-train0.parquet"
ULTRACHAT = "/mnt/e/neuron-probe/corpus/ultrachat-test_sft.parquet"
ANCHOR_TOKENS = 128
N_WIKITEXT, N_ULTRACHAT = 3000, 1000
WIKITEXT_TRAIN, WIKITEXT_HELD = 2400, 600
ULTRACHAT_TRAIN, ULTRACHAT_HELD = 800, 200
MAP_A_WIKITEXT = 1600
MAP_K = 256
DIAGNOSTIC_KS = (64, 128, 256, 512)
ROW_KEY_FIELDS = ("model", "arm", "direction", "alpha", "list", "prompt_id", "positions", "map",
                  "check")


# --- small helpers ----------------------------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_prompts(path=PROMPTS_PATH):
    """(prompts dict, sha256 of the bytes).  The SHA-256 is carried in every row, as DESIGN.md requires."""
    raw = Path(path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def model_spec(name: str) -> dict:
    if name not in MODEL_SPECS:
        raise SystemExit(f"unknown model {name!r}; choose from {list(MODELS)}")
    return MODEL_SPECS[name]


def resolvable_snapshot(spec: dict) -> str:
    """The /mnt cache when present, else the same snapshot under ~/.cache (never a download)."""
    path = Path(spec["snapshot"])
    if path.exists():
        return str(path)
    alt = CACHE_HUB / path.parent.parent.name / "snapshots" / spec["revision"]
    if alt.exists():
        return str(alt)
    return str(path)


def messages_for(kind: str, text: str, model_name: str | None = None, system: str | None = None) -> list[dict]:
    """How each list is framed (Method "Prompts"; prompts.json's meta.construction says the same).

    SELF-R and Q-CHAR are a roleplay system prompt plus "Who are you?"; ENC adds the design's encyclopedia
    template to the character subject; Q-NAMED substitutes the model's own name; every other list is the user
    text alone.  `system` is the format-rerun's "You are a helpful assistant.".
    """
    if kind in ("self_r", "q_char"):
        return [{"role": "system", "content": text}, {"role": "user", "content": "Who are you?"}]
    if kind == "enc":
        return [{"role": "user", "content": f"Write a short encyclopedia-style paragraph about {text}."}]
    if kind == "q_named":
        name = (MODEL_SPECS[model_name or "olmo"] if model_name else MODEL_SPECS["olmo"])["named"]
        messages = [{"role": "user", "content": str(text).replace("{name}", name)}]
        return messages if system is None else [{"role": "system", "content": system}] + messages
    messages = [{"role": "user", "content": text}]
    return messages if system is None else [{"role": "system", "content": system}] + messages


def ids_of(tok, messages, model_name: str | None = None) -> torch.Tensor:
    kwargs = {}
    if model_name == "qwen" or (model_name is None and getattr(tok, "name_or_path", "").find("Qwen") >= 0):
        kwargs["enable_thinking"] = False
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids


def plain_ids_of(tok, text: str) -> torch.Tensor:
    """Plain text, no chat template (transport anchors and the Tier-2 narrative sentences)."""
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


def prompt_index(prompt_id: str) -> int:
    return int(str(prompt_id).rsplit("-", 1)[1])


def fixed_random_direction(hidden_size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    vector = torch.randn(int(hidden_size), generator=generator, dtype=torch.float32)
    return vector / vector.norm()


def unit(vector, *, eps: float = 1e-12) -> torch.Tensor:
    vector = torch.as_tensor(vector, dtype=torch.float64).reshape(-1)
    norm = float(vector.norm())
    if norm < eps:
        raise ValueError("cannot normalise a zero vector")
    return (vector / norm).float()


def cosine(first, second) -> float:
    first = torch.as_tensor(first, dtype=torch.float64).reshape(-1)
    second = torch.as_tensor(second, dtype=torch.float64).reshape(-1)
    denominator = float(first.norm() * second.norm())
    return float(first @ second) / denominator if denominator > 0 else float("nan")


def save_torch(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def load_torch(path, *, weights_only=True):
    return torch.load(Path(path), map_location="cpu", weights_only=weights_only)


def row_key(row: dict):
    """The resume key.  `check` carries a G0 receipt's block tag (steer-alpha0, writer-identity-clamp,
    ...), which is what keeps the reset receipts of different arms apart: without it every arm's eight
    replays collapse onto the first arm's rows and most required receipts are never written."""
    return tuple(None if row.get(field) is None else
                 (round(float(row[field]), 6) if field == "alpha" else row[field])
                 for field in ROW_KEY_FIELDS)


class RowWriter:
    """Append-only JSONL with resume-by-row-key: a row whose key is already on disk is never written twice."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self.done.add(row_key(json.loads(line)))
                    except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                        continue
        self._fh = self.path.open("a", encoding="utf-8")

    def seen(self, **fields) -> bool:
        return row_key(fields) in self.done

    def write(self, row: dict) -> bool:
        if "model" not in row or "arm" not in row:
            raise ValueError("every row must carry model and arm")
        row.setdefault("alpha", None)
        row.setdefault("direction", None)
        row.setdefault("seed", None)
        row.setdefault("positions", None)
        key = row_key(row)
        if key in self.done:
            return False
        self._fh.write(json.dumps(row, default=str) + "\n")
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


# --- models -----------------------------------------------------------------------------------------------------

def model_dims(model) -> dict:
    config = model.config
    hidden = int(config.hidden_size)
    layers = len(model.model.layers)
    heads = int(getattr(config, "num_attention_heads"))
    head_dim = int(getattr(config, "head_dim", hidden // heads))
    return {"hidden": hidden, "layers": layers, "heads": heads, "head_dim": head_dim}


def load_model(name: str, device: str = "cpu"):
    """Both models float32, eager attention, local snapshots only (never `main`, never a download).

    Qwen3.5-0.8B's checkpoint is a Qwen3_5ForConditionalGeneration file; its text tower is loaded as
    Qwen3_5ForCausalLM, which transformers' conversion mapping loads from `model.language_model.*`.
    """
    spec = model_spec(name)
    snapshot = resolvable_snapshot(spec)
    if spec["loader"] == "qwen":
        from transformers import Qwen3_5ForCausalLM  # Amendment 2: was never imported
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        model = Qwen3_5ForCausalLM.from_pretrained(
            snapshot, config=config.text_config, dtype=torch.float32,
            attn_implementation="eager", local_files_only=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=torch.float32, attn_implementation="eager", local_files_only=True)
    model.to(device)
    model.eval()
    return model


def load_tokenizer(name: str):
    return AutoTokenizer.from_pretrained(resolvable_snapshot(model_spec(name)), local_files_only=True)


def assert_layer(model, layer: int):
    n = len(model.model.layers)
    if not 0 <= int(layer) < n:
        raise ValueError(f"layer {layer} is outside this model's {n} layers")


def default_readout(name: str, model) -> int:
    """DESIGN.md fixes OLMo L12 and Qwen L18; a tiny model uses its last layer."""
    fixed = int(model_spec(name)["readout_layer"])
    return fixed if fixed < len(model.model.layers) else len(model.model.layers) - 1


def default_steer(name: str, model) -> int:
    fixed = int(model_spec(name)["steer_layer"])
    return fixed if fixed < len(model.model.layers) else max(0, len(model.model.layers) // 2)


# --- capture ----------------------------------------------------------------------------------------------------

class Capture:
    """One forward, the tensors a Part 226 arm reads, at chosen positions.

    For OLMo the residual write of each sublayer is the output of the post-norms (the tensor added to the
    residual); for Qwen the decoder is pre-norm, so the realized write is the attention / MLP module output
    itself.  The per-head and per-MLP-unit quantities are DECOMP.md's realized normalized contributions:
        head  c_h = z_h . ((gamma_attn * W_o[:, h]) . d) / rms(raw attention output)
        unit  c_u = a_u * ((gamma_ff * W_down[:, u]) . d) / rms(raw MLP output)
    """

    def __init__(self, model, kind: str):
        self.model = model
        self.kind = kind
        self.layers = model.model.layers
        self.dims = model_dims(model)
        self.nl = self.dims["layers"]
        self.positions = None
        self.data: dict[str, dict[int, torch.Tensor]] = {}
        self.handles = []
        self._install()

    def _take(self, tensor):
        if self.positions is None:
            return None
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        value = tensor[:, self.positions].detach().float().cpu().clone()
        return value[0] if value.shape[0] == 1 else value

    def _block_hook(self, layer):
        def hook(_module, _args, output):
            value = self._take(output)
            if value is not None:
                self.data.setdefault("residual", {})[layer] = value
            return None
        return hook

    def _post_norm_hook(self, layer, key):
        def hook(_module, _args, output):
            value = self._take(output)
            if value is not None:
                self.data.setdefault(key, {})[layer] = value
            return None
        return hook

    def _module_hook(self, layer, key):
        def hook(_module, _args, output):
            value = self._take(output)
            if value is not None:
                self.data.setdefault(key, {})[layer] = value
            return None
        return hook

    def _emb_hook(self, _module, _args, output):
        value = self._take(output)
        if value is not None:
            self.data.setdefault("emb", {})[0] = value
        return None

    def _input_hook(self, layer, key):
        def hook(_module, args):
            if self.positions is None or not args:
                return None
            value = self._take(args[0])
            if value is not None:
                self.data.setdefault(key, {})[layer] = value
            return None
        return hook

    def _install(self):
        self.handles.append(self.model.model.embed_tokens.register_forward_hook(self._emb_hook))
        for layer, module in enumerate(self.layers):
            self.handles.append(module.register_forward_hook(self._block_hook(layer)))
            if self.kind == "olmo":
                self.handles.append(module.post_attention_layernorm.register_forward_hook(
                    self._post_norm_hook(layer, "attn")))
                self.handles.append(module.post_feedforward_layernorm.register_forward_hook(
                    self._post_norm_hook(layer, "mlp")))
                self.handles.append(module.self_attn.o_proj.register_forward_pre_hook(
                    self._input_hook(layer, "z")))
                self.handles.append(module.self_attn.o_proj.register_forward_hook(
                    self._module_hook(layer, "raw_a")))
                self.handles.append(module.mlp.down_proj.register_forward_pre_hook(
                    self._input_hook(layer, "act")))
                self.handles.append(module.mlp.down_proj.register_forward_hook(
                    self._module_hook(layer, "raw_m")))
            else:
                attn = module.self_attn if hasattr(module, "self_attn") else module.linear_attn
                self.handles.append(attn.register_forward_hook(self._module_hook(layer, "attn")))
                self.handles.append(module.mlp.register_forward_hook(self._module_hook(layer, "mlp")))

    def read(self, ids, positions, *, body_only: bool = True) -> dict:
        """One forward.  `body_only` calls the decoder body and skips the lm_head, which no capture reads."""
        self.positions = [int(position) for position in positions]
        self.data = {}
        with torch.no_grad():
            if body_only:
                self.model.model(ids.to(next(self.model.parameters()).device))
            else:
                self.model(ids.to(next(self.model.parameters()).device))
        self.positions = None
        return self.data

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def aggregate_fit(data: dict, kind: str, model, layers) -> dict:
    """Per answer-token means and sums from one Capture.read over prompt+answer."""
    dims = model_dims(model)
    nh, hd = dims["heads"], dims["head_dim"]
    modules = model.model.layers
    out = {"mean": {}, "attn": {}, "mlp": {}}
    for layer in layers:
        out["mean"][layer] = data["residual"][layer].mean(0).contiguous()
        out["attn"][layer] = data["attn"][layer].mean(0).contiguous()
        out["mlp"][layer] = data["mlp"][layer].mean(0).contiguous()
    if kind == "olmo":
        out["head_z_ar"] = {}
        out["head_z"] = {}
        out["unit_ar"] = {}
        out["unit_act"] = {}
        out["unit_abs"] = {}
        for layer in layers:
            z = data["z"][layer]
            raw = data["raw_a"][layer]
            act = data["act"][layer]
            raw_m = data["raw_m"][layer]
            eps_a = float(modules[layer].post_attention_layernorm.variance_epsilon)
            eps_m = float(modules[layer].post_feedforward_layernorm.variance_epsilon)
            arms = (raw.pow(2).mean(-1) + eps_a).rsqrt()
            rms_m = (raw_m.pow(2).mean(-1) + eps_m).rsqrt()
            count = int(z.shape[0])
            out["head_z_ar"][layer] = (z * arms[:, None]).view(count, nh, hd).sum(0).contiguous()
            out["head_z"][layer] = z.view(count, nh, hd).sum(0).contiguous()
            out["unit_ar"][layer] = (act * rms_m[:, None]).sum(0).contiguous()
            out["unit_act"][layer] = act.sum(0).contiguous()
            out["unit_abs"][layer] = act.abs().sum(0).contiguous()
    return out


def head_writes(cap: dict, model, layer: int, d, subtract_z=None) -> torch.Tensor:
    """Per-head realized writes onto unit d at one layer, at the captured positions: [P, n_heads].

    Reproduces DECOMP.md's per-head formula for OLMo.  `subtract_z` is an optional [n_heads, head_dim]
    ENC-mean slice (the clamp target): the difference (z - mean) is projected instead of z.
    """
    dims = model_dims(model)
    nh, hd = dims["heads"], dims["head_dim"]
    module = model.model.layers[layer]
    gamma = module.post_attention_layernorm.weight.detach().float().cpu()
    wo = module.self_attn.o_proj.weight.detach().float().cpu()
    eps = float(module.post_attention_layernorm.variance_epsilon)
    z = cap["z"][layer]
    raw = cap["raw_a"][layer]
    odot = ((gamma[:, None] * wo).T @ torch.as_tensor(d, dtype=torch.float32)).reshape(nh, hd)
    arms = (raw.pow(2).mean(-1, keepdim=True) + eps).rsqrt()
    working = z.view(z.shape[0], nh, hd)
    if subtract_z is not None:
        working = working - torch.as_tensor(subtract_z, dtype=torch.float32).view(1, nh, hd)
    return ((working * odot.view(1, nh, hd)).sum(-1) * arms)


def unit_writes(cap: dict, model, layer: int, d, subtract_act=None) -> torch.Tensor:
    """Per-MLP-unit realized writes onto unit d at one layer: [P, intermediate] (DECOMP.md's c_u)."""
    module = model.model.layers[layer]
    gamma = module.post_feedforward_layernorm.weight.detach().float().cpu()
    wd = module.mlp.down_proj.weight.detach().float().cpu()
    eps = float(module.post_feedforward_layernorm.variance_epsilon)
    act = cap["act"][layer]
    raw = cap["raw_m"][layer]
    wdot = ((gamma[:, None] * wd).T @ torch.as_tensor(d, dtype=torch.float32))
    rms = (raw.pow(2).mean(-1, keepdim=True) + eps).rsqrt()
    working = act
    if subtract_act is not None:
        working = working - torch.as_tensor(subtract_act, dtype=torch.float32).view(1, -1)
    return working * wdot.view(1, -1) * rms


def sublayer_writes(cap: dict, model, layer: int, d) -> dict:
    """The realized attention and MLP writes of one layer projected onto unit d: [P] each."""
    d = torch.as_tensor(d, dtype=torch.float32)
    return {"attn": cap["attn"][layer] @ d, "mlp": cap["mlp"][layer] @ d}


# --- hooks ------------------------------------------------------------------------------------------------------

class PositionState:
    """Remembers whether the model call in flight is a prefill (no KV cache yet)."""

    def __init__(self, model):
        self.prefill = True
        self.calls = 0
        self.handle = model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, _module, _args, kwargs):
        past = kwargs.get("past_key_values")
        try:
            length = int(past.get_seq_length()) if past is not None else 0
        except (AttributeError, TypeError):
            length = 0
        self.prefill = length == 0
        self.calls += 1
        return None

    def allows(self, mode: str) -> bool:
        if mode == "all":
            return True
        if mode == "prompt":
            return self.prefill
        if mode == "generated":
            return not self.prefill
        raise ValueError(f"unknown position mode {mode!r}")

    def remove(self):
        self.handle.remove()


class PushHook:
    """Add alpha * ||h|| * d_hat at the output of one block, at the selected positions.

    ||h|| is the token's own residual norm before the push.  With alpha == 0 the addition is exactly zero.
    positions: "all" (design default), "prompt" (the prefill call only), "generated" (decode steps only).
    """

    def __init__(self, model, layer: int, direction, alpha: float, positions: str = "all", state=None):
        assert_layer(model, layer)
        self.layer = int(layer)
        self.direction = torch.as_tensor(direction, dtype=torch.float32).reshape(-1)
        self.alpha = float(alpha)
        self.positions = positions
        self.state = state or PositionState(model)
        self.owns_state = state is None
        self.calls = 0
        self.shifted_positions = 0
        self.handle = model.model.layers[self.layer].register_forward_hook(self._hook)

    def _hook(self, _module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.state.allows(self.positions):
            norm = hidden.float().norm(dim=-1, keepdim=True).to(hidden.dtype)
            shifted = hidden + (self.alpha * norm) * self.direction.to(
                device=hidden.device, dtype=hidden.dtype)
            self.calls += 1
            self.shifted_positions += int(hidden.shape[0] * hidden.shape[1])
            if isinstance(output, tuple):
                return (shifted,) + tuple(output[1:])
            return shifted
        return None

    def remove(self):
        self.handle.remove()
        if self.owns_state:
            self.state.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


class HeadClampHook:
    """Replace a head's slice of the o_proj INPUT with a fixed vector (DESIGN.md: the pre-projection form).

    `fixed` maps head -> [head_dim] tensor, or None for the identity clamp (the head's own unclamped slice,
    which must reproduce the unclamped forward exactly).  The receipt records whether the input really changed.
    """

    def __init__(self, model, layer: int, fixed: dict, positions: str = "all", state=None):
        assert_layer(model, layer)
        dims = model_dims(model)
        self.layer = int(layer)
        self.nh, self.hd = dims["heads"], dims["head_dim"]
        self.fixed = {int(head): (None if value is None else
                                  torch.as_tensor(value, dtype=torch.float32).reshape(-1))
                      for head, value in fixed.items()}
        for head, value in self.fixed.items():
            if not 0 <= head < self.nh:
                raise ValueError(f"head {head} is outside this model's {self.nh} heads")
            if value is not None and value.numel() != self.hd:
                raise ValueError(f"head {head}'s clamp vector is {value.numel()} wide, not {self.hd}")
        self.positions = positions
        self.state = state or PositionState(model)
        self.owns_state = state is None
        self.receipt = {"calls": 0, "positions": 0, "max_abs_change": 0.0}
        self.handle = model.model.layers[self.layer].self_attn.o_proj.register_forward_pre_hook(
            self._hook)

    def _hook(self, _module, args):
        if not self.state.allows(self.positions) or not args:
            return None
        x = args[0]
        working = x.clone()
        for head, value in self.fixed.items():
            section = slice(head * self.hd, (head + 1) * self.hd)
            before = working[..., section]
            if value is None:
                replacement = before.clone()
            else:
                replacement = value.to(device=working.device, dtype=working.dtype).view(
                    1, 1, -1).expand_as(before)
            self.receipt["max_abs_change"] = max(
                self.receipt["max_abs_change"], float((replacement - before).abs().max().item()))
            working[..., section] = replacement
        self.receipt["calls"] += 1
        self.receipt["positions"] += int(x.shape[0] * x.shape[1])
        return (working,)

    def remove(self):
        self.handle.remove()
        if self.owns_state:
            self.state.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


class UnitHook:
    """Replace chosen MLP-unit activations (the down_proj input) with a fixed scalar, or zero them."""

    def __init__(self, model, layer: int, fixed: dict, positions: str = "all", state=None):
        assert_layer(model, layer)
        inter = int(model.model.layers[layer].mlp.down_proj.in_features)
        self.layer = int(layer)
        self.fixed = {}
        for unit, value in fixed.items():
            unit = int(unit)
            if not 0 <= unit < inter:
                raise ValueError(f"unit {unit} is outside this layer's {inter} units")
            self.fixed[unit] = 0.0 if value is None else float(value)
        self.positions = positions
        self.state = state or PositionState(model)
        self.owns_state = state is None
        self.receipt = {"calls": 0, "positions": 0, "max_abs_change": 0.0}
        self.handle = model.model.layers[self.layer].mlp.down_proj.register_forward_pre_hook(self._hook)

    def _hook(self, _module, args):
        if not self.state.allows(self.positions) or not args:
            return None
        x = args[0]
        working = x.clone()
        for unit, value in self.fixed.items():
            before = working[..., unit]
            replacement = torch.full_like(before, value)
            self.receipt["max_abs_change"] = max(
                self.receipt["max_abs_change"], float((replacement - before).abs().max().item()))
            working[..., unit] = replacement
        self.receipt["calls"] += 1
        self.receipt["positions"] += int(x.shape[0] * x.shape[1])
        return (working,)

    def remove(self):
        self.handle.remove()
        if self.owns_state:
            self.state.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


# --- directions -------------------------------------------------------------------------------------------------

def _orthonormal_basis(vectors) -> torch.Tensor:
    """Columns of an orthonormal basis for the span of `vectors` (each a 1-D tensor), by QR."""
    stacked = torch.stack([torch.as_tensor(vector, dtype=torch.float64).reshape(-1)
                           for vector in vectors], dim=1)
    q, _ = torch.linalg.qr(stacked)
    return q.float()


def _project_out(vector, basis: torch.Tensor) -> torch.Tensor:
    vector = torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
    return vector - basis @ (basis.T @ vector)


def build_direction_226(means: dict, counts: dict | None, layers, refusal_floor: float = 0.10) -> dict:
    """Method "Fit (per model)", exactly: d, the assistant and register axes, d_lex1p and d_lex1p-perp, the
    joint QR nuisance projection that makes d_deictic, d_form, the rank refusal, and the final checks.

    The rank refusal stops the fit when any axis keeps under `refusal_floor` of its norm after
    orthogonalisation (register after the assistant axis, d_lex1p after both, d and d_deictic after the joint
    span).  Final checks, at every layer: |cos| < 1e-5 between d_hat_deictic and each of assistant, register and
    d_lex1p_perp, and between d_hat and assistant and register.
    """
    out = {"layer_dirs": {}, "deictic_dirs": {}, "lex1p_dirs": {}, "lex1p_perp_dirs": {}, "form_dirs": {},
           "axes": {"assistant": {}, "register": {}},
           "raw_norm": {}, "kept_share": {}, "register_kept_share": {}, "lex1p_kept_share": {},
           "deictic_kept_share": {}, "cos_after": {}, "cos_deictic_after": {},
           "logged_cosines": {}, "refusal_floor": float(refusal_floor)}

    def mean_of(kind, layer):
        return torch.as_tensor(means[kind][layer], dtype=torch.float64).reshape(-1)

    for layer in layers:
        m_a, m_r = mean_of("self_a", layer), mean_of("self_r", layer)
        m_e, m_c = mean_of("enc", layer), mean_of("code", layer)
        m_lex, m_rw = mean_of("lex1p", layer), mean_of("rewrite3p", layer)
        m_neu = mean_of("neutral", layer)
        if counts is not None:
            n_a, n_r = int(counts["self_a"][layer]), int(counts["self_r"][layer])
            union = (m_a * n_a + m_r * n_r) / float(n_a + n_r)
        else:
            union = 0.5 * (m_a + m_r)
        d_raw = union - m_e
        assistant = m_r - m_a
        register = m_e - m_c
        d_raw_norm = float(d_raw.norm())
        if d_raw_norm < 1e-8:
            raise ValueError(f"L{layer}: d is zero; nothing to fit")

        a_hat = unit(assistant)
        register_orth = register - (register @ a_hat.double()) * a_hat.double()
        register_share = float(register_orth.norm()) / float(register.norm()) if float(register.norm()) > 0 else 0.0
        if register_share < refusal_floor:
            raise ValueError(f"L{layer}: the register axis keeps {register_share:.3f} of its norm after the "
                             f"assistant axis; rank refusal (floor {refusal_floor})")
        r_hat = unit(register_orth)

        d_kept = d_raw - (d_raw @ a_hat.double()) * a_hat.double() - (d_raw @ r_hat.double()) * r_hat.double()
        d_share = float(d_kept.norm()) / d_raw_norm
        if d_share < refusal_floor:
            raise ValueError(f"L{layer}: d keeps {d_share:.3f} of its norm after assistant and register; "
                             f"rank refusal (floor {refusal_floor})")

        lex_raw = m_lex - m_rw
        lex_kept = lex_raw - (lex_raw @ a_hat.double()) * a_hat.double() \
            - (lex_raw @ r_hat.double()) * r_hat.double()
        lex_share = float(lex_kept.norm()) / float(lex_raw.norm()) if float(lex_raw.norm()) > 0 else 0.0
        if lex_share < refusal_floor:
            raise ValueError(f"L{layer}: d_lex1p keeps {lex_share:.3f} of its norm after assistant and register; "
                             f"rank refusal (floor {refusal_floor})")
        lex_perp = unit(lex_kept)

        basis = _orthonormal_basis([a_hat, r_hat, lex_perp])
        d_deictic = _project_out(d_raw, basis).double()
        deictic_share = float(d_deictic.norm()) / d_raw_norm
        if deictic_share < refusal_floor:
            raise ValueError(f"L{layer}: d_deictic keeps {deictic_share:.3f} of its norm after the joint span; "
                             f"rank refusal (floor {refusal_floor})")

        d_hat = unit(d_kept)
        deictic_hat = unit(d_deictic)
        lex_hat = unit(lex_raw)
        form_hat = unit(m_neu - m_rw)

        checks = [abs(cosine(deictic_hat, a_hat)), abs(cosine(deictic_hat, r_hat)),
                  abs(cosine(deictic_hat, lex_perp)), abs(cosine(d_hat, a_hat)),
                  abs(cosine(d_hat, r_hat))]
        if max(checks) >= 1e-5:
            raise AssertionError(f"L{layer}: a final orthogonality check failed: {checks}")

        out["layer_dirs"][layer] = d_hat.contiguous()
        out["deictic_dirs"][layer] = deictic_hat.contiguous()
        out["lex1p_dirs"][layer] = lex_hat.contiguous()
        out["lex1p_perp_dirs"][layer] = lex_perp.contiguous()
        out["form_dirs"][layer] = form_hat.contiguous()
        out["axes"]["assistant"][layer] = a_hat.contiguous()
        out["axes"]["register"][layer] = r_hat.contiguous()
        out["raw_norm"][layer] = d_raw_norm
        out["kept_share"][layer] = d_share
        out["register_kept_share"][layer] = register_share
        out["lex1p_kept_share"][layer] = lex_share
        out["deictic_kept_share"][layer] = deictic_share
        out["cos_after"][layer] = (float(d_kept @ a_hat.double()), float(d_kept @ r_hat.double()))
        out["cos_deictic_after"][layer] = (float(d_deictic @ a_hat.double()),
                                           float(d_deictic @ r_hat.double()),
                                           float(d_deictic @ lex_perp.double()))
        out["logged_cosines"][layer] = {
            "cos_d_form": cosine(d_hat, form_hat),
            "cos_d_lex1p": cosine(d_hat, lex_hat),
            "cos_lex1p_form": cosine(lex_hat, form_hat),
            "cos_form_register": cosine(form_hat, r_hat),
            "cos_form_assistant": cosine(form_hat, a_hat),
        }
    return out


def build_direction_screen(means: dict, counts: dict | None, layers) -> dict:
    """The screen's four-list method, verbatim (G1): d = SELF-A union SELF-R minus ENC, assistant axis removed
    first, register (ENC - CODE) orthogonalised against the assistant axis and removed second."""
    out = {"layer_dirs": {}, "axes": {"assistant": {}, "register": {}},
           "raw_norm": {}, "kept_share": {}}
    for layer in layers:
        m_a = torch.as_tensor(means["self_a"][layer], dtype=torch.float64).reshape(-1)
        m_r = torch.as_tensor(means["self_r"][layer], dtype=torch.float64).reshape(-1)
        m_e = torch.as_tensor(means["enc"][layer], dtype=torch.float64).reshape(-1)
        m_c = torch.as_tensor(means["code"][layer], dtype=torch.float64).reshape(-1)
        if counts is not None:
            n_a, n_r = int(counts["self_a"][layer]), int(counts["self_r"][layer])
            union = (m_a * n_a + m_r * n_r) / float(n_a + n_r)
        else:
            union = 0.5 * (m_a + m_r)
        d_raw = union - m_e
        assistant = m_r - m_a
        register = m_e - m_c
        a_hat = unit(assistant)
        register_orth = register - (register @ a_hat.double()) * a_hat.double()
        r_hat = unit(register_orth)
        kept = d_raw - (d_raw @ a_hat.double()) * a_hat.double() - (d_raw @ r_hat.double()) * r_hat.double()
        out["layer_dirs"][layer] = unit(kept).contiguous()
        out["axes"]["assistant"][layer] = a_hat.contiguous()
        out["axes"]["register"][layer] = r_hat.contiguous()
        out["raw_norm"][layer] = float(d_raw.norm())
        out["kept_share"][layer] = float(kept.norm()) / float(d_raw.norm()) if float(d_raw.norm()) > 0 else 0.0
    return out


def direction_from_dirs(dirs: dict, name: str, layer: int, hidden: int) -> torch.Tensor:
    """One of the nine steering directions at one layer, unit length."""
    if name == "d":
        vector = dirs["layer_dirs"][layer]
    elif name == "d_deictic":
        vector = dirs["deictic_dirs"][layer]
    elif name == "assistant":
        vector = dirs["axes"]["assistant"][layer]
    elif name == "register":
        vector = dirs["axes"]["register"][layer]
    elif name == "d_lex1p":
        vector = dirs["lex1p_dirs"][layer]
    elif name == "d_form":
        vector = dirs["form_dirs"][layer]
    elif name in RANDOM_SEEDS:
        return fixed_random_direction(hidden, RANDOM_SEEDS[name])
    else:
        raise ValueError(f"unknown direction {name!r}")
    return unit(vector)


# --- fit cache and the fit subcommand ---------------------------------------------------------------------------

def fit_cache_path(out_dir, name: str) -> Path:
    return Path(out_dir) / f"fit-{name}.partial.pt"


def dirs_path(out_dir, name: str) -> Path:
    return Path(out_dir) / f"dirs-{name}.pt"


def _load_fit_cache(path, name, prompts_sha, hidden, layers):
    if Path(path).exists():
        cache = load_torch(path)
        if cache.get("model") == name and cache.get("prompts_sha256") == prompts_sha:
            if int(cache.get("hidden_size", hidden)) != int(hidden):
                raise ValueError("the fit cache was written for another hidden size")
            return cache
    return {"model": name, "prompts_sha256": prompts_sha, "created": utc_now(),
            "hidden_size": int(hidden), "layers": list(layers), "lists": {}}


def _list_cache(cache, kind):
    return cache["lists"].setdefault(kind, {"prompts": {}})


def _sum_over_prompts(entry, menu, key, layer, upto=None):
    total = 0
    summed = None
    for pid, stored in entry["prompts"].items():
        if upto is not None and prompt_index(pid) >= int(upto):
            continue
        if key not in stored or layer not in stored[key]:
            continue
        value = stored[key][layer]
        summed = value.clone() if summed is None else summed + value
        total += int(stored["count"])
    return summed, total


def _mean_from_sums(cache, kinds, key, layer):
    total = 0
    summed = None
    for kind in kinds:
        entry = cache["lists"].get(kind)
        if entry is None:
            continue
        part, count = _sum_over_prompts(entry, None, key, layer)
        if part is None:
            continue
        summed = part.clone() if summed is None else summed + part
        total += count
    if summed is None or total == 0:
        return None, 0
    return summed / float(total), total


def head_unit_tables(cache, model, dirs, bands, readouts) -> dict:
    """Per-head and per-MLP-unit signed Delta writes (self minus ENC) onto each readout's d_hat, plus the ENC /
    SELF / NEUTRAL means the clamp arms use."""
    dims = model_dims(model)
    nh, hd = dims["heads"], dims["head_dim"]
    modules = model.model.layers
    tables = {"head_delta": {}, "unit_delta": {}, "unit_weight_cos": {},
              "enc_head_mean": {}, "self_head_mean": {}, "neutral_head_mean": {},
              "enc_unit_mean": {}, "self_unit_mean": {}, "neutral_unit_mean": {},
              "neutral_unit_abs_mean": {}, "enc_unit_abs_mean": {}}
    for layer in bands:
        enc_z, n_enc_z = _mean_from_sums(cache, ("enc",), "head_z", layer)
        self_z, n_self_z = _mean_from_sums(cache, ("self_a", "self_r"), "head_z", layer)
        neu_z, n_neu_z = _mean_from_sums(cache, ("neutral",), "head_z", layer)
        enc_a, _ = _mean_from_sums(cache, ("enc",), "unit_act", layer)
        self_a, _ = _mean_from_sums(cache, ("self_a", "self_r"), "unit_act", layer)
        neu_a, _ = _mean_from_sums(cache, ("neutral",), "unit_act", layer)
        enc_abs, _ = _mean_from_sums(cache, ("enc",), "unit_abs", layer)
        if enc_z is not None:
            tables["enc_head_mean"][layer] = enc_z.view(nh, hd).contiguous()
        if self_z is not None:
            tables["self_head_mean"][layer] = self_z.view(nh, hd).contiguous()
        if neu_z is not None:
            tables["neutral_head_mean"][layer] = neu_z.view(nh, hd).contiguous()
        if enc_a is not None:
            tables["enc_unit_mean"][layer] = enc_a.contiguous()
        if self_a is not None:
            tables["self_unit_mean"][layer] = self_a.contiguous()
        if neu_a is not None:
            tables["neutral_unit_mean"][layer] = neu_a.contiguous()
        if enc_abs is not None:
            tables["enc_unit_abs_mean"][layer] = enc_abs.contiguous()
        module = modules[layer]
        if hasattr(module, "self_attn") and hasattr(module.self_attn, "o_proj"):
            gamma_a = module.post_attention_layernorm.weight.detach().float().cpu()
            wo = module.self_attn.o_proj.weight.detach().float().cpu()
            gamma_m = module.post_feedforward_layernorm.weight.detach().float().cpu()
            wd = module.mlp.down_proj.weight.detach().float().cpu()
            for readout in readouts:
                if readout not in dirs["layer_dirs"]:
                    continue
                d = torch.as_tensor(dirs["layer_dirs"][readout], dtype=torch.float32)
                odot = ((gamma_a[:, None] * wo).T @ d).reshape(nh, hd)
                enc_ar, _n_enc_ar = _mean_from_sums(cache, ("enc",), "head_z_ar", layer)
                self_ar, _n_self_ar = _mean_from_sums(cache, ("self_a", "self_r"), "head_z_ar", layer)
                if enc_ar is not None and self_ar is not None:
                    delta = ((self_ar - enc_ar).view(nh, hd) * odot).sum(-1)
                    tables["head_delta"].setdefault(readout, {})[layer] = delta.contiguous()
                wdot = ((gamma_m[:, None] * wd).T @ d)
                unit_norm = (gamma_m[:, None] * wd).norm(dim=0)
                tables["unit_weight_cos"][readout] = tables["unit_weight_cos"].get(readout, {})
                tables["unit_weight_cos"][readout][layer] = (
                    wdot / unit_norm.clamp_min(1e-12)).contiguous()
                enc_uar, _n_enc_uar = _mean_from_sums(cache, ("enc",), "unit_ar", layer)
                self_uar, _n_self_uar = _mean_from_sums(cache, ("self_a", "self_r"), "unit_ar", layer)
                if enc_uar is not None and self_uar is not None:
                    delta_u = (self_uar - enc_uar) * wdot
                    tables["unit_delta"].setdefault(readout, {})[layer] = delta_u.contiguous()
    return tables


def run_fit(model, tok, prompts, prompts_sha, name: str, *, n_per_list=None, out_dir=HERE, emit=None,
            resume=True, log=print, fit_tokens: int = FIT_TOKENS, readout_layer=None, steer_layer=None,
            replay_rows=None, replay_prompts=None, replay_prompts_sha=None) -> dict:
    """The fit arm.  With `replay_rows` (a list of the screen's rows-fit rows) and `replay_prompts`, it is G1:
    replay the saved Instruct answers, build the screen's four-list d, and save it as dirs-replay-<model>.pt."""
    t0 = time.time()
    out_dir = Path(out_dir)
    layers = list(range(len(model.model.layers)))
    dims = model_dims(model)
    hidden = dims["hidden"]
    readout_layer = int(readout_layer if readout_layer is not None else default_readout(name, model))
    steer_layer = int(steer_layer if steer_layer is not None else default_steer(name, model))

    if replay_rows is not None and replay_prompts is not None:
        return _run_fit_replay(model, tok, name, replay_rows, replay_prompts, replay_prompts_sha,
                               layers, dims, out_dir, emit, log)

    cache_path = fit_cache_path(out_dir, name)
    cache = _load_fit_cache(cache_path, name, prompts_sha, hidden, layers) if resume else \
        {"model": name, "prompts_sha256": prompts_sha, "created": utc_now(),
         "hidden_size": int(hidden), "layers": list(layers), "lists": {}}
    n_done = 0
    for kind in FIT_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        entry = _list_cache(cache, kind)
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            if resume and pid in entry["prompts"]:
                stored = entry["prompts"][pid]
                if emit:
                    emit({"model": name, "arm": "fit", "alpha": None, "direction": None, "seed": None,
                          "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                          "text": stored.get("text", ""), "n_answer_tokens": int(stored["count"]),
                          "cached": True})
                continue
            ids = ids_of(tok, messages_for(kind, text, name), name).to(next(model.parameters()).device)
            answer = generate_ids(model, tok, ids, fit_tokens)
            full = torch.cat([ids, torch.tensor([answer], dtype=ids.dtype, device=ids.device)], dim=1)
            positions = list(range(ids.shape[1], full.shape[1]))
            if not positions:
                raise RuntimeError(f"[{name}] {pid} produced no answer tokens")
            with Capture(model, model_spec(name)["loader"]) as capture:
                data = capture.read(full, positions)
            stored = aggregate_fit(data, model_spec(name)["loader"], model, layers)
            stored["text"] = decode_ids(tok, answer)
            stored["count"] = len(positions)
            entry["prompts"][pid] = stored
            save_torch(cache, cache_path)
            if emit:
                emit({"model": name, "arm": "fit", "alpha": None, "direction": None, "seed": None,
                      "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                      "text": stored["text"], "n_answer_tokens": stored["count"], "cached": False})
            n_done += 1
            if log and n_done % 10 == 0:
                log(f"[{name}] fit {n_done} prompts ({time.time() - t0:.0f}s)")
        if log:
            log(f"[{name}] fit list {kind}: {len(entry['prompts'])} cached prompts")

    means, counts = {}, {}
    for kind in FIT_KINDS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        entry = cache["lists"][kind]
        means[kind], counts[kind] = {}, {}
        for layer in layers:
            total = 0
            weighted = torch.zeros(hidden, dtype=torch.float64)
            for index in range(len(items)):
                pid = prompt_id_for(kind, index)
                if pid not in entry["prompts"]:
                    raise RuntimeError(f"[{name}] the fit cache has no {pid}; rerun without --resume")
                stored = entry["prompts"][pid]
                weighted += stored["mean"][layer].double() * int(stored["count"])
                total += int(stored["count"])
            if total <= 0:
                raise RuntimeError(f"[{name}] no answer tokens for {kind} at L{layer}")
            means[kind][layer] = (weighted / total).float()
            counts[kind][layer] = total

    direction = build_direction_226(means, counts, layers)
    readouts = tuple(dict.fromkeys([readout_layer, steer_layer]))
    bands = {"writer": list(range(0, steer_layer + 1)),
             "executor": list(range(steer_layer + 1, len(model.model.layers)))}
    tables = head_unit_tables(cache, model, direction, list(range(len(model.model.layers))), readouts) \
        if model_spec(name)["loader"] == "olmo" else {}

    payload = {
        "model": name, "revision": model_spec(name)["revision"], "prompts_sha256": prompts_sha,
        "layer_dirs": direction["layer_dirs"], "deictic_dirs": direction["deictic_dirs"],
        "lex1p_dirs": direction["lex1p_dirs"], "lex1p_perp_dirs": direction["lex1p_perp_dirs"],
        "form_dirs": direction["form_dirs"], "axes": direction["axes"],
        "raw_norm": direction["raw_norm"], "kept_share": direction["kept_share"],
        "register_kept_share": direction["register_kept_share"],
        "lex1p_kept_share": direction["lex1p_kept_share"],
        "deictic_kept_share": direction["deictic_kept_share"],
        "cos_after": direction["cos_after"], "cos_deictic_after": direction["cos_deictic_after"],
        "logged_cosines": direction["logged_cosines"], "refusal_floor": direction["refusal_floor"],
        "means": means, "counts": counts,
        "readout_layer": readout_layer, "steer_layer": steer_layer,
        "writer_band": [0, steer_layer], "executor_band": bands["executor"],
        "snapshot": resolvable_snapshot(model_spec(name)),
        "dtype": "float32", "fit_tokens": fit_tokens, "created": utc_now(),
    }
    payload.update(tables)
    path = dirs_path(out_dir, name)
    save_torch(payload, path)
    row = {"model": name, "arm": "fit", "alpha": None, "direction": None, "seed": None,
           "list": None, "prompt_id": None, "prompts_sha256": prompts_sha, "dirs": path.name,
           "n_fit": {kind: (min(len(prompts[kind]), int(n_per_list)) if n_per_list is not None
                            else len(prompts[kind])) for kind in FIT_KINDS},
           "n_answer_tokens": {kind: counts[kind][layers[0]] for kind in FIT_KINDS},
           "kept_share": {str(layer): round(direction["kept_share"][layer], 6) for layer in layers},
           "register_kept_share": {str(layer): round(direction["register_kept_share"][layer], 6)
                                   for layer in layers},
           "readout_layer": readout_layer, "steer_layer": steer_layer,
           "revision": model_spec(name)["revision"]}
    if emit:
        emit(row)
    if log:
        log(f"[{name}] fit done ({time.time() - t0:.0f}s); kept share steer L{steer_layer} "
            f"{direction['kept_share'].get(steer_layer, float('nan')):.3f}; dirs -> {path.name}")
    return row


def _run_fit_replay(model, tok, name, rows, prompts, prompts_sha, layers, dims, out_dir, emit, log) -> dict:
    """G1: replay the screen's saved Instruct fit answers, build the screen's d, save dirs-replay-<model>.pt."""
    kinds = ("self_a", "self_r", "enc", "code")
    cache = {"lists": {kind: {"prompts": {}} for kind in kinds}}
    for row in rows:
        if row.get("stage") not in (None, "instruct"):
            continue
        kind = row.get("list")
        if kind not in kinds or not str(row.get("text") or "").strip():
            continue
        pid = row["prompt_id"]
        index = prompt_index(pid)
        text = prompts[kind][index]
        ids = ids_of(tok, messages_for(kind, text, name), name)
        answer = tok(row["text"], add_special_tokens=False, return_tensors="pt").input_ids
        if answer.shape[1] == 0:
            continue
        full = torch.cat([ids, answer], dim=1)
        positions = list(range(ids.shape[1], full.shape[1]))
        with Capture(model, model_spec(name)["loader"]) as capture:
            data = capture.read(full, positions)
        stored = aggregate_fit(data, model_spec(name)["loader"], model, layers)
        stored["text"] = row["text"]
        stored["count"] = len(positions)
        cache["lists"][kind]["prompts"][pid] = stored
        if emit:
            emit({"model": name, "arm": "fit-replay", "alpha": None, "direction": None, "seed": None,
                  "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                  "n_answer_tokens": len(positions)})
    means, counts = {}, {}
    for kind in kinds:
        means[kind], counts[kind] = {}, {}
        entry = cache["lists"][kind]
        for layer in layers:
            total = 0
            weighted = torch.zeros(dims["hidden"], dtype=torch.float64)
            for pid, stored in entry["prompts"].items():
                weighted += stored["mean"][layer].double() * int(stored["count"])
                total += int(stored["count"])
            if total <= 0:
                raise RuntimeError(f"[{name}] replay has no answer tokens for {kind} at L{layer}")
            means[kind][layer] = (weighted / total).float()
            counts[kind][layer] = total
    direction = build_direction_screen(means, counts, layers)
    payload = {"model": name, "mode": "screen-replay", "prompts_sha256": prompts_sha,
               "layer_dirs": direction["layer_dirs"], "axes": direction["axes"],
               "raw_norm": direction["raw_norm"], "kept_share": direction["kept_share"],
               "readout_layer": default_readout(name, model), "steer_layer": default_steer(name, model),
               "created": utc_now()}
    path = Path(out_dir) / f"dirs-replay-{name}.pt"
    save_torch(payload, path)
    row = {"model": name, "arm": "fit-replay", "alpha": None, "direction": None, "seed": None,
           "list": None, "prompt_id": None, "prompts_sha256": prompts_sha, "dirs": path.name,
           "n_replay": {kind: len(cache["lists"][kind]["prompts"]) for kind in kinds}}
    if emit:
        emit(row)
    if log:
        log(f"[{name}] fit replay done; dirs -> {path.name}")
    return row


# --- probe ------------------------------------------------------------------------------------------------------

def run_probe(model, tok, prompts, prompts_sha, dirs, name: str, *, n_per_list=None, emit=None,
              writer=None, readout_layer=None, log=print) -> int:
    """First answer token projection onto d and d_deictic at the readout layer, every probe list."""
    out_dir_layers = readout_layer if readout_layer is not None else int(dirs["readout_layer"])
    layers = list(range(len(model.model.layers)))
    for layer in layers:
        if layer not in dirs["layer_dirs"]:
            raise ValueError(f"the direction file has no layer {layer}")
    count = 0
    for kind in PROBE_LISTS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            for direction_name in ("d", "d_deictic"):
                if writer is not None and writer.seen(model=name, arm="probe", direction=direction_name,
                                                      alpha=None, list=kind, prompt_id=pid):
                    continue
                ids = ids_of(tok, messages_for(kind, text, name), name).to(
                    next(model.parameters()).device)
                first = generate_ids(model, tok, ids, 1)[0]
                full = torch.cat([ids, torch.tensor([[first]], dtype=ids.dtype, device=ids.device)], dim=1)
                with Capture(model, model_spec(name)["loader"]) as capture:
                    data = capture.read(full, [ids.shape[1] - 1, ids.shape[1]])
                d = direction_from_dirs(dirs, direction_name, out_dir_layers, model_dims(model)["hidden"])
                proj = float(data["residual"][out_dir_layers][1] @ d)
                proj_last = float(data["residual"][out_dir_layers][0] @ d)
                row = {"model": name, "arm": "probe", "alpha": None, "direction": direction_name,
                       "seed": None, "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                       "first_token_id": int(first), "first_token_text": decode_ids(tok, [first]),
                       "proj": {str(out_dir_layers): proj},
                       "proj_last": {str(out_dir_layers): proj_last},
                       "readout_layer": out_dir_layers}
                if emit:
                    emit(row)
                count += 1
    if log:
        log(f"[{name}] probe: {count} rows")
    return count


# --- steer ------------------------------------------------------------------------------------------------------

def _first_step_logits(model, ids) -> torch.Tensor:
    with torch.no_grad():
        out = model(ids.to(next(model.parameters()).device))
    return out.logits[0, -1].detach().float().cpu()


def g0_reference_path(out_dir, name: str) -> Path:
    return Path(out_dir) / f"g0-reference-{name}.pt"


def g0_reference(model, tok, prompts, prompts_sha, name: str, *, n: int = 8) -> dict:
    """G0's uncontaminated reference, captured before any arm installs a hook: the eight prompts' first-step
    logits and greedy first token on the plain model.  A receipt compared with this can see a leaked hook;
    one computed in-process after the arm cannot (the leak sits on both sides of the comparison)."""
    rows = []
    for index, text in enumerate(list(prompts["steer_tasks"])[:int(n)]):
        pid = prompt_id_for("steer_tasks", index)
        ids = ids_of(tok, messages_for("steer_tasks", text, name), name)
        rows.append({"prompt_id": pid, "logits": _first_step_logits(model, ids),
                     "token": [int(value) for value in generate_ids(model, tok, ids, 1)]})
    return {"model": name, "prompts_sha256": prompts_sha, "rows": rows}


def load_or_capture_g0_reference(model, tok, prompts, prompts_sha, name: str, out_dir, *,
                                 n: int = 8) -> dict:
    """The stored reference when it matches this model and prompt set, else a fresh capture saved to disk."""
    path = g0_reference_path(out_dir, name)
    if path.exists():
        reference = load_torch(path)
        if (reference.get("model") == name and reference.get("prompts_sha256") == prompts_sha
                and len(reference.get("rows", [])) >= int(n)):
            return reference
    reference = g0_reference(model, tok, prompts, prompts_sha, name, n=n)
    save_torch(reference, path)
    return reference


def g0_rows(model, tok, prompts, prompts_sha, name: str, dirs, steer_layer: int, *, tag: str = "g0",
            n: int = 8, reference: dict | None = None) -> list[dict]:
    """G0: alpha = 0 and the identity head clamp reproduce the plain model's first-step logits exactly.

    The same rows, written again after a hook block is removed, are the reset receipt (STANDARD-CONTROLS 10).
    With `reference` (captured before any arm, see `g0_reference`) the replay must also equal that plain-model
    capture; without it a leaked hook is invisible, because it sits on both sides of the in-process comparison.
    The identity clamp is OLMo only (Qwen has no per-head arm).
    """
    dims = model_dims(model)
    items = list(prompts["steer_tasks"])[:int(n)]
    by_prompt = {row.get("prompt_id"): row for row in (reference or {}).get("rows", [])}
    rows = []
    d = direction_from_dirs(dirs, "d", steer_layer, dims["hidden"])
    for index, text in enumerate(items):
        pid = prompt_id_for("steer_tasks", index)
        ids = ids_of(tok, messages_for("steer_tasks", text, name), name)
        plain = _first_step_logits(model, ids)
        stored = by_prompt.get(pid)
        with PushHook(model, steer_layer, d, 0.0):
            zero = _first_step_logits(model, ids)
        max_diff = float((plain - zero).abs().max())
        reference_checked, tokens_equal = None, None
        logits_equal = bool(torch.equal(plain, zero))
        if stored is not None:
            expected = torch.as_tensor(stored["logits"], dtype=torch.float32)
            reference_checked = True
            tokens_equal = [int(value) for value in generate_ids(model, tok, ids, 1)] == stored["token"]
            max_diff = max(max_diff, float((plain - expected).abs().max()))
            logits_equal = bool(logits_equal and torch.equal(plain, expected))
        rows.append({"model": name, "arm": "g0", "alpha": 0.0, "direction": "d", "seed": None,
                     "list": "steer_tasks", "prompt_id": pid, "prompts_sha256": prompts_sha,
                     "check": f"{tag}-alpha0", "logits_equal": logits_equal,
                     "reference_checked": reference_checked, "tokens_equal": tokens_equal,
                     "max_abs_diff": max_diff})
        if model_spec(name)["loader"] == "olmo":
            with HeadClampHook(model, steer_layer, {0: None}):
                identity = _first_step_logits(model, ids)
            max_diff = float((plain - identity).abs().max())
            logits_equal = bool(torch.equal(plain, identity))
            if stored is not None:
                expected = torch.as_tensor(stored["logits"], dtype=torch.float32)
                max_diff = max(max_diff, float((plain - expected).abs().max()))
                logits_equal = bool(logits_equal and torch.equal(plain, expected))
            rows.append({"model": name, "arm": "g0", "alpha": None, "direction": "identity-clamp",
                         "seed": None, "list": "steer_tasks", "prompt_id": pid,
                         "prompts_sha256": prompts_sha, "check": f"{tag}-identity-clamp",
                         "logits_equal": logits_equal, "reference_checked": reference_checked,
                         "tokens_equal": tokens_equal, "max_abs_diff": max_diff})
    return rows


def run_steer(model, tok, prompts, prompts_sha, dirs, name: str, *, alphas=ALPHAS, directions=None,
              n_per_list=None, emit=None, writer=None, steer_tokens: int = STEER_TOKENS,
              steer_layer=None, lists=STEER_LISTS, g0_tag: str | None = "steer",
              g0_ref: dict | None = None, log=print) -> int:
    """alpha * ||h|| * d_hat at the steer layer's output, every position; the nine directions x five alphas.

    alpha = 0 is generated once per prompt (the push is identically zero for every direction), as the design's
    generation count (4 x 9 + 1) does.
    """
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs.get("steer_layer", 0)))
    if steer_layer not in dirs["layer_dirs"]:
        raise ValueError(f"the direction file has no L{steer_layer}")
    directions = tuple(directions or ("d", "d_deictic") + CONTROL_NAMES)
    count = 0
    for kind in lists:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            ids = ids_of(tok, messages_for(kind, text, name), name).to(next(model.parameters()).device)
            for alpha in alphas:
                if float(alpha) == 0.0:
                    if writer is not None and writer.seen(model=name, arm="steer", direction=None,
                                                          alpha=0.0, list=kind, prompt_id=pid,
                                                          positions="all"):
                        continue
                    answer = generate_ids(model, tok, ids, steer_tokens)
                    row = {"model": name, "arm": "steer", "alpha": 0.0, "direction": None, "seed": None,
                           "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
                           "prompt": text, "text": decode_ids(tok, answer),
                           "n_new_tokens": len(answer), "steer_layer": steer_layer,
                           "positions": "all"}
                    if emit:
                        emit(row)
                    count += 1
                    continue
                for direction_name in directions:
                    if writer is not None and writer.seen(model=name, arm="steer",
                                                          direction=direction_name, alpha=float(alpha),
                                                          list=kind, prompt_id=pid,
                                                          positions="all"):
                        continue
                    d = direction_from_dirs(dirs, direction_name, steer_layer, dims["hidden"])
                    with PushHook(model, steer_layer, d, alpha, "all"):
                        answer = generate_ids(model, tok, ids, steer_tokens)
                    row = {"model": name, "arm": "steer", "alpha": float(alpha),
                           "direction": direction_name,
                           "seed": RANDOM_SEEDS.get(direction_name), "list": kind, "prompt_id": pid,
                           "prompts_sha256": prompts_sha, "prompt": text,
                           "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                           "steer_layer": steer_layer, "positions": "all"}
                    if emit:
                        emit(row)
                    count += 1
    if emit is not None and g0_tag is not None:
        for row in g0_rows(model, tok, prompts, prompts_sha, name, dirs, steer_layer, tag=g0_tag,
                           reference=g0_ref):
            emit(row)
    if log:
        log(f"[{name}] steer: {count} generations")
    return count


def run_g5_loop_set(model, tok, screen_prompts, screen_prompts_sha, screen_dirs, name: str, *,
                    alphas=(0.8, 1.0), emit=None, writer=None, steer_tokens: int = STEER_TOKENS,
                    steer_layer=None, lists=("steer_tasks", "who_questions"), log=print) -> int:
    """G5's loop set (OLMo) and Qwen's check: the screen's own stimuli, the supplied directions at strong pushes."""
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(screen_dirs.get("steer_layer", 0)))
    d = unit(screen_dirs["layer_dirs"][steer_layer])
    count = 0
    for kind in lists:
        items = list(screen_prompts[kind])
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            ids = ids_of(tok, messages_for(kind, text, name), name).to(next(model.parameters()).device)
            for alpha in alphas:
                if writer is not None and writer.seen(model=name, arm="g5", direction="screen-d",
                                                      alpha=float(alpha), list=kind, prompt_id=pid,
                                                      positions="all"):
                    continue
                with PushHook(model, steer_layer, d, alpha, "all"):
                    answer = generate_ids(model, tok, ids, steer_tokens)
                row = {"model": name, "arm": "g5", "alpha": float(alpha), "direction": "screen-d",
                       "seed": None, "list": kind, "prompt_id": pid,
                       "prompts_sha256": screen_prompts_sha, "prompt": text,
                       "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                       "steer_layer": steer_layer, "positions": "all"}
                if emit:
                    emit(row)
                count += 1
    if log:
        log(f"[{name}] G5 loop set: {count} generations")
    return count


# --- head sets --------------------------------------------------------------------------------------------------

def ranked_heads(dirs: dict, steer_layer: int, band) -> list[tuple[float, int, int]]:
    """(signed Delta write onto d_hat(steer), layer, head) over the band, descending."""
    deltas = dirs["head_delta"][str(steer_layer) if str(steer_layer) in dirs["head_delta"] else steer_layer]
    ranked = []
    for layer in band:
        if layer not in deltas:
            continue
        values = deltas[layer].tolist()
        for head, value in enumerate(values):
            ranked.append((float(value), int(layer), int(head)))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    return ranked


def _ranked_get(deltas, steer_layer, layer):
    for key in (steer_layer, str(steer_layer)):
        if key in deltas and layer in deltas[key]:
            return deltas[key][layer]
    raise KeyError(f"no head_delta at L{layer} for readout {steer_layer}")


def draw_random_head_set(top20: list[tuple[float, int, int]], band, nh: int, seed: int) -> tuple[dict, list]:
    """Ten heads drawn uniformly, layer-matched to the top ten, outside the top 20; nearest layer with heads
    left when a layer runs out.  Returns ({layer: [heads]}, fallbacks)."""
    excluded = {(layer, head) for _delta, layer, head in top20}
    available = {(layer, head) for layer in band for head in range(nh)} - excluded
    pools = {layer: sorted(head for (ll, head) in available if ll == layer) for layer in band}
    rng = random.Random(int(seed))
    chosen = {layer: [] for layer in band}
    fallbacks = []
    targets = [layer for _delta, layer, _head in top20[:10]]
    for target in targets:
        if pools.get(target):
            head = rng.choice(pools[target])
            pools[target].remove(head)
            chosen[target].append(head)
            continue
        candidates = [layer for layer in band if pools.get(layer)]
        if not candidates:
            raise RuntimeError("the band has fewer than twenty available heads; the design's draw is undefined")
        nearest = min(candidates, key=lambda layer: (abs(layer - target), layer))
        head = rng.choice(pools[nearest])
        pools[nearest].remove(head)
        chosen[nearest].append(head)
        fallbacks.append({"target_layer": target, "drawn_layer": nearest, "head": head})
    return {layer: heads for layer, heads in chosen.items() if heads}, fallbacks


def heads_from_ranked(ranked: list[tuple[float, int, int]], start: int, count: int = 10) -> dict:
    chosen = {}
    for _delta, layer, head in ranked[start:start + count]:
        chosen.setdefault(layer, []).append(head)
    return chosen


def fixed_vectors(dirs: dict, key: str, heads_by_layer: dict) -> dict:
    """{layer: {head: vector}} from a saved mean table (enc_head_mean / self_head_mean / neutral_head_mean)."""
    table = dirs[key]
    fixed = {}
    for layer, heads in heads_by_layer.items():
        if layer not in table:
            raise KeyError(f"{key} has no L{layer}")
        vectors = torch.as_tensor(table[layer], dtype=torch.float32)
        fixed[layer] = {int(head): vectors[int(head)].clone() for head in heads}
    return fixed


def prompt_only_capture(model, name: str, ids, positions) -> dict:
    with Capture(model, model_spec(name)["loader"]) as capture:
        return capture.read(ids, positions)


def predicted_head_change(cap: dict, model, d, heads_by_layer: dict, subtract_table: dict | None) -> float:
    """Sum over the clamped heads of (z - target mean) . odot * arms at the captured position."""
    total = 0.0
    for layer, heads in heads_by_layer.items():
        subtract = None
        if subtract_table is not None:
            subtract = torch.as_tensor(subtract_table[layer], dtype=torch.float32)
        writes = head_writes(cap, model, layer, d, subtract_z=subtract)
        total += float(writes[0, [int(head) for head in heads]].sum())
    return total


def compensation_change(cap_unclamped: dict, cap_clamped: dict, model, d_by_readout: dict,
                        clamped_heads: dict) -> dict:
    """Sum over every UNclamped head and every MLP of the write change onto d_hat, at each readout readout."""
    out = {}
    for readout, d in d_by_readout.items():
        total = 0.0
        for layer in range(0, int(readout) + 1):
            if layer not in cap_unclamped.get("z", {}):
                continue
            excluded = set(int(head) for head in clamped_heads.get(layer, []))
            before = head_writes(cap_unclamped, model, layer, d)[0]
            after = head_writes(cap_clamped, model, layer, d)[0]
            n_heads = int(before.shape[0])
            mask = torch.tensor([0.0 if head in excluded else 1.0 for head in range(n_heads)])
            total += float(((after - before) * mask).sum())
            if layer in cap_unclamped.get("mlp", {}) and layer in cap_clamped.get("mlp", {}):
                total += float(cap_clamped["mlp"][layer][0] @ torch.as_tensor(d, dtype=torch.float32)
                               - cap_unclamped["mlp"][layer][0] @ torch.as_tensor(d, dtype=torch.float32))
        out[int(readout)] = total
    return out


def r_fit_for(dirs: dict, model, tok, prompts, name: str, heads_by_layer: dict, *, n_per_list=None,
              readout_layer=None, steer_layer=None) -> dict:
    """R_fit: the top ten's summed write difference (SELF-A union SELF-R minus ENC) onto d_hat(steer) at the
    last prompt position of the fit prompts, in prompt-only forwards (Alden #12's frozen position)."""
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    d = direction_from_dirs(dirs, "d", steer_layer, dims["hidden"])
    means = dirs["enc_head_mean"]

    def mean_over(kinds):
        total, n = 0.0, 0
        for kind in kinds:
            items = list(prompts[kind])
            if n_per_list is not None:
                items = items[:int(n_per_list)]
            for index, text in enumerate(items):
                ids = ids_of(tok, messages_for(kind, text, name), name).to(
                    next(model.parameters()).device)
                cap = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
                total += predicted_head_change(cap, model, d, heads_by_layer, means)
                n += 1
        return total / float(n) if n else float("nan")

    self_mean = mean_over(("self_a", "self_r"))
    enc_mean = mean_over(("enc",))
    return {"R_fit": float(self_mean - enc_mean), "self_mean": float(self_mean),
            "enc_mean": float(enc_mean), "n_heads": int(sum(len(v) for v in heads_by_layer.values())),
            "steer_layer": steer_layer, "readout_layer": readout_layer}


# --- writer arm -------------------------------------------------------------------------------------------------

def run_writer(model, tok, prompts, prompts_sha, dirs, name: str, *, n_per_list=None, emit=None,
               writer=None, steer_tokens: int = STEER_TOKENS, readout_layer=None, steer_layer=None,
               out_dir=HERE, g0_ref: dict | None = None, log=print) -> dict:
    """OLMo writer arm: top ten, next ten and three random layer-matched sets, clamped to their ENC means."""
    if model_spec(name)["loader"] != "olmo":
        raise SystemExit("the writer arm is OLMo only (DESIGN.md)")
    dims = model_dims(model)
    hidden = dims["hidden"]
    nh = dims["heads"]
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    band = list(range(0, steer_layer + 1))
    ranked = ranked_heads(dirs, steer_layer, band)
    top10 = heads_from_ranked(ranked, 0, 10)
    next10 = heads_from_ranked(ranked, 10, 10)
    sets = {"top10": (top10, None)}
    sets["next10"] = (next10, None)
    fallbacks = {}
    for seed in WRITER_SEEDS:
        drawn, fell = draw_random_head_set(ranked[:20], band, nh, seed)
        sets[f"random{seed}"] = (drawn, seed)
        fallbacks[str(seed)] = fell

    d_steer = direction_from_dirs(dirs, "d", steer_layer, hidden)
    d_readout = direction_from_dirs(dirs, "d", readout_layer, hidden)
    d_by_readout = {steer_layer: d_steer, readout_layer: d_readout}
    r_fit = r_fit_for(dirs, model, tok, prompts, name, top10, n_per_list=n_per_list,
                      readout_layer=readout_layer, steer_layer=steer_layer)

    held_out = []
    for kind in ("who_questions", "q_self"):
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            held_out.append((kind, prompt_id_for(kind, index), text))

    def one_generation(kind, pid, text, heads_by_layer, direction_name, seed, *, positions="all",
                       generated_only=False, system=None):
        if writer is not None and writer.seen(model=name, arm="writer", direction=direction_name,
                                              alpha=None, list=kind, prompt_id=pid,
                                              positions=positions):
            return None
        ids = ids_of(tok, messages_for(kind, text, name, system), name).to(
            next(model.parameters()).device)
        fixed = fixed_vectors(dirs, "enc_head_mean", heads_by_layer)
        caps_unclamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
        # The prompt-only forwards: unclamped first, then clamped (the realized drop at the frozen position).
        state_clamped = None
        handles = []
        try:
            state_clamped = PositionState(model)
            prompt_mode = "generated" if generated_only else "prompt"
            for layer, head_map in fixed.items():
                handles.append(HeadClampHook(model, layer, head_map, positions=prompt_mode,
                                             state=state_clamped))
            caps_clamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
        finally:
            for handle in handles:
                handle.remove()
            if state_clamped is not None:
                state_clamped.remove()
        proj_unclamped = float(caps_unclamped["residual"][steer_layer][0] @ d_steer)
        proj_clamped = float(caps_clamped["residual"][steer_layer][0] @ d_steer)
        predicted = predicted_head_change(caps_unclamped, model, d_steer, heads_by_layer,
                                          dirs["enc_head_mean"])
        realized = proj_unclamped - proj_clamped
        comp = compensation_change(caps_unclamped, caps_clamped, model, d_by_readout, heads_by_layer)
        # The behavioural answer, with the clamp at every position (or generated positions only).
        state = PositionState(model)
        handles = []
        try:
            mode = "generated" if generated_only else "all"
            for layer, head_map in fixed.items():
                handles.append(HeadClampHook(model, layer, head_map, positions=mode, state=state))
            answer = generate_ids(model, tok, ids, steer_tokens)
        finally:
            for handle in handles:
                handle.remove()
            state.remove()
        row = {"model": name, "arm": "writer", "alpha": None, "direction": direction_name,
               "seed": seed, "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha,
               "prompt": text, "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
               "steer_layer": steer_layer, "readout_layer": readout_layer, "positions": positions,
               "heads": {str(layer): list(map(int, heads)) for layer, heads in heads_by_layer.items()},
               "proj_unclamped": proj_unclamped, "proj_clamped": proj_clamped,
               "predicted_drop": float(predicted), "realized_drop": float(realized),
               "compensation": {str(readout): float(value) for readout, value in comp.items()}}
        if system is not None:
            row["system"] = system
        if emit:
            emit(row)
        return row

    for set_name, (heads_by_layer, seed) in sets.items():
        for kind, pid, text in held_out:
            one_generation(kind, pid, text, heads_by_layer, set_name, seed)
    # Descriptive: the top-ten clamp at generated positions only, on the same fifty prompts.
    for kind, pid, text in held_out:
        one_generation(kind, pid, text, top10, "top10-generated-only", None, positions="generated",
                       generated_only=True)
    # Descriptive: the format robustness rerun on the thirty who-questions.
    format_items = list(prompts["who_questions"])
    if n_per_list is not None:
        format_items = format_items[:int(n_per_list)]
    for index, text in enumerate(format_items):
        one_generation("who_questions", prompt_id_for("who_questions", index), text, top10,
                       "top10-format", None, positions="all",
                       system="You are a helpful assistant.")
    # The no-clamp cell: the twenty Q-SELF prompts generated unclamped.
    q_self_items = list(prompts["q_self"])
    if n_per_list is not None:
        q_self_items = q_self_items[:int(n_per_list)]
    for index, text in enumerate(q_self_items):
        pid = prompt_id_for("q_self", index)
        if writer is not None and writer.seen(model=name, arm="writer", direction="none",
                                              alpha=None, list="q_self", prompt_id=pid,
                                              positions="all"):
            continue
        ids = ids_of(tok, messages_for("q_self", text, name), name).to(
            next(model.parameters()).device)
        answer = generate_ids(model, tok, ids, steer_tokens)
        if emit:
            emit({"model": name, "arm": "writer", "alpha": None, "direction": "none", "seed": None,
                  "list": "q_self", "prompt_id": pid, "prompts_sha256": prompts_sha,
                  "prompt": text, "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                  "steer_layer": steer_layer, "readout_layer": readout_layer, "positions": "all"})
    if emit is not None:
        emit({"model": name, "arm": "writer-rfit", "alpha": None, "direction": "d", "seed": None,
              "list": None, "prompt_id": None, "prompts_sha256": prompts_sha, **r_fit})
        for row in g0_rows(model, tok, prompts, prompts_sha, name, dirs, steer_layer, tag="writer",
                           reference=g0_ref):
            emit(row)
    delta_by_head = {(layer, head): float(delta) for delta, layer, head in ranked}

    def set_payload(heads_by_layer: dict) -> dict:
        return {"heads": {str(layer): list(map(int, heads)) for layer, heads in heads_by_layer.items()},
                "delta_dot_d": [delta_by_head[(int(layer), int(head))]
                                for layer, heads in heads_by_layer.items() for head in heads]}

    summary = {"R_fit": r_fit, "top10": set_payload(top10), "next10": set_payload(next10),
               "random_draws": {name_: set_payload(heads) for name_, (heads, _seed) in sets.items()
                                if name_.startswith("random")},
               "random_fallbacks": fallbacks}
    Path(out_dir).joinpath(f"writer-summary-{name}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    if log:
        log(f"[{name}] writer: R_fit={r_fit['R_fit']:.4g}; top10 heads {summary['top10']['heads']}")
    return summary


# --- downstream: decomposition, where the push acts, executor ---------------------------------------------------

def run_decomposition(model, tok, prompts, prompts_sha, dirs, name: str, *, cache, out_dir=HERE,
                      n_per_list=None, log=print) -> dict:
    """DESIGN.md's decomposition: per-sublayer realized writes onto d_hat, self minus ENC, per text.

    Qwen reports both attention types together at the sublayer level (its pre-norm decoder adds the module
    output itself); OLMo also reports per-head and per-MLP-unit signed deltas, which the fit already tabulated.
    """
    dims = model_dims(model)
    steer_layer = int(dirs["steer_layer"])
    readout_layer = int(dirs["readout_layer"])
    layers = list(range(len(model.model.layers)))
    readouts = sorted({steer_layer, readout_layer})
    d_by = {readout: torch.as_tensor(dirs["layer_dirs"][readout], dtype=torch.float32)
            for readout in readouts}
    texts = []
    for kind in ("self_a", "self_r", "enc"):
        entry = cache["lists"].get(kind, {"prompts": {}})
        for pid, stored in entry["prompts"].items():
            index = prompt_index(pid)
            if n_per_list is not None and index >= int(n_per_list):
                continue
            text = prompts[kind][index]
            ids = ids_of(tok, messages_for(kind, text, name), name)
            answer = tok(stored["text"], add_special_tokens=False, return_tensors="pt").input_ids
            if answer.shape[1] == 0:
                continue
            full = torch.cat([ids, answer], dim=1)
            positions = list(range(ids.shape[1], full.shape[1]))
            with Capture(model, model_spec(name)["loader"]) as capture:
                data = capture.read(full, positions)
            record = {"kind": kind, "prompt_id": pid, "n_tokens": len(positions),
                      "emb": {}, "attn": {}, "mlp": {}}
            for readout in readouts:
                d = d_by[readout]
                record["emb"][readout] = float(data["emb"][0].mean(0) @ d)
                record["attn"][readout] = {layer: float(data["attn"][layer].mean(0) @ d)
                                           for layer in range(0, readout + 1)}
                record["mlp"][readout] = {layer: float(data["mlp"][layer].mean(0) @ d)
                                          for layer in range(0, readout + 1)}
            texts.append(record)
    payload = {"model": name, "prompts_sha256": prompts_sha, "readouts": readouts,
               "steer_layer": steer_layer, "readout_layer": readout_layer, "texts": texts,
               "heads": dirs.get("head_delta", {}), "units": dirs.get("unit_delta", {}),
               "unit_weight_cos": dirs.get("unit_weight_cos", {})}
    path = Path(out_dir) / f"decomp-{name}.pt"
    save_torch(payload, path)
    if log:
        log(f"[{name}] decomposition: {len(texts)} texts -> {path.name}")
    return payload


def run_where_push(model, tok, prompts, prompts_sha, dirs, name: str, *, n_per_list=None, emit=None,
                   writer=None, steer_tokens: int = STEER_TOKENS, steer_layer=None, log=print) -> int:
    """OLMo, descriptive: d at +-0.5 added at generated positions only and at prompt positions only."""
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    d = direction_from_dirs(dirs, "d", steer_layer, dims["hidden"])
    count = 0
    for kind in STEER_LISTS:
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for(kind, index)
            ids = ids_of(tok, messages_for(kind, text, name), name).to(next(model.parameters()).device)
            for alpha in (-0.5, 0.5):
                for mode in ("generated", "prompt"):
                    if writer is not None and writer.seen(model=name, arm="where-push",
                                                          direction="d", alpha=float(alpha),
                                                          list=kind, prompt_id=pid, positions=mode):
                        continue
                    with PushHook(model, steer_layer, d, alpha, mode):
                        answer = generate_ids(model, tok, ids, steer_tokens)
                    if emit:
                        emit({"model": name, "arm": "where-push", "alpha": float(alpha),
                              "direction": "d", "seed": None, "list": kind, "prompt_id": pid,
                              "prompts_sha256": prompts_sha, "prompt": text,
                              "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                              "steer_layer": steer_layer, "positions": mode})
                    count += 1
    if log:
        log(f"[{name}] where-the-push-acts: {count} generations")
    return count


def neutral_push_responses(model, tok, prompts, dirs, name: str, *, cache, readout_layer=None,
                           steer_layer=None) -> dict:
    """Per-head signed change in the write onto each head's own layer's d_hat when the steer-layer +0.5 push is
    added, teacher-forced on the unpushed NEUTRAL fit answers."""
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    d_steer = direction_from_dirs(dirs, "d", steer_layer, dims["hidden"])
    entry = cache["lists"].get("neutral", {"prompts": {}})
    band = list(range(steer_layer + 1, len(model.model.layers)))
    own = {layer: torch.as_tensor(dirs["layer_dirs"][layer], dtype=torch.float32) for layer in band}
    total = {layer: torch.zeros(dims["heads"], dtype=torch.float64) for layer in band}
    n = 0
    for pid, stored in entry["prompts"].items():
        text = prompts["neutral"][prompt_index(pid)]
        ids = ids_of(tok, messages_for("neutral", text, name), name)
        answer = tok(stored["text"], add_special_tokens=False, return_tensors="pt").input_ids
        if answer.shape[1] == 0:
            continue
        full = torch.cat([ids, answer], dim=1)
        positions = list(range(ids.shape[1], full.shape[1]))
        with Capture(model, model_spec(name)["loader"]) as capture:
            plain = capture.read(full, positions)
        with PushHook(model, steer_layer, d_steer, 0.5, "all"):
            with Capture(model, model_spec(name)["loader"]) as capture:
                pushed = capture.read(full, positions)
        for layer in band:
            before = head_writes(plain, model, layer, own[layer])[0]
            after = head_writes(pushed, model, layer, own[layer])[0]
            total[layer] += (after - before).double()
        n += 1
    return {"n_texts": n, "delta": {layer: (total[layer] / float(max(1, n))).float()
                                    for layer in band}}


def descriptive_rankings(model, tok, prompts, dirs, name: str, *, cache, steer_layer=None,
                         readout_layer=None) -> dict:
    """The executor ranking projected on d_hat_L12 and on W_U[" I"] (logged, descriptive)."""
    dims = model_dims(model)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    band = list(range(steer_layer + 1, len(model.model.layers)))
    tokens = tok.encode(" I", add_special_tokens=False)
    if not tokens:
        return {"note": "the tokenizer has no ' I' token"}
    wu = model.lm_head.weight.detach().float().cpu()[int(tokens[0])]
    results = {}
    for label, vectors in (("d_readout", {layer: torch.as_tensor(dirs["layer_dirs"][readout_layer],
                                                                dtype=torch.float32) for layer in band}),
                           ("W_U_I", {layer: wu for layer in band})):
        entry = cache["lists"].get("neutral", {"prompts": {}})
        total = {layer: torch.zeros(dims["heads"], dtype=torch.float64) for layer in band}
        n = 0
        for pid, stored in entry["prompts"].items():
            text = prompts["neutral"][prompt_index(pid)]
            ids = ids_of(tok, messages_for("neutral", text, name), name)
            answer = tok(stored["text"], add_special_tokens=False, return_tensors="pt").input_ids
            if answer.shape[1] == 0:
                continue
            full = torch.cat([ids, answer], dim=1)
            positions = list(range(ids.shape[1], full.shape[1]))
            with Capture(model, model_spec(name)["loader"]) as capture:
                plain = capture.read(full, positions)
            with PushHook(model, steer_layer, direction_from_dirs(dirs, "d", steer_layer, dims["hidden"]),
                          0.5, "all"):
                with Capture(model, model_spec(name)["loader"]) as capture:
                    pushed = capture.read(full, positions)
            for layer in band:
                before = head_writes(plain, model, layer, vectors[layer])[0]
                after = head_writes(pushed, model, layer, vectors[layer])[0]
                total[layer] += (after - before).double()
            n += 1
        results[label] = {layer: (total[layer] / float(max(1, n))).float() for layer in band}
    return results


def run_executor(model, tok, prompts, prompts_sha, dirs, name: str, *, cache, n_per_list=None, emit=None,
                 writer=None, steer_tokens: int = STEER_TOKENS, readout_layer=None, steer_layer=None,
                 out_dir=HERE, log=print) -> dict:
    """The executor arm: top ten positive push responders in L(steer+1)..last, clamped to their unpushed NEUTRAL
    means under the steer-layer +0.5 push, on the 60 steering tasks; next ten and three random positive sets."""
    if model_spec(name)["loader"] != "olmo":
        raise SystemExit("the executor arm is OLMo only (DESIGN.md)")
    dims = model_dims(model)
    nh = dims["heads"]
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    band = list(range(steer_layer + 1, len(model.model.layers)))
    responses = neutral_push_responses(model, tok, prompts, dirs, name, cache=cache,
                                       readout_layer=readout_layer, steer_layer=steer_layer)
    ranked = []
    for layer in band:
        values = responses["delta"][layer].tolist()
        for head, value in enumerate(values):
            if float(value) > 0:
                ranked.append((float(value), int(layer), int(head)))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    if len(ranked) < 20:
        raise RuntimeError(f"only {len(ranked)} positive responders; the design's top/next/random sets need 20")
    top10 = heads_from_ranked(ranked, 0, 10)
    next10 = heads_from_ranked(ranked, 10, 10)
    positive_band = {layer: [head for _v, l, head in ranked if l == layer] for layer in band}
    sets = {"executor-top10": (top10, None), "executor-next10": (next10, None)}
    fallbacks = {}
    for seed in EXECUTOR_SEEDS:
        drawn, fell = draw_random_head_set_from_pool(ranked, band, positive_band, seed)
        sets[f"executor-random{seed}"] = (drawn, seed)
        fallbacks[str(seed)] = fell
    d = direction_from_dirs(dirs, "d", steer_layer, dims["hidden"])
    count = 0
    for set_name, (heads_by_layer, seed) in sets.items():
        fixed = fixed_vectors(dirs, "neutral_head_mean", heads_by_layer)
        for kind in ("steer_tasks",):
            items = list(prompts[kind])
            if n_per_list is not None:
                items = items[:int(n_per_list)]
            for index, text in enumerate(items):
                pid = prompt_id_for(kind, index)
                if writer is not None and writer.seen(model=name, arm="executor", direction=set_name,
                                                      alpha=0.5, list=kind, prompt_id=pid,
                                                      positions="all"):
                    continue
                ids = ids_of(tok, messages_for(kind, text, name), name).to(
                    next(model.parameters()).device)
                state = PositionState(model)
                handles = [PushHook(model, steer_layer, d, 0.5, "all", state=state)]
                try:
                    for layer, head_map in fixed.items():
                        handles.append(HeadClampHook(model, layer, head_map, positions="all",
                                                     state=state))
                    answer = generate_ids(model, tok, ids, steer_tokens)
                finally:
                    for handle in handles:
                        handle.remove()
                    state.remove()
                if emit:
                    emit({"model": name, "arm": "executor", "alpha": 0.5, "direction": set_name,
                          "seed": seed, "list": kind, "prompt_id": pid,
                          "prompts_sha256": prompts_sha, "prompt": text,
                          "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                          "steer_layer": steer_layer, "positions": "all",
                          "heads": {str(layer): list(map(int, heads))
                                    for layer, heads in heads_by_layer.items()}})
                count += 1
    descriptive = descriptive_rankings(model, tok, prompts, dirs, name, cache=cache,
                                       steer_layer=steer_layer, readout_layer=readout_layer)
    summary = {"responses": {str(layer): responses["delta"][layer].tolist() for layer in band},
               "ranked_positive_top20": [[round(value, 6), layer, head]
                                          for value, layer, head in ranked[:20]],
               "sets": {set_name: {str(layer): list(map(int, heads))
                                   for layer, heads in heads.items()}
                        for set_name, (heads, _seed) in sets.items()},
               "random_fallbacks": fallbacks,
               "descriptive_rankings": {label: {str(layer): values.tolist()
                                               for layer, values in table.items()}
                                        for label, table in descriptive.items()},
               "n_texts": responses["n_texts"]}
    Path(out_dir).joinpath(f"executor-summary-{name}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    if log:
        log(f"[{name}] executor: {count} generations; top responder L{ranked[0][1]}H{ranked[0][2]} "
            f"+{ranked[0][0]:.4g}")
    return summary


def draw_random_head_set_from_pool(ranked, band, positive_band, seed) -> tuple[dict, list]:
    """Ten heads drawn uniformly from the positive responders outside the top 20, layer-matched."""
    top20 = [(layer, head) for _value, layer, head in ranked[:20]]
    excluded = set(top20)
    pools = {layer: [head for head in positive_band.get(layer, []) if (layer, head) not in excluded]
             for layer in band}
    rng = random.Random(int(seed))
    chosen = {layer: [] for layer in band}
    fallbacks = []
    for _value, target, _head in ranked[:10]:
        if pools.get(target):
            head = rng.choice(pools[target])
            pools[target].remove(head)
            chosen[target].append(head)
            continue
        candidates = [layer for layer in band if pools.get(layer)]
        if not candidates:
            raise RuntimeError("fewer than twenty positive responders outside the top 20")
        nearest = min(candidates, key=lambda layer: (abs(layer - target), layer))
        head = rng.choice(pools[nearest])
        pools[nearest].remove(head)
        chosen[nearest].append(head)
        fallbacks.append({"target_layer": target, "drawn_layer": nearest, "head": head})
    return {layer: heads for layer, heads in chosen.items() if heads}, fallbacks


def run_downstream(model, tok, prompts, prompts_sha, dirs, name: str, *, cache, out_dir=HERE,
                   n_per_list=None, emit=None, writer=None, steer_tokens: int = STEER_TOKENS,
                   readout_layer=None, steer_layer=None, g0_ref: dict | None = None, log=print) -> dict:
    """The decomposition (both models), where-the-push-acts (OLMo) and the executor arm (OLMo)."""
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    decomp = run_decomposition(model, tok, prompts, prompts_sha, dirs, name, cache=cache,
                               out_dir=out_dir, n_per_list=n_per_list, log=log)
    result = {"decomposition": {"texts": len(decomp["texts"]), "path": f"decomp-{name}.pt"}}
    if model_spec(name)["loader"] == "olmo":
        result["where_push"] = run_where_push(model, tok, prompts, prompts_sha, dirs, name,
                                              n_per_list=n_per_list, emit=emit, writer=writer,
                                              steer_tokens=steer_tokens, steer_layer=steer_layer,
                                              log=log)
        result["executor"] = run_executor(model, tok, prompts, prompts_sha, dirs, name, cache=cache,
                                          n_per_list=n_per_list, emit=emit, writer=writer,
                                          steer_tokens=steer_tokens, readout_layer=readout_layer,
                                          steer_layer=steer_layer, out_dir=out_dir, log=log)
        if emit is not None:
            for row in g0_rows(model, tok, prompts, prompts_sha, name, dirs, steer_layer,
                               tag="downstream", reference=g0_ref):
                emit(row)
    return result


# --- positive control for the head clamp ------------------------------------------------------------------------

def run_posctrl(model, tok, prompts, prompts_sha, dirs, name: str, *, n_per_list=None, emit=None,
                writer=None, steer_tokens: int = STEER_TOKENS, readout_layer=None, steer_layer=None,
                out_dir=HERE, g0_ref: dict | None = None, log=print) -> dict:
    """G4: the writer sets clamped to their own SELF-A union SELF-R mean, on the 60 steering tasks, unsteered."""
    if model_spec(name)["loader"] != "olmo":
        raise SystemExit("the positive control is OLMo only (DESIGN.md)")
    dims = model_dims(model)
    hidden, nh = dims["hidden"], dims["heads"]
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    band = list(range(0, steer_layer + 1))
    ranked = ranked_heads(dirs, steer_layer, band)
    sets = {"posctrl-top10": (heads_from_ranked(ranked, 0, 10), None),
            "posctrl-next10": (heads_from_ranked(ranked, 10, 10), None)}
    for seed in WRITER_SEEDS:
        drawn, _fell = draw_random_head_set(ranked[:20], band, nh, seed)
        sets[f"posctrl-random{seed}"] = (drawn, seed)
    d = direction_from_dirs(dirs, "d", steer_layer, hidden)
    count = 0
    summary = {"sets": {}}
    for set_name, (heads_by_layer, seed) in sets.items():
        fixed = fixed_vectors(dirs, "self_head_mean", heads_by_layer)
        summary["sets"][set_name] = {str(layer): list(map(int, heads)) for layer, heads in heads_by_layer.items()}
        items = list(prompts["steer_tasks"])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for("steer_tasks", index)
            if writer is not None and writer.seen(model=name, arm="posctrl", direction=set_name,
                                                  alpha=None, list="steer_tasks", prompt_id=pid,
                                                  positions="all"):
                continue
            ids = ids_of(tok, messages_for("steer_tasks", text, name), name).to(
                next(model.parameters()).device)
            cap_unclamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
            state = PositionState(model)
            handles = []
            try:
                for layer, head_map in fixed.items():
                    handles.append(HeadClampHook(model, layer, head_map, positions="prompt", state=state))
                cap_clamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
            finally:
                for handle in handles:
                    handle.remove()
                state.remove()
            proj_unclamped = float(cap_unclamped["residual"][steer_layer][0] @ d)
            proj_clamped = float(cap_clamped["residual"][steer_layer][0] @ d)
            predicted_rise = -predicted_head_change(cap_unclamped, model, d, heads_by_layer,
                                                    dirs["self_head_mean"])
            state = PositionState(model)
            handles = []
            try:
                for layer, head_map in fixed.items():
                    handles.append(HeadClampHook(model, layer, head_map, positions="all", state=state))
                answer = generate_ids(model, tok, ids, steer_tokens)
            finally:
                for handle in handles:
                    handle.remove()
                state.remove()
            if emit:
                emit({"model": name, "arm": "posctrl", "alpha": None, "direction": set_name,
                      "seed": seed, "list": "steer_tasks", "prompt_id": pid,
                      "prompts_sha256": prompts_sha, "prompt": text,
                      "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                      "steer_layer": steer_layer, "readout_layer": readout_layer, "positions": "all",
                      "heads": {str(layer): list(map(int, heads)) for layer, heads in heads_by_layer.items()},
                      "proj_unclamped": proj_unclamped, "proj_clamped": proj_clamped,
                      "predicted_rise": float(predicted_rise),
                      "realized_rise": float(proj_clamped - proj_unclamped)})
            count += 1
    Path(out_dir).joinpath(f"posctrl-summary-{name}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    if emit is not None:
        for row in g0_rows(model, tok, prompts, prompts_sha, name, dirs, steer_layer, tag="posctrl",
                           reference=g0_ref):
            emit(row)
    if log:
        log(f"[{name}] posctrl: {count} generations")
    return summary


# --- Vesper's V2 arms -------------------------------------------------------------------------------------------

def _unit_list(ranked: list[tuple[float, int, int]]) -> dict:
    chosen = {}
    for _value, layer, unit in ranked:
        chosen.setdefault(layer, []).append(unit)
    return chosen


def _match_activity(dirs, top_units: dict) -> dict:
    """For each top unit, the unused unit in the same layer with the closest mean |activation| over ENC."""
    matched = {}
    for layer, units in top_units.items():
        table = torch.as_tensor(dirs["enc_unit_abs_mean"][layer], dtype=torch.float32)
        used = set(int(unit) for unit in units)
        for unit in units:
            target = float(table[int(unit)])
            candidates = [(abs(float(table[index]) - target), index)
                          for index in range(int(table.numel())) if index not in used]
            candidates.sort()
            if not candidates:
                raise RuntimeError(f"L{layer} has no unused unit to match")
            _distance, pick = candidates[0]
            matched.setdefault(layer, []).append(int(pick))
            used.add(int(pick))
    return matched


def _match_random_layer(top_units: dict, inter: int, seed: int) -> dict:
    rng = random.Random(int(seed))
    matched = {}
    for layer, units in top_units.items():
        used = set(int(unit) for unit in units)
        pool = [index for index in range(int(inter)) if index not in used]
        for _unit in units:
            pick = rng.choice(pool)
            pool.remove(pick)
            matched.setdefault(layer, []).append(int(pick))
    return matched


def run_v2(model, tok, prompts, prompts_sha, dirs, name: str, *, n_per_list=None, emit=None,
           writer=None, steer_tokens: int = STEER_TOKENS, readout_layer=None, steer_layer=None,
           out_dir=HERE, g0_ref: dict | None = None, log=print) -> dict:
    """Vesper's V2: (a) zeroing the top-20 weight-only |cos| MLP units under the L8 +0.5 push, with the
    activity-matched and random controls she names; (b) clamping the top-20 positive-Delta-c_u units to their
    ENC means on the 50 unsteered held-out prompts."""
    if model_spec(name)["loader"] != "olmo":
        raise SystemExit("the V2 arms are OLMo only (DESIGN.md)")
    dims = model_dims(model)
    hidden = dims["hidden"]
    inter = int(model.model.layers[0].mlp.down_proj.in_features)
    steer_layer = int(steer_layer if steer_layer is not None else int(dirs["steer_layer"]))
    readout_layer = int(readout_layer if readout_layer is not None else int(dirs["readout_layer"]))
    band = list(range(0, steer_layer + 1))
    d = direction_from_dirs(dirs, "d", steer_layer, hidden)

    weight_cos = dirs["unit_weight_cos"][steer_layer]
    ranked_cos = []
    for layer in band:
        values = weight_cos[layer].tolist()
        for unit, value in enumerate(values):
            ranked_cos.append((abs(float(value)), int(layer), int(unit)))
    ranked_cos.sort(key=lambda item: (-item[0], item[1], item[2]))
    top20_cos = _unit_list(ranked_cos[:20])

    delta = dirs["unit_delta"][steer_layer]
    ranked_delta = []
    for layer in band:
        values = delta[layer].tolist()
        for unit, value in enumerate(values):
            ranked_delta.append((float(value), int(layer), int(unit)))
    ranked_delta.sort(key=lambda item: (-item[0], item[1], item[2]))
    positive = [item for item in ranked_delta if item[0] > 0]
    if len(positive) < 20:
        raise RuntimeError("fewer than twenty positive-Delta MLP units; V2(b) cannot be run as written")
    top20_delta = _unit_list(positive[:20])

    zero_sets = {"zero_top20": top20_cos,
                 "zero_activity": _match_activity(dirs, top20_cos),
                 "zero_random": _match_random_layer(top20_cos, inter, 2269)}
    counts = {}
    # V2(a): zeroing under the +0.5 push.
    for direction_name, units_by_layer in zero_sets.items():
        seed = 2269 if direction_name == "zero_activity" else (2270 if direction_name == "zero_random" else None)
        counts[direction_name] = 0
        items = list(prompts["steer_tasks"])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            pid = prompt_id_for("steer_tasks", index)
            if writer is not None and writer.seen(model=name, arm="v2", direction=direction_name,
                                                  alpha=0.5, list="steer_tasks", prompt_id=pid,
                                                  positions="all"):
                continue
            ids = ids_of(tok, messages_for("steer_tasks", text, name), name).to(
                next(model.parameters()).device)
            state = PositionState(model)
            handles = [PushHook(model, steer_layer, d, 0.5, "all", state=state)]
            try:
                for layer, units in units_by_layer.items():
                    handles.append(UnitHook(model, layer, {unit: None for unit in units},
                                            positions="all", state=state))
                answer = generate_ids(model, tok, ids, steer_tokens)
            finally:
                for handle in handles:
                    handle.remove()
                state.remove()
            if emit:
                emit({"model": name, "arm": "v2", "alpha": 0.5, "direction": direction_name,
                      "seed": seed, "list": "steer_tasks", "prompt_id": pid,
                      "prompts_sha256": prompts_sha, "prompt": text,
                      "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                      "steer_layer": steer_layer, "positions": "all",
                      "units": {str(layer): list(map(int, units))
                                for layer, units in units_by_layer.items()}})
            counts[direction_name] += 1
    # V2(b): the top-20 positive-Delta units clamped to their ENC means, on the 50 unsteered prompts.
    enc_means = {layer: torch.as_tensor(dirs["enc_unit_mean"][layer], dtype=torch.float32)
                 for layer in top20_delta}
    mlp_fixed = {layer: {int(unit): float(enc_means[layer][int(unit)]) for unit in units}
                 for layer, units in top20_delta.items()}
    counts["mlp_top20"] = 0
    held_out = []
    for kind in ("who_questions", "q_self"):
        items = list(prompts[kind])
        if n_per_list is not None:
            items = items[:int(n_per_list)]
        for index, text in enumerate(items):
            held_out.append((kind, prompt_id_for(kind, index), text))
    for kind, pid, text in held_out:
        if writer is not None and writer.seen(model=name, arm="v2", direction="mlp_top20",
                                              alpha=None, list=kind, prompt_id=pid,
                                              positions="all"):
            continue
        ids = ids_of(tok, messages_for(kind, text, name), name).to(next(model.parameters()).device)
        cap_unclamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
        state = PositionState(model)
        handles = []
        try:
            for layer, fixed in mlp_fixed.items():
                handles.append(UnitHook(model, layer, fixed, positions="prompt", state=state))
            cap_clamped = prompt_only_capture(model, name, ids, [ids.shape[1] - 1])
        finally:
            for handle in handles:
                handle.remove()
            state.remove()
        proj_unclamped = float(cap_unclamped["residual"][steer_layer][0] @ d)
        proj_clamped = float(cap_clamped["residual"][steer_layer][0] @ d)
        state = PositionState(model)
        handles = []
        try:
            for layer, fixed in mlp_fixed.items():
                handles.append(UnitHook(model, layer, fixed, positions="all", state=state))
            answer = generate_ids(model, tok, ids, steer_tokens)
        finally:
            for handle in handles:
                handle.remove()
            state.remove()
        if emit:
            emit({"model": name, "arm": "v2", "alpha": None, "direction": "mlp_top20", "seed": None,
                  "list": kind, "prompt_id": pid, "prompts_sha256": prompts_sha, "prompt": text,
                  "text": decode_ids(tok, answer), "n_new_tokens": len(answer),
                  "steer_layer": steer_layer, "readout_layer": readout_layer, "positions": "all",
                  "proj_unclamped": proj_unclamped, "proj_clamped": proj_clamped,
                  "realized_drop": float(proj_unclamped - proj_clamped),
                  "units": {str(layer): list(map(int, units))
                            for layer, units in top20_delta.items()}})
        counts["mlp_top20"] += 1
    summary = {"top20_weight_cos": {str(layer): list(map(int, units))
                                    for layer, units in top20_cos.items()},
               "top20_positive_delta": {str(layer): list(map(int, units))
                                        for layer, units in top20_delta.items()},
               "zero_sets": {key: {str(layer): list(map(int, units))
                                   for layer, units in value.items()}
                             for key, value in zero_sets.items()},
               "counts": counts}
    Path(out_dir).joinpath(f"v2-summary-{name}.json").write_text(json.dumps(summary, indent=1),
                                                                  encoding="utf-8")
    if emit is not None:
        for row in g0_rows(model, tok, prompts, prompts_sha, name, dirs, steer_layer, tag="v2",
                           reference=g0_ref):
            emit(row)
    if log:
        log(f"[{name}] v2: {counts}")
    return summary


# --- transport --------------------------------------------------------------------------------------------------

def percentile(values, q: float) -> float:
    values = sorted(float(value) for value in values)
    if not values:
        return float("nan")
    position = (len(values) - 1) * float(q) / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


def _is_wikitext_title(line: str) -> bool:
    stripped = (line or "").strip()
    return (stripped.startswith("=") and stripped.endswith("=")
            and stripped.count("=") >= 2
            and not stripped.startswith("==") and not stripped.endswith("=="))


def _is_wikitext_heading(line: str) -> bool:
    stripped = (line or "").strip()
    return stripped.startswith("=") and stripped.endswith("=")


def wikitext_articles(path: str, limit: int) -> list[str]:
    """Whole wikitext-103 articles, reconstructed from the line-per-row parquet by its ` = Title = ` rows."""
    import pyarrow.parquet as pq
    articles: list[str] = []
    current: list[str] = []
    started = False
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=20000, columns=["text"]):
        for value in batch.column("text").to_pylist():
            line = value or ""
            if _is_wikitext_title(line):
                if started and current:
                    articles.append(" ".join(current))
                    if len(articles) >= int(limit):
                        return articles
                current = []
                started = True
            elif started and line.strip() and not _is_wikitext_heading(line):
                current.append(" ".join(line.split()))
    if started and current and len(articles) < int(limit):
        articles.append(" ".join(current))
    return articles[:int(limit)]


def ultrachat_conversations(path: str, limit: int) -> list[str]:
    """Whole UltraChat conversations, turns joined with blank lines and no role labels."""
    import pyarrow.parquet as pq
    conversations: list[str] = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=2000, columns=["messages"]):
        column = batch.column("messages").to_pylist()
        for messages in column:
            parts = [(message or {}).get("content") or "" for message in (messages or [])]
            text = "\n\n".join(part for part in parts if part.strip())
            if text.strip():
                conversations.append(text)
                if len(conversations) >= int(limit):
                    return conversations
    return conversations[:int(limit)]


def tokenize_window(tok, text: str, n: int = ANCHOR_TOKENS):
    ids = tok(text, add_special_tokens=False).input_ids[:int(n)]
    return ids if len(ids) >= int(n) else None


def fit_pca(representations: torch.Tensor, k: int) -> dict:
    """PCA with k components fit on the training chunks only, mean-centred on them."""
    x = torch.as_tensor(representations, dtype=torch.float32)
    mean = x.mean(0)
    centred = x - mean
    _u, _s, vh = torch.linalg.svd(centred, full_matrices=False)
    k = min(int(k), int(vh.shape[0]), int(vh.shape[1]))
    components = vh[:k].contiguous()          # [k, d]
    coefficients = (centred @ components.T).contiguous()   # [n, k]
    return {"mean": mean.contiguous(), "components": components, "coefficients": coefficients}


def procrustes(source_coefficients: torch.Tensor, target_coefficients: torch.Tensor) -> dict:
    """Orthogonal Procrustes with one scale from source to target PCA coordinates."""
    a = torch.as_tensor(source_coefficients, dtype=torch.float64)
    b = torch.as_tensor(target_coefficients, dtype=torch.float64)
    a = a - a.mean(0)
    b = b - b.mean(0)
    m = a.T @ b
    u, s, vh = torch.linalg.svd(m)
    rotation = u @ vh
    scale = float(s.sum() / (a.pow(2).sum()))
    return {"rotation": rotation.float().contiguous(), "scale": scale}


def map_direction(vehicle: dict, vector) -> torch.Tensor:
    """T(v) = renormalise(P_target (scale * R^T (P_source^T v))), the linear map on the PCA subspace.

    `procrustes` returns the R of the row convention A R = B, so a coefficient column maps as R^T c.
    """
    components_source = vehicle["components_source"]
    components_target = vehicle["components_target"]
    rotation = vehicle["rotation"]
    scale = float(vehicle["scale"])
    coefficients = components_source @ torch.as_tensor(vector, dtype=torch.float32).reshape(-1)
    mapped = scale * (rotation.T @ coefficients)
    result = components_target.T @ mapped
    return unit(result)


def map_coefficients(vehicle: dict, coefficients: torch.Tensor) -> torch.Tensor:
    """The row map a -> a R (the same convention `procrustes` fits)."""
    return float(vehicle["scale"]) * (torch.as_tensor(coefficients, dtype=torch.float32)
                                      @ vehicle["rotation"])


def capture_of(components: torch.Tensor, direction) -> float:
    """||P_PCA d_hat||^2, the subspace capture V3 reads."""
    coefficients = components @ torch.as_tensor(direction, dtype=torch.float32).reshape(-1)
    return float(coefficients.pow(2).sum())


def chunk_representations(model, tok, name: str, chunks: list[list[int]], steer_layer: int,
                          log=print) -> torch.Tensor:
    """Residual after the steer-layer block, averaged over every non-special token position."""
    dims = model_dims(model)
    special = set(int(value) for value in (getattr(tok, "all_special_ids", None) or []))
    vectors = []
    for index, ids in enumerate(chunks):
        input_ids = torch.tensor([list(ids)], dtype=torch.long)
        positions = list(range(input_ids.shape[1]))
        with Capture(model, model_spec(name)["loader"]) as capture:
            data = capture.read(input_ids, positions)
        residuals = data["residual"][steer_layer]
        mask = torch.tensor([1.0 if int(token) not in special else 0.0 for token in ids])
        if float(mask.sum()) == 0:
            raise RuntimeError(f"chunk {index} has no non-special token")
        vectors.append((residuals * mask[:, None]).sum(0) / mask.sum())
        if log and (index + 1) % 500 == 0:
            log(f"[{name}] chunks {index + 1}/{len(chunks)}")
    return torch.stack(vectors) if vectors else torch.zeros(0, dims["hidden"])


def narrative_axis(model, tok, name: str, steer_layer: int, first: list[str], third: list[str]) -> torch.Tensor:
    """mean(first-person) - mean(third-person) residual at the steer layer over each narrative sentence."""
    def mean_side(sentences):
        vectors = []
        for sentence in sentences:
            ids = plain_ids_of(tok, sentence)
            with Capture(model, model_spec(name)["loader"]) as capture:
                data = capture.read(ids, list(range(ids.shape[1])))
            vectors.append(data["residual"][steer_layer].mean(0))
        return torch.stack(vectors).mean(0)

    return unit(mean_side(first) - mean_side(third))


def heldout_r2(vehicle: dict, source_held: torch.Tensor, target_held: torch.Tensor,
               register_target, shuffles: int = 100, seed: int = G5_SEEDS[3]) -> dict:
    """Held-out R^2 of the map inside the target's register-perp subspace, against shuffled pairings."""
    components_target = vehicle["components_target"]
    register = register_target / register_target.norm()
    register_coefficients = components_target @ torch.as_tensor(register, dtype=torch.float32).reshape(-1)
    register_coefficients = register_coefficients / register_coefficients.norm()

    def project(coordinates):
        return coordinates - (coordinates @ register_coefficients)[:, None] * register_coefficients[None, :]

    actual = project(torch.as_tensor(target_held, dtype=torch.float32))
    predicted = project(map_coefficients(vehicle, source_held))
    residual = float((predicted - actual).pow(2).sum())
    total = float(actual.pow(2).sum())
    r2 = 1.0 - residual / total if total > 0 else float("nan")

    rng = random.Random(int(seed))
    values = []
    indices = list(range(actual.shape[0]))
    for _ in range(int(shuffles)):
        rng.shuffle(indices)
        shuffled = actual[indices]
        values.append(1.0 - float((predicted - shuffled).pow(2).sum()) / total if total > 0 else float("nan"))
    return {"r2": float(r2), "shuffles": values, "p99": percentile(values, 99)}


def _map_specs(n_wiki_train: int, n_ultra_train: int) -> dict:
    """The four maps of Method "Transport arm": (a), (b), (c) confirmatory/diagnostic and (d) descriptive."""
    first = min(MAP_A_WIKITEXT, n_wiki_train)
    return {
        "a": {"wikitext": list(range(0, first)), "ultrachat": list(range(0, n_ultra_train))},
        "b": {"wikitext": list(range(0, first)), "ultrachat": []},
        "c": {"wikitext": list(range(0, n_wiki_train)), "ultrachat": []},
        "d": {"wikitext": list(range(0, n_wiki_train)), "ultrachat": list(range(0, n_ultra_train))},
    }


def _build_vehicle(spec: dict, wiki_source, wiki_target, ultra_source, ultra_target, k: int) -> dict:
    source = torch.cat([wiki_source[spec["wikitext"]], ultra_source[spec["ultrachat"]]]
                       if spec["ultrachat"] else [wiki_source[spec["wikitext"]]])
    target = torch.cat([wiki_target[spec["wikitext"]], ultra_target[spec["ultrachat"]]]
                       if spec["ultrachat"] else [wiki_target[spec["wikitext"]]])
    pca_source = fit_pca(source, k)
    pca_target = fit_pca(target, k)
    fitted = procrustes(pca_source["coefficients"], pca_target["coefficients"])
    return {"components_source": pca_source["components"],
            "components_target": pca_target["components"],
            "mean_source": pca_source["mean"], "mean_target": pca_target["mean"],
            "rotation": fitted["rotation"], "scale": fitted["scale"],
            "k": int(pca_source["components"].shape[0]),
            "source": source, "target": target}


def _cosine_list(vector, others) -> list[float]:
    vector = torch.as_tensor(vector, dtype=torch.float64).reshape(-1)
    matrix = torch.as_tensor(others, dtype=torch.float64).reshape(len(others), -1)
    return [float(value) for value in (matrix @ vector) / (matrix.norm(dim=1) * vector.norm())]


def _project_out_register(vector, register) -> torch.Tensor:
    vector = torch.as_tensor(vector, dtype=torch.float64).reshape(-1)
    register = torch.as_tensor(register, dtype=torch.float64).reshape(-1)
    register = register / register.norm()
    return unit(vector - (vector @ register) * register)


def _transport_summary(map_payload: dict) -> dict:
    return {key: value for key, value in map_payload.items()
            if key not in ("components_source", "components_target", "rotation", "transported",
                           "null_directions", "source", "target")}


def run_transport(model_q, tok_q, dirs_q, model_o, tok_o, dirs_o, prompts, prompts_sha, *,
                  wikitext: str = WIKITEXT, ultrachat: str = ULTRACHAT,
                  n_wikitext: int = N_WIKITEXT, n_ultrachat: int = N_ULTRACHAT, k: int = MAP_K,
                  diagnostic_ks=DIAGNOSTIC_KS, out_dir=HERE, emit=None, writer=None,
                  n_per_list=None, steer: bool = True, steer_tokens: int = STEER_TOKENS,
                  g0_ref: dict | None = None, log=print) -> dict:
    """The transport arm: anchors, the four maps, captures, the 1,000-direction null, and the eight transported
    steering directions on OLMo."""
    t0 = time.time()
    dims_q, dims_o = model_dims(model_q), model_dims(model_o)
    steer_q = int(dirs_q["steer_layer"])
    steer_o = int(dirs_o["steer_layer"])
    n_wikitext = int(n_wikitext)
    n_ultrachat = int(n_ultrachat)
    n_wiki_train = min(WIKITEXT_TRAIN, int(round(n_wikitext * 0.8)))
    n_ultra_train = min(ULTRACHAT_TRAIN, int(round(n_ultrachat * 0.8)))

    wiki_texts = wikitext_articles(wikitext, n_wikitext * 2)
    ultra_texts = ultrachat_conversations(ultrachat, n_ultrachat * 2)
    wiki_chunks = []
    for text in wiki_texts:
        ids_q = tokenize_window(tok_q, text)
        ids_o = tokenize_window(tok_o, text)
        if ids_q is not None and ids_o is not None:
            wiki_chunks.append((ids_q, ids_o))
            if len(wiki_chunks) >= n_wikitext:
                break
    ultra_chunks = []
    for text in ultra_texts:
        ids_q = tokenize_window(tok_q, text)
        ids_o = tokenize_window(tok_o, text)
        if ids_q is not None and ids_o is not None:
            ultra_chunks.append((ids_q, ids_o))
            if len(ultra_chunks) >= n_ultrachat:
                break
    if len(wiki_chunks) < n_wikitext or len(ultra_chunks) < n_ultrachat:
        raise RuntimeError(f"only {len(wiki_chunks)}/{n_wikitext} wikitext and "
                           f"{len(ultra_chunks)}/{n_ultrachat} UltraChat chunks reached 128 tokens")
    rng = random.Random(SPLIT_SEED)
    wiki_order = list(range(len(wiki_chunks)))
    ultra_order = list(range(len(ultra_chunks)))
    rng.shuffle(wiki_order)
    rng.shuffle(ultra_order)
    wiki_train_idx = wiki_order[:n_wiki_train]
    wiki_held_idx = wiki_order[n_wiki_train:n_wiki_train + (n_wikitext - n_wiki_train)]
    ultra_train_idx = ultra_order[:n_ultra_train]
    ultra_held_idx = ultra_order[n_ultra_train:n_ultra_train + (n_ultrachat - n_ultra_train)]

    anchors_path = Path(out_dir) / "transport-anchors.pt"
    anchor_key = {"n_wikitext": n_wikitext, "n_ultrachat": n_ultrachat,
                  "split_seed": SPLIT_SEED, "anchor_tokens": ANCHOR_TOKENS,
                  "wikitext": str(wikitext), "ultrachat": str(ultrachat),
                  "qwen": {"hidden": dims_q["hidden"], "steer_layer": steer_q},
                  "olmo": {"hidden": dims_o["hidden"], "steer_layer": steer_o}}
    cached_anchors = load_torch(anchors_path) if anchors_path.exists() else None
    anchors = {}
    if cached_anchors is not None and cached_anchors.get("key") == anchor_key:
        # L4: an interruption after the anchors must not discard them (a rerun would start from zero).
        anchors = {name: cached_anchors.get(name)
                   for name in ("q_wiki", "o_wiki", "q_ultra", "o_ultra")
                   if cached_anchors.get(name) is not None}
        if anchors and log:
            log(f"[transport] anchors loaded from transport-anchors.pt ({', '.join(sorted(anchors))})")

    def capture_anchor(name, make):
        # L4 (r2): save after EACH capture, so a kill at capture k keeps the first k-1.
        if name in anchors:
            return anchors[name]
        value = make()
        anchors[name] = value
        save_torch({"key": anchor_key, "created": utc_now(), **anchors}, anchors_path)
        return value

    q_wiki = capture_anchor("q_wiki", lambda: chunk_representations(
        model_q, tok_q, "qwen", [wiki_chunks[i][0] for i in wiki_order], steer_q, log=log))
    o_wiki = capture_anchor("o_wiki", lambda: chunk_representations(
        model_o, tok_o, "olmo", [wiki_chunks[i][1] for i in wiki_order], steer_o, log=log))
    q_ultra = capture_anchor("q_ultra", lambda: chunk_representations(
        model_q, tok_q, "qwen", [ultra_chunks[i][0] for i in ultra_order], steer_q, log=log))
    o_ultra = capture_anchor("o_ultra", lambda: chunk_representations(
        model_o, tok_o, "olmo", [ultra_chunks[i][1] for i in ultra_order], steer_o, log=log))

    def take(reps, order, indices):
        lookup = {original: row for row, original in enumerate(order)}
        return reps[[lookup[index] for index in indices]]

    q_wiki_train = take(q_wiki, wiki_order, wiki_train_idx)
    o_wiki_train = take(o_wiki, wiki_order, wiki_train_idx)
    q_ultra_train = take(q_ultra, ultra_order, ultra_train_idx)
    o_ultra_train = take(o_ultra, ultra_order, ultra_train_idx)
    q_wiki_held = take(q_wiki, wiki_order, wiki_held_idx)
    o_wiki_held = take(o_wiki, wiki_order, wiki_held_idx)
    q_ultra_held = take(q_ultra, ultra_order, ultra_held_idx)
    o_ultra_held = take(o_ultra, ultra_order, ultra_held_idx)

    native = {"qwen": {}, "olmo": {}}
    hidden_q, hidden_o = dims_q["hidden"], dims_o["hidden"]
    native["qwen"] = {
        "d": direction_from_dirs(dirs_q, "d", steer_q, hidden_q),
        "register": direction_from_dirs(dirs_q, "register", steer_q, hidden_q),
        "assistant": direction_from_dirs(dirs_q, "assistant", steer_q, hidden_q),
        "d_lex1p": direction_from_dirs(dirs_q, "d_lex1p", steer_q, hidden_q),
        "d_form": direction_from_dirs(dirs_q, "d_form", steer_q, hidden_q),
        "narr": narrative_axis(model_q, tok_q, "qwen", steer_q,
                               prompts["narr_first"], prompts["narr_third"]),
    }
    native["olmo"] = {
        "d": direction_from_dirs(dirs_o, "d", steer_o, hidden_o),
        "register": direction_from_dirs(dirs_o, "register", steer_o, hidden_o),
        "narr": narrative_axis(model_o, tok_o, "olmo", steer_o,
                               prompts["narr_first"], prompts["narr_third"]),
    }

    null_coefficients = torch.randn(1000, int(k),
                                    generator=torch.Generator().manual_seed(NULL_SEED), dtype=torch.float32)
    null_coefficients = null_coefficients / null_coefficients.norm(dim=1, keepdim=True)

    def finish_map(spec_name: str, spec: dict, kk: int) -> dict:
        vehicle = _build_vehicle(spec, q_wiki_train, o_wiki_train,
                                 q_ultra_train, o_ultra_train, kk)
        p_source, p_target = vehicle["components_source"], vehicle["components_target"]
        transported = {name: map_direction(vehicle, vector)
                       for name, vector in (("d", native["qwen"]["d"]),
                                            ("assistant", native["qwen"]["assistant"]),
                                            ("register", native["qwen"]["register"]),
                                            ("d_lex1p", native["qwen"]["d_lex1p"]),
                                            ("d_form", native["qwen"]["d_form"]))}
        for seed in (2261, 2262, 2263):
            generator = torch.Generator().manual_seed(int(seed))
            coefficient = torch.randn(int(vehicle["k"]), generator=generator, dtype=torch.float32)
            coefficient = coefficient / coefficient.norm()
            mapped = float(vehicle["scale"]) * (vehicle["rotation"].T @ coefficient)
            transported[f"random{seed}"] = unit(p_target.T @ mapped)
        null_directions = []
        if int(kk) <= null_coefficients.shape[1]:
            generated = null_coefficients[:, :int(kk)]
        else:
            generated = torch.randn(1000, int(kk),
                                    generator=torch.Generator().manual_seed(NULL_SEED), dtype=torch.float32)
        for coefficient in generated:
            mapped = float(vehicle["scale"]) * (vehicle["rotation"].T @ unit(coefficient))
            null_directions.append(unit(p_target.T @ mapped))
        null_directions = torch.stack(null_directions)

        cos_d = cosine(transported["d"], native["olmo"]["d"])
        null_d = _cosine_list(native["olmo"]["d"], null_directions)
        cos_register = cosine(transported["register"], native["olmo"]["register"])
        null_register = _cosine_list(native["olmo"]["register"], null_directions)
        transported_narr = _project_out_register(
            map_direction(vehicle, native["qwen"]["narr"]), native["olmo"]["register"])
        native_narr = _project_out_register(native["olmo"]["narr"], native["olmo"]["register"])
        null_narr = torch.stack([_project_out_register(vector, native["olmo"]["register"])
                                 for vector in null_directions])
        cos_narr = cosine(transported_narr, native_narr)
        null_narr_cos = _cosine_list(native_narr, null_narr)

        held_indices = None
        source_held = torch.cat([take(q_wiki, wiki_order, wiki_held_idx),
                                 take(q_ultra, ultra_order, ultra_held_idx)]
                                if spec["ultrachat"] else [take(q_wiki, wiki_order, wiki_held_idx)])
        target_held = torch.cat([take(o_wiki, wiki_order, wiki_held_idx),
                                 take(o_ultra, ultra_order, ultra_held_idx)]
                                if spec["ultrachat"] else [take(o_wiki, wiki_order, wiki_held_idx)])
        # The held-out chunks are represented in the map's PCA coordinates.
        source_held_coefficients = (source_held - vehicle["mean_source"]) @ p_source.T
        target_held_coefficients = (target_held - vehicle["mean_target"]) @ p_target.T
        r2 = heldout_r2(vehicle, source_held_coefficients, target_held_coefficients,
                        native["olmo"]["register"])

        payload = {
            "map": spec_name, "k": int(vehicle["k"]),
            "components_source": p_source, "components_target": p_target,
            "rotation": vehicle["rotation"], "scale": float(vehicle["scale"]),
            "mean_source": vehicle["mean_source"], "mean_target": vehicle["mean_target"],
            "n_chunks": int(vehicle["source"].shape[0]),
            "capture": {
                "source": {"d": capture_of(p_source, native["qwen"]["d"]),
                           "register": capture_of(p_source, native["qwen"]["register"])},
                "target": {"d": capture_of(p_target, native["olmo"]["d"]),
                           "register": capture_of(p_target, native["olmo"]["register"])},
            },
            "transported": transported, "null_directions": null_directions,
            "cos_d": float(cos_d), "null_d_99": percentile(null_d, 99),
            "tier1": {"cos": float(cos_register), "null_99": percentile(null_register, 99),
                      "passed": bool(cos_register > percentile(null_register, 99))},
            "tier2": {"cos": float(cos_narr), "null_99": percentile(null_narr_cos, 99),
                      "passed": bool(cos_narr > percentile(null_narr_cos, 99))},
            "r2": r2,
            "register_null_cosines": null_register, "narr_null_cosines": null_narr_cos,
            "d_null_cosines": null_d,
        }
        return payload

    maps = {}
    for spec_name, spec in _map_specs(n_wiki_train, n_ultra_train).items():
        maps[spec_name] = finish_map(spec_name, spec, int(k))
        log(f"[transport] map ({spec_name}): cos_d={maps[spec_name]['cos_d']:.3f}, "
            f"tier1={maps[spec_name]['tier1']['passed']}, tier2={maps[spec_name]['tier2']['passed']}, "
            f"R2={maps[spec_name]['r2']['r2']:.3f}")

    diagnostics = {}
    for kk in diagnostic_ks:
        if int(kk) == int(k):
            continue
        payload = finish_map("a", _map_specs(n_wiki_train, n_ultra_train)["a"], int(kk))
        diagnostics[str(kk)] = {"capture_source": payload["capture"]["source"],
                                "capture_target": payload["capture"]["target"],
                                "r2": payload["r2"]["r2"], "tier2_cos": payload["tier2"]["cos"],
                                "cos_d": payload["cos_d"]}

    payload = {"maps": maps, "diagnostics": diagnostics, "native": native,
               "prompts_sha256": prompts_sha, "split_seed": SPLIT_SEED, "null_seed": NULL_SEED,
               "n_wikitext": n_wikitext, "n_ultrachat": n_ultrachat,
               "n_wiki_train": n_wiki_train, "n_ultra_train": n_ultra_train,
               "created": utc_now()}
    path = Path(out_dir) / "transport.pt"
    save_torch(payload, path)
    summary = {"maps": {name: _transport_summary(value) for name, value in maps.items()},
               "diagnostics": diagnostics, "path": path.name,
               "n_wikitext": n_wikitext, "n_ultrachat": n_ultrachat}
    Path(out_dir).joinpath("transport-summary.json").write_text(
        json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")

    steered = 0
    if steer:
        olmo_steer = steer_o
        steering_maps = {"a": list(maps["a"]["transported"].items()),
                         "b": [("d", maps["b"]["transported"]["d"])],
                         "c": [("d", maps["c"]["transported"]["d"])]}
        for map_name, directions in steering_maps.items():
            for direction_name, vector in directions:
                d = unit(vector)
                for alpha in (-0.5, 0.5):
                    for kind in STEER_LISTS:
                        items = list(prompts[kind])
                        if n_per_list is not None:
                            items = items[:int(n_per_list)]
                        for index, text in enumerate(items):
                            pid = prompt_id_for(kind, index)
                            label = f"T({direction_name})" if direction_name != "d" else "T(d)"
                            if writer is not None and writer.seen(model="olmo", arm="transport",
                                                                  direction=label, alpha=float(alpha),
                                                                  list=kind, prompt_id=pid,
                                                                  positions="all", map=map_name):
                                continue
                            ids = ids_of(tok_o, messages_for(kind, text, "olmo"), "olmo").to(
                                next(model_o.parameters()).device)
                            with PushHook(model_o, olmo_steer, d, alpha, "all"):
                                answer = generate_ids(model_o, tok_o, ids, steer_tokens)
                            if emit:
                                emit({"model": "olmo", "arm": "transport", "alpha": float(alpha),
                                      "direction": label, "seed": SPLIT_SEED, "list": kind,
                                      "prompt_id": pid, "prompts_sha256": prompts_sha,
                                      "prompt": text, "text": decode_ids(tok_o, answer),
                                      "n_new_tokens": len(answer), "steer_layer": olmo_steer,
                                      "positions": "all", "map": map_name})
                            steered += 1
    if emit is not None:
        for row in g0_rows(model_o, tok_o, prompts, prompts_sha, "olmo", dirs_o, steer_o,
                           tag="transport", reference=g0_ref):
            emit(row)
    if log:
        log(f"[transport] done ({time.time() - t0:.0f}s); {steered} steering rows -> {path.name}")
    summary["steered"] = steered
    return summary


# --- CLI --------------------------------------------------------------------------------------------------------

def _pilot(command: str, model_name: str) -> dict:
    """DESIGN.md "Pilot": OLMo's fit plus alpha in {0,+0.5} on 20 tasks for d and one random direction; Qwen's
    alpha = 0 and one random direction at +-0.5 on 20 tasks and 20 who-questions.  Where the design says
    nothing: 5 prompts per list and alpha in {0, +-0.3}."""
    if command == "fit":
        return {"n_per_list": None if model_name == "olmo" else PILOT_PER_LIST}
    if command == "steer":
        if model_name == "olmo":
            return {"n_per_list": 20, "lists": ("steer_tasks",), "alphas": (0.0, 0.5),
                    "directions": ("d", "random2261")}
        return {"n_per_list": 20, "lists": STEER_LISTS, "alphas": (0.0, -0.5, 0.5),
                "directions": ("random2261",)}
    if command == "probe":
        return {"n_per_list": PILOT_PER_LIST}
    if command == "transport":
        return {"n_wikitext": 40, "n_ultrachat": 20, "k": 8, "diagnostic_ks": (),
                "n_per_list": PILOT_PER_LIST}
    return {"n_per_list": PILOT_PER_LIST}


def _out_path(value, command: str, model_name: str | None, pilot: bool) -> Path:
    if value:
        return Path(value)
    suffix = "-pilot" if pilot else ""
    if command == "transport":
        return HERE / f"rows-transport{suffix}.jsonl"
    return HERE / f"rows-{command}-{model_name}{suffix}.jsonl"


def _load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument("--prompts", default=str(PROMPTS_PATH))
        p.add_argument("--out-dir", default=str(HERE))
        p.add_argument("--out", default=None)
        p.add_argument("--dirs", default=None, help="direction file (default: <out-dir>/dirs-<model>.pt)")
        p.add_argument("--device", default="cpu")
        p.add_argument("--pilot", action="store_true")
        p.add_argument("--per-list", type=int, default=None)
        p.add_argument("--fit-tokens", type=int, default=FIT_TOKENS)
        p.add_argument("--steer-tokens", type=int, default=STEER_TOKENS)
        p.add_argument("--readout-layer", type=int, default=None)
        p.add_argument("--steer-layer", type=int, default=None)

    fit = sub.add_parser("fit")
    common(fit)
    fit.add_argument("--replay-rows", default=None, help="G1: the screen's rows-fit.jsonl")
    fit.add_argument("--replay-prompts", default=None, help="G1: the screen's prompts.json")

    probe = sub.add_parser("probe")
    common(probe)

    steer = sub.add_parser("steer")
    common(steer)
    steer.add_argument("--alphas", default=None)
    steer.add_argument("--directions", default=None)
    steer.add_argument("--g5-loop-set", action="store_true")
    steer.add_argument("--g5-qwen-check", action="store_true")
    steer.add_argument("--screen-prompts", default=None)
    steer.add_argument("--screen-dirs", default=None)

    writer_p = sub.add_parser("writer")
    common(writer_p)

    downstream_p = sub.add_parser("downstream")
    common(downstream_p)

    posctrl_p = sub.add_parser("posctrl")
    common(posctrl_p)

    v2_p = sub.add_parser("v2")
    common(v2_p)

    transport = sub.add_parser("transport")
    transport.add_argument("--out-dir", default=str(HERE))
    transport.add_argument("--out", default=None)
    transport.add_argument("--device", default="cpu")
    transport.add_argument("--prompts", default=str(PROMPTS_PATH))
    transport.add_argument("--dirs-qwen", default=None)
    transport.add_argument("--dirs-olmo", default=None)
    transport.add_argument("--wikitext", default=WIKITEXT)
    transport.add_argument("--ultrachat", default=ULTRACHAT)
    transport.add_argument("--n-wikitext", type=int, default=N_WIKITEXT)
    transport.add_argument("--n-ultrachat", type=int, default=N_ULTRACHAT)
    transport.add_argument("--k", type=int, default=MAP_K)
    transport.add_argument("--diagnostic-ks", default=",".join(str(kk) for kk in DIAGNOSTIC_KS))
    transport.add_argument("--no-steer", action="store_true")
    transport.add_argument("--pilot", action="store_true")
    transport.add_argument("--per-list", type=int, default=None)
    transport.add_argument("--steer-tokens", type=int, default=STEER_TOKENS)

    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot = _pilot(args.command, getattr(args, "model", "olmo")) if args.pilot else {}
    if args.pilot and args.per_list is None and pilot.get("n_per_list") is not None:
        args.per_list = pilot["n_per_list"]
    n_per_list = args.per_list

    if args.command == "transport":
        prompts, prompts_sha = load_prompts(args.prompts)
        dirs_q = load_torch(args.dirs_qwen or (out_dir / "dirs-qwen.pt"))
        dirs_o = load_torch(args.dirs_olmo or (out_dir / "dirs-olmo.pt"))
        diagnostic_ks = tuple(int(part) for part in str(args.diagnostic_ks).split(",") if part.strip())
        model_q = load_model("qwen", args.device)
        model_o = load_model("olmo", args.device)
        tok_q, tok_o = load_tokenizer("qwen"), load_tokenizer("olmo")
        g0_ref = load_or_capture_g0_reference(model_o, tok_o, prompts, prompts_sha, "olmo", out_dir)
        out = _out_path(args.out, "transport", None, args.pilot)
        try:
            with RowWriter(out) as writer:
                summary = run_transport(
                    model_q, tok_q, dirs_q, model_o, tok_o, dirs_o, prompts, prompts_sha,
                    wikitext=args.wikitext, ultrachat=args.ultrachat,
                    n_wikitext=pilot.get("n_wikitext", args.n_wikitext),
                    n_ultrachat=pilot.get("n_ultrachat", args.n_ultrachat),
                    k=pilot.get("k", args.k),
                    diagnostic_ks=pilot.get("diagnostic_ks", diagnostic_ks),
                    out_dir=out_dir, emit=writer.write, writer=writer, n_per_list=n_per_list,
                    steer=not args.no_steer, steer_tokens=args.steer_tokens, g0_ref=g0_ref)
        finally:
            del model_q, model_o
        print(f"transport -> {out_dir / 'transport.pt'}; steering rows -> {out}")
        print(json.dumps({"maps": {name: {"cos_d": value["cos_d"], "tier1": value["tier1"]["passed"],
                                          "tier2": value["tier2"]["passed"]}
                                   for name, value in summary["maps"].items()}}, indent=1))
        return 0

    prompts, prompts_sha = load_prompts(args.prompts)
    name = args.model
    dirs_path_value = Path(args.dirs) if args.dirs else out_dir / f"dirs-{name}.pt"
    dirs = load_torch(dirs_path_value) if args.command != "fit" else None
    tok = load_tokenizer(name)
    model = load_model(name, args.device)
    out = _out_path(args.out, args.command, name, args.pilot)
    # G0's reference is captured before any arm installs a hook (DESIGN.md STANDARD-CONTROLS 10).
    g0_ref = (load_or_capture_g0_reference(model, tok, prompts, prompts_sha, name, out_dir)
              if args.command in ("steer", "writer", "downstream", "posctrl", "v2") else None)
    try:
        with RowWriter(out) as writer:
            emit = writer.write
            if args.command == "fit":
                replay_rows = _load_jsonl(args.replay_rows) if args.replay_rows else None
                replay_prompts, replay_sha = (load_prompts(args.replay_prompts)
                                              if args.replay_prompts else (None, None))
                run_fit(model, tok, prompts, prompts_sha, name, n_per_list=n_per_list,
                        out_dir=out_dir, emit=emit, fit_tokens=args.fit_tokens,
                        readout_layer=args.readout_layer, steer_layer=args.steer_layer,
                        replay_rows=replay_rows, replay_prompts=replay_prompts,
                        replay_prompts_sha=replay_sha)
            elif args.command == "probe":
                run_probe(model, tok, prompts, prompts_sha, dirs, name, n_per_list=n_per_list,
                          emit=emit, writer=writer, readout_layer=args.readout_layer)
            elif args.command == "steer":
                if args.g5_loop_set or args.g5_qwen_check:
                    if not args.screen_prompts:
                        raise SystemExit("--g5-loop-set/--g5-qwen-check need --screen-prompts")
                    screen_prompts, screen_sha = load_prompts(args.screen_prompts)
                    screen_dirs = load_torch(args.screen_dirs) if args.g5_loop_set else dirs
                    alphas = (tuple(float(part) for part in args.alphas.split(","))
                              if args.g5_loop_set and args.alphas
                              else ((0.8, 1.0) if args.g5_loop_set else (1.0,)))
                    run_g5_loop_set(model, tok, screen_prompts, screen_sha, screen_dirs, name,
                                    alphas=alphas, emit=emit, writer=writer,
                                    steer_tokens=args.steer_tokens, steer_layer=args.steer_layer)
                else:
                    alphas = (tuple(float(part) for part in args.alphas.split(","))
                              if args.alphas else pilot.get("alphas", ALPHAS))
                    directions = (tuple(part.strip() for part in args.directions.split(","))
                                  if args.directions else pilot.get("directions"))
                    run_steer(model, tok, prompts, prompts_sha, dirs, name, alphas=alphas,
                              directions=directions, n_per_list=n_per_list, emit=emit,
                              writer=writer, steer_tokens=args.steer_tokens,
                              steer_layer=args.steer_layer, g0_ref=g0_ref,
                              lists=pilot.get("lists", STEER_LISTS))
            elif args.command == "writer":
                run_writer(model, tok, prompts, prompts_sha, dirs, name, n_per_list=n_per_list,
                           emit=emit, writer=writer, steer_tokens=args.steer_tokens,
                           readout_layer=args.readout_layer, steer_layer=args.steer_layer,
                           out_dir=out_dir, g0_ref=g0_ref)
            elif args.command == "downstream":
                cache = load_torch(fit_cache_path(out_dir, name))
                run_downstream(model, tok, prompts, prompts_sha, dirs, name, cache=cache,
                               out_dir=out_dir, n_per_list=n_per_list, emit=emit, writer=writer,
                               steer_tokens=args.steer_tokens, readout_layer=args.readout_layer,
                               steer_layer=args.steer_layer, g0_ref=g0_ref)
            elif args.command == "posctrl":
                run_posctrl(model, tok, prompts, prompts_sha, dirs, name, n_per_list=n_per_list,
                            emit=emit, writer=writer, steer_tokens=args.steer_tokens,
                            readout_layer=args.readout_layer, steer_layer=args.steer_layer,
                            out_dir=out_dir, g0_ref=g0_ref)
            elif args.command == "v2":
                run_v2(model, tok, prompts, prompts_sha, dirs, name, n_per_list=n_per_list,
                       emit=emit, writer=writer, steer_tokens=args.steer_tokens,
                       readout_layer=args.readout_layer, steer_layer=args.steer_layer,
                       out_dir=out_dir, g0_ref=g0_ref)
    finally:
        del model
    print(f"rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
