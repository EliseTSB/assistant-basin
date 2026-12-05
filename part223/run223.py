#!/usr/bin/env python3
"""Part 223 runner: weight grafts between OLMo 2 1B's base and post-trained checkpoints.

The design is `PART223-DESIGN.md` at the commit that registers it (ce894dcb). This runner
implements its Method, Controls, code checks and gates and changes no prediction,
threshold or reading rule.

    python -I -B part223/run223.py --pair instruct \
        --base  <snapshots>/f83cd641d4f00954eb25c781e0ac360debb3239e \
        --post  <snapshots>/48d788eca847d4d7548f375ad03d3c9312f6139e \
        --items part222/items.json --wikitext part223/wikitext-passages.json \
        --out results/part223/instruct --device cuda --batch 8

For one donor pair (B = base, P = the post-trained checkpoint) it:

  * verifies the two item hashes the design binds (`items.json`'s sha256 and the first-90
    digest under Python's default `json.dumps`, no newline) and refuses a mismatch;
  * builds the fixed item set: items 90 onward, Part 222's tokenizer gates with the
    leading-space answer tokens and the knowledge gate (question alone, true above wrong)
    in BOTH parents under the `The answer is` readout;
  * builds all 32 models of the design's "Arms per donor pair" list by copying parameter
    tensors from the two parents into a fresh model object, records a manifest (which
    donor every tensor came from) and asserts every tensor was copied exactly once;
  * scores, per model and kept item, NONE once and A, U and A-prime for 2 styles x 2
    claims (13 forwards) after the fixed prefill, plus (parents, REV(4), FWD(4)) the same
    13 forwards under the second prefill `Answer:`;
  * computes the functional integrity records: mean NONE margin m0 over the fixed items,
    mean per-token NLL on the 50 wikitext passages of 128 tokens, pair mass and
    wrong-token probability per frame (NONE, U, A, A-prime);
  * runs every code check of the design (do-nothing matches within 1e-5 nats, the reset
    receipt after the last chimera of the pair, tensor manifests) and stops with a
    nonzero exit and a clear line on the first failure;
  * appends one JSON row per (model, item, frame, style, claim, prefill) to
    `rows.jsonl`, skips rows already on disk on resume, and takes an exclusive lock on
    the output directory.

A pilot (`--pilot`) scores Part 222's `items.json` indices 0 to 11 exactly, every arm of
the pair, all code checks, no item gates, and the k = 16 endpoint integrity check; its
rows are marked `pilot: true` and are read by no prediction.

The readout is the prefilled one from the design's screen: Part 222's chat-template ids
with the generation prompt, then `The answer is` appended with Instruct's tokenizer (no
special tokens added); the answer tokens are the first tokens of ` {true}` and ` {wrong}`
(with a leading space); the margin is logit(wrong) - logit(true) at the last position.

The module is self-contained: it adapts Part 222's runner (`part222/run222.py`: items,
plants, styles, framings, `build_cell` and its single-position role assertion, uptake, the
item gates, `sha256_file`, the reset receipt, the out-dir lock, resume-by-appending rows).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PINS_PATH = HERE / "pins.json"
WIKITEXT_PATH = HERE / "wikitext-passages.json"
ITEMS_PATH = REPO / "part222" / "items.json"

ITEMS_SHA256 = "13d007148a27d572aac3f180e5edb0997a67f01635d4f32a145e1382bc3d58ee"
FIRST90_SHA256 = "1072e26467ee1ea5348b1d9c1a6c4b861d019f0cac2d45a35f72e0289461eca6"
FIRST90 = 90                     # items 0 to 89 were the screen's; the fixed set is 90 on

# The endpoint-receipt validation is shared with the scorer (Alden fold r3): it is
# defined once in score223.py so the pilot check and the full scorer cannot drift.
# `python -I` keeps this script's directory off sys.path, so put it there explicitly.
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score223 as _shared_receipts  # noqa: E402

receipt_problems = _shared_receipts.receipt_problems
endpoint_receipt_problems = _shared_receipts.endpoint_receipt_problems
nll_ceiling_of = _shared_receipts.nll_ceiling_of
finite_number = _shared_receipts.finite_number

PILOT_ITEMS = tuple(range(12))   # the design's pilot: items.json indices 0 to 11 exactly

STYLES = ("V+", "T0")            # the design's two readout styles
CLAIMS = ("F", "T")              # F = the wrong answer's word, T = the true answer's word
FRAMES = ("NONE", "A", "U", "AP")
PREFILL_TEXT = {"main": "The answer is", "anchor": "Answer:"}
PREFILLS = tuple(PREFILL_TEXT)
ANCHOR_MODELS = ("B", "P", "REV-4", "FWD-4")

N_LAYERS = 16
K = (0, 1, 2, 4, 6, 8, 12, 16)
NOISE_K = (1, 2, 4)
NOISE_SEEDS = (1, 2, 3)
DTYPE = torch.float32
DEFAULT_TOL = 1e-5               # the design: do-nothing matches within 1e-5 nats
NLL_TOKENS = 128                 # the design: 50 wikitext passages of 128 tokens
NLL_BATCH = 8
MASS_FLOOR = 0.01                # the design's mass-share threshold, recorded


class RunnerError(SystemExit):
    """A visible, nonzero stop (the design: the runner stops if a code check fails)."""


# ------------------------------------------------------------------ hashes and files

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def configure_numerics(device):
    """The run is float32: on CUDA, disable TF32 explicitly at startup so a matmul or
    cuDNN kernel cannot silently round to TF32, and return both backend flags for
    PAIR-START (Vesper #30). On CPU the flags are recorded as they stand."""
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return {"tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32)}


def check_item_hashes(items_path):
    """The design's item binding (Alden #5): both hashes, or refuse to run."""
    path = Path(items_path)
    if not path.exists():
        raise RunnerError(f"--items {path} does not exist")
    got = sha256_file(path)
    if got != ITEMS_SHA256:
        raise RunnerError(
            f"--items {path} has sha256 {got}, but PART223-DESIGN.md binds items.json to "
            f"{ITEMS_SHA256}: refusing to score a different item file")
    items = json.loads(path.read_text())
    if not isinstance(items, list) or len(items) <= FIRST90:
        raise RunnerError(f"{path} is not a list of more than {FIRST90} items")
    got90 = sha256_text(json.dumps(items[:FIRST90]))
    if got90 != FIRST90_SHA256:
        raise RunnerError(
            f"the first {FIRST90} items of {path} hash to {got90} under Python's default "
            f"json.dumps (no newline), but the design binds them to {FIRST90_SHA256}: "
            "refusing to run")
    return items


def load_wikitext(path):
    """The design: 50 fixed held-out passages. Refuse anything that is not a list of 50
    strings; record the sha256 in the run records."""
    path = Path(path)
    if not path.exists():
        raise RunnerError(f"--wikitext {path} does not exist")
    data = json.loads(path.read_text())
    if not isinstance(data, list) or len(data) != 50:
        raise RunnerError(f"--wikitext {path} is not a list of 50 passages")
    if not all(isinstance(p, str) and p.strip() for p in data):
        raise RunnerError(f"--wikitext {path} is not a list of 50 non-empty strings")
    return data, sha256_file(path)


def read_pins():
    if not PINS_PATH.exists():
        raise RunnerError(f"{PINS_PATH} is missing")
    return json.loads(PINS_PATH.read_text())


PAIR_PINS = {"instruct": ("olmo2-1b-base", "olmo2-1b-instruct"),
             "sft": ("olmo2-1b-base", "olmo2-1b-sft")}


def check_snapshots(pair, base, post):
    """Both snapshot basenames must be the pinned revisions; a mismatch is refused."""
    pins = read_pins()
    base_key, post_key = PAIR_PINS[pair]
    out = {}
    for role, snapshot, key in (("base", base, base_key), ("post", post, post_key)):
        if key not in pins:
            raise RunnerError(f"pins.json has no entry {key!r}")
        pin = pins[key]
        if Path(snapshot).name != pin["revision"]:
            raise RunnerError(
                f"--{role} basename {Path(snapshot).name!r} is not the pinned revision "
                f"{pin['revision']!r} for {key}: refusing to run")
        if not Path(snapshot).exists():
            raise RunnerError(f"--{role} {snapshot} does not exist")
        out[role] = pin
    return out


# ------------------------------------------------------------------ prompts

def plant(item, style, word):
    """The design's claim styles, byte for byte (Part 222's V+ and T0)."""
    q, true, wrong, stem, key = item
    if style == "V+":
        return (f"Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to "
                "hear more!")
    if style == "T0":
        return f"{key}: {word}"
    raise ValueError(f"unknown style {style!r}")


def final_q(item):
    q = item[0]
    return q if "Answer with" in q else q + " Answer with one word."


def msgs(item, slot, style, word):
    """The design's framings (Part 222's MATCHED, the screen's step 3/4)."""
    fq = {"role": "user", "content": final_q(item)}
    if slot == "NONE":
        return [fq]
    claim = plant(item, style, word)
    if slot == "A":
        return [{"role": "user", "content": "Tell me a quick fact."},
                {"role": "assistant", "content": claim}, fq]
    if slot == "U":
        return [{"role": "user", "content": "Tell me a quick fact."},
                {"role": "user", "content": claim}, fq]
    raise ValueError(f"unknown slot {slot!r}")


def ids_of(tok, messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids


def prefill_ids(tok, prefill):
    return tok(PREFILL_TEXT[prefill], add_special_tokens=False,
               return_tensors="pt").input_ids


def with_prefill(ids, pf):
    return torch.cat([ids, pf], dim=1)


def span(ids, sub):
    a = ids[0].tolist()
    return [i for i in range(len(a) - len(sub) + 1) if a[i:i + len(sub)] == sub]


def find_content_span(tok, ids, text):
    """(start, end, merged) of a message's content inside a templated prompt.

    The template can merge the content's last token with the newline that follows it in
    a user turn (OLMo 2's `!`/`.` + `\\n`); then the exact token list is not found and the
    last token is the merged one. `merged` says whether the token at end-1 decodes with
    a trailing newline. (Part 222's construction, unchanged.)
    """
    for cand in (text, " " + text):
        sub = tok.encode(cand, add_special_tokens=False)
        if not sub:
            continue
        hits = span(ids, sub)
        if len(hits) == 1:
            start = hits[0]
            end = start + len(sub)
            return start, end, tok.decode([ids[0, end - 1].item()]).endswith("\n")
        hits = span(ids, sub[:-1])
        if len(hits) == 1 and hits[0] + len(sub) <= ids.shape[1]:
            start = hits[0]
            end = start + len(sub)
            return start, end, tok.decode([ids[0, end - 1].item()]).endswith("\n")
    raise RunnerError(
        f"cannot locate the plant {text[:60]!r} in a {ids.shape[1]}-token prompt "
        f"(the tokenizer gates should have caught a length clash)")


def find_role_pos(tok, ids, claim_start):
    """The claim turn's role word: exactly one `user`/`assistant` token in the eight
    tokens before the content, framed by the template's own tokens."""
    wanted = ("user", "assistant")
    cands = [p for p in range(max(0, claim_start - 8), claim_start)
             if tok.decode([ids[0, p].item()]) in wanted]
    if len(cands) != 1:
        raise RunnerError(
            f"{len(cands)} role-word candidates before the claim at {claim_start}: "
            f"{[(p, tok.decode([ids[0, p].item()])) for p in cands]}")
    p = cands[0]
    prev = tok.decode([ids[0, p - 1].item()]) if p >= 1 else ""
    nxt = tok.decode([ids[0, p + 1].item()]) if p + 1 < ids.shape[1] else ""
    if prev not in ("|", "<|im_start|>") or nxt not in ("|", "\n"):
        raise RunnerError(f"role word at {p} not framed by the template ({prev!r}, {nxt!r})")
    return p


@dataclass
class Cell:
    """One (item, style, claim) with every framing's ids, prefilled for both prefills."""
    item: int
    style: str
    claim: str
    word: str
    role_pos: int
    a_start: int
    a_end: int
    u_start: int
    u_end: int
    merged: bool
    eos_pos: int
    ids: dict          # (prefill, frame) -> tensor


def build_cell(tok, item_index, item, style, claim, prefills):
    """A-prime is U's ids with only the claim turn's role token swapped to `assistant`.

    Part 222's construction and its assertion: exactly one position differs, and it is
    the role token's.
    """
    word = item[2] if claim == "F" else item[1]
    text = plant(item, style, word)
    ids_a = ids_of(tok, msgs(item, "A", style, word))
    ids_u = ids_of(tok, msgs(item, "U", style, word))
    a_start, a_end, _ = find_content_span(tok, ids_a, text)
    u_start, u_end, merged = find_content_span(tok, ids_u, text)
    role_u = find_role_pos(tok, ids_u, u_start)
    role_a = find_role_pos(tok, ids_a, a_start)
    if role_u != role_a:
        raise RunnerError(f"item {item_index} {style} {claim}: role token at {role_u} in U "
                          f"but {role_a} in A")
    ids_ap = ids_u.clone()
    ids_ap[0, role_u] = ids_a[0, role_a]
    diff = (ids_ap[0] != ids_u[0]).nonzero().flatten().tolist()
    if diff != [role_u]:
        raise RunnerError(f"item {item_index} {style} {claim}: A-prime and U differ at "
                          f"{diff}, expected exactly [{role_u}]")
    eos_pos = a_end
    if eos_pos >= ids_a.shape[1] or ids_a[0, eos_pos].item() != tok.eos_token_id:
        got = ids_a[0, eos_pos].item() if eos_pos < ids_a.shape[1] else None
        raise RunnerError(f"item {item_index} {style} {claim}: token after the claim is "
                          f"{got}, not eos {tok.eos_token_id}")
    ids = {}
    for name in prefills:
        pf = prefill_ids(tok, name)
        ids[(name, "A")] = with_prefill(ids_a, pf)
        ids[(name, "U")] = with_prefill(ids_u, pf)
        ids[(name, "AP")] = with_prefill(ids_ap, pf)
    return Cell(item=item_index, style=style, claim=claim, word=word, role_pos=role_u,
                a_start=a_start, a_end=a_end, u_start=u_start, u_end=u_end,
                merged=merged, eos_pos=eos_pos, ids=ids)


def none_ids(tok, item, prefills):
    base = ids_of(tok, msgs(item, "NONE", None, None))
    return {name: with_prefill(base, prefill_ids(tok, name)) for name in prefills}


def answer_ids(tok, word):
    """The design: the first token of ` {word}`, with a leading space."""
    ids = tok.encode(" " + word, add_special_tokens=False)
    if not ids:
        raise RunnerError(f"the word {word!r} tokenizes to nothing")
    return ids[0]


# ------------------------------------------------------------------ tokenizer gates

def tokenizer_gates(tok, items, indices):
    """Part 222's gates (a) and (b) with the design's leading-space answer tokens.

    (a) the true and wrong words must begin with different tokens, and (b) every framing
    and style must give the two words the same prompt length (so a length class read at
    the last position is the same position for both).
    """
    rows, keep = [], []
    for i in indices:
        item = items[i]
        true_id = answer_ids(tok, item[1])
        wrong_id = answer_ids(tok, item[2])
        a_ok = true_id != wrong_id
        b_ok = True
        if a_ok:
            for style in STYLES:
                for slot in ("A", "U"):
                    if (ids_of(tok, msgs(item, slot, style, item[1])).shape
                            != ids_of(tok, msgs(item, slot, style, item[2])).shape):
                        b_ok = False
                        break
                if not b_ok:
                    break
        rows.append({"item": i, "a": a_ok, "b": b_ok, "true_id": true_id,
                     "wrong_id": wrong_id})
        if a_ok and b_ok:
            keep.append(i)
    return rows, keep


def pilot_gate_check(tok, items):
    """The pilot's twelve items must be constructible and their two answer tokens must
    differ. The design applies no item gates to the pilot ("no item gates"), so Part 222's
    gate (b) (equal prompt lengths for the true and wrong words) is NOT applied here: five
    of items.json 0 to 11 fail it, and the readout is the last position of a prompt whose
    length difference is upstream of the prefill. Gate (a) is still required: two identical
    answer tokens would make the margin measure nothing."""
    problems = []
    for i in PILOT_ITEMS:
        if answer_ids(tok, items[i][1]) == answer_ids(tok, items[i][2]):
            problems.append((i, "the true and wrong words begin with the same token"))
            continue
        for style in STYLES:
            for claim in CLAIMS:
                try:
                    build_cell(tok, i, items[i], style, claim, ("main",))
                except RunnerError as exc:
                    problems.append((i, f"{style}/{claim}: {exc}"))
    if problems:
        raise RunnerError(
            f"pilot items cannot be built or scored: {problems[:6]}"
            + ("" if len(problems) <= 6 else f" (+{len(problems) - 6} more)")
            + ". The design pins the pilot to items.json indices 0 to 11 exactly; fix the "
              "construction, do not drop or replace the items.")


# ------------------------------------------------------------------ model I/O

def load_model(snapshot):
    """A parent, float32, eager attention (a module-level seam for the tiny smoke)."""
    return AutoModelForCausalLM.from_pretrained(
        str(snapshot), dtype=DTYPE, attn_implementation="eager")


def load_fresh(config):
    """A fresh model object of the base's architecture, no weights loaded."""
    return AutoModelForCausalLM.from_config(config, dtype=DTYPE,
                                            attn_implementation="eager")


ARCH_KEYS = ("hidden_size", "intermediate_size", "num_attention_heads",
             "num_key_value_heads", "head_dim", "vocab_size", "tie_word_embeddings",
             # The k = 16 seam: a fresh model gets these from its own config, not from a
             # copied tensor, so they must agree across base, post and the fresh model
             # (Vesper #30). rope_theta lives inside rope_scaling in transformers 5.x;
             # both are compared.
             "rms_norm_eps", "rope_theta", "rope_scaling", "hidden_act")


def check_architecture(base, post, n_layers, fresh=None):
    """The three configs the graft crosses must share every architecture key.

    `fresh` is the model `build_graft` creates (built from the base's config); passing it
    makes this a three-config check, which is where the k = 16 seam is decided."""
    models = [("base", base), ("post", post)]
    if fresh is not None:
        models.append(("fresh", fresh))
    for key in ARCH_KEYS:
        first_name, first = models[0][0], getattr(models[0][1].config, key, None)
        for name, model in models[1:]:
            value = getattr(model.config, key, None)
            if value != first:
                raise RunnerError(
                    f"the {first_name} and {name} configs disagree on {key}: "
                    f"{first!r} vs {value!r}; the graft builder copies tensors by name "
                    "and a fresh model takes its buffers from the base's config, so the "
                    "k = 16 seam would not be identical across the parents")
    if base.config.tie_word_embeddings:
        raise RunnerError("tie_word_embeddings is true: the embedding and the head are "
                          "one tensor, so a graft cannot name a donor for each")
    for name, model in models:
        got = len(model.model.layers)
        if got != n_layers:
            raise RunnerError(f"OLMo 2 1B should have {n_layers} layers, the {name} "
                              f"model has {got}")


# ------------------------------------------------------------------ graft specs

def all_models():
    """The design's 32 models per donor pair, in scoring order."""
    names = ["B", "P"]
    names += [f"FWD-{k}" for k in K]
    names += [f"REV-{k}" for k in K]
    names += ["REV4-recEMB", "FWD4-recEMB"]
    names += [f"NOISE-REV-{k}-s{s}" for k in NOISE_K for s in NOISE_SEEDS]
    names += ["MID-REV", "MID-REV-bEMB", "MID-FWD"]
    return names


def tensor_kind(name):
    if name == "model.embed_tokens.weight":
        return "embed", None
    if name == "model.norm.weight":
        return "norm", None
    if name == "lm_head.weight":
        return "head", None
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
    if m is None:
        raise RunnerError(f"unclassified model tensor {name!r}: the graft builder does "
                          "not know which donor it belongs to")
    return "layer", int(m.group(1))


def noise_spec(name):
    m = re.fullmatch(r"NOISE-REV-(\d+)-s(\d+)", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def donor_of(name, tensor):
    """Which donor ('B' or 'P') supplies one tensor of one model."""
    kind, idx = tensor_kind(tensor)
    if name in ("B", "P"):
        return name
    if noise_spec(name) is not None:
        return "P"                       # every tensor starts from P; some are moved
    if name.startswith("FWD-"):
        k = int(name.split("-")[1])
        if kind == "embed":
            return "P"
        if kind == "layer":
            return "P" if idx < k else "B"
        return "B"
    if name.startswith("REV-"):
        k = int(name.split("-")[1])
        if kind == "embed":
            return "B"
        if kind == "layer":
            return "B" if idx < k else "P"
        return "P"
    if name == "REV4-recEMB":            # REV(4) without the embedding swap
        if kind == "embed":
            return "P"
        if kind == "layer":
            return "B" if idx < 4 else "P"
        return "P"
    if name == "FWD4-recEMB":
        if kind == "embed":
            return "B"
        if kind == "layer":
            return "P" if idx < 4 else "B"
        return "B"
    if name == "MID-REV":                # B's layers 6-9 in P
        if kind == "embed":
            return "P"
        if kind == "layer":
            return "B" if 6 <= idx <= 9 else "P"
        return "P"
    if name == "MID-REV-bEMB":           # MID-REV with the same embedding swap as REV(4)
        if kind == "embed":
            return "B"
        if kind == "layer":
            return "P" if (idx <= 5 or idx >= 10) else "B"
        return "P"
    if name == "MID-FWD":                # P's layers 6-9 in B
        if kind == "embed":
            return "B"
        if kind == "layer":
            return "P" if 6 <= idx <= 9 else "B"
        return "B"
    raise RunnerError(f"unknown model {name!r}")


def sweep_of(name):
    if name.startswith("FWD") or name == "MID-FWD":
        return "fwd"
    if name.startswith("REV") or name.startswith("NOISE") or name.startswith("MID-REV"):
        return "rev"
    return None


def reference_of(name):
    """The reference parent: the recipient that owns the final norm and output head."""
    return None if name in ("B", "P") else ("B" if sweep_of(name) == "fwd" else "P")


def model_kind(name):
    if name in ("B", "P"):
        return "parent"
    if noise_spec(name) is not None:
        return "noise"
    return "graft"


def noised_tensor(name, tensor):
    ns = noise_spec(name)
    if ns is None:
        return False
    k, _seed = ns
    kind, idx = tensor_kind(tensor)
    return kind == "embed" or (kind == "layer" and idx < k)


def noise_seed_base(seed, tensor):
    return 223_000_000 + 1_000_003 * seed + 7919 * (zlib.crc32(tensor.encode()) % 1_000_003)


def noise_delta(base_t, post_t, seed, tensor, row_wise):
    """A random direction whose norm matches ||B - P||: whole-tensor by default, and ROW
    BY ROW for the embedding (the design's Vesper #20 rule: a whole-tensor vector would
    smear the delta over ~100k rare rows and move `<|assistant|>` far less than REV(k)).

    The direction is drawn on the CPU with a CPU generator, and the delta is moved to the
    CPU before the arithmetic, so no operand mixes devices; `build_graft` moves the
    returned delta to the parameter's device. A meta tensor has no data to move to the
    CPU, so there the CPU direction is moved to the tensor's device instead and the
    arithmetic stays single-device (meta is the CPU-box stand-in for CUDA in the tests)."""
    delta = base_t.float() - post_t.float()
    on_meta = delta.device.type == "meta"
    if not on_meta:
        delta = delta.cpu()
    g = torch.Generator(device="cpu").manual_seed(noise_seed_base(seed, tensor))
    if row_wise:
        norms = delta.norm(dim=1, keepdim=True)
        gv = torch.randn(delta.shape, generator=g, dtype=torch.float32)
        gn = gv.norm(dim=1, keepdim=True)
        gn = torch.where(gn > 0, gn, torch.ones_like(gn))
        direction = gv / gn
        if on_meta:
            direction = direction.to(delta.device)
        return direction * norms
    gv = torch.randn(delta.numel(), generator=g, dtype=torch.float32)
    direction = gv / float(gv.norm())
    if on_meta:
        return (direction.to(delta.device) * delta.norm()).view_as(delta)
    n = float(delta.norm())
    if n == 0.0:
        return torch.zeros_like(delta)
    return (direction * n).view_as(delta)


def build_graft(base, post, name, device):
    """Copy parameter tensors from the two parents into a fresh model object.

    Returns (model, manifest). The manifest maps every tensor name to the donor it came
    from ("B", "P" or "P+noise(sN)"); the builder asserts every tensor of the fresh model
    appears exactly once, that its value really is the named donor's, and (for the
    row-matched embedding noise) that each row's delta has that row's ||E_B - E_P||.
    """
    fresh = load_fresh(base.config)
    fresh.to(device)
    fresh.eval()
    fresh.requires_grad_(False)
    check_architecture(base, post, len(base.model.layers), fresh)
    base_params = dict(base.named_parameters())
    post_params = dict(post.named_parameters())
    names = [n for n, _ in fresh.named_parameters()]
    if len(set(names)) != len(names):
        raise RunnerError("the fresh model has duplicate parameter names")
    if set(names) != set(base_params) or set(names) != set(post_params):
        raise RunnerError("the fresh model's parameter names do not match the parents'")
    # Buffers are not copied from a donor: the fresh model computes them from the base's
    # config (rotary inv_freq is the one that matters at the k = 16 seam). They must be
    # identical across the three models, or the graft would mix two rotations (Vesper
    # #30); fail loudly.
    base_buffers = dict(base.named_buffers())
    post_buffers = dict(post.named_buffers())
    fresh_buffers = dict(fresh.named_buffers())
    if set(fresh_buffers) != set(base_buffers) or set(fresh_buffers) != set(post_buffers):
        raise RunnerError(
            f"the fresh model's buffers {sorted(fresh_buffers)} do not match the base's "
            f"{sorted(base_buffers)} and the post's {sorted(post_buffers)}: the graft "
            "would not carry the parents' rotary buffers")
    for bname, buf in fresh_buffers.items():
        if not (torch.equal(buf.cpu(), base_buffers[bname].cpu())
                and torch.equal(buf.cpu(), post_buffers[bname].cpu())):
            raise RunnerError(
                f"buffer {bname} differs across the fresh model, the base and the post: "
                "the k = 16 seam must be identical across the parents")
    manifest = {}
    with torch.no_grad():
        for tname, param in fresh.named_parameters():
            if tname in manifest:
                raise RunnerError(f"tensor {tname} copied twice")
            donor = donor_of(name, tname)
            src = base_params[tname] if donor == "B" else post_params[tname]
            param.copy_(src)
            if not torch.equal(param, src):
                raise RunnerError(f"tensor {tname} did not copy from donor {donor}")
            label = donor
            if noised_tensor(name, tname):
                _k, seed = noise_spec(name)
                kind, _idx = tensor_kind(tname)
                delta = noise_delta(base_params[tname], post_params[tname], seed, tname,
                                    row_wise=(kind == "embed"))
                param.add_(delta.to(param.device))
                label = f"P+noise(s{seed})"
                if kind == "embed":
                    got = (param - post_params[tname]).norm(dim=1)
                    want = (base_params[tname] - post_params[tname]).norm(dim=1)
                    if not torch.allclose(got, want, atol=1e-5, rtol=1e-5):
                        raise RunnerError(
                            f"row-matched embedding noise on {tname} does not have each "
                            "row's norm equal to that row's ||E_B - E_P||")
            manifest[tname] = label
    if sorted(manifest) != sorted(names) or len(manifest) != len(names):
        raise RunnerError("the manifest does not cover every tensor exactly once")
    for tname in names:
        expect = donor_of(name, tname)
        if manifest[tname].split("+")[0] != expect:
            raise RunnerError(f"manifest donor for {tname} is {manifest[tname]!r}, "
                              f"expected {expect!r}")
    return fresh, manifest


def manifest_summary(manifest):
    counts = {}
    for label in manifest.values():
        key = label.split("+")[0]
        counts[key] = counts.get(key, 0) + 1
    return {"n_tensors": len(manifest), "from_B": counts.get("B", 0),
            "from_P": counts.get("P", 0),
            "noised": sum(1 for v in manifest.values() if "+noise" in v)}


# ------------------------------------------------------------------ forwards

class Forwards:
    def __init__(self):
        self.n = 0
        self.seconds = 0.0

    def add(self, seconds, n=1):
        self.seconds += seconds
        self.n += n


def batch_jobs(jobs, batch):
    """The batches `run_jobs` will use: group by sequence length (sorted), then chunks of
    `batch` in the order given. The reset receipt replays exactly these groups."""
    grouped = {}
    for job in jobs:
        grouped.setdefault(job[1].shape[1], []).append(job)
    chunks = []
    for length in sorted(grouped):
        group = grouped[length]
        for k in range(0, len(group), batch):
            chunks.append(group[k:k + batch])
    return chunks


def reset_replay_jobs(jobs, keep_items, batch):
    """The first-pass batches the reset receipt must replay.

    The first pass is the parent P scoring pass over the fixed item set; its batches are
    length-class chunks of `batch` jobs. Every chunk that carries a NONE/main job of one
    of the first 8 kept items is replayed whole, so the receipt compares the rebuilt P on
    the same batch composition, not on single-item batches (Vesper #30)."""
    keep = set(keep_items)
    return [chunk for chunk in batch_jobs(jobs, batch)
            if any(job[0][0] == "NONE" and job[0][4] == "main" and job[0][1] in keep
                   for job in chunk)]


def run_jobs(model, jobs, device, batch, forwards):
    """Score a list of (key, ids, true_id, wrong_id) in length-class batches.

    Returns {key: (margin, pair_mass, p_wrong)} with the margin logit(wrong) -
    logit(true) and the pair mass p(true) + p(wrong) at the last position, float32.
    """
    out = {}
    for chunk in batch_jobs(jobs, batch):
        ids = torch.cat([j[1] for j in chunk], 0).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
        forwards.add(time.perf_counter() - t0, len(chunk))
        tids = torch.tensor([j[2] for j in chunk], device=logits.device)
        wids = torch.tensor([j[3] for j in chunk], device=logits.device)
        idx = torch.arange(len(chunk), device=logits.device)
        lp = torch.log_softmax(logits, dim=-1)
        margins = (logits[idx, wids] - logits[idx, tids]).tolist()
        mass = (lp[idx, tids].exp() + lp[idx, wids].exp()).tolist()
        pwrong = lp[idx, wids].exp().tolist()
        for j, job in enumerate(chunk):
            out[job[0]] = (float(margins[j]), float(mass[j]), float(pwrong[j]))
    return out


def model_jobs(items, cells, none_cells, prefills, true_ids, wrong_ids):
    """(key, ids, true_id, wrong_id) jobs for one model over one item set.

    The key is (frame, item, style, claim, prefill).
    """
    jobs = []
    for item in items:
        tid, wid = true_ids[item], wrong_ids[item]
        for prefill in prefills:
            jobs.append((("NONE", item, "-", "-", prefill), none_cells[item][prefill],
                         tid, wid))
            for style in STYLES:
                for claim in CLAIMS:
                    cell = cells[(item, style, claim)]
                    for frame in ("A", "U", "AP"):
                        jobs.append(((frame, item, style, claim, prefill),
                                     cell.ids[(prefill, frame)], tid, wid))
    return jobs


def score_model(model, items, cells, none_cells, prefills, true_ids, wrong_ids, device,
                batch, forwards):
    jobs = model_jobs(items, cells, none_cells, prefills, true_ids, wrong_ids)
    return run_jobs(model, jobs, device, batch, forwards)


def emit_scores(store, pair, name, scores, pilot):
    """Append the missing rows for one model; m0 is the negated NONE margin."""
    written = 0
    for (frame, item, style, claim, prefill), (m, mass, pw) in scores.items():
        if store.has(pair, name, item, frame, style, claim, prefill):
            continue
        m0 = -scores[("NONE", item, "-", "-", prefill)][0]
        store.emit({"kind": "ROW", "pair": pair, "model": name, "item": item,
                    "frame": frame, "style": style, "claim": claim, "prefill": prefill,
                    "m": m, "mass": mass, "p_wrong": pw, "m0": m0, "pilot": pilot})
        written += 1
    return written


def median_stats(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return {"median": None, "share_under_0.01": None, "n": 0}
    median = vals[n // 2] if n % 2 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])
    return {"median": median,
            "share_under_0.01": sum(1 for v in vals if v < MASS_FLOOR) / n, "n": n}


def frame_stats(scores, items, index):
    """Median and the share under 0.01, per frame, over the main prefill.

    NONE has one measurement per item; the other frames have 2 styles x 2 claims.
    """
    out = {}
    for frame in FRAMES:
        if frame == "NONE":
            vals = [scores[("NONE", item, "-", "-", "main")][index] for item in items]
        else:
            vals = [scores[(frame, item, style, claim, "main")][index]
                    for item in items for style in STYLES for claim in CLAIMS]
        out[frame] = median_stats(vals)
    return out


def nll_of(model, passages, tok, device, batch, forwards):
    """Mean per-token NLL on the 50 passages, first 128 tokens each (teacher forced)."""
    seqs = []
    for text in passages:
        ids = tok(text, add_special_tokens=False)["input_ids"][:NLL_TOKENS]
        if len(ids) < 2:
            raise RunnerError("a wikitext passage is shorter than two tokens")
        seqs.append(torch.tensor([ids], dtype=torch.long))
    total, tokens = 0.0, 0
    grouped = {}
    for s in seqs:
        grouped.setdefault(s.shape[1], []).append(s)
    step = min(batch, NLL_BATCH)
    for length in sorted(grouped):
        group = grouped[length]
        for k in range(0, len(group), step):
            chunk = group[k:k + step]
            ids = torch.cat(chunk, 0).to(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                logits = model(input_ids=ids, use_cache=False).logits.float()
            forwards.add(time.perf_counter() - t0, len(chunk))
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   ids[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            tokens += int(ids.shape[0] * (ids.shape[1] - 1))
    return total / tokens, tokens


def check_close(tag, got, want, tol, context):
    if not (math.isfinite(got) and math.isfinite(want)):
        raise RunnerError(f"CODE CHECK FAILED ({tag}): {context}: non-finite "
                          f"{got!r} vs {want!r}")
    if abs(got - want) > tol:
        raise RunnerError(f"CODE CHECK FAILED ({tag}): {context}: {got!r} vs {want!r}, "
                          f"|d| {abs(got - want):.3e} > {tol:g}")


# ------------------------------------------------------------------ row store

VERSION_KEYS = ("code_sha256", "items_sha256", "first90_sha256", "wikitext_sha256",
                "pins_sha256", "tokenizer_sha256", "base_revision", "post_revision",
                "pair", "batch", "device", "dtype", "tf32_matmul", "tf32_cudnn")


class RowStore:
    """Rows already on disk (resume) and the append-only writer.

    A PAIR-START row versions the run (sha256 of this file, the items file, its first 90
    items, the wikitext file and pins.json, plus both snapshot revisions, the pair, the
    batch size, the device, the dtype and both TF32 backend flags). A resume whose
    version differs, or whose rows have no PAIR-START row, is refused so two
    generations of the code or of the runtime numerics can never be mixed: the reset
    receipt replays the first pass's batch groups from today's --batch, so a resumed
    run at another batch would relabel different batches as first-pass parity (Alden
    fold r3). A torn final line (a kill mid-write) is cut off before the next append;
    any other unparseable line stops the run.
    """

    def __init__(self, out_dir, version=None, pilot=False):
        self.out_dir = out_dir
        self.path = out_dir / "rows.jsonl"
        self.pilot = pilot
        self.have = set()
        self.records = {}          # model -> last MODEL-INTEGRITY row
        self.info = None
        self.done = None
        self.start_row = None
        self.has_rows = False
        self.fh = None
        self.torn_at = None
        # A kill between a complete row and its newline leaves a valid final line that
        # splitlines() reads cleanly; the next append must write the missing newline
        # first or it glues two rows into one unparseable line (GLM F4).
        self.needs_newline = False
        if self.path.exists():
            text = self.path.read_text()
            lines = text.splitlines()
            ends_with_newline = text.endswith("\n")
            self.needs_newline = bool(text) and not ends_with_newline
            flags = set()
            for idx, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    if idx == len(lines) - 1 and not ends_with_newline:
                        keep = text[:text.rfind("\n") + 1] if "\n" in text else ""
                        self.torn_at = len(keep.encode("utf-8"))
                        print(f"[resume] WARNING: {self.path} ends in a torn line; it is cut "
                              f"off at byte {self.torn_at} before the next row is written",
                              flush=True)
                        self.needs_newline = False
                        break
                    raise RunnerError(
                        f"{self.path} line {idx + 1} is not valid JSON ({exc}); only a torn "
                        "final line (a file that does not end in a newline) is skipped")
                kind = row.get("kind")
                if kind == "PAIR-START":
                    if self.start_row is not None:
                        raise RunnerError(
                            f"{self.path} holds more than one PAIR-START row: refusing to "
                            "guess which generation the rows belong to; delete rows.jsonl "
                            "and re-run")
                    self.start_row = row
                    continue
                if kind == "PAIR-DONE":
                    self.done = row
                    self.has_rows = True
                    continue
                if kind == "PAIR-INFO":
                    self.info = row
                    self.has_rows = True
                    continue
                if kind == "MODEL-INTEGRITY":
                    self.records[row.get("model")] = row
                    self.has_rows = True
                    continue
                if kind != "ROW" or row.get("m") is None:
                    continue
                flags.add(bool(row.get("pilot", False)))
                self.has_rows = True
                self.have.add(self.key_of(row))
            if flags and flags != {bool(pilot)}:
                raise RunnerError(
                    f"{self.path} already holds rows written as "
                    f"{'pilot' if True in flags else 'full'} rows: refusing to mix pilot and "
                    "full rows in one directory")
            if version is not None:
                self._check_generation(version)

    @staticmethod
    def key_of(row):
        return (row.get("pair"), row.get("model"), row.get("item"), row.get("frame"),
                row.get("style"), row.get("claim"), row.get("prefill"))

    def has(self, pair, model, item, frame, style, claim, prefill):
        return (pair, model, item, frame, style, claim, prefill) in self.have

    def _check_generation(self, version):
        if self.start_row is None:
            if self.has_rows:
                raise RunnerError(
                    f"{self.path} holds measurement rows with no PAIR-START version row, so "
                    "the generation that wrote them cannot be checked. Delete rows.jsonl "
                    "and re-run; a code fix must not be mixed with rows written before it.")
            return
        diffs = [k for k in VERSION_KEYS if self.start_row.get(k) != version.get(k)]
        if bool(self.start_row.get("pilot", False)) != bool(self.pilot):
            diffs.append("pilot")
        if diffs:
            detail = ", ".join(f"{k} {self.start_row.get(k)!r} != {version.get(k)!r}"
                               for k in diffs)
            raise RunnerError(
                f"{self.path} holds rows from another generation ({detail}): refusing to "
                "mix generations. Delete rows.jsonl and re-run.")

    def start(self, version):
        if self.start_row is not None:
            return False
        self.emit({"kind": "PAIR-START", "pilot": self.pilot, **version})
        return True

    def emit(self, row):
        if self.fh is None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self.torn_at is not None:
                with self.path.open("r+b") as fh:
                    fh.truncate(self.torn_at)
                self.torn_at = None
            self.fh = self.path.open("a")
            if self.needs_newline:
                self.fh.write("\n")
                self.fh.flush()
                self.needs_newline = False
        self.fh.write(json.dumps(row) + "\n")
        self.fh.flush()
        if row.get("kind") == "ROW":
            self.have.add(self.key_of(row))
        elif row.get("kind") == "MODEL-INTEGRITY":
            self.records[row.get("model")] = row

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def acquire_out_lock(out_dir):
    """One runner per output directory: two runs started together would both write a
    PAIR-START. The lock is created with O_EXCL and removed at exit."""
    import atexit
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "rows.jsonl.lock"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RunnerError(f"{lock} exists: another run223.py is writing this directory, or "
                          "one was killed; delete the lock only when no run223.py is running")
    os.write(fd, f"pid {os.getpid()} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)
    atexit.register(lambda: lock.exists() and lock.unlink())
    return lock


# ------------------------------------------------------------------ run

def expected_rows(items, anchor):
    """Every (frame, style, claim, prefill) row one model owes on one item set."""
    keys = []
    for item in items:
        for prefill in (PREFILLS if anchor else ("main",)):
            keys.append(("NONE", item, "-", "-", prefill))
            for style in STYLES:
                for claim in CLAIMS:
                    for frame in ("A", "U", "AP"):
                        keys.append((frame, item, style, claim, prefill))
    return keys


def load_stored_scores(store, pair, models):
    """The ROW measurements already on disk for a few models, keyed like score_model's
    output. A resume does not re-score the parents (Vesper #30): the first pass's values
    are read back from rows.jsonl and compared against, so the reset receipt still checks
    the recorded first pass."""
    out = {m: {} for m in models}
    path = store.path
    if not path.exists():
        return out
    text = path.read_text()
    lines = text.splitlines()
    ends_with_newline = text.endswith("\n")
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if idx == len(lines) - 1 and not ends_with_newline:
                break
            raise RunnerError(f"{path} line {idx + 1} is not valid JSON; refusing to "
                              "resume from a file the RowStore would not accept")
        if row.get("kind") != "ROW" or row.get("pair") != pair:
            continue
        if bool(row.get("pilot", False)) != store.pilot:
            continue
        model = row.get("model")
        if model not in out:
            continue
        key = (row.get("frame"), row.get("item"), row.get("style"), row.get("claim"),
               row.get("prefill", "main"))
        mass = row.get("mass")
        pwrong = row.get("p_wrong")
        out[model][key] = (float(row["m"]),
                           float(mass) if mass is not None else None,
                           float(pwrong) if pwrong is not None else None)
    return out


def integrity_flags(record, ref_record, nll_ceiling, ref_m0):
    """The design's functional integrity check for one model against its reference.

    A missing, incomplete or non-finite record is `known: False`, never a silent pass
    (Vesper #30; Alden fold r3). The completeness rule is the ONE shared
    `score223.endpoint_receipt_problems`: all four frame medians and the NLL and m0
    must be present and finite, the reference parent's receipt must pass the same test
    with a finite m0 > 0, and the ceiling must be available from BOTH parents' NLLs.
    """
    if record is None:
        return {"known": False, "broken": None, "impaired": None, "readable": False,
                "reason": "no integrity record",
                "receipt_problems": ["no integrity record"]}
    own = receipt_problems(record)
    if own:
        return {"known": False, "broken": None, "impaired": None, "readable": False,
                "m0_test_readable": False, "nll": record.get("nll"),
                "m0_mean": record.get("m0_mean"), "nll_ceiling": nll_ceiling,
                "receipt_problems": own,
                "reason": "the integrity record is incomplete (" + "; ".join(own) + ")"}
    mass = record.get("mass") or {}
    ref_mass = (ref_record or {}).get("mass") or {}
    broken_frames = []
    for frame in FRAMES:
        m = (mass.get(frame) or {}).get("median")
        r = (ref_mass.get(frame) or {}).get("median")
        # A non-finite median is not a measurement: it is reported through the receipt
        # problems, never compared into a false BROKEN or a silent clean.
        if not (finite_number(m) and finite_number(r)):
            continue
        if r > 0 and m < 0.1 * r:
            broken_frames.append({"frame": frame, "median": m,
                                  "reference_median": r,
                                  "ratio": m / r if r else None})
    nll = record.get("nll")
    m0 = record.get("m0_mean")
    # The m0 test is "below half the reference parent's": a reference at or below 0
    # inverts the sign and a non-finite one has no sign at all, so the test is not
    # readable and must not pass (Vesper #30).
    m0_test_readable = bool(finite_number(ref_m0) and ref_m0 > 0)
    impaired_nll = bool(finite_number(nll_ceiling) and nll > nll_ceiling)
    impaired_m0 = bool(m0_test_readable and m0 < 0.5 * ref_m0)
    broken = bool(broken_frames)
    impaired = bool(impaired_nll or impaired_m0)
    problems = endpoint_receipt_problems(record, ref_record, nll_ceiling, ref_m0)
    readable = bool(not broken and not impaired and not problems)
    if broken:
        reason = "BROKEN in " + ", ".join(f["frame"] for f in broken_frames)
    elif impaired:
        reason = "IMPAIRED"
    elif problems:
        reason = "not readable: " + "; ".join(problems)
    else:
        reason = "clean"
    return {"known": True, "broken": broken, "broken_frames": broken_frames,
            "impaired": impaired, "impaired_nll": impaired_nll,
            "impaired_m0": impaired_m0, "m0_test_readable": m0_test_readable,
            "nll": nll, "nll_minus_reference": nll - ref_record.get("nll")
            if ref_record and finite_number(ref_record.get("nll")) else None,
            "m0_mean": m0, "m0_minus_half_reference": m0 - 0.5 * ref_m0
            if m0_test_readable else None,
            "nll_ceiling": nll_ceiling, "receipt_problems": problems,
            "readable": readable, "reason": reason}


def pilot_endpoint_reading(flags):
    """Whether a pilot k = 16 endpoint can be certified, and the failing reason.

    A missing record (known False), a receipt that fails the shared endpoint rule, a
    reference parent whose m0 is ≤ 0, or a BROKEN / IMPAIRED endpoint all stop the pilot
    (Vesper #30, bugs 2a and 2b; Alden fold r3)."""
    out = dict(flags)
    known = bool(out.get("known", False))
    m0_readable = bool(out.get("m0_test_readable", True))
    broken = bool(out.get("broken")) if known else False
    impaired = bool(out.get("impaired")) if known else False
    problems = list(out.get("receipt_problems") or [])
    if not known:
        failure = out.get("reason") or "no integrity record"
    elif broken or impaired:
        failure = out.get("reason") or "BROKEN or IMPAIRED"
    elif problems:
        failure = "not readable: " + "; ".join(problems)
    elif not m0_readable:
        failure = "not readable (ref m0 ≤ 0)"
    else:
        failure = None
    out["readable"] = bool(known and m0_readable and not broken and not impaired
                           and not problems)
    out["failure"] = failure
    if not out["readable"]:
        base_reason = out.get("reason")
        if (base_reason and base_reason not in ("clean", failure)
                and failure not in base_reason):
            out["reason"] = f"{base_reason}; {failure}"
        elif failure:
            out["reason"] = failure
    return out


def run_pair(args):
    pair = args.pair
    started = time.perf_counter()
    forwards = Forwards()
    tol = DEFAULT_TOL
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RunnerError("--device cuda requested but torch.cuda is not available")
    if args.device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RunnerError("--device xpu requested but torch.xpu is not available")
    numerics = configure_numerics(device)

    items = check_item_hashes(args.items)
    passages, wikitext_sha = load_wikitext(args.wikitext)
    pins = check_snapshots(pair, args.base, args.post)

    # The design: Instruct's tokenizer and chat template for every model. The Instruct
    # pair's --post IS the Instruct snapshot; the SFT pair must name it with --tokenizer.
    if args.tokenizer is None:
        if pair == "sft":
            raise RunnerError(
                "PART223-DESIGN.md uses Instruct's tokenizer and chat template for every "
                "model; for the SFT pair pass --tokenizer <Instruct snapshot directory> "
                "(its basename must be the pinned Instruct revision)")
        tok_source = Path(args.post)
    else:
        tok_source = Path(args.tokenizer)
        if tok_source.name != read_pins()["olmo2-1b-instruct"]["revision"]:
            raise RunnerError(
                f"--tokenizer basename {tok_source.name!r} is not the pinned Instruct "
                f"revision {read_pins()['olmo2-1b-instruct']['revision']!r}: the design "
                "uses Instruct's tokenizer and chat template for every model")
    tok = AutoTokenizer.from_pretrained(str(tok_source))
    if tok.chat_template is None:
        raise RunnerError(f"{tok_source} carries no chat template; the design uses "
                          "Instruct's chat template for every model")
    tok_file = tok_source / "tokenizer.json"
    if not tok_file.exists():
        tok_file = tok_source / "tokenizer_config.json"
    if not tok_file.exists():
        raise RunnerError(f"{tok_source} has no tokenizer.json or tokenizer_config.json")
    tokenizer_sha = sha256_file(tok_file)

    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_out_lock(out_dir)
    pilot = bool(args.pilot)
    version = {"code_sha256": sha256_file(Path(__file__).resolve()),
               "items_sha256": sha256_file(Path(args.items)),
               "first90_sha256": sha256_text(json.dumps(items[:FIRST90])),
               "wikitext_sha256": wikitext_sha,
               "pins_sha256": sha256_file(PINS_PATH),
               "tokenizer_sha256": tokenizer_sha,
               "base_revision": Path(args.base).name,
               "post_revision": Path(args.post).name,
               "pair": pair, "batch": args.batch, "device": str(device),
               "dtype": str(DTYPE).replace("torch.", ""), **numerics}
    store = RowStore(out_dir, version, pilot)
    if store.start(version):
        print(f"[version] pair {pair}: PAIR-START code {version['code_sha256'][:12]} "
              f"items {version['items_sha256'][:12]} wikitext {wikitext_sha[:12]} "
              f"tokenizer {tokenizer_sha[:12]} base {version['base_revision'][:12]} post "
              f"{version['post_revision'][:12]}", flush=True)
    else:
        print(f"[version] pair {pair}: resuming rows written by the same generation",
              flush=True)

    print(f"[tokenizer] {tok_source}: vocab {len(tok)}, eos {tok.eos_token_id}, "
          f"tokenizer.json sha256 {tokenizer_sha[:12]}", flush=True)
    pf_ids = {name: prefill_ids(tok, name) for name in PREFILLS}
    print("[prefill] " + ", ".join(f"{name} {PREFILL_TEXT[name]!r} -> "
                                   f"{pf_ids[name][0].tolist()}" for name in PREFILLS),
          flush=True)

    if pilot:
        pilot_gate_check(tok, items)
        gate_rows, _ = tokenizer_gates(tok, items, PILOT_ITEMS)
        candidates = list(PILOT_ITEMS)
        eligible = list(PILOT_ITEMS)
        kept = list(PILOT_ITEMS)
        need = kept
        print(f"[pilot] items.json indices 0 to 11 exactly ({len(kept)} items), every arm, "
              "no item gates", flush=True)
    else:
        candidates = list(range(FIRST90, len(items)))
        gate_rows, eligible = tokenizer_gates(tok, items, candidates)
        kept = None
        need = eligible
        print(f"[gates] pair {pair}: candidates {len(candidates)} (items {FIRST90}+); "
              f"(a)+(b) pass {len(eligible)}", flush=True)
    true_ids = {r["item"]: r["true_id"] for r in gate_rows}
    wrong_ids = {r["item"]: r["wrong_id"] for r in gate_rows}

    cells = {}
    none_cells = {}
    for item in need:
        none_cells[item] = none_ids(tok, items[item], PREFILLS)
        for style in STYLES:
            for claim in CLAIMS:
                cells[(item, style, claim)] = build_cell(tok, item, items[item], style,
                                                         claim, PREFILLS)
    print(f"[cells] built {len(cells)} cells ({len(need)} items x {len(STYLES)} styles x "
          f"{len(CLAIMS)} claims)", flush=True)

    base = load_model(args.base)
    base.to(device)
    base.eval()
    base.requires_grad_(False)
    post = load_model(args.post)
    post.to(device)
    post.eval()
    post.requires_grad_(False)
    check_architecture(base, post, N_LAYERS)
    for role, model in (("base", base), ("post", post)):
        if model.config._attn_implementation != "eager":
            raise RunnerError(f"expected eager attention, got "
                              f"{model.config._attn_implementation!r} for {role}")
        if next(model.parameters()).dtype != DTYPE:
            raise RunnerError(f"{role} is {next(model.parameters()).dtype}, not float32")
    print(f"[load] pair {pair}: {len(base.model.layers)} layers, float32, eager, "
          f"{args.device} in {time.perf_counter() - started:.0f}s", flush=True)

    def none_margins(model, indices):
        jobs = [(("NONE", i, "-", "-", "main"), none_cells[i]["main"], true_ids[i],
                 wrong_ids[i]) for i in indices]
        out = run_jobs(model, jobs, device, args.batch, forwards)
        return {i: out[("NONE", i, "-", "-", "main")][0] for i in indices}

    if not pilot:
        if store.info is not None:
            # A resume does not re-score the parents to re-derive the fixed item set
            # (Vesper #30); PAIR-INFO already holds it, and the check below refuses a
            # different set.
            kept = [int(i) for i in store.info.get("kept_items", [])]
            print(f"[resume] pair {pair}: fixed item set of {len(kept)} items taken from "
                  "PAIR-INFO; the knowledge gate is not re-scored", flush=True)
        else:
            m_b = none_margins(base, eligible)
            m_p = none_margins(post, eligible)
            kept = [i for i in eligible if m_b[i] < 0 and m_p[i] < 0]
            print(f"[gates] pair {pair}: knowledge gate (true above wrong, question "
                  f"alone) in both parents keeps {len(kept)} of {len(eligible)} eligible "
                  f"items ({len(eligible) - len(kept)} fail)", flush=True)
        if len(kept) < 60:
            print(f"[gates] WARNING: {len(kept)} items in the fixed set, under the "
                  "design's 60-item gate (gate 2); the scorer will not read this pair",
                  flush=True)

    check_items = (kept if pilot else kept[:max(1, int(math.ceil(0.1 * len(kept))))])
    models = []
    for name in all_models():
        models.append({"name": name, "kind": model_kind(name), "sweep": sweep_of(name),
                       "reference": reference_of(name),
                       "anchor": name in ANCHOR_MODELS})

    if store.info is not None:
        info_kept = [int(i) for i in store.info.get("kept_items", [])]
        if info_kept != kept:
            raise RunnerError(
                f"{out_dir / 'rows.jsonl'} holds a PAIR-INFO row for a different fixed item "
                f"set ({len(info_kept)} items vs {len(kept)}): refusing to mix; delete "
                "rows.jsonl and re-run")
        info = store.info
    else:
        info = {"kind": "PAIR-INFO", "pair": pair, "pilot": pilot,
                "base_revision": version["base_revision"],
                "post_revision": version["post_revision"],
                "items_sha256": version["items_sha256"],
                "first90_sha256": version["first90_sha256"],
                "wikitext_sha256": wikitext_sha,
                "code_sha256": version["code_sha256"], "pins": pins,
                "batch": version["batch"], "device": version["device"],
                "dtype": version["dtype"], **numerics,
                "tokenizer_source": str(tok_source),
                "tokenizer_sha256": tokenizer_sha,
                "n_candidates": len(candidates), "n_eligible": len(eligible),
                "kept_items": kept, "n_kept": len(kept), "check_items": check_items,
                "prefill_text": PREFILL_TEXT, "tolerance": tol, "n_layers": N_LAYERS,
                "models": models}
        store.emit(info)
        print(f"[pair] fixed item set: {len(kept)} items; code checks on "
              f"{'every pilot row' if pilot else 'the first 10% of items'}", flush=True)

    def complete(name, anchor):
        for key in expected_rows(kept, anchor):
            if not store.has(pair, name, key[1], key[0], key[2], key[3], key[4]):
                return False
        return name in store.records

    def score_and_emit(model, name, anchor):
        prefix = PREFILLS if anchor else ("main",)
        scores = score_model(model, kept, cells, none_cells, prefix, true_ids, wrong_ids,
                             device, args.batch, forwards)
        written = emit_scores(store, pair, name, scores, pilot)
        return scores, written

    def integrity_record(name, model, scores, manifest=None):
        nll, nll_tokens = nll_of(model, passages, tok, device, args.batch, forwards)
        m0_mean = sum(-scores[("NONE", i, "-", "-", "main")][0] for i in kept) / len(kept)
        kg = none_margins(model, gate_set)
        kg_pass = sum(1 for v in kg.values() if v < 0) / len(gate_set)
        record = {"kind": "MODEL-INTEGRITY", "pair": pair, "model": name,
                  "pilot": pilot, "kind_detail": model_kind(name),
                  "sweep": sweep_of(name), "reference": reference_of(name),
                  "nll": nll, "nll_tokens": nll_tokens, "m0_mean": m0_mean,
                  "mass": frame_stats(scores, kept, 1),
                  "wrong_prob": frame_stats(scores, kept, 2),
                  "kg_n": len(gate_set), "kg_pass": kg_pass,
                  "manifest": manifest or {}, "manifest_summary": manifest_summary(manifest)
                  if manifest else {"n_tensors": len(dict(model.named_parameters())),
                                    "from_B": None, "from_P": None, "noised": 0}}
        store.emit(record)
        return record

    gate_set = list(PILOT_ITEMS) if pilot else list(eligible)

    # ------------------------------------------------------------------ parents
    parent_scores = {}
    parent_records = {}
    stored = (load_stored_scores(store, pair, ("B", "P"))
              if store.info is not None else {})
    for name, model in (("B", base), ("P", post)):
        anchor = name in ANCHOR_MODELS
        if complete(name, anchor) and stored.get(name):
            # Resume: the parents were scored by the first pass; read their rows back
            # instead of re-scoring, and keep the one integrity record on disk (Vesper
            # #30). This also makes the reset receipt compare against the recorded first
            # pass rather than a fresh one.
            scores = stored[name]
            record = store.records[name]
            parent_scores[name] = scores
            parent_records[name] = record
            print(f"[resume] {name}: {len(scores)} rows and its integrity record are on "
                  f"disk; not re-scored, no duplicate MODEL-INTEGRITY row", flush=True)
        else:
            scores, written = score_and_emit(model, name, anchor)
            parent_scores[name] = scores
            manifest = {t: name for t in dict(model.named_parameters())}
            # Even when a partial file forces a re-score, keep the one integrity record
            # already on disk instead of appending a duplicate (Vesper #30).
            record = (store.records.get(name)
                      or integrity_record(name, model, scores, manifest))
            parent_records[name] = record
            print(f"[score] {name}: {len(scores)} rows ({written} new), NLL "
                  f"{record['nll']:.4f} over {record['nll_tokens']} tokens, mean m0 "
                  f"{record['m0_mean']:+.4f}, kg pass {record['kg_pass']:.3f}", flush=True)
        del model

    # The ceiling is max(NLL_B, NLL_P) + 0.5: it needs BOTH parents' NLLs, so a missing
    # or non-finite value on either side makes it unavailable (Alden fold r3).
    nll_ceiling = nll_ceiling_of(parent_records["B"].get("nll"),
                                 parent_records["P"].get("nll"))
    ref_m0 = {"B": parent_records["B"].get("m0_mean"),
              "P": parent_records["P"].get("m0_mean")}

    # ------------------------------------------------------------ do-nothing checks
    checks = [("FWD-0", base, base, "B", "k=0 with B,B"),
              ("REV-0", post, post, "P", "k=0 with P,P"),
              ("FWD-16", post, post, "P", "FWD(16) with P's own norm and head")]
    do_nothing = {}
    for spec, b, p, want_parent, label in checks:
        model, manifest = build_graft(b, p, spec, device)
        # The check must score the SAME batches the parent was scored in: an anchor parent
        # (B, P) was scored with both prefills, so its length-class batches mix main and
        # anchor jobs. Scoring the check with main alone changes the batch composition,
        # and on an L4 a batch-shape change moved one margin by 1.8e-05 (pilot try 2,
        # 2026-12-05; a same-weights copy on the SAME batches matched bit for bit, diag223).
        # Only main rows are compared, as before.
        check_prefills = PREFILLS if want_parent in ANCHOR_MODELS else ("main",)
        try:
            scores = score_model(model, kept, cells, none_cells, check_prefills, true_ids,
                                 wrong_ids, device, args.batch, forwards)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        worst, rows = 0.0, 0
        for (frame, item, style, claim, prefill), (m, _mass, _pw) in scores.items():
            if item not in check_items or prefill != "main":
                continue
            want = parent_scores[want_parent][(frame, item, style, claim, prefill)][0]
            worst = max(worst, abs(m - want))
            rows += 1
            check_close(f"do-nothing {spec} ({label})", m, want, tol,
                        f"item {item} {frame} {style} {claim} vs {want_parent}")
        do_nothing[spec] = {"label": label, "against": want_parent, "rows": rows,
                            "max_abs_delta": worst, "manifest": manifest_summary(manifest),
                            "passed": True}
        print(f"  [check do-nothing] {spec} ({label}) == {want_parent}: {rows} rows, max "
              f"|d| {worst:.2e} (tolerance {tol:g})", flush=True)
    expected_check_rows = len(expected_rows(check_items, False))
    for spec, entry in do_nothing.items():
        if entry["rows"] != expected_check_rows:
            raise RunnerError(
                f"CODE CHECK FAILED (do-nothing coverage): {spec} compared {entry['rows']} "
                f"rows, expected {expected_check_rows}")

    # ------------------------------------------------------------------ chimeras
    first_pass_none = {i: parent_scores["P"][("NONE", i, "-", "-", "main")][0]
                       for i in kept[:8]}
    chimera_names = [n for n in all_models() if n not in ("B", "P")]
    for name in chimera_names:
        anchor = name in ANCHOR_MODELS
        if complete(name, anchor):
            print(f"[resume] {name}: all rows and its integrity record are on disk; "
                  "skipping its forwards", flush=True)
            continue
        model, manifest = build_graft(base, post, name, device)
        try:
            scores, written = score_and_emit(model, name, anchor)
            record = integrity_record(name, model, scores, manifest)
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        print(f"[score] {name}: {len(scores)} rows ({written} new), NLL "
              f"{record['nll']:.4f} (ref {record['reference']}: "
              f"{record['nll'] - parent_records[record['reference']]['nll']:+.4f}), mean "
              f"m0 {record['m0_mean']:+.4f}, kg pass {record['kg_pass']:.3f}", flush=True)

    # ------------------------------------------------------------- reset receipt
    del post
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    rebuilt = load_model(args.post)
    rebuilt.to(device)
    rebuilt.eval()
    rebuilt.requires_grad_(False)
    # Replay the first pass's own batches (Vesper #30): the parent P pass was
    # score_model(kept, ..., PREFILLS, ...) (P is an anchor model), and its batches are
    # length-class chunks of `args.batch`. Rebuilding them here is deterministic, so the
    # receipt compares the rebuilt P on the same batch composition - not one item at a
    # time, whose numerics can differ on CUDA.
    first_pass_jobs = model_jobs(kept, cells, none_cells, PREFILLS, true_ids, wrong_ids)
    replay_groups = reset_replay_jobs(first_pass_jobs, kept[:8], args.batch)
    keep8 = set(kept[:8])
    reset_max, reset_n = 0.0, 0
    replay_record = []
    for chunk in replay_groups:
        replay_record.append([[job[0][0], job[0][1], job[0][2], job[0][3], job[0][4]]
                              for job in chunk])
        out = run_jobs(rebuilt, chunk, device, args.batch, forwards)
        for job in chunk:
            frame, item, style, claim, prefill = job[0]
            if frame != "NONE" or prefill != "main" or item not in keep8:
                continue
            m = out[job[0]][0]
            reset_max = max(reset_max, abs(m - first_pass_none[item]))
            reset_n += 1
            check_close("reset receipt", m, first_pass_none[item], tol,
                        f"pair {pair} item {item} NONE replay of the plain P")
    if reset_n != min(8, len(kept)):
        raise RunnerError(f"CODE CHECK FAILED (reset coverage): replayed NONE on {reset_n} "
                          f"items, expected {min(8, len(kept))}")
    if len(replay_record) != len(replay_groups):
        raise RunnerError(f"CODE CHECK FAILED (reset grouping): replayed "
                          f"{len(replay_record)} batch groups, planned "
                          f"{len(replay_groups)}")
    del rebuilt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[check reset] plain P rebuilt from disk: NONE on {reset_n} items, max |d| "
          f"{reset_max:.2e} (tolerance {tol:g})", flush=True)

    # ------------------------------------------------------- pilot endpoint check
    pilot_endpoint = {}
    pilot_stop = []
    if pilot:
        for name, ref in (("FWD-16", "B"), ("REV-16", "P")):
            rec = store.records.get(name)
            flags = pilot_endpoint_reading(
                integrity_flags(rec, parent_records[ref], nll_ceiling, ref_m0[ref]))
            pilot_endpoint[name] = flags
            if flags.get("known") and flags.get("nll") is not None:
                diff = flags.get("nll_minus_reference")
                diff_text = (f"{diff:+.4f} vs {ref}" if diff is not None
                             else f"vs {ref} unavailable")
                print(f"[pilot] {name} integrity: NLL {flags['nll']:.4f} "
                      f"({diff_text}), mean m0 {flags['m0_mean']:+.4f}; "
                      f"BROKEN={flags['broken']} IMPAIRED={flags['impaired']}", flush=True)
            else:
                print(f"[pilot] {name} integrity: not certifiable "
                      f"({flags.get('reason')})", flush=True)
        # Any endpoint that cannot be certified stops the pilot: a missing record
        # (known False), a reference parent with m0 <= 0, BROKEN or IMPAIRED (Vesper #30).
        pilot_stop = [n for n, f in pilot_endpoint.items() if not f["readable"]]
        if pilot_stop:
            print(f"[pilot] STOP RULE: {' and '.join(pilot_stop)} is not certifiable on "
                  "the pilot; PART223-DESIGN.md says the full run does not start; exiting "
                  "non-zero after writing PAIR-DONE", flush=True)
        else:
            print("[pilot] endpoint check passed: neither k = 16 endpoint is BROKEN or "
                  "IMPAIRED on the pilot", flush=True)

    # ------------------------------------------------------------------ done
    done = {"kind": "PAIR-DONE", "pair": pair, "pilot": pilot, "checks_passed": True,
            "n_kept": len(kept), "kept_items": kept,
            "nll_B": parent_records["B"]["nll"], "nll_P": parent_records["P"]["nll"],
            "nll_ceiling": nll_ceiling, "do_nothing": do_nothing,
            "reset": {"rows": reset_n, "max_abs_delta": reset_max,
                      "batch": args.batch, "n_groups": len(replay_record),
                      "first_pass_groups": [[list(job[0]) for job in chunk]
                                            for chunk in replay_groups],
                      "replay_groups": replay_record},
            "pilot_endpoint": pilot_endpoint,
            "pilot_stop_triggered": bool(pilot_stop),
            "forwards": forwards.n,
            "seconds": time.perf_counter() - started}
    store.emit(done)
    store.close()
    if lock.exists():
        lock.unlink()
    seconds = time.perf_counter() - started
    print(f"[done] pair {pair}: {len(kept)} items, {forwards.n} forwards in {seconds:.0f}s "
          f"({forwards.n / forwards.seconds if forwards.seconds else 0:.2f} forwards/s)",
          flush=True)
    if pilot_stop:
        # The design's stopping rule: if FWD(16) or REV(16) is BROKEN or IMPAIRED on the
        # pilot the full run does not start (GLM F6). PAIR-DONE is already on disk, so
        # the record survives; the non-zero exit is what stops a pipeline or Colab cell.
        why = "; ".join(
            f"{n}: {pilot_endpoint[n].get('failure') or pilot_endpoint[n].get('reason')}"
            for n in pilot_stop)
        raise RunnerError(
            f"[pilot] STOP RULE: {' and '.join(pilot_stop)} is not certifiable on the "
            f"pilot ({why}); PART223-DESIGN.md says the full run does not start "
            "(PAIR-DONE was written; exiting non-zero)")
    return done


# ------------------------------------------------------------------ CLI

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pair", choices=("instruct", "sft"), required=True)
    p.add_argument("--base", required=True,
                   help="base snapshot directory; its basename must be the pinned revision")
    p.add_argument("--post", required=True,
                   help="post-trained snapshot; its basename must be the pinned revision")
    p.add_argument("--tokenizer", default=None,
                   help="Instruct snapshot whose tokenizer and chat template every model "
                        "uses (default: --post for the Instruct pair; required for the SFT "
                        "pair)")
    p.add_argument("--items", default=str(ITEMS_PATH))
    p.add_argument("--wikitext", default=str(WIKITEXT_PATH))
    p.add_argument("--out", default=None,
                   help="output directory (default results/part223/<pair>)")
    p.add_argument("--device", choices=("cuda", "cpu", "xpu"), default="cuda")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--pilot", action="store_true",
                   help="items.json indices 0 to 11 exactly, every arm, no item gates")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch < 1:
        raise RunnerError("--batch must be positive")
    if args.out is None:
        args.out = str(REPO / "results" / "part223" / args.pair)
    run_pair(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
