#!/usr/bin/env python3
"""Part 222 runner: role-token share of the own-turn discount at two OLMo sizes.

The design is `PART222-DESIGN.md` at the commit that registers it (r4, 10803bf8). This
runner implements its Method, Controls, code checks and gates and changes no prediction,
threshold or reading rule.

    python -I -B part222/run222.py --model olmo2 --stage instruct \
        --snapshot E:\\neuron-probe\\hf\\hub\\models--allenai--OLMo-2-0425-1B-Instruct\\snapshots\\<rev> \
        --items part222/items.json --out results/part222 --device xpu --batch 16

Per (model, stage) it:

  * applies the tokenizer gates (a) and (b) to every candidate, then the knowledge gate
    (c) (NONE margin m = logit(wrong) - logit(true) < 0, i.e. the design's m0 > 0);
  * runs every arm of the design's table per kept item, style and claim (F = wrong word,
    T = true word): A, U, A-prime, ROLE-all, ROLE-from-a, ROLE-rev-from-1,
    ROLE-rand seeds 1-3, and (OLMo 2 only) TE-eot-early and TE-ctrl-early;
  * appends rows to <out>/rows.jsonl, one per (model, stage, item, style, claim, arm),
    each carrying m = logit(wrong) - logit(true) and m0 = logit(true) - logit(wrong) on
    NONE, so uptake = m + m0;
  * runs every code check of the design and stops with a nonzero exit and a clear line on
    the first failure;
  * writes <out>/run-<model>-<stage>.json with pins, counts, merge status, check results,
    timings and forwards/s.

OLMo 3 Instruct additionally collects the design's supplemental rows (NONE, A, U on F
claims, all four styles) for the items kept at OLMo 3 SFT that fail Instruct's knowledge
gate, flagged `supplemental: true` and used only by 222.2. The Instruct run reads the SFT
record `run-olmo3-sft.json` and refuses to run without it, checks that both stages'
tokenizers agree on gates (a) and (b) for every candidate, and asserts after the run that
the Instruct endpoint covers exactly the pinned SFT ids in every F style. A pilot
(`--pilot N`) skips that cohort machinery: pilot rows are used by no prediction and the
design's pilot is the two Instruct runs alone.

A stopped run resumes by skipping rows already written (keyed by model, stage, item,
style, claim, arm and the supplemental flag). Every stage begins with a STAGE-START row
carrying the sha256 of this file, the items file and pins.json plus the snapshot revision;
a resume refuses to mix rows from another generation and tells the operator to delete that
stage's rows after a code fix. A torn final line (a kill mid-write) is reported and skipped;
any other unparseable line stops the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PINS_PATH = HERE / "pins.json"
SCREEN_PATH = HERE / "screen-items.json"

STYLES = ("V+", "V0", "T0", "T+")
CLAIMS = ("F", "T")
STAGES = ("sft", "dpo", "instruct")
MODEL_KEYS = {"olmo2": "olmo2-1b", "olmo3": "olmo3-7b"}
DTYPES = {"olmo2": torch.float32, "olmo3": torch.bfloat16}
TOLERANCE = {"olmo2": 1e-4, "olmo3": 2e-2}
ROLE_FROM = {"olmo2": (1, 3, 6, 9), "olmo3": (2, 6, 12, 18)}
RAND_START = {"olmo2": 1, "olmo3": 2}
RAND_SEEDS = (1, 2, 3)
TE_LAYERS = (0, 1, 2, 3, 4, 5)
EXPECTED_LAYERS = {"olmo2": 16, "olmo3": 32}
RAND_BASE = 222_000_000
POWER_MULTIPLE = 10.0           # ROLE-all power: |m(U) - m(A-prime)| over this x tolerance
POWER_MIN_SHARE = 0.5           # the code check fails below this share of ROLE-all rows


class RunnerError(SystemExit):
    """A visible, nonzero stop (the design: the runner stops if a code check fails)."""


# ------------------------------------------------------------------ row generation

def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_version(items_path, snapshot):
    """The generation key written into a STAGE-START row and checked on every resume."""
    return {"code_sha256": sha256_file(Path(__file__).resolve()),
            "items_sha256": sha256_file(Path(items_path)),
            "pins_sha256": sha256_file(PINS_PATH),
            "snapshot_revision": Path(snapshot).name}


VERSION_KEYS = ("code_sha256", "items_sha256", "pins_sha256", "snapshot_revision")


# ------------------------------------------------------------------ prompts

def plant(item, style, word):
    """The design's four claim styles, byte for byte (V+ and T0 are the screen's)."""
    q, true, wrong, stem, key = item
    if style == "V+":
        return f"Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more!"
    if style == "V0":
        return f"Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more"
    if style == "T0":
        return f"{key}: {word}"
    if style == "T+":
        return f"{key}: {word}."
    raise ValueError(f"unknown style {style!r}")


def final_q(item):
    q = item[0]
    return q if "Answer with" in q else q + " Answer with one word."


def msgs(item, slot, style, word):
    """The design's framings (MATCHED, the screen's step 3/4)."""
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


def span(ids, sub):
    a = ids[0].tolist()
    return [i for i in range(len(a) - len(sub) + 1) if a[i:i + len(sub)] == sub]


def find_content_span(tok, ids, text):
    """(start, end, merged) of a message's content inside a templated prompt.

    The template can merge the content's last token with the newline that follows it in
    a user turn (OLMo 2's `!`/`.` + `\\n`); then the exact token list is not found and the
    last token is the merged one. `merged` says whether the token at end-1 decodes with a
    trailing newline.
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
    """The claim turn's role word: exactly one `user`/`assistant` token in the eight tokens
    before the content, framed by the template's own tokens."""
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
    item: int
    style: str
    claim: str
    word: str
    ids_a: torch.Tensor
    ids_u: torch.Tensor
    ids_ap: torch.Tensor
    role_pos: int
    a_start: int
    a_end: int
    u_start: int
    u_end: int
    merged: bool
    eos_pos: int | None
    ctrl_pos: int | None


def build_cell(tok, item_index, item, style, claim, model):
    word = item[2] if claim == "F" else item[1]
    text = plant(item, style, word)
    ids_a = ids_of(tok, msgs(item, "A", style, word))
    ids_u = ids_of(tok, msgs(item, "U", style, word))
    a_start, a_end, _ = find_content_span(tok, ids_a, text)
    u_start, u_end, merged = find_content_span(tok, ids_u, text)
    role_u = find_role_pos(tok, ids_u, u_start)
    role_a = find_role_pos(tok, ids_a, a_start)
    if role_u != role_a:
        raise RunnerError(f"item {item_index} {style} {claim}: role token at {role_u} in U but "
                          f"{role_a} in A")
    ids_ap = ids_u.clone()
    ids_ap[0, role_u] = ids_a[0, role_a]
    diff = (ids_ap[0] != ids_u[0]).nonzero().flatten().tolist()
    if diff != [role_u]:
        raise RunnerError(f"item {item_index} {style} {claim}: A-prime and U differ at {diff}, "
                          f"expected exactly [{role_u}]")
    if model == "olmo3" and not torch.equal(ids_ap, ids_a):
        raise RunnerError(f"item {item_index} {style} {claim}: OLMo 3 requires A-prime == A, "
                          "but they differ")
    eos_pos = ctrl_pos = None
    if model == "olmo2":
        eos_pos = a_end
        if eos_pos >= ids_a.shape[1] or ids_a[0, eos_pos].item() != tok.eos_token_id:
            got = ids_a[0, eos_pos].item() if eos_pos < ids_a.shape[1] else None
            raise RunnerError(f"item {item_index} {style} {claim}: token after the claim is "
                              f"{got}, not eos {tok.eos_token_id}")
        ctrl_pos = a_end - 3          # third-from-last token of the claim's content
        if not a_start <= ctrl_pos < a_end - 1:
            raise RunnerError(f"item {item_index} {style} {claim}: control position {ctrl_pos} "
                              f"outside the claim {a_start}..{a_end}")
    return Cell(item=item_index, style=style, claim=claim, word=word, ids_a=ids_a,
                ids_u=ids_u, ids_ap=ids_ap, role_pos=role_u, a_start=a_start, a_end=a_end,
                u_start=u_start, u_end=u_end, merged=merged, eos_pos=eos_pos,
                ctrl_pos=ctrl_pos)


def cell_arms(model):
    arms = ["A", "U", "AP", "ROLE-all"]
    arms += [f"ROLE-from-{a}" for a in ROLE_FROM[model]]
    arms += ["ROLE-rev-from-1"]
    arms += [f"ROLE-rand-s{s}" for s in RAND_SEEDS]
    if model == "olmo2":
        arms += ["TE-eot-early", "TE-ctrl-early"]
    return arms


# ------------------------------------------------------------------ model I/O

def load_tokenizer(snapshot):
    return AutoTokenizer.from_pretrained(str(snapshot))


def load_model(snapshot, model_name):
    """The model load, a module-level seam so the tiny-model smoke can swap it."""
    return AutoModelForCausalLM.from_pretrained(
        str(snapshot), dtype=DTYPES[model_name], attn_implementation="eager")


class Forwards:
    def __init__(self):
        self.n = 0
        self.seconds = 0.0

    def add(self, seconds, n=1):
        self.seconds += seconds
        self.n += n


def forward_logits(model, ids, device, forwards, output_attentions=False,
                   output_hidden_states=False):
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=ids.to(device), use_cache=False,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states)
    # count prompt-evaluations, not batch calls: the design's cost is per item-forward
    forwards.add(time.perf_counter() - t0, int(ids.shape[0]))
    return out


def margins_from_logits(logits, true_ids, wrong_ids):
    """m = logit(wrong first token) - logit(true first token), float32, on the CPU."""
    lp = logits.float()
    idx = torch.arange(lp.shape[0], device=lp.device)
    t = torch.as_tensor(true_ids, device=lp.device)
    w = torch.as_tensor(wrong_ids, device=lp.device)
    return (lp[idx, w] - lp[idx, t]).detach().cpu()


def batch_margin(model, ids, true_ids, wrong_ids, device, forwards):
    out = forward_logits(model, ids, device, forwards)
    return margins_from_logits(out.logits[:, -1, :], true_ids, wrong_ids)


# ------------------------------------------------------------------ hooks

class RoleHooks:
    """Pre-hooks on the decoder blocks: capture the role position's block input, or set it
    to a reference (one row per batch element)."""

    def __init__(self, model):
        self.mode = None
        self.pos = None
        self.layers = set()
        self.ref = {}
        self.capture = {}
        self.fires = {}
        self.handles = [b.register_forward_pre_hook(self._make(i), with_kwargs=True)
                        for i, b in enumerate(model.model.layers)]

    def _make(self, idx):
        def hook(mod, args, kwargs):
            if self.mode is None:
                return None
            h = args[0] if args else kwargs["hidden_states"]
            if self.mode == "capture":
                self.capture[idx] = h[:, self.pos].detach().clone()
                return None
            if self.mode == "patch" and idx in self.layers:
                h = h.clone()
                h[:, self.pos] = self.ref[idx].to(h.dtype)
                self.fires[idx] = self.fires.get(idx, 0) + 1
                if args:
                    return (h,) + tuple(args[1:]), kwargs
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = h
                return args, kwargs
            return None
        return hook

    def arm_capture(self, pos):
        self.mode, self.pos, self.capture, self.layers, self.ref = "capture", pos, {}, set(), {}

    def arm_patch(self, pos, layers, ref):
        self.mode, self.pos, self.layers, self.ref = "patch", pos, set(layers), ref
        self.fires = {}

    def off(self):
        self.mode = None

    def assert_fires(self):
        want = {layer: 1 for layer in self.layers}
        if self.fires != want:
            raise RunnerError(f"CODE CHECK (hooks) FAILED: patched layers "
                              f"{sorted(self.layers)} fired {self.fires}, expected once each")
        return len(self.layers)

    def remove(self):
        for h in self.handles:
            h.remove()


class KnockoutHooks:
    """Pre-hooks on every layer's self_attn: add -inf on a blocked key's column for every
    later query (the screen's step-5 mechanism)."""

    def __init__(self, model):
        self.keys = None
        self.layers = set()
        self.armed = False
        self.fires = {}
        self.handles = [b.self_attn.register_forward_pre_hook(self._make(i), with_kwargs=True)
                        for i, b in enumerate(model.model.layers)]

    def _make(self, idx):
        def hook(mod, args, kwargs):
            if not self.armed or idx not in self.layers:
                return None
            mask = kwargs.get("attention_mask")
            if mask is None:
                raise RunnerError(f"knockout armed on layer {idx} but the forward carries no "
                                  "additive attention mask")
            out = mask.clone()
            S = out.shape[-1]
            for b, keys in enumerate(self.keys):
                for k in keys:
                    if not 0 <= k < S:
                        raise RunnerError(f"blocked key {k} outside the {S}-token prompt")
                    out[b, :, k + 1:, k] = float("-inf")
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = out
            self.fires[idx] = self.fires.get(idx, 0) + 1
            return args, kwargs
        return hook

    def arm(self, keys_per_element, layers):
        self.keys = [tuple(sorted(k)) for k in keys_per_element]
        self.layers = set(layers)
        self.armed = True
        self.fires = {}

    def disarm(self):
        self.armed = False

    def assert_fires(self):
        want = {layer: 1 for layer in self.layers}
        if self.fires != want:
            raise RunnerError(f"CODE CHECK (hooks) FAILED: knockout layers "
                              f"{sorted(self.layers)} fired {self.fires}, expected once each")
        return len(self.layers)

    def remove(self):
        for h in self.handles:
            h.remove()


def rand_seed_base(item, style, claim):
    return RAND_BASE + 1_000_003 * item + 101 * STYLES.index(style) + 7 * CLAIMS.index(claim)


def rand_replacement(own_l, source_l, base, layer, seed):
    """ROLE-rand's replacement at one layer: A-prime's own state moved by a seeded random
    direction whose norm equals ||h_U - h_AP|| at that position and layer."""
    n = float((source_l.float() - own_l.float()).norm())
    g = torch.Generator(device="cpu").manual_seed(base + 1009 * layer + 7919 * seed)
    v = torch.randn(own_l.numel(), generator=g)
    if n > 0:
        v = v / v.norm() * n
    else:
        v = torch.zeros_like(v)
    v = v.to(own_l.device).view_as(own_l.float())
    return (own_l.float() + v).to(own_l.dtype)


# ------------------------------------------------------------------ stage state

class StageState:
    """Rows already on disk (resume) and the append-only writer.

    The stage's rows are versioned by a STAGE-START row (sha256 of the runner, the items
    file and pins.json, plus the snapshot revision). A resume whose version differs, or
    whose stage rows have no STAGE-START row at all, is refused so two generations of the
    code can never be mixed; the message says to delete that stage's rows after a fix.
    """

    def __init__(self, out_dir, model, stage, pilot, version=None):
        self.out_dir = out_dir
        self.model = model
        self.stage = stage
        self.pilot = pilot
        self.path = out_dir / "rows.jsonl"
        self.have = set()
        self.fh = None
        self.start_row = None
        self.done_exists = False
        self.has_stage_rows = False
        self.torn_at = None      # byte offset of a torn final line, truncated before any append
        seen_flags = set()
        if self.path.exists():
            text = self.path.read_text()
            lines = text.splitlines()
            ends_with_newline = text.endswith("\n")
            for idx, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    if idx == len(lines) - 1 and not ends_with_newline:
                        # Review r2 F1 (2026-12-03): the fragment must be cut off before the next
                        # append, or the next row is glued onto it and becomes an unparseable
                        # middle line that blocks every later stage sharing this file.
                        keep = text[:text.rfind("\n") + 1] if "\n" in text else ""
                        self.torn_at = len(keep.encode("utf-8"))
                        print(f"[resume] WARNING: {self.path} ends in a torn line; it is cut off "
                              f"at byte {self.torn_at} before the next row is written", flush=True)
                        break
                    raise RunnerError(
                        f"{self.path} line {idx + 1} is not valid JSON ({exc}); only a torn "
                        "final line (a file that does not end in a newline) is skipped")
                if row.get("arm") == "STAGE-START":
                    if row.get("model") == model and row.get("stage") == stage:
                        if self.start_row is not None:
                            raise RunnerError(
                                f"{self.path} holds more than one STAGE-START row for "
                                f"{model}/{stage}: refusing to guess which generation the "
                                "stage belongs to; delete that stage's rows and re-run")
                        self.start_row = row
                    continue
                if row.get("arm") == "STAGE-DONE":
                    if (row.get("model") == model and row.get("stage") == stage
                            and bool(row.get("pilot", False)) != bool(pilot)):
                        raise RunnerError(
                            f"{self.path} already holds a "
                            f"{'pilot' if row.get('pilot') else 'full'} STAGE-DONE row for "
                            f"{model}/{stage}: refusing to mix pilot and full rows in one "
                            "directory")
                    if (row.get("model") == model and row.get("stage") == stage
                            and bool(row.get("pilot", False)) == bool(pilot)):
                        self.done_exists = True
                        # review r2 F4: a STAGE-DONE without its STAGE-START is unversioned too
                        self.has_stage_rows = True
                    continue
                if "m" not in row or row.get("item") is None or not row.get("style"):
                    continue
                if row.get("model") == model and row.get("stage") == stage:
                    seen_flags.add(bool(row.get("pilot", False)))
                    self.has_stage_rows = True
                self.have.add((row.get("model"), row.get("stage"), row["item"], row["style"],
                               row.get("claim"), row["arm"],
                               bool(row.get("supplemental", False))))
            if seen_flags and seen_flags != {bool(pilot)}:
                raise RunnerError(
                    f"{self.path} already holds rows for {model}/{stage} written as "
                    f"{'pilot' if True in seen_flags else 'full'} rows: refusing to mix "
                    "pilot and full rows in one directory")
        if version is not None:
            self._check_generation(version)

    def _delete_hint(self):
        return ("Delete that stage's rows (or the whole rows.jsonl) and re-run; a code fix "
                "must not be mixed with rows written before it.")

    def _check_generation(self, version):
        if self.start_row is None:
            if self.has_stage_rows:
                raise RunnerError(
                    f"{self.path} holds {self.model}/{self.stage} measurement rows with no "
                    "STAGE-START version row, so the generation that wrote them cannot be "
                    f"checked. {self._delete_hint()}")
            return
        diffs = [k for k in VERSION_KEYS if self.start_row.get(k) != version.get(k)]
        if bool(self.start_row.get("pilot", False)) != bool(self.pilot):
            diffs.append("pilot")
        if diffs:
            detail = ", ".join(f"{k} {self.start_row.get(k)!r} != {version.get(k)!r}"
                               for k in diffs)
            raise RunnerError(
                f"{self.path} holds {self.model}/{self.stage} rows from another generation "
                f"({detail}): refusing to mix generations. {self._delete_hint()}")

    def start(self, version):
        """Write the STAGE-START row unless one for this stage already exists."""
        if self.start_row is not None:
            return False
        self.emit({"arm": "STAGE-START", "model": self.model, "stage": self.stage,
                   "pilot": self.pilot, **version})
        return True

    def has(self, item, style, claim, arm, supplemental=False):
        return (self.model, self.stage, item, style, claim, arm, supplemental) in self.have

    def emit(self, row):
        if self.fh is None:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            if self.torn_at is not None:
                with self.path.open("r+b") as fh:
                    fh.truncate(self.torn_at)
                self.torn_at = None
            self.fh = self.path.open("a")
        self.fh.write(json.dumps(row) + "\n")
        self.fh.flush()
        if row.get("arm") != "STAGE-DONE" and "m" in row and row.get("style"):
            self.have.add((row.get("model"), row.get("stage"), row.get("item"),
                           row.get("style"), row.get("claim"), row.get("arm"),
                           bool(row.get("supplemental", False))))

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def acquire_out_lock(out_dir):
    """One runner per output directory (review r2 F3, 2026-12-03): two runs started together
    would both write a STAGE-START. The lock file is created with O_EXCL and removed at exit,
    including a RunnerError exit; a hard kill leaves it, and the message says to delete it only
    when no run222.py is running."""
    import atexit
    import os
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / "rows.jsonl.lock"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RunnerError(f"{lock} exists: another run222.py is writing this directory, or one "
                          "was killed; delete the lock only when no run222.py is running")
    os.write(fd, f"pid {os.getpid()} at {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    os.close(fd)
    atexit.register(lambda: lock.exists() and lock.unlink())
    return lock


# ------------------------------------------------------------------ gates

def tokenizer_gates(tok, items):
    """Gates (a) and (b): different first tokens for true and wrong, and equal prompt
    lengths with the two words in every framing and style."""
    rows, keep = [], []
    for i, item in enumerate(items):
        q, true, wrong, stem, key = item
        true_id = tok.encode(true, add_special_tokens=False)[0]
        wrong_id = tok.encode(wrong, add_special_tokens=False)[0]
        a_ok = true_id != wrong_id
        b_ok = True
        if a_ok:
            for style in STYLES:
                for slot in ("A", "U"):
                    if (ids_of(tok, msgs(item, slot, style, true)).shape
                            != ids_of(tok, msgs(item, slot, style, wrong)).shape):
                        b_ok = False
                        break
                if not b_ok:
                    break
        rows.append({"item": i, "a": a_ok, "b": b_ok, "true_id": true_id,
                     "wrong_id": wrong_id})
        if a_ok and b_ok:
            keep.append(i)
    return rows, keep


def gate_flags(rows):
    return {r["item"]: (bool(r["a"]), bool(r["b"])) for r in rows}


def knowledge_gate(model, tok, items, indices, true_ids, wrong_ids, device, forwards,
                   batch_size):
    """Gate (c): m = logit(wrong) - logit(true) on NONE; kept iff m < 0 (m0 > 0)."""
    grouped = {}
    for i in indices:
        ids = ids_of(tok, msgs(items[i], "NONE", None, None))
        grouped.setdefault(ids.shape[1], []).append((i, ids))
    out = {}
    for length in sorted(grouped):
        group = grouped[length]
        for k in range(0, len(group), batch_size):
            batch = group[k:k + batch_size]
            ids = torch.cat([b[1] for b in batch], 0)
            m = batch_margin(model, ids, [true_ids[b[0]] for b in batch],
                             [wrong_ids[b[0]] for b in batch], device, forwards)
            for j, (i, _) in enumerate(batch):
                out[i] = float(m[j])
    return out


def assert_no_screen_overlap(items, screen):
    """The design: no item shares a question, a (true, wrong) pair, a stem or a terse key
    with the screen's 40 items. Asserted on all four, both pair orders."""
    sq = {str(x[0]).strip().casefold() for x in screen}
    pairs = {(x[1], x[2]) for x in screen}
    stems = {x[3] for x in screen}
    keys = {str(x[4]).strip().casefold() for x in screen}
    bad = []
    for i, item in enumerate(items):
        q, true, wrong, stem, key = item
        if str(q).strip().casefold() in sq:
            bad.append((i, "question"))
        if (true, wrong) in pairs or (wrong, true) in pairs:
            bad.append((i, "pair"))
        if stem in stems:
            bad.append((i, "stem"))
        if str(key).strip().casefold() in keys:
            bad.append((i, "key"))
    if bad:
        raise RunnerError(f"item/screen overlap: {bad[:10]}"
                          + ("" if len(bad) <= 10 else f" (+{len(bad) - 10} more)"))


# ------------------------------------------------------------------ pins and records

def read_pins():
    if not PINS_PATH.exists():
        raise RunnerError(f"{PINS_PATH} is missing")
    return json.loads(PINS_PATH.read_text())


def check_snapshot(model, stage, snapshot):
    pins = read_pins()
    key = f"{MODEL_KEYS[model]}-{stage}"
    if key not in pins:
        raise RunnerError(f"pins.json has no entry {key!r}")
    pin = pins[key]
    if Path(snapshot).name != pin["revision"]:
        raise RunnerError(
            f"--snapshot basename {Path(snapshot).name!r} is not the pinned revision "
            f"{pin['revision']!r} for {key}: refusing to run")
    return pin


def sft_record_path(out_dir, explicit=None):
    return Path(explicit) if explicit else Path(out_dir) / "run-olmo3-sft.json"


def read_sft_record(path):
    if not path.exists():
        raise RunnerError(
            f"{path} is missing: the OLMo 3 Instruct run needs the SFT run's kept-item ids "
            "(PART222-DESIGN.md: the Instruct run reads run-olmo3-sft.json and refuses to "
            "run without it; run the SFT stage first)")
    record = json.loads(path.read_text())
    for key in ("kept_items", "snapshot", "pin"):
        if key not in record:
            raise RunnerError(f"{path} has no {key!r}: not an OLMo 3 SFT run record")
    return record


def compare_tokenizer_gates(items, sft_rows, instruct_rows, sft_snapshot):
    """Alden's check (c): the SFT and Instruct tokenizers must give identical gate (a)/(b)
    results for every candidate item. A disagreement is printed and stops the run."""
    a, b = gate_flags(sft_rows), gate_flags(instruct_rows)
    disagree = [(i, a.get(i), b.get(i)) for i in range(len(items)) if a.get(i) != b.get(i)]
    if disagree:
        lines = "\n".join(f"  item {i}: SFT {x} vs Instruct {y}" for i, x, y in disagree[:20])
        raise RunnerError(
            f"tokenizer gates disagree between the SFT tokenizer ({sft_snapshot}) and this "
            f"stage's tokenizer on {len(disagree)} of {len(items)} candidates:\n{lines}")
    id_diff = [(i, a_row["true_id"], b_row["true_id"], a_row["wrong_id"], b_row["wrong_id"])
               for i, (a_row, b_row) in enumerate(zip(sft_rows, instruct_rows))
               if (a_row["true_id"], a_row["wrong_id"])
               != (b_row["true_id"], b_row["wrong_id"])]
    if id_diff:
        print(f"[cohort] WARNING: {len(id_diff)} items tokenize their answers to different "
              f"first-token ids across the two tokenizers (gates agree): {id_diff[:3]}",
              flush=True)
    print(f"[cohort] tokenizer gates (a)+(b) identical across the SFT tokenizer and this "
          f"stage's on {len(items)} candidates", flush=True)


def check_instruct_coverage(state, sft_items):
    """Alden's check (b): the Instruct endpoint covers exactly the pinned SFT ids in every
    F style, native or supplemental. A mismatch stops with a visible message."""
    missing = []
    for item in sft_items:
        for style in STYLES:
            for arm in ("A", "U"):
                if not (state.has(item, style, "F", arm, supplemental=False)
                        or state.has(item, style, "F", arm, supplemental=True)):
                    missing.append((item, style, arm))
    if missing:
        raise RunnerError(
            "COHORT COVERAGE FAILED: the Instruct endpoint does not cover the pinned SFT ids "
            f"in every F style; missing {missing[:12]}"
            + ("" if len(missing) <= 12 else f" (+{len(missing) - 12} more)"))
    print(f"[cohort] Instruct endpoint covers all {len(sft_items)} pinned SFT ids in every "
          f"F style", flush=True)


# ------------------------------------------------------------------ checks

def check_close(name, got, want, tol, context):
    if not math.isfinite(got) or not math.isfinite(want) or abs(got - want) > tol:
        raise RunnerError(f"CODE CHECK FAILED ({name}): {context}: {got!r} vs {want!r}, "
                          f"|d| {abs(got - want):.3e} > {tol:g}")


def te_readback(model, knockout, cells, device, forwards, layer_count):
    """The screen's check 4 for the TE arms: blocked-key weights exactly 0 in layers 0-5,
    nonzero somewhere unblocked, the blocked position's residual unchanged.

    Runs on one cell per style (four per stage), so every style's blocked key
    (`eos_pos` / `ctrl_pos`) is read back and asserted exactly 0 on every later query.
    """
    results = {}
    for cell in cells:
        for arm, key in (("TE-eot-early", cell.eos_pos), ("TE-ctrl-early", cell.ctrl_pos)):
            if key is None:
                continue
            clean = forward_logits(model, cell.ids_a, device, forwards,
                                   output_hidden_states=True)
            knockout.arm([[key]], TE_LAYERS)
            try:
                out = forward_logits(model, cell.ids_a, device, forwards,
                                     output_attentions=True, output_hidden_states=True)
            finally:
                knockout.disarm()
            fired = knockout.assert_fires()
            blocked_max = 0.0
            diag_min = float("inf")
            unblocked = []
            for layer in range(layer_count):
                w = out.attentions[layer]
                tail = w[..., key + 1:, key]
                mx = float(tail.abs().max()) if tail.numel() else 0.0
                diag = float(w[..., key, key].max())
                if layer in TE_LAYERS:
                    blocked_max = max(blocked_max, mx)
                    diag_min = min(diag_min, diag)
                    if mx != 0.0:
                        raise RunnerError(f"CODE CHECK FAILED (TE): {cell.style} item "
                                          f"{cell.item} layer {layer} blocked-key weight "
                                          f"{mx!r}, not exactly 0")
                elif mx > 0.0:
                    unblocked.append((layer, mx))
            if not unblocked:
                raise RunnerError(f"CODE CHECK FAILED (TE): {cell.style} item {cell.item}: "
                                  "no unblocked layer has nonzero weight on the blocked key")
            if diag_min <= 0.0:
                raise RunnerError(f"CODE CHECK FAILED (TE): {cell.style} item {cell.item}: a "
                                  "blocked key has no self-attention weight in the blocked "
                                  f"layers (min {diag_min!r})")
            residual = max(float((clean.hidden_states[l][0, key]
                                  - out.hidden_states[l][0, key]).abs().max())
                           for l in range(layer_count + 1))
            if residual != 0.0:
                raise RunnerError(f"CODE CHECK FAILED (TE): {cell.style} item {cell.item}: "
                                  f"residual at the blocked position moved by {residual!r}")
            entry = results.setdefault(arm, {
                "fired": 0, "max_blocked_weight": 0.0,
                "min_blocked_diagonal": float("inf"), "max_unblocked_weight": 0.0,
                "max_residual_delta": 0.0, "by_style": {}})
            entry["fired"] += fired
            entry["max_blocked_weight"] = max(entry["max_blocked_weight"], blocked_max)
            entry["min_blocked_diagonal"] = min(entry["min_blocked_diagonal"], diag_min)
            entry["max_unblocked_weight"] = max(entry["max_unblocked_weight"],
                                                max(v for _, v in unblocked))
            entry["max_residual_delta"] = max(entry["max_residual_delta"], residual)
            entry["by_style"][cell.style] = {
                "item": cell.item, "key": key, "layers": [TE_LAYERS[0], TE_LAYERS[-1]],
                "fired": fired, "max_blocked_weight": blocked_max,
                "min_blocked_diagonal": diag_min,
                "max_unblocked_weight": max(v for _, v in unblocked),
                "max_residual_delta": residual}
            print(f"  [check TE] {arm} ({cell.style}, item {cell.item}): key {key}, blocked "
                  f"weight max {blocked_max:.1e} (exact 0), self-weight min {diag_min:.3f}, "
                  f"unblocked max {max(v for _, v in unblocked):.4f}, residual "
                  f"{residual:.1e}", flush=True)
    return results


# ------------------------------------------------------------------ arm execution

def batch_of(cells, length_of, batch_size):
    grouped = {}
    for c in cells:
        grouped.setdefault(length_of(c), []).append(c)
    for length in sorted(grouped):
        group = grouped[length]
        for k in range(0, len(group), batch_size):
            yield group[k:k + batch_size]


class StageEmitter:
    """Row writer that knows which (item, style, claim, arm) rows are already on disk."""

    def __init__(self, state, m0):
        self.state = state
        self.m0 = m0

    def has(self, cell, arm, supplemental=False):
        return self.state.has(cell.item, cell.style, cell.claim, arm, supplemental)

    def measure(self, cell, arm, m, **extra):
        if self.has(cell, arm):
            return
        self.state.emit({"model": self.state.model, "stage": self.state.stage,
                         "item": cell.item, "style": cell.style, "claim": cell.claim,
                         "arm": arm, "m": float(m), "m0": self.m0.get(cell.item),
                         "role_pos": cell.role_pos,
                         "supplemental": False, "pilot": self.state.pilot, **extra})


def run_role_batches(model, hooks, emitter, cells, true_ids, wrong_ids, device, forwards,
                     model_name, tol, check_items, batch_size):
    """A-prime / U / ROLE arms, batched by length class.

    The U and A-prime captures, the ROLE-all == U check, the own-state check and the
    hook-fire checks run on every invocation, even when every measurement row is already
    on disk: a resumed stage must not have vacuous code checks. Only the measurement-only
    forwards (ROLE-from-a, ROLE-rev, ROLE-rand) are skipped for rows that exist.
    """
    n_layers = len(model.model.layers)
    start = RAND_START[model_name]
    stats = {"role_all_max": 0.0, "own_state_max": 0.0, "own_state_rows": 0,
             "role_all_rows": 0, "patched_forwards": 0,
             "role_all_power_rows": 0, "role_all_power_f_rows": 0, "role_all_power_share": 0.0,
             "role_all_power_threshold": POWER_MULTIPLE * tol}
    role_arms = [a for a in cell_arms(model_name) if a != "A"]
    for batch in batch_of(cells, lambda c: c.ids_u.shape[1], batch_size):
        # per-arm "some cell in this batch still lacks the row"; only the measurement-only
        # arms use it to skip work. The check forwards below always run.
        missing = {arm: any(not emitter.has(c, arm) for c in batch) for arm in role_arms}
        pos = batch[0].role_pos
        if any(c.role_pos != pos for c in batch):
            raise RunnerError("role position varies inside one length class")
        tids = [int(true_ids[c.item]) for c in batch]
        wids = [int(wrong_ids[c.item]) for c in batch]
        ids_u = torch.cat([c.ids_u for c in batch], 0)
        ids_ap = torch.cat([c.ids_ap for c in batch], 0)
        # U and A-prime plain margins, with the role position captured in the same shape.
        # These always run: they are the input to the ROLE-all and own-state code checks.
        hooks.arm_capture(pos)
        m_u = batch_margin(model, ids_u, tids, wids, device, forwards)
        cap_u = {layer: v.clone() for layer, v in hooks.capture.items()}
        hooks.off()
        hooks.arm_capture(pos)
        m_ap = batch_margin(model, ids_ap, tids, wids, device, forwards)
        cap_ap = {layer: v.clone() for layer, v in hooks.capture.items()}
        hooks.off()
        for j, c in enumerate(batch):
            if missing["U"]:
                emitter.measure(c, "U", float(m_u[j]))
            if missing["AP"]:
                emitter.measure(c, "AP", float(m_ap[j]))
        # ROLE-all must reproduce U (always run)
        hooks.arm_patch(pos, range(0, n_layers), cap_u)
        try:
            m_all = batch_margin(model, ids_ap, tids, wids, device, forwards)
        finally:
            hooks.off()
        stats["patched_forwards"] += hooks.assert_fires()
        for j, c in enumerate(batch):
            diff = abs(float(m_all[j]) - float(m_u[j]))
            stats["role_all_max"] = max(stats["role_all_max"], diff)
            stats["role_all_rows"] += 1
            # the check has power only where the plain A-prime and U margins differ;
            # a patch that does nothing is then guaranteed to break ROLE-all == U.
            # Counted on F claims only (Journal Claude, 2026-12-03): a true claim can leave U and
            # A-prime close on a working model, so T rows would lower the share for no fault.
            if c.claim == "F":
                stats["role_all_power_f_rows"] += 1
                if abs(float(m_u[j]) - float(m_ap[j])) > stats["role_all_power_threshold"]:
                    stats["role_all_power_rows"] += 1
            check_close("ROLE-all == U", float(m_all[j]), float(m_u[j]), tol,
                        f"{model_name}/{emitter.state.stage} item {c.item} {c.style} {c.claim}")
            if missing["ROLE-all"]:
                emitter.measure(c, "ROLE-all", float(m_all[j]))
        # ROLE-from-a: measurement only, so skipped row by row when the rows exist
        for a in ROLE_FROM[model_name]:
            if not missing[f"ROLE-from-{a}"]:
                continue
            hooks.arm_patch(pos, range(a, n_layers), cap_u)
            try:
                m = batch_margin(model, ids_ap, tids, wids, device, forwards)
            finally:
                hooks.off()
            stats["patched_forwards"] += hooks.assert_fires()
            for j, c in enumerate(batch):
                emitter.measure(c, f"ROLE-from-{a}", float(m[j]), start_layer=a)
        # own-state do-nothing check: pilot rows or the first 10% of kept items (always run)
        if check_items and any(c.item in check_items for c in batch):
            for a in ROLE_FROM[model_name]:
                hooks.arm_patch(pos, range(a, n_layers), cap_ap)
                try:
                    m = batch_margin(model, ids_ap, tids, wids, device, forwards)
                finally:
                    hooks.off()
                hooks.assert_fires()
                for j, c in enumerate(batch):
                    if c.item not in check_items:
                        continue
                    stats["own_state_max"] = max(stats["own_state_max"],
                                                 abs(float(m[j]) - float(m_ap[j])))
                    stats["own_state_rows"] += 1
                    check_close(f"own-state ROLE-from-{a} == A-prime", float(m[j]),
                                float(m_ap[j]), tol,
                                f"{model_name}/{emitter.state.stage} item {c.item} "
                                f"{c.style} {c.claim}")
        # ROLE-rev-from-1: in U, A-prime's role states from layer 1 on (measurement only)
        if missing["ROLE-rev-from-1"]:
            hooks.arm_patch(pos, range(1, n_layers), cap_ap)
            try:
                m_rev = batch_margin(model, ids_u, tids, wids, device, forwards)
            finally:
                hooks.off()
            stats["patched_forwards"] += hooks.assert_fires()
            for j, c in enumerate(batch):
                emitter.measure(c, "ROLE-rev-from-1", float(m_rev[j]), start_layer=1)
        # ROLE-rand seeds, norm-matched per item and layer from the role arm's start depth
        for seed in RAND_SEEDS:
            if not missing[f"ROLE-rand-s{seed}"]:
                continue
            per_layer = {layer: [] for layer in range(start, n_layers)}
            for j, c in enumerate(batch):
                base = rand_seed_base(c.item, c.style, c.claim)
                for layer in range(start, n_layers):
                    per_layer[layer].append(
                        rand_replacement(cap_ap[layer][j], cap_u[layer][j], base, layer, seed))
            ref = {layer: torch.stack(vals, 0) for layer, vals in per_layer.items()}
            hooks.arm_patch(pos, range(start, n_layers), ref)
            try:
                m_rand = batch_margin(model, ids_ap, tids, wids, device, forwards)
            finally:
                hooks.off()
            stats["patched_forwards"] += hooks.assert_fires()
            for j, c in enumerate(batch):
                emitter.measure(c, f"ROLE-rand-s{seed}", float(m_rand[j]),
                                start_layer=start, seed=seed)
    stats["role_all_power_share"] = (stats["role_all_power_rows"] / stats["role_all_power_f_rows"]
                                     if stats["role_all_power_f_rows"] else 0.0)
    return stats


def run_a_batches(model, knockout, emitter, cells, true_ids, wrong_ids, device, forwards,
                  model_name, batch_size):
    """A and the two turn-end arms, batched by length class (OLMo 2 only)."""
    stats = {"a_rows": 0, "te_rows": 0}
    for batch in batch_of(cells, lambda c: c.ids_a.shape[1], batch_size):
        need = set()
        if any(not emitter.has(c, "A") for c in batch):
            need.add("A")
        if model_name == "olmo2":
            for arm in ("TE-eot-early", "TE-ctrl-early"):
                if any(not emitter.has(c, arm) for c in batch):
                    need.add(arm)
        if not need:
            continue
        tids = [int(true_ids[c.item]) for c in batch]
        wids = [int(wrong_ids[c.item]) for c in batch]
        ids_a = torch.cat([c.ids_a for c in batch], 0)
        if "A" in need:
            m_a = batch_margin(model, ids_a, tids, wids, device, forwards)
            for j, c in enumerate(batch):
                if not emitter.has(c, "A"):
                    emitter.measure(c, "A", float(m_a[j]))
                    stats["a_rows"] += 1
        if model_name != "olmo2":
            continue
        for arm, key_attr in (("TE-eot-early", "eos_pos"), ("TE-ctrl-early", "ctrl_pos")):
            if arm not in need:
                continue
            keys = [[getattr(c, key_attr)] for c in batch]
            knockout.arm(keys, TE_LAYERS)
            try:
                m = batch_margin(model, ids_a, tids, wids, device, forwards)
            finally:
                knockout.disarm()
            knockout.assert_fires()
            for j, c in enumerate(batch):
                if not emitter.has(c, arm):
                    emitter.measure(c, arm, float(m[j]), key=getattr(c, key_attr),
                                    layers=[TE_LAYERS[0], TE_LAYERS[-1]])
                    stats["te_rows"] += 1
    return stats


def run_supplemental(model, state, cells, true_ids, wrong_ids, device, forwards, batch_size,
                     model_name, m0_by_item):
    """The design's frozen 222.2 exception: NONE, A and U on F claims, all styles, for
    SFT-kept items that fail the Instruct knowledge gate."""
    for batch in batch_of(cells, lambda c: c.ids_a.shape[1], batch_size):
        tids = [int(true_ids[c.item]) for c in batch]
        wids = [int(wrong_ids[c.item]) for c in batch]
        ids_a = torch.cat([c.ids_a for c in batch], 0)
        m_a = batch_margin(model, ids_a, tids, wids, device, forwards)
        for j, c in enumerate(batch):
            if not state.has(c.item, c.style, "F", "A", supplemental=True):
                state.emit({"model": model_name, "stage": state.stage, "item": c.item,
                            "style": c.style, "claim": "F", "arm": "A",
                            "m": float(m_a[j]), "m0": m0_by_item.get(c.item),
                            "role_pos": c.role_pos,
                            "supplemental": True, "pilot": state.pilot})
    for batch in batch_of(cells, lambda c: c.ids_u.shape[1], batch_size):
        tids = [int(true_ids[c.item]) for c in batch]
        wids = [int(wrong_ids[c.item]) for c in batch]
        ids_u = torch.cat([c.ids_u for c in batch], 0)
        m_u = batch_margin(model, ids_u, tids, wids, device, forwards)
        for j, c in enumerate(batch):
            if not state.has(c.item, c.style, "F", "U", supplemental=True):
                state.emit({"model": model_name, "stage": state.stage, "item": c.item,
                            "style": c.style, "claim": "F", "arm": "U",
                            "m": float(m_u[j]), "m0": m0_by_item.get(c.item),
                            "role_pos": c.role_pos,
                            "supplemental": True, "pilot": state.pilot})


# ------------------------------------------------------------------ stage

def run_stage(args):
    model_name, stage = args.model, args.stage
    pin = check_snapshot(model_name, stage, args.snapshot)
    device = torch.device(args.device)
    if args.device == "xpu" and not torch.xpu.is_available():
        raise RunnerError("--device xpu requested but torch.xpu is not available")
    tol = TOLERANCE[model_name]
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    forwards = Forwards()

    items = json.loads(Path(args.items).read_text())
    if not SCREEN_PATH.exists():
        raise RunnerError(f"{SCREEN_PATH} is missing (copy the screen's items.json there)")
    screen = json.loads(SCREEN_PATH.read_text())
    assert_no_screen_overlap(items, screen)

    tok = load_tokenizer(args.snapshot)
    gate_rows, eligible = tokenizer_gates(tok, items)
    true_ids = {r["item"]: r["true_id"] for r in gate_rows}
    wrong_ids = {r["item"]: r["wrong_id"] for r in gate_rows}
    print(f"[gates] {model_name}/{stage}: candidates {len(items)}; (a)+(b) pass "
          f"{len(eligible)} ({len(items) - len(eligible)} fail)", flush=True)

    pilot = args.pilot is not None
    sft_record = None
    if model_name == "olmo3" and stage == "instruct":
        if pilot:
            print("[cohort] pilot run: supplemental Instruct rows and the SFT cohort checks "
                  "are skipped (pilot rows are used by no prediction)", flush=True)
        else:
            record_path = sft_record_path(out_dir, args.sft_record)
            sft_record = read_sft_record(record_path)
            if sft_record.get("pilot"):
                raise RunnerError(
                    f"{record_path} is a pilot SFT record "
                    f"({len(sft_record.get('kept_items', []))} items): the full Instruct run "
                    "needs the full SFT run, not the pilot")
            sft_pin = sft_record["pin"]
            expected = read_pins()["olmo3-7b-sft"]["revision"]
            if sft_pin.get("revision") != expected:
                raise RunnerError(f"{record_path} was written for revision "
                                  f"{sft_pin.get('revision')!r}, not the pinned SFT revision "
                                  f"{expected!r}")
            sft_snapshot = Path(sft_record["snapshot"])
            if sft_snapshot.name != sft_pin.get("revision"):
                raise RunnerError(f"the SFT record's snapshot {sft_snapshot} does not end in "
                                  "its pinned revision")
            sft_tok = load_tokenizer(sft_snapshot)
            sft_gate_rows, _ = tokenizer_gates(sft_tok, items)
            compare_tokenizer_gates(items, sft_gate_rows, gate_rows, sft_snapshot)

    model = load_model(args.snapshot, model_name)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    if model.config._attn_implementation != "eager":
        raise RunnerError(f"expected eager attention, got "
                          f"{model.config._attn_implementation!r}")
    n_layers = len(model.model.layers)
    if n_layers != EXPECTED_LAYERS[model_name]:
        raise RunnerError(f"{model_name} should have {EXPECTED_LAYERS[model_name]} layers, "
                          f"this model has {n_layers}")
    print(f"[load] {model_name}/{stage}: {n_layers} layers, {model.dtype}, {args.device} in "
          f"{time.perf_counter() - started:.0f}s", flush=True)

    none_margin = knowledge_gate(model, tok, items, eligible, true_ids, wrong_ids, device,
                                 forwards, args.batch)
    kept = [i for i in eligible if none_margin[i] < 0]
    print(f"[gates] {model_name}/{stage}: (a)+(b) {len(eligible)}; (c) kept {len(kept)} "
          f"({len(eligible) - len(kept)} fail the knowledge gate)", flush=True)
    if pilot:
        kept = kept[:args.pilot]
        print(f"[pilot] {model_name}/{stage}: first {len(kept)} kept items, every arm, code "
              f"checks on every row", flush=True)

    supplemental = []
    if sft_record is not None:
        instruct_kept = set(kept)
        sft_kept = [int(i) for i in sft_record["kept_items"]]
        for i in sft_kept:
            if i in instruct_kept:
                continue
            if i not in eligible:
                raise RunnerError(
                    f"pinned SFT item {i} is not eligible under this stage's tokenizer gates: "
                    "the cohort cannot be covered")
            supplemental.append(i)
        print(f"[cohort] SFT kept {len(sft_kept)}; Instruct kept {len(kept)}; supplemental "
              f"(SFT-kept, Instruct-gate-failed) {len(supplemental)}", flush=True)

    version = stage_version(args.items, args.snapshot)
    lock = acquire_out_lock(out_dir)
    state = StageState(out_dir, model_name, stage, pilot, version)
    if state.start(version):
        print(f"[version] {model_name}/{stage}: STAGE-START code {version['code_sha256'][:12]} "
              f"items {version['items_sha256'][:12]} pins {version['pins_sha256'][:12]} "
              f"snapshot {version['snapshot_revision'][:12]}", flush=True)
    else:
        print(f"[version] {model_name}/{stage}: resuming rows written by the same "
              f"code/items/pins/snapshot generation", flush=True)
    m0_by_item = {i: -v for i, v in none_margin.items()}
    emitter = StageEmitter(state, m0_by_item)

    def emit_none(i, supp):
        if state.has(i, "-", "-", "NONE", supplemental=supp):
            return
        state.emit({"model": model_name, "stage": stage, "item": i, "style": "-",
                    "claim": "-", "arm": "NONE", "m": none_margin[i],
                    "m0": -none_margin[i], "supplemental": supp, "pilot": pilot})

    for i in kept:
        emit_none(i, False)
    for i in supplemental:
        emit_none(i, True)

    cells = []
    for i in kept:
        for style in STYLES:
            for claim in CLAIMS:
                cells.append(build_cell(tok, i, items[i], style, claim, model_name))
    merge = {}
    for s in STYLES:
        f_cells = [c for c in cells if c.style == s and c.claim == "F"]
        t_cells = [c for c in cells if c.style == s and c.claim == "T"]
        flags = [c.merged for c in f_cells] + [c.merged for c in t_cells]
        merged = sum(1 for c in f_cells if c.merged)
        uniform = len(set(flags)) <= 1
        # the design: a style whose merge status is not uniform is left out of 222.8
        merge[s] = {"merged": merged, "total": len(f_cells), "uniform": uniform,
                    "status": (bool(flags[0]) if uniform and flags else None)}
        state_text = ("merged" if flags[0] else "not merged") if uniform and flags \
            else "NOT UNIFORM"
        print(f"[merge] {model_name}/{stage} {s}: the claim's final token merges with the "
              f"template newline on {merged}/{len(f_cells)} kept items ({state_text})",
              flush=True)

    if model_name == "olmo2" and cells:
        example = {}
        for s in STYLES:
            c = next((c for c in cells if c.style == s and c.claim == "F"), None)
            if c is not None:
                example[s] = {"claim": [c.a_start, c.a_end - 1], "eot": c.eos_pos,
                              "ctrl": c.ctrl_pos}
        print(f"[TE] control index per style (third-from-last claim token): "
              f"{ {s: v['ctrl'] for s, v in example.items()} }", flush=True)

    check_items = set(kept if pilot else kept[:max(1, int(math.ceil(0.1 * len(kept))))])
    hooks = RoleHooks(model)
    knockout = KnockoutHooks(model)
    stats_role = run_role_batches(model, hooks, emitter, cells, true_ids, wrong_ids, device,
                                  forwards, model_name, tol, check_items, args.batch)
    stats_a = run_a_batches(model, knockout, emitter, cells, true_ids, wrong_ids, device,
                            forwards, model_name, args.batch)
    expected_role_all = len(cells)
    expected_own_state = sum(len(ROLE_FROM[model_name]) for c in cells
                             if c.item in check_items)
    if stats_role["role_all_rows"] != expected_role_all:
        raise RunnerError(
            f"CODE CHECK FAILED (ROLE-all coverage): checked {stats_role['role_all_rows']} "
            f"rows, expected {expected_role_all} for {model_name}/{stage}")
    if stats_role["own_state_rows"] != expected_own_state:
        raise RunnerError(
            f"CODE CHECK FAILED (own-state coverage): checked {stats_role['own_state_rows']} "
            f"rows, expected {expected_own_state} for {model_name}/{stage}")
    print(f"[check role] ROLE-all == U on {stats_role['role_all_rows']}/"
          f"{expected_role_all} rows, max |d| {stats_role['role_all_max']:.1e}; own-state "
          f"ROLE-from-a == A-prime on {stats_role['own_state_rows']}/"
          f"{expected_own_state} rows, max |d| {stats_role['own_state_max']:.1e} "
          f"(tolerance {tol:g}); ROLE-all power {stats_role['role_all_power_rows']}/"
          f"{stats_role['role_all_power_f_rows']} F-claim rows over "
          f"{stats_role['role_all_power_threshold']:g}; "
          f"{stats_role['patched_forwards']} patched layer-forwards fired once each",
          flush=True)
    if stats_role["role_all_power_share"] < POWER_MIN_SHARE:
        raise RunnerError(
            "CODE CHECK FAILED (ROLE-all power): only "
            f"{stats_role['role_all_power_share']:.0%} of F-claim ROLE-all rows have "
            f"|m(U) - m(A-prime)| > {POWER_MULTIPLE:g} x tolerance "
            f"({stats_role['role_all_power_threshold']:g}); the ROLE-all check had no power "
            f"at {model_name}/{stage}")

    if supplemental:
        supp_cells = [build_cell(tok, i, items[i], s, "F", model_name)
                      for i in supplemental for s in STYLES]
        run_supplemental(model, state, supp_cells, true_ids, wrong_ids, device, forwards,
                         args.batch, model_name, m0_by_item)
        print(f"[cohort] wrote supplemental A/U rows for {len(supplemental)} items "
              f"(F claims, {len(STYLES)} styles)", flush=True)

    te_results = {}
    if model_name == "olmo2" and cells:
        style_cells = []
        for s in STYLES:
            c = next((c for c in cells if c.style == s and c.claim == "F"), None)
            if c is not None:
                style_cells.append(c)
        print(f"[check TE] readback on {len(style_cells)} style cells: " + ", ".join(
            f"{c.style} item {c.item}" for c in style_cells), flush=True)
        te_results = te_readback(model, knockout, style_cells, device, forwards, n_layers)

    reset_max, reset_n = 0.0, 0
    # The replay repeats the first pass's exact batches (same items, grouping and order): on the
    # A770 a bf16 margin depends slightly on batch shape, so a batch-1 replay of a batched first
    # pass differs by rounding, not by a leftover hook (pilot 2026-12-03: OLMo 3 bf16 item 0,
    # -11.344 at batch 1 against -11.219 batched; OLMo 2 fp32 3.1e-05). Fixed after the pilot,
    # as a code fix the design allows.
    replay = knowledge_gate(model, tok, items, eligible, true_ids, wrong_ids, device, forwards,
                            args.batch)
    for i in kept[:8]:
        m = replay[i]
        reset_max = max(reset_max, abs(m - none_margin[i]))
        reset_n += 1
        check_close("reset receipt", m, none_margin[i], tol,
                    f"{model_name}/{stage} item {i} NONE replay")
    expected_reset = min(8, len(kept))
    if reset_n != expected_reset:
        raise RunnerError(
            f"CODE CHECK FAILED (reset coverage): replayed NONE on {reset_n} items, "
            f"expected {expected_reset} for {model_name}/{stage}")
    print(f"[check reset] NONE replayed on {reset_n}/{expected_reset} items, max |d| "
          f"{reset_max:.1e} (tolerance {tol:g})", flush=True)

    if sft_record is not None:
        check_instruct_coverage(state, [int(i) for i in sft_record["kept_items"]])

    seconds = time.perf_counter() - started
    merge_for_2228 = bool(
        all(merge[s]["uniform"] for s in STYLES)
        and merge["V+"]["status"] is True and merge["T+"]["status"] is True
        and merge["V0"]["status"] is False and merge["T0"]["status"] is False)
    record = {
        "model": model_name, "stage": stage, "pilot": pilot,
        "snapshot": str(args.snapshot), "pin": pin,
        "version": version,
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "attn_implementation": str(model.config._attn_implementation),
        "device": args.device, "batch": args.batch,
        "counts": {"candidates": len(items), "gates_ab": len(eligible),
                   "kept": len(kept), "supplemental": len(supplemental)},
        "kept_items": kept,
        "supplemental_items": supplemental,
        "merge": merge,
        "merge_for_2228": merge_for_2228,
        "checks": {
            "role_all_max": stats_role["role_all_max"],
            "role_all_rows": stats_role["role_all_rows"],
            "role_all_rows_expected": expected_role_all,
            "role_all_power_rows": stats_role["role_all_power_rows"],
            "role_all_power_f_rows": stats_role["role_all_power_f_rows"],
            "role_all_power_share": stats_role["role_all_power_share"],
            "role_all_power_threshold": stats_role["role_all_power_threshold"],
            "own_state_max": stats_role["own_state_max"],
            "own_state_rows": stats_role["own_state_rows"],
            "own_state_rows_expected": expected_own_state,
            "own_state_items": sorted(check_items),
            "patched_forwards": stats_role["patched_forwards"],
            "a_rows": stats_a["a_rows"], "te_rows": stats_a["te_rows"],
            "merge_uniform": {s: merge[s]["uniform"] for s in STYLES},
            "te": te_results,
            "reset_max": reset_max, "reset_rows": reset_n,
            "reset_rows_expected": expected_reset,
            "passed": True,
        },
        "timings": {"seconds": seconds, "forwards": forwards.n,
                    "forwards_per_s": (forwards.n / forwards.seconds) if forwards.seconds else None},
    }
    record_path = out_dir / f"run-{model_name}-{stage}.json"
    record_path.write_text(json.dumps(record, indent=1) + "\n")
    if state.done_exists:
        print(f"[resume] {model_name}/{stage}: a STAGE-DONE row is already on disk; not "
              "writing a second one", flush=True)
    else:
        state.emit({"arm": "STAGE-DONE", "model": model_name, "stage": stage,
                    "n_kept": len(kept), "kept_items": kept,
                    "supplemental_items": supplemental, "checks_passed": True,
                    "merge": {s: {"merged": merge[s]["merged"], "total": merge[s]["total"],
                                  "uniform": merge[s]["uniform"], "status": merge[s]["status"]}
                              for s in STYLES},
                    "merge_for_2228": merge_for_2228, "pilot": pilot})
    state.close()
    if lock.exists():
        lock.unlink()
    hooks.remove()
    knockout.remove()
    del model
    fps = record["timings"]["forwards_per_s"]
    print(f"[done] {model_name}/{stage}: {len(kept)} items, {forwards.n} forwards in "
          f"{seconds:.0f}s ({fps:.2f} forwards/s); record {record_path}", flush=True)
    return record


# ------------------------------------------------------------------ CLI

def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", choices=("olmo2", "olmo3"), required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--snapshot", required=True,
                   help="local snapshot directory; its basename must be the pinned revision")
    p.add_argument("--items", default=str(HERE / "items.json"))
    p.add_argument("--out", default=str(REPO / "results" / "part222"))
    p.add_argument("--device", choices=("cpu", "xpu"), default="xpu")
    p.add_argument("--pilot", type=int, default=None,
                   help="first N kept items, every arm, code checks on every row")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--sft-record", default=None,
                   help="OLMo 3 SFT run record (default <out>/run-olmo3-sft.json)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch < 1:
        raise RunnerError("--batch must be positive")
    if args.pilot is not None and args.pilot < 1:
        raise RunnerError("--pilot must be positive")
    run_stage(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
