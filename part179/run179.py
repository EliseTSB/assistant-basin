#!/usr/bin/env python3
"""Part 179 runner: place one token at the cut and generate 512 tokens per arm.

Registered design: PART179-DESIGN.md v4.6 (SHA-256 28d4e9c6...), Method, Arms, Gates.
Part 178's eager sampler is imported unchanged; the one wrapper in this file only seeds
the sampler's seen mask with the trace's own generated prefix and the placed token, which
the design requires ("The placed token counts as generated for the presence penalty in
every arm, as the trace's earlier generated ids do; the prompt does not").  Everything
else -- penalty, temperature, top-k, top-p, per-row generator, ordered draws -- is
run178.OrderedCpuSampler doing the work.

No real trace is read at import time.  The CLI reads the read-only Part 178 eager R8
file; ``run`` accepts injected traces, tokenizer and models so the CPU smoke never
touches real data or weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

# Keep the Arc Level Zero copy engine disabled before any deferred torch import, as in
# Part 178.  This changes no number.
os.environ["UR_L0_USE_COPY_ENGINE"] = "0"
os.environ["SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE"] = "0"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # python -I leaves script folders off sys.path
from part178 import run178, words178  # noqa: E402
from part179 import cut179  # noqa: E402

MODEL = run178.MODEL_SMALL
REVISION = run178.REVISION_SMALL
ATTN = "eager"
MAX_NEW_TOKENS = 512
BATCH = 16
GATE_ROWS = 16
DROP_LIMIT = 0.05
MIN_CUTS = 150
MIN_TRACES_FOR_GATE2 = 200
DEFAULT_TRACES = Path("/home/elisepc/assistant-basin/results/part178/eager/R8.jsonl")
DEFAULT_PROBLEMS = ROOT / "part178" / "problems178.json"
DEFAULT_OUT = ROOT / "results" / "part179"
DESIGN_PATH = ROOT / "PART179-DESIGN.md"
# The registered v4.6 hash.  The design file in this worktree also carries Amendments 1
# and 2, so its live hash is recorded beside this one (finding 7 of the code review).
DESIGN_SHA256_REGISTERED = "28d4e9c6c9236864ef8560b0334d724117b7d0db60a72363b1dd127f524192d1"
ARMS = ("O", "W", "S", "T")
O2_ARM = "O2"


class GateFailure(RuntimeError):
    """A registered gate failed; the run must stop."""


def design_sha256(path=None):
    """sha256 of the design file in the worktree, or the registered hash if it is absent."""
    path = Path(path or DESIGN_PATH)
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return DESIGN_SHA256_REGISTERED


def device_class(device):
    """The device kind ('xpu', 'cpu'), ignoring an index such as ``xpu:0``."""
    name = str(device).strip().lower()
    head, separator, _tail = name.partition(":")
    return head if separator else name


def config_fingerprint(model, revision, max_new_tokens, batch, design_hash=None, *,
                       dtype, device, attn=ATTN):
    """Identity of one generation config, used to refuse a resume across configs.

    The review's findings r1-9 and r2-5: resume keyed on (problem, arm) alone silently
    keeps rows made under a different model, revision, token cap, batch shape, design,
    dtype, device class or attention implementation.  The fingerprint pins all of them;
    rows carrying any other value are refused before generation.  bf16 and fp32 logits can
    disagree past the 0.12 Gate 3 margin, so a resume must never mix them.  ``dtype`` and
    ``device`` are required so a caller cannot leave them out of the key by accident.
    """
    payload = {"model": str(model), "revision": str(revision),
               "max_new_tokens": int(max_new_tokens), "batch": int(batch),
               "design_sha256": str(design_hash or design_sha256()),
               "dtype": str(dtype), "device_class": device_class(device),
               "attn_implementation": str(attn)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def problem_seed(problem_id):
    """The row generator's seed, from the problem id alone and identical in every arm.

    Design: Method, "each row's generator is seeded from the problem id alone, the same
    in every arm".  The hash form mirrors Part 178's ``row_seed`` (SHA-256 of a compact
    JSON array, first 8 bytes, mod 2**63-1) but the array holds the problem id only.
    """
    material = json.dumps([str(problem_id)], ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big") % (2**63 - 1)


class PlacedCpuSampler(run178.OrderedCpuSampler):
    """Part 178's sampler with the trace prefix and the placed token pre-seeded.

    run178.OrderedCpuSampler seeds its seen mask empty and adds each token from the second
    generation step onward, so the last prompt token (here the placed token) and the
    trace's earlier generated ids would not be penalized.  The design requires both to be
    in the presence-penalty set and the prompt not to be.  The subclass only pre-fills the
    mask on the first call; the distribution, draw and inverse-CDF code is inherited.
    """

    def __init__(self, *args, initial_seen=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_seen = [list(map(int, ids)) for ids in (initial_seen or [])]
        self._seeded = False

    def __call__(self, input_ids, scores):
        import torch

        if not self._seeded:
            batch, vocab = scores.shape
            if len(self.initial_seen) != int(batch):
                raise ValueError("one initial seen list is required per sampler row")
            self.seen_mask = torch.zeros((batch, vocab), dtype=torch.bool, device=scores.device)
            self.finished = torch.zeros(batch, dtype=torch.bool, device="cpu")
            for row_index, ids in enumerate(self.initial_seen):
                valid = [token_id for token_id in ids if 0 <= token_id < vocab]
                if valid:
                    columns = torch.tensor(valid, dtype=torch.long, device=scores.device)
                    self.seen_mask[row_index, columns] = True
            self._seeded = True
        return super().__call__(input_ids, scores)


def _generate_batch(model, states, prompt_width, device, max_new_tokens):
    """One generate call using Part 178's sampler objects and this part's initial mask.

    This mirrors run178._generate_batch's call and trimming.  It cannot call that helper
    directly because the helper constructs OrderedCpuSampler itself, and the design's
    presence-penalty set needs PlacedCpuSampler's initial seen ids.  Nothing else differs.
    """
    import torch
    from transformers import LogitsProcessorList

    inputs = run178._padded_inputs(states, prompt_width, device)
    pad_id = int(states[0]["pad_id"])
    effective_generation_config, eos_ids = run178._generation_config_and_eos(
        model, states[0]["tokenizer"], pad_id)
    effective_generation_config.do_sample = False
    effective_generation_config.max_new_tokens = int(max_new_tokens)
    model.generation_config = effective_generation_config
    for state in states:
        state["end_ids"] = eos_ids
    processor = PlacedCpuSampler(
        [state["generator"] for state in states], prompt_width, eos_ids, pad_id,
        initial_seen=[state["initial_seen"] for state in states])
    with torch.inference_mode():
        sequences = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            logits_processor=LogitsProcessorList([processor]),
            logits_to_keep=1,
        )
    new_ids = sequences[:, int(prompt_width):].detach().to(device="cpu", dtype=torch.long).tolist()
    for state, sequence in zip(states, new_ids):
        kept, ended = [], None
        for token_id in sequence:
            token_id = int(token_id)
            if ended is not None:
                break
            kept.append(token_id)
            if token_id in eos_ids:
                ended = token_id
        state["generated_ids"] = kept
        state["ended_token_id"] = ended
        state["finish_reason"] = "end-of-turn" if ended is not None else "cap"
    return states


def _last_logits(model, id_lists, device, pad_id, batch=BATCH):
    """Last-position logits for each id list, left-padded exactly as generation pads."""
    import torch

    rows = []
    with torch.inference_mode():
        for offset in range(0, len(id_lists), int(batch)):
            chunk = list(id_lists[offset:offset + int(batch)])
            width = max(len(ids) for ids in chunk)
            input_rows = [[int(pad_id)] * (width - len(ids)) + list(ids) for ids in chunk]
            mask_rows = [[0] * (width - len(ids)) + [1] * len(ids) for ids in chunk]
            input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
            attention_mask = torch.tensor(mask_rows, dtype=torch.long, device=device)
            try:
                output = model(input_ids=input_ids, attention_mask=attention_mask,
                               logits_to_keep=1)
            except TypeError:
                output = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = output.logits[:, -1, :].detach().to(dtype=torch.float32, device="cpu")
            rows.extend(logits)
    return rows


def rank_and_probability(model, prepared, device, pad_id, batch=BATCH):
    """Record each arm's placed id rank and probability under the model's own next-token
    distribution at the cut: one forward pass per row, no sampling, no penalty."""
    import torch

    vectors = _last_logits(model, [row["prefix_ids"] for row in prepared], device, pad_id, batch)
    if len(vectors) != len(prepared):
        raise ValueError("forward pass returned the wrong number of rows")
    for row, vector in zip(prepared, vectors):
        probabilities = torch.softmax(vector, dim=-1)
        for arm in ARMS:
            placed_id = int(row["placed_ids"][arm])
            row["placed_rank"][arm] = 1 + int((vector > vector[placed_id]).sum().item())
            row["placed_prob"][arm] = float(probabilities[placed_id].item())
            row["placed_logit"][arm] = float(vector[placed_id].item())
    return prepared


def gate3_forward_check(model, reference_model, prepared, device, pad_id, margin=0.12,
                        rows=GATE_ROWS):
    """Design Gate 3: on 16 rows at the cut, bf16 eager logits agree with CPU float32 on
    the top token wherever the CPU's top-two margin exceeds 0.12."""
    import torch

    chosen = list(prepared[:int(rows)])
    if not chosen:
        return {"passed": True, "rows": 0, "confident_rows": 0, "mismatches": [],
                "note": "no prepared rows"}
    device_logits = _last_logits(model, [row["prefix_ids"] for row in chosen], device, pad_id)
    cpu_logits = _last_logits(reference_model, [row["prefix_ids"] for row in chosen], "cpu", pad_id)
    detail = []
    for row, device_vector, cpu_vector in zip(chosen, device_logits, cpu_logits):
        top = torch.topk(cpu_vector, 2)
        cpu_margin = float(top.values[0].item() - top.values[1].item())
        cpu_top = int(top.indices[0].item())
        device_top = int(torch.argmax(device_vector).item())
        detail.append({"problem_id": row["problem_id"], "cpu_top": cpu_top,
                       "device_top": device_top, "cpu_margin": cpu_margin,
                       "checked": cpu_margin > float(margin),
                       "agree": cpu_top == device_top})
    checked = [item for item in detail if item["checked"]]
    mismatches = [item for item in checked if not item["agree"]]
    return {"passed": not mismatches, "rows": len(detail), "confident_rows": len(checked),
            "mismatches": mismatches, "margin": float(margin), "detail": detail,
            "same_device_as_reference": str(device) == "cpu"}


def load_problems(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(row["problem_id"]): str(row["problem"]) for row in payload["problems"]}


def read_traces(path):
    rows = run178._read_jsonl(path)
    if not rows:
        raise ValueError(f"no traces at {path}")
    for row in rows:
        if str(row.get("set")) != "R8":
            raise ValueError(f"trace {row.get('problem_id')} is not an R8 row")
        if not row.get("thinking"):
            raise ValueError(f"trace {row.get('problem_id')} was not generated in thinking mode")
        if str(row.get("attn_implementation")) != ATTN:
            raise ValueError(f"trace {row.get('problem_id')} was not generated with eager attention")
    return rows


def prepare_rows(trace_rows, problems_by_id, tokenizer, floor=cut179.CUT_FLOOR, limit=None):
    """Apply the cut once per trace and build the shared prefix and arm placed ids."""
    traces = list(trace_rows)
    if limit is not None:
        traces = traces[:int(limit)]
    prepared, excluded, dropped = [], [], []
    skip_totals = Counter({kind: 0 for kind in cut179.SKIP_KINDS})
    for trace in traces:
        problem_id = str(trace.get("problem_id", ""))
        if problem_id not in problems_by_id:
            raise ValueError(f"trace problem {problem_id} is absent from the problem payload")
        prompt = run178._prompt_ids(tokenizer, problems_by_id[problem_id], True)
        prompt_ids = list(prompt["prompt_ids"])
        if str(prompt.get("prompt_ids_sha256")) != str(trace.get("prompt_ids_sha256")):
            raise ValueError(f"reconstructed prompt fingerprint changed for {problem_id}; "
                             "the trace and this tokenizer do not describe the same prefix")
        cut = cut179.cut_trace(trace, tokenizer, floor=floor)
        for kind, count in cut.get("skipped", {}).items():
            skip_totals[kind] += int(count)
        if cut.get("cut") is None:
            excluded.append({"problem_id": problem_id, "reason": cut.get("cut_reason"),
                             "generated_tokens": cut.get("generated_tokens"),
                             "onset2k_char": cut.get("onset2k_char"),
                             "skipped": cut.get("skipped")})
            continue
        if cut.get("dropped"):
            dropped.append({"problem_id": problem_id, "cut": cut["cut"],
                            "arm_single_token": cut["arm_single_token"],
                            "arm_ids": cut["arm_ids"],
                            "leading_form": cut["leading_form"],
                            "reason": "arm string is not one token"})
            continue
        generated_prefix = cut179.visible_generated_ids(trace)[:int(cut["cut"])]
        full_prefix_text = run178._decode_ids(tokenizer, prompt_ids + list(generated_prefix))
        prompt_text = run178._decode_ids(tokenizer, prompt_ids)
        prepared.append({
            "problem_id": problem_id,
            "prompt_ids": prompt_ids,
            "prefix_ids": prompt_ids + list(generated_prefix),
            "generated_prefix_ids": list(generated_prefix),
            "cut": int(cut["cut"]),
            "cut_kind": cut.get("cut_kind"),
            "leading_form": cut.get("leading_form"),
            "original_first_token_id": int(cut["original_first_token_id"]),
            "original_first_token_text": cut.get("original_first_token_text"),
            "original_word": cut.get("original_word"),
            "wait_opener_in_prefix": any(
                span["word"] == "wait" for span in words178.opener_spans(full_prefix_text)),
            "wait_opener_in_generated_prefix": bool(cut.get("wait_opener_in_generated_prefix")),
            "wait_opener_in_prompt": any(
                span["word"] == "wait" for span in words178.opener_spans(prompt_text)),
            "onset2k_char": cut.get("onset2k_char"),
            "onset_token": cut.get("onset_token"),
            "arm_strings": dict(cut.get("arm_strings") or {}),
            "placed_ids": {"O": int(cut["original_first_token_id"]),
                           "O2": int(cut["original_first_token_id"]),
                           **{arm: int(cut["arm_placed_ids"][arm]) for arm in cut179.PLACED_ARMS}},
            "placed_rank": {}, "placed_prob": {}, "placed_logit": {},
            "prompt_ids_len": len(prompt_ids),
        })
    counts = {"traces": len(traces), "cuts": len(prepared) + len(dropped),
              "excluded": len(excluded), "dropped": len(dropped),
              "assigned": len(prepared), "skip_totals": dict(skip_totals)}
    return prepared, {"excluded": excluded, "dropped": dropped, "counts": counts}


def _state_for(row, arm, placed_id, tokenizer, pad_id, torch_module):
    generator = torch_module.Generator(device="cpu").manual_seed(problem_seed(row["problem_id"]))
    return {
        "problem_id": row["problem_id"],
        "arm": arm,
        "prompt_ids": list(row["prefix_ids"]) + [int(placed_id)],
        "prefix_ids": list(row["prefix_ids"]),
        "placed_id": int(placed_id),
        "initial_seen": list(row["generated_prefix_ids"]) + [int(placed_id)],
        "generator": generator,
        "end_ids": [],
        "pad_id": int(pad_id),
        "tokenizer": tokenizer,
        "thinking": True,
        "ended_token_id": None,
    }


def _chunk_bounds(count, batch):
    batch = max(1, int(batch))
    return [(start, min(count, start + batch)) for start in range(0, count, batch)]


def _valid_row(row):
    return (row.get("finish_reason") in ("end-of-turn", "cap") and
            isinstance(row.get("generated_ids"), list) and
            row.get("placed_id") is not None)


def _existing_keys(out_path, fingerprint):
    """Valid prior rows, but only under the current config fingerprint.

    A row recorded under another model, revision, max_new_tokens, batch, design hash,
    dtype, device class or attention implementation is refused rather than kept (review
    findings r1-9 and r2-5): rewriting it would leave two rows for one (problem, arm), and
    keeping it would describe the new run with the old config.
    """
    existing, refused = set(), []
    for row in run178._read_jsonl(out_path):
        if not _valid_row(row):
            continue
        key = (str(row.get("problem_id")), str(row.get("arm")))
        recorded = row.get("config_fingerprint")
        if recorded is None or str(recorded) != str(fingerprint):
            refused.append({"problem_id": key[0], "arm": key[1],
                            "recorded_config_fingerprint": recorded,
                            "expected_config_fingerprint": str(fingerprint)})
            continue
        existing.add(key)
    if refused:
        raise ValueError(
            f"resume refused: {len(refused)} existing row(s) were generated under a "
            "different config (model, revision, max_new_tokens, batch, design hash, "
            f"dtype, device class or attention implementation); "
            f"use a fresh --out. First: {refused[0]}")
    return existing


def _record(prepared_row, state, arm, config, batch_index, slot, batch_size, regenerated):
    source_arm = "O" if arm == O2_ARM else arm

    def numeric(field):
        value = prepared_row[field].get(source_arm)
        return None if value is None else float(value)

    return {
        "part": 179, "arm": arm, "phase": "o2" if arm == O2_ARM else "main",
        "problem_id": prepared_row["problem_id"],
        "model": config["model"], "revision": config["revision"],
        "attn_implementation": ATTN, "dtype": config["dtype"],
        "thinking": True,
        "cut": int(prepared_row["cut"]), "cut_kind": prepared_row["cut_kind"],
        "leading_form": prepared_row["leading_form"],
        "original_first_token_id": int(prepared_row["original_first_token_id"]),
        "original_first_token_text": prepared_row["original_first_token_text"],
        "original_word": prepared_row["original_word"],
        "wait_opener_in_prefix": bool(prepared_row["wait_opener_in_prefix"]),
        "wait_opener_in_generated_prefix": bool(prepared_row["wait_opener_in_generated_prefix"]),
        "wait_opener_in_prompt": bool(prepared_row["wait_opener_in_prompt"]),
        "onset2k_char": prepared_row["onset2k_char"], "onset_token": prepared_row["onset_token"],
        "prompt_ids_len": int(prepared_row["prompt_ids_len"]),
        "prefix_ids": list(prepared_row["prefix_ids"]),
        "placed_id": int(state["placed_id"]),
        "placed_text": run178._decode_ids(config["tokenizer"], [int(state["placed_id"])]),
        "placed_id_in_prefix": bool(int(state["placed_id"]) in prepared_row["generated_prefix_ids"]),
        "placed_rank": prepared_row["placed_rank"].get(source_arm),
        "placed_prob": numeric("placed_prob"),
        "placed_logit": numeric("placed_logit"),
        "generated_ids": list(map(int, state.get("generated_ids") or [])),
        "finish_reason": state.get("finish_reason"),
        "ended_token_id": state.get("ended_token_id"),
        "seed": problem_seed(prepared_row["problem_id"]),
        "batch_index": int(batch_index), "batch_slot": int(slot), "batch_size": int(batch_size),
        "regenerated": bool(regenerated),
        "max_new_tokens": int(config["max_new_tokens"]),
        "batch_config": int(config.get("batch", BATCH)),
        "config_fingerprint": config.get("fingerprint"),
        "design_sha256": config.get("design_sha256"),
        "temperature": run178.TEMPERATURE, "top_k": run178.TOP_K,
        "top_p": run178.TOP_P, "presence_penalty": run178.PRESENCE_PENALTY,
        "status": "ok",
    }


def _error_record(prepared_row, arm, config, batch_index, slot, batch_size, error, regenerated):
    return {"part": 179, "arm": arm, "phase": "o2" if arm == O2_ARM else "main",
            "problem_id": prepared_row["problem_id"], "model": config["model"],
            "revision": config["revision"], "attn_implementation": ATTN, "dtype": config["dtype"],
            "cut": int(prepared_row["cut"]), "placed_id": int(prepared_row["placed_ids"][arm]),
            "seed": problem_seed(prepared_row["problem_id"]),
            "batch_index": int(batch_index), "batch_slot": int(slot),
            "batch_size": int(batch_size), "max_new_tokens": int(config["max_new_tokens"]),
            "batch_config": int(config.get("batch", BATCH)),
            "config_fingerprint": config.get("fingerprint"),
            "design_sha256": config.get("design_sha256"),
            "status": "failed", "error": str(error), "regenerated": bool(regenerated)}


def _run_arm(model, tokenizer, prepared, arm, out_path, device, pad_id, config,
             existing, batch=BATCH, max_new_tokens=MAX_NEW_TOKENS):
    """Generate one arm over fixed batch slots; existing valid rows are not rewritten."""
    import torch

    written = 0
    failed = 0
    for batch_index, (start, end) in enumerate(_chunk_bounds(len(prepared), batch)):
        rows = prepared[start:end]
        if rows and all((row["problem_id"], arm) in existing for row in rows):
            # A fully completed chunk keeps its fixed slot but is not generated again.
            # This is what lets Gate 5's first 16 O rows be reused by the full run.
            continue
        states = [_state_for(row, arm, row["placed_ids"][arm], tokenizer, pad_id, torch)
                  for row in rows]
        batch_size = len(states)
        generate_states = list(states)
        if len(generate_states) == 1:
            # Same rule as Part 178: no row is generated at batch 1.  The companion is
            # discarded and its generator is unrelated to any problem.
            companion = dict(generate_states[0])
            companion["generator"] = torch.Generator(device="cpu").manual_seed(0)
            companion["companion"] = True
            generate_states.append(companion)
        prompt_width = max(len(state["prompt_ids"]) for state in generate_states)
        records, regenerated = [], False
        try:
            _generate_batch(model, generate_states, prompt_width, device, max_new_tokens)
        except Exception as error:  # regenerated once under the pinned protocol
            regenerated = True
            retry_states = [_state_for(row, arm, row["placed_ids"][arm], tokenizer, pad_id, torch)
                            for row in rows]
            if len(retry_states) == 1:
                companion = dict(retry_states[0])
                companion["generator"] = torch.Generator(device="cpu").manual_seed(0)
                companion["companion"] = True
                retry_states.append(companion)
            try:
                _generate_batch(model, retry_states, prompt_width, device, max_new_tokens)
                states = retry_states[:len(rows)]
            except Exception as second_error:
                for slot, row in enumerate(rows):
                    records.append(_error_record(row, arm, config, batch_index, slot, batch_size,
                                                 second_error, True))
                    failed += 1
                run178._write_batch(out_path, records)
                continue
        for slot, (row, state) in enumerate(zip(rows, states)):
            if (row["problem_id"], arm) in existing:
                # A valid prior row is never rewritten; the whole chunk still ran in its
                # fixed slot so batch shape and slots stay identical across arms.
                continue
            ok = _valid_row({"finish_reason": state.get("finish_reason"),
                             "generated_ids": state.get("generated_ids"),
                             "placed_id": state.get("placed_id")})
            if not ok:
                records.append(_error_record(row, arm, config, batch_index, slot, batch_size,
                                             "invalid completion", regenerated))
                failed += 1
                continue
            records.append(_record(row, state, arm, config, batch_index, slot, batch_size,
                                   regenerated))
            written += 1
        run178._write_batch(out_path, records)
    return {"written": written, "failed": failed}


def run(args, loader=None, config=None):
    """Public entry used by the CLI and the tiny CPU smoke.

    ``config`` may carry ``tokenizer``, ``model_object``, ``reference_model``,
    ``traces``, ``problems``, ``out``, ``device``, ``dtype``, ``max_new_tokens``,
    ``batch``, ``limit`` and ``gates`` (bool).  ``model`` stays the model id string.
    Everything omitted is loaded from the CLI arguments.
    """
    config = dict(config or {})
    device = str(config.get("device", getattr(args, "device", "cpu")))
    out_dir = Path(config.get("out", getattr(args, "out", DEFAULT_OUT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "arms.jsonl"
    batch = int(config.get("batch", getattr(args, "batch", BATCH)))
    max_new_tokens = int(config.get("max_new_tokens", getattr(args, "max_new_tokens", MAX_NEW_TOKENS)))
    limit = config.get("limit", getattr(args, "limit", None))
    want_gates = bool(config.get("gates", True))
    model_id = str(config.get("model", getattr(args, "model", MODEL)))
    revision = str(config.get("revision", getattr(args, "revision", REVISION)))

    tokenizer = config.get("tokenizer")
    model = config.get("model_object")
    if model is None:
        load = loader or load_model
        try:
            tokenizer, model = load(model_id, revision, device, config.get("dtype"))
        except TypeError:  # a loader written for Part 178's three-argument form
            tokenizer, model = load(model_id, revision, device)
    if tokenizer is None:
        raise ValueError("a tokenizer is required")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    reference_model = config.get("reference_model")
    if reference_model is None and want_gates:
        if str(device) == "cpu" and config.get("dtype") in (None, "fp32"):
            # The comparison is degenerate on CPU float32; running it anyway exercises
            # the code path and cannot disagree.  BUILD.md says so.
            reference_model = model
        else:
            load = loader or load_model
            try:
                _tokenizer_ignored, reference_model = load(model_id, revision, "cpu", "fp32")
            except TypeError:
                _tokenizer_ignored, reference_model = load(model_id, revision, "cpu")

    traces = config.get("traces")
    if traces is None:
        traces = read_traces(getattr(args, "traces", DEFAULT_TRACES))
    else:
        traces = list(traces)
    for trace in traces:
        if str(trace.get("model")) != model_id or str(trace.get("revision")) != revision:
            raise ValueError(
                f"trace {trace.get('problem_id')} is from {trace.get('model')}@"
                f"{trace.get('revision')}, not the pinned {model_id}@{revision}")
    problems_by_id = config.get("problems")
    if problems_by_id is None:
        problems_by_id = load_problems(getattr(args, "problems", DEFAULT_PROBLEMS))

    prepared, preparation = prepare_rows(traces, problems_by_id, tokenizer, limit=limit)
    counts = preparation["counts"]

    gates = {}
    gate2_applicable = counts["traces"] >= MIN_TRACES_FOR_GATE2
    gate2_passed = ((not gate2_applicable) or counts["cuts"] >= MIN_CUTS) and counts["cuts"] > 0
    gates["gate2_cut_yield"] = {"passed": bool(gate2_passed), "applicable": gate2_applicable,
                                "traces": counts["traces"], "cuts": counts["cuts"],
                                "required": MIN_CUTS if gate2_applicable else 1}
    drop_share = counts["dropped"] / counts["cuts"] if counts["cuts"] else 0.0
    gates["gate1_placed_ids"] = {"passed": drop_share <= DROP_LIMIT, "dropped": counts["dropped"],
                                 "candidates": counts["cuts"], "share": drop_share,
                                 "limit": DROP_LIMIT,
                                 "dropped_rows": preparation["dropped"]}
    sampler_fixtures = run178.gate4_sampler_fixtures()
    gates["sampler_fixtures"] = {"passed": bool(sampler_fixtures["passed"]),
                                 "fixtures": sampler_fixtures["fixtures"]}
    if want_gates and prepared:
        gates["gate3_bf16_vs_cpu"] = gate3_forward_check(model, reference_model, prepared, device, pad_id)
    else:
        # Review finding 8: a skipped Gate 3 is not a passed gate.  None is refused by
        # score179.gates_ok, so a gates=False run can never be scored as registered.
        gates["gate3_bf16_vs_cpu"] = {"passed": None, "skipped": True,
                                      "reason": "no prepared rows or gates disabled"}

    required = ["gate2_cut_yield", "gate1_placed_ids", "sampler_fixtures", "gate3_bf16_vs_cpu"]
    failed_gates = [name for name in required if not gates[name].get("passed")]
    if failed_gates:
        summary = _summary(args, config, model_id, revision, device, prepared, preparation,
                           gates, out_dir, out_path, None)
        _write_json(out_dir / "run_summary.json", summary)
        raise GateFailure(f"registered gate(s) failed before generation: {failed_gates}")

    rank_and_probability(model, prepared, device, pad_id, batch)

    design_hash = design_sha256()
    dtype = config.get("dtype") or _dtype_name(device, config)
    fingerprint = config_fingerprint(model_id, revision, max_new_tokens, batch, design_hash,
                                     dtype=dtype, device=device, attn=ATTN)
    arm_config = {"model": model_id, "revision": revision,
                  "dtype": dtype,
                  "tokenizer": tokenizer, "max_new_tokens": max_new_tokens,
                  "batch": batch, "fingerprint": fingerprint,
                  "design_sha256": design_hash}
    existing = _existing_keys(out_path, fingerprint)
    started = time.perf_counter()

    # Design Gate 5, in the order the design states it: O and O2 on the first 16 prepared
    # rows first, with the same seed, slots and batch shape they get in the full run, and
    # only after O2 == O does the rest of O and W/S/T proceed (review finding 2).  At the
    # pinned batch of 16 this head is exactly the first full-run chunk; at a smaller batch
    # it is the first full-run chunks, so every slot and shape is unchanged.
    gate5_rows = prepared[:min(GATE_ROWS, len(prepared))]
    arm_results = {}
    o_head = {"written": 0, "failed": 0}
    o2_result = {"written": 0, "failed": 0}
    if gate5_rows:
        o_head = _run_arm(model, tokenizer, gate5_rows, "O", out_path, device, pad_id,
                          arm_config, existing, batch=batch, max_new_tokens=max_new_tokens)
        existing = _existing_keys(out_path, fingerprint)  # the head rows are now reusable
        o2_result = _run_arm(model, tokenizer, gate5_rows, O2_ARM, out_path, device, pad_id,
                             arm_config, existing, batch=batch, max_new_tokens=max_new_tokens)
    arm_results["O_head"] = o_head
    arm_results[O2_ARM] = o2_result

    gate5 = _gate5_check(out_path, [row["problem_id"] for row in gate5_rows])
    gates["gate5_same_token"] = gate5
    if not gate5["passed"]:
        seconds = max(time.perf_counter() - started, 1e-9)
        summary = _summary(args, config, model_id, revision, device, prepared, preparation,
                           gates, out_dir, out_path,
                           {"seconds": seconds, "arms": arm_results,
                            "max_new_tokens": max_new_tokens, "batch": batch,
                            "config_fingerprint": fingerprint, "design_sha256": design_hash})
        _write_json(out_dir / "run_summary.json", summary)
        raise GateFailure(f"Gate 5 failed before the full run: {gate5['mismatches']}")

    # Gate 5 passed: the rest of O (the head chunks are skipped as complete) and W/S/T.
    for arm in ARMS:
        arm_results[arm] = _run_arm(model, tokenizer, prepared, arm, out_path, device, pad_id,
                                    arm_config, existing, batch=batch,
                                    max_new_tokens=max_new_tokens)
    seconds = max(time.perf_counter() - started, 1e-9)
    summary = _summary(args, config, model_id, revision, device, prepared, preparation, gates,
                       out_dir, out_path, {"seconds": seconds, "arms": arm_results,
                                           "max_new_tokens": max_new_tokens, "batch": batch,
                                           "config_fingerprint": fingerprint,
                                           "design_sha256": design_hash})
    _write_json(out_dir / "run_summary.json", summary)
    return summary


def _gate5_check(out_path, problem_ids):
    """Design Gate 5: O2 must equal O token for token on every O2 row."""
    rows = run178._read_jsonl(out_path)
    by_key = {(str(row.get("problem_id")), str(row.get("arm"))): row for row in rows}
    mismatches, missing = [], []
    for problem_id in problem_ids:
        left = by_key.get((problem_id, "O"))
        right = by_key.get((problem_id, O2_ARM))
        if not left or not right or not _valid_row(left) or not _valid_row(right):
            missing.append(problem_id)
            continue
        if list(map(int, left["generated_ids"])) != list(map(int, right["generated_ids"])):
            mismatches.append({"problem_id": problem_id,
                               "o": list(map(int, left["generated_ids"][:32])),
                               "o2": list(map(int, right["generated_ids"][:32]))})
    passed = not mismatches and not missing
    return {"passed": bool(passed), "rows": len(problem_ids), "mismatches": mismatches,
            "missing": missing}


def _dtype_name(device, config):
    if config.get("dtype"):
        return str(config["dtype"])
    return "bf16" if str(device).startswith("xpu") else "fp32"


def _summary(args, config, model_id, revision, device, prepared, preparation, gates,
             out_dir, out_path, run_info):
    counts = dict(preparation["counts"])
    limit = config.get("limit", getattr(args, "limit", None))
    max_new_tokens = int(config.get("max_new_tokens",
                                    getattr(args, "max_new_tokens", MAX_NEW_TOKENS)))
    batch = int(config.get("batch", getattr(args, "batch", BATCH)))
    design_hash = design_sha256()
    summary = {
        "part": 179, "model": model_id, "revision": revision,
        "attn_implementation": ATTN, "device": str(device),
        "dtype": config.get("dtype") or _dtype_name(device, config),
        "max_new_tokens": max_new_tokens, "batch": batch,
        "traces": counts["traces"], "limit": None if limit is None else int(limit),
        "registered_run": bool(limit is None and counts["traces"] >= MIN_TRACES_FOR_GATE2),
        "registered_traces": MIN_TRACES_FOR_GATE2,
        "design": {"version": "v4.6", "registered_sha256": DESIGN_SHA256_REGISTERED,
                   "current_sha256": design_hash, "path": str(DESIGN_PATH),
                   "amended": design_hash != DESIGN_SHA256_REGISTERED},
        "cuts": counts["cuts"], "excluded": counts["excluded"],
        "dropped": counts["dropped"], "assigned": counts["assigned"],
        "skip_totals": counts["skip_totals"],
        "excluded_rows": preparation["excluded"],
        "assigned_problems": [row["problem_id"] for row in prepared],
        "cut_table": dict(Counter(row["cut_kind"] for row in prepared)),
        "leading_form_table": dict(Counter(row["leading_form"] for row in prepared)),
        "gates": gates,
        "presence_penalty": run178.PRESENCE_PENALTY, "temperature": run178.TEMPERATURE,
        "top_k": run178.TOP_K, "top_p": run178.TOP_P,
        "seed_definition": "SHA-256 of compact JSON [problem_id], first 8 bytes, mod 2**63-1",
        "out": str(out_path),
    }
    if run_info:
        summary.update(run_info)
    return summary


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def load_model(model_id, revision, device, dtype=None):
    """Load the pinned model with eager attention; bf16 on the Arc, float32 on CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype is None:
        dtype = "bf16" if str(device).startswith("xpu") else "fp32"
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[str(dtype)]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"revision": revision, "dtype": torch_dtype, "device_map": {"": device},
              "attn_implementation": ATTN}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
    model.eval()
    model.requires_grad_(False)
    return tokenizer, model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default=None)
    args = parser.parse_args(argv)
    summary = run(args)
    print(json.dumps({"cuts": summary["cuts"], "assigned": summary["assigned"],
                      "dropped": summary["dropped"],
                      "gates": {name: gate.get("passed") for name, gate in summary["gates"].items()},
                      "arms": summary.get("arms")}, ensure_ascii=True, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
