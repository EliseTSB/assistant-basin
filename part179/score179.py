#!/usr/bin/env python3
"""Part 179 scorer: every outcome, table and registered verdict. (Design: Outcomes, Predictions, Reading rules)

The scorer reads only the runner's JSONL (one row per problem and arm) and an optional
premise-label file.  It never regenerates anything.  Every number it writes comes from
the design's stated rules:

* late wait count: ``wait`` opener spans starting at continuation positions 65 to 512,
  found by ``words178.opener_spans`` on the last 200 prefix tokens plus the placed token
  plus the continuation; spans are masked by token position and the placed token's own
  span is never counted;
* old-number share: maximal digit strings (decimals kept, leading zeros dropped) in the
  first 64 continuation tokens, and the share that already occur anywhere in the prefix;
* percentile intervals by the order statistic rule (seed 179, 2,000 resamples), never
  interpolated, plus infinity sorted last and undefined dropped; more than 2.5% nonfinite
  resamples makes the estimate unread;
* pooled old-number resamples with a zero pooled number count are redrawn;
* every prediction's disjoint held / failed / inconclusive / unread rule.

A verdict the scorer cannot compute is ``inconclusive`` or ``unread``, never held.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # python -I leaves script folders off sys.path
from part178 import words178  # noqa: E402

DESIGN_VERSION = "v4.6"
# The registered hash (the design at registration, before Amendments 1 and 2).  The current
# worktree file's sha256 is computed at run time and recorded beside it (review finding 7).
DESIGN_SHA256 = "28d4e9c6c9236864ef8560b0334d724117b7d0db60a72363b1dd127f524192d1"
DESIGN_PATH = ROOT / "PART179-DESIGN.md"
MIN_REGISTERED_TRACES = 200
SEED = 179
REPS = 2000
NONFINITE_LIMIT = 0.025
MIN_NUMBERS = 300
LATE_FIRST_INDEX = 64          # 0-based index of continuation position 65
WINDOW_END = 512               # positions 65..512, 448 scheduled positions
CONTEXT_PREFIX_TOKENS = 200
ARMS = ("O", "W", "S", "T")
PREDICTION_KEYS = ("179.1", "179.2", "179.3", "179.4", "179.5",
                   "179.W1", "179.W2", "179.W4", "179.W3")
EXCLUDED_ORIGINAL_WORDS = frozenset(("wait", "so", "then"))
DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CACHED_SNAPSHOT = "/mnt/e/neuron-probe/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots"

# The design pins the whole generation rig (Method): 512 new tokens per arm at batch 16,
# Qwen3.5-0.8B at the pinned revision, bf16, eager attention, and Part 178's sampler
# (presence penalty 1.5, temperature 0.6, top-k 20, top-p 0.95).  A summary that records
# any other value is not the registered run, whatever its trace count (code review r2, F1):
# 179.1/179.2/179.3 are defined on positions 65-512 and are silently unread on a short run.
REGISTERED_GENERATION = {
    "model": DEFAULT_MODEL,
    "revision": DEFAULT_REVISION,
    "max_new_tokens": 512,
    "batch": 16,
    "dtype": "bf16",
    "attn_implementation": "eager",
    "presence_penalty": 1.5,
    "temperature": 0.6,
    "top_k": 20,
    "top_p": 0.95,
}


# --------------------------------------------------------------------------------------
# Reading and decoding
# --------------------------------------------------------------------------------------
def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def write_json(path, value):
    """Write strict JSON atomically, so an interrupted writer cannot leave half a file.

    The reader and premise files are optional inputs to the scorer; the reader stage writes
    them while the run is live, so a write that is cut off must leave either the old file or
    the new one, never a prefix that makes ``read_json`` raise (code review r2, F4).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(json_safe(value), ensure_ascii=True, indent=2) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def json_safe(value):
    """Convert floats for strict JSON: +inf becomes the string "Infinity" (Part 165)."""
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def _repo_relative(path):
    try:
        return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).name


def design_provenance(path=None):
    """Both design hashes: the registered v4.6 one and the live amended file's (finding 7)."""
    path = Path(path or DESIGN_PATH)
    current = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return {"version": DESIGN_VERSION, "sha256": DESIGN_SHA256,
            # Relative to the repository root, so a rescore on another machine is byte-identical
            # (the first published score.json carried this machine's absolute path; 2026-12-02).
            "registered_sha256": DESIGN_SHA256, "current_path": _repo_relative(path),
            "current_sha256": current,
            "amended": None if current is None else current != DESIGN_SHA256}


def _generation_mismatches(summary):
    """Every pinned generation field the summary does not record at its registered value."""
    mismatches = []
    for key, expected in REGISTERED_GENERATION.items():
        recorded = summary.get(key)
        if recorded is None:
            mismatches.append(f"{key} is not recorded (the registered value is {expected!r})")
            continue
        if isinstance(expected, str):
            matches = str(recorded) == expected
        elif isinstance(expected, int):
            try:
                matches = int(recorded) == expected
            except (TypeError, ValueError):
                matches = False
        else:  # the sampler settings are floats
            try:
                matches = float(recorded) == float(expected)
            except (TypeError, ValueError):
                matches = False
        if not matches:
            mismatches.append(f"{key} is {recorded!r}, not {expected!r}")
    return mismatches


def registered_run_status(summary):
    """Is this the registered 200-trace run under the pinned generation config?

    (Review findings r1-1 and r2-F1.)  A verdict may be other than ``unread`` only when
    Gate 2 was applicable and passed, or when the summary carries an explicit
    ``registered_run`` flag, and in either case only when the summary records the
    registered trace count *and* every pinned generation field: 512 new tokens per arm,
    batch 16, the pinned model and revision, bf16, eager attention and Part 178's sampler.
    A 16-trace pilot, a 200-trace run with a 64-token cap, and an fp32 or sdpa run are
    therefore all unscorable, and any mismatch gives nine ``unread``.
    """
    summary = summary or {}
    gate2 = (summary.get("gates") or {}).get("gate2_cut_yield") or {}
    traces = summary.get("traces")
    if traces is not None:
        try:
            traces = int(traces)
        except (TypeError, ValueError):
            return False, f"the run records an unreadable trace count: {traces!r}"
        if traces < MIN_REGISTERED_TRACES:
            return False, (f"the run has {traces} traces, fewer than the registered "
                           f"{MIN_REGISTERED_TRACES}")
    mismatches = _generation_mismatches(summary)
    if mismatches:
        return False, ("not the pinned 512-token/batch-16 bf16-eager registered run: "
                       + "; ".join(mismatches))
    if summary.get("registered_run") is True:
        return True, None
    if gate2.get("applicable") is not True:
        return False, ("Gate 2 is not applicable: this is not the registered 200-trace run "
                       "(a pilot or a --limit run is not scorable)")
    if gate2.get("passed") is not True:
        return False, "Gate 2 did not pass"
    return True, None


def decode(tokenizer, ids):
    try:
        return tokenizer.decode(list(map(int, ids)), skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(list(map(int, ids)))


def visible_continuation(row):
    """The continuation's text tokens: a trailing genuine end token is not a thought token."""
    ids = [int(value) for value in row.get("generated_ids") or []]
    ended = row.get("ended_token_id")
    if ended is not None and ids and ids[-1] == int(ended):
        ids = ids[:-1]
    return ids


# --------------------------------------------------------------------------------------
# Gate 4: the number reader
# --------------------------------------------------------------------------------------
# A number is a maximal run of digits with an optional decimal point between digits and
# optional comma-grouped thousands.  Commas are removed, leading zeros are dropped from
# the integer part, and the fractional part is kept as written.  This reading is stated in
# BUILD.md; it is the design's "maximal digit strings, decimals kept, leading zeros
# dropped" with the comma case (a Gate 4 fixture) settled as one thousand, not "1"+"0".
NUMBER_RE = re.compile(
    r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)(?!\.\d)")


def numbers_in_text(text):
    """Return the design's numbers in one text, in order (Gate 4)."""
    values = []
    for match in NUMBER_RE.finditer(str(text or "")):
        raw = match.group(0).replace(",", "")
        if "." in raw:
            whole, fraction = raw.split(".", 1)
            whole = whole.lstrip("0") or "0"
            values.append(whole + "." + fraction)
        else:
            values.append(raw.lstrip("0") or "0")
    return values


# --------------------------------------------------------------------------------------
# Gate 6: scoring context and late-window counts
# --------------------------------------------------------------------------------------
def scoring_context(prefix_ids, placed_id, continuation_ids, tokenizer,
                    window=CONTEXT_PREFIX_TOKENS):
    """Find opener spans on the last 200 prefix tokens + placed token + continuation.

    Spans are masked by their starting token's position: a span is a continuation opener
    only when it starts at or after continuation index 0.  A span starting at the placed
    token (index -1) and any prefix span are dropped, which is the design's "placed
    token's own opener span is never counted".
    """
    tail = list(prefix_ids)[-int(window):]
    context_ids = tail + [int(placed_id)] + list(continuation_ids)
    text = decode(tokenizer, context_ids)
    ids, offsets = words178.token_offsets(text, tokenizer, kept_ids=context_ids)
    if ids != context_ids:
        raise ValueError("scoring context offsets did not retain the context ids")
    base = len(tail) + 1
    events = []
    for span in words178.opener_spans(text):
        token_index = int(words178._token_for_char(offsets, int(span["start"])))
        events.append({"word": span["word"], "token_index": token_index,
                       "cont_index": token_index - base,
                       "char_start": int(span["start"])})
    return {"text": text, "context_ids": context_ids, "events": events,
            "continuation_offset": base, "prefix_tail_length": len(tail)}


def window_counts(events, continuation_length):
    """Late (positions 65-512) and first-64 counts, with the placed span already excluded."""
    late = [event for event in events
            if LATE_FIRST_INDEX <= event["cont_index"] < WINDOW_END]
    first = [event for event in events if 0 <= event["cont_index"] < LATE_FIRST_INDEX]
    return {
        "late_wait": sum(1 for event in late if event["word"] == "wait"),
        "late_openers": len(late),
        "late_tokens": max(0, min(int(continuation_length), WINDOW_END) - LATE_FIRST_INDEX),
        "first64_wait": sum(1 for event in first if event["word"] == "wait"),
        "first64_openers": len(first),
        "first64_tokens": min(int(continuation_length), LATE_FIRST_INDEX),
    }


def row_metrics(row, tokenizer):
    """One scored row: window counts, numbers and the descriptive thought length."""
    continuation = visible_continuation(row)
    context = scoring_context(row.get("prefix_ids") or [], row.get("placed_id"), continuation,
                              tokenizer)
    counts = window_counts(context["events"], len(continuation))
    number_text = decode(tokenizer, continuation[:LATE_FIRST_INDEX])
    prefix_text = decode(tokenizer, row.get("prefix_ids") or [])
    row_numbers = numbers_in_text(number_text)
    prefix_numbers = set(numbers_in_text(prefix_text))
    thought_lengths = [event["cont_index"] + 1 for event in context["events"]
                       if event["cont_index"] >= 0]
    counts.update({
        "problem_id": str(row.get("problem_id")),
        "arm": str(row.get("arm")),
        "continuation_length": len(continuation),
        "ended": row.get("finish_reason") == "end-of-turn",
        "finish_reason": row.get("finish_reason"),
        "n_numbers": len(row_numbers),
        "n_old": sum(1 for value in row_numbers if value in prefix_numbers),
        "has_number": bool(row_numbers),
        "thought_length": min(thought_lengths) if thought_lengths else None,
        "placed_id_in_prefix": bool(row.get("placed_id_in_prefix")),
        "cut_kind": row.get("cut_kind"),
        "leading_form": row.get("leading_form"),
        "original_word": row.get("original_word"),
        "placed_id": row.get("placed_id"),
    })
    return counts


# --------------------------------------------------------------------------------------
# Bootstrap and order statistics
# --------------------------------------------------------------------------------------
def ceil_rank(q, n):
    """1-indexed order-statistic rank, ceil(q * n)."""
    return max(1, int(math.ceil(float(q) * int(n))))


def order_stat_interval(values):
    """Two order statistics, never interpolated; None dropped, +inf sorted last."""
    usable = [float(value) for value in values if value is not None]
    if not usable:
        return {"lower": None, "upper": None, "n_used": 0}
    ordered = sorted(usable)  # Python sorts +inf after every finite value
    n = len(ordered)
    lower_rank = min(ceil_rank(0.025, n), n)
    upper_rank = min(ceil_rank(0.975, n), n)
    return {"lower": ordered[lower_rank - 1], "upper": ordered[upper_rank - 1],
            "n_used": n, "lower_rank": lower_rank, "upper_rank": upper_rank}


def _draw_indices(rng, n):
    return [rng.randrange(n) for _ in range(n)]


def summarise_ratio_samples(point, samples, *, reps, seed, comparator_zero=False):
    """Apply the design's finite-sample rule to already-drawn ratio resamples.

    ``samples`` has one entry per scheduled resample: a float, ``None`` for undefined
    (both counts zero), or +inf (positive numerator, zero comparator).  Explicit so the
    fixtures can pin exactly 50 nonfinite of 2,000 (read) and 51 (unread).
    """
    result = {"replicates": int(reps), "seed": int(seed), "ci95": None,
              "n_infinite": 0, "n_undefined": 0, "status": "unread", "reason": None,
              "point": point}
    if comparator_zero:
        result["reason"] = "full-data comparator mean is zero"
        return result
    n_infinite = sum(1 for value in samples if value is not None and
                     isinstance(value, float) and math.isinf(value))
    n_undefined = sum(1 for value in samples if value is None)
    nonfinite = n_infinite + n_undefined
    result.update({"n_infinite": n_infinite, "n_undefined": n_undefined,
                   "nonfinite_share": nonfinite / float(reps) if reps else None})
    if reps and nonfinite > NONFINITE_LIMIT * int(reps):
        result["reason"] = (f"{nonfinite} of {int(reps)} resamples are infinite or undefined "
                            f"(more than 2.5%)")
        return result
    interval = order_stat_interval(samples)
    result["ci95"] = {"lower": interval["lower"], "upper": interval["upper"],
                      "replicates": interval["n_used"], "seed": int(seed)}
    result["status"] = "read"
    return result


def ratio_bootstrap(arm_values, comparator_values, *, reps=REPS, seed=SEED):
    """Paired problem bootstrap of a ratio of mean counts (design: Outcomes, late weight).

    A resample with a positive numerator and a zero comparator is +inf; both zero is
    undefined.  The full-data comparator zero, or more than 2.5% infinite-or-undefined
    resamples, makes the estimate unread.
    """
    arm = [float(value) for value in arm_values]
    comparator = [float(value) for value in comparator_values]
    n = len(arm)
    result = {"n_problems": n, "replicates": int(reps), "seed": int(seed),
              "point": None, "paired_difference": None, "ci95": None,
              "n_infinite": 0, "n_undefined": 0, "status": "unread", "reason": None}
    if n == 0 or len(comparator) != n:
        result["reason"] = "no paired problems"
        return result
    arm_mean = sum(arm) / n
    comparator_mean = sum(comparator) / n
    result["arm_mean"] = arm_mean
    result["comparator_mean"] = comparator_mean
    result["paired_difference"] = arm_mean - comparator_mean
    if comparator_mean == 0:
        result["reason"] = "full-data comparator mean is zero"
        return result
    result["point"] = arm_mean / comparator_mean
    rng = random.Random(int(seed))
    samples = []
    for _ in range(int(reps)):
        indices = _draw_indices(rng, n)
        numerator = sum(arm[index] for index in indices) / n
        denominator = sum(comparator[index] for index in indices) / n
        if denominator > 0:
            samples.append(numerator / denominator)
        elif numerator > 0:
            samples.append(float("inf"))
        else:
            samples.append(None)
    summary = summarise_ratio_samples(result["point"], samples, reps=reps, seed=seed)
    result.update({key: summary[key] for key in
                   ("ci95", "n_infinite", "n_undefined", "nonfinite_share", "status", "reason")
                   if key in summary})
    return result


def share_bootstrap(arm_old, arm_numbers, comparator_old, comparator_numbers, *,
                    reps=REPS, seed=SEED, redraw_limit=1000):
    """Paired problem bootstrap of a pooled old-number share difference.

    Design: "a resample whose pooled number count is zero is redrawn; a full-data pooled
    count of zero makes that outcome unread."  A replicate that exhausts ``redraw_limit``
    attempts is kept as undefined and counted against the 2.5% rule (a conservative
    reading, stated in BUILD.md).
    """
    old_a = [float(value) for value in arm_old]
    num_a = [float(value) for value in arm_numbers]
    old_c = [float(value) for value in comparator_old]
    num_c = [float(value) for value in comparator_numbers]
    n = len(old_a)
    result = {"n_problems": n, "replicates": int(reps), "seed": int(seed),
              "point": None, "ci95": None, "status": "unread", "reason": None,
              "arm_old": int(sum(old_a)), "arm_numbers": int(sum(num_a)),
              "comparator_old": int(sum(old_c)), "comparator_numbers": int(sum(num_c)),
              "n_redrawn": 0, "n_undefined": 0}
    if n == 0 or not (len(num_a) == len(old_c) == len(num_c) == n):
        result["reason"] = "no paired problems"
        return result
    if result["arm_numbers"] == 0 or result["comparator_numbers"] == 0:
        result["reason"] = "full-data pooled number count is zero"
        return result
    result["arm_share"] = result["arm_old"] / result["arm_numbers"]
    result["comparator_share"] = result["comparator_old"] / result["comparator_numbers"]
    result["point"] = result["arm_share"] - result["comparator_share"]
    rng = random.Random(int(seed))
    samples, redrawn, undefined = [], 0, 0
    for _ in range(int(reps)):
        for attempt in range(int(redraw_limit)):
            indices = _draw_indices(rng, n)
            pooled_a = sum(num_a[index] for index in indices)
            pooled_c = sum(num_c[index] for index in indices)
            if pooled_a > 0 and pooled_c > 0:
                if attempt:
                    redrawn += 1
                samples.append(sum(old_a[index] for index in indices) / pooled_a -
                               sum(old_c[index] for index in indices) / pooled_c)
                break
        else:
            samples.append(None)
            undefined += 1
    result["n_redrawn"] = redrawn
    result["n_undefined"] = undefined
    if reps and undefined > NONFINITE_LIMIT * int(reps):
        result["reason"] = f"{undefined} of {int(reps)} resamples could not be redrawn"
        return result
    interval = order_stat_interval(samples)
    result["ci95"] = {"lower": interval["lower"], "upper": interval["upper"],
                      "replicates": interval["n_used"], "seed": int(seed)}
    result["status"] = "read"
    return result


# --------------------------------------------------------------------------------------
# Prediction rules (pure functions; each is tested on both sides of every bar)
# --------------------------------------------------------------------------------------
def rule_179_1(point, lower, upper):
    if point is None or lower is None or upper is None:
        return "unread"
    if point >= 1.25 and lower > 1.0:
        return "held"
    if upper < 1.25:
        return "failed"
    return "inconclusive"


rule_w1 = rule_179_1


def rule_179_2(ws, wt):
    """Both W/S and W/T must meet 179.1's held rule; failed if either upper is below 1.25."""
    if ws is None or wt is None:
        return "unread"
    if (ws["point"] is not None and ws["lower"] is not None and
            wt["point"] is not None and wt["lower"] is not None and
            ws["point"] >= 1.25 and ws["lower"] > 1.0 and
            wt["point"] >= 1.25 and wt["lower"] > 1.0):
        return "held"
    if (ws["upper"] is not None and ws["upper"] < 1.25) or \
            (wt["upper"] is not None and wt["upper"] < 1.25):
        return "failed"
    return "inconclusive"


def rule_179_3(lower, upper):
    if lower is None or upper is None:
        return "unread"
    if lower >= 0.67 and upper <= 1.5:
        return "held"
    if upper < 0.67 or lower > 1.5:
        return "failed"
    return "inconclusive"


def rule_179_4(point, lower, upper, n_w, n_o):
    if min(n_w, n_o) < MIN_NUMBERS:
        return "unread"
    if point is None or lower is None or upper is None:
        return "unread"
    if point >= 0.10 and lower > 0:
        return "held"
    if upper < 0.10:
        return "failed"
    return "inconclusive"


def rule_179_5(lower, upper, n_t, n_o):
    if min(n_t, n_o) < MIN_NUMBERS:
        return "unread"
    if lower is None or upper is None:
        return "unread"
    if lower >= -0.10 and upper <= 0.10:
        return "held"
    if upper < -0.10 or lower > 0.10:
        return "failed"
    return "inconclusive"


def rule_w2(wo, ws):
    """Weaver's frozen three-step rule, checked in that order.

    (1) failed if the W/S interval lies entirely inside [0.9, 1.1], checked first;
    (2) held if the W/S lower bound exceeds 1.1 and W/O point minus W/S point is at least
    half the W/S interval width;
    (3) otherwise inconclusive.  A zero-width W/S interval with W/O equal to W/S is held
    under this literal rule (Alden's fixture) and the raw gap is reported.
    """
    if wo is None or ws is None:
        return "unread"
    lower, upper = ws.get("lower"), ws.get("upper")
    if lower is None or upper is None:
        return "unread"
    if lower >= 0.9 and upper <= 1.1:
        return "failed"
    point_wo, point_ws = wo.get("point"), ws.get("point")
    width = upper - lower
    if (point_wo is not None and point_ws is not None and
            math.isfinite(point_wo) and math.isfinite(point_ws) and
            math.isfinite(width) and lower > 1.1 and
            (point_wo - point_ws) >= 0.5 * width):
        return "held"
    return "inconclusive"


def rule_w4(point, lower, upper, n_w, n_o):
    """Weaver: the same W/O old-number difference, claimed below 0.10."""
    if min(n_w, n_o) < MIN_NUMBERS:
        return "unread"
    if point is None or lower is None or upper is None:
        return "unread"
    if point < 0.10 and upper < 0.10:
        return "held"
    if point >= 0.10 and lower > 0:
        return "failed"
    return "inconclusive"


def w2_detail(wo, ws):
    """The raw gap and clauses W2 reports beside its verdict."""
    if wo is None or ws is None:
        return {"raw_gap_WO_minus_WS": None, "WS_interval_width": None,
                "clause_WS_above_1.0": None, "clause_smaller_than_WO": None}
    gap = wo["point"] - ws["point"]
    return {"raw_gap_WO_minus_WS": gap,
            "WS_interval_width": ws["upper"] - ws["lower"],
            "clause_WS_above_1.0": ws["point"] > 1.0,
            "clause_smaller_than_WO": gap > 0}


def rule_w3(point, lower, upper, n_w, n_s, n_t):
    """Weaver: S above T on old-number share, computed as the paired S minus T difference.

    ``held`` needs the whole claim: point above 0 and the lower bound above 0.  ``failed``
    is the stated falsifier: W-T at most W-S, i.e. S-T at most 0 on the point estimate.
    """
    if min(n_w, n_s, n_t) < MIN_NUMBERS:
        return "unread"
    if point is None or lower is None:
        return "unread"
    if point > 0 and lower > 0:
        return "held"
    if point <= 0:
        return "failed"
    return "inconclusive"


# --------------------------------------------------------------------------------------
# Run loading and tables
# --------------------------------------------------------------------------------------
def _valid_run_row(row):
    return (row.get("status", "ok") == "ok" and
            row.get("finish_reason") in ("end-of-turn", "cap") and
            isinstance(row.get("generated_ids"), list) and row.get("placed_id") is not None and
            isinstance(row.get("prefix_ids"), list) and row.get("prefix_ids"))


def load_run(run_path):
    """Read one run directory (or arms.jsonl) and return rows plus its summary."""
    path = Path(run_path)
    if path.is_dir():
        rows = read_jsonl(path / "arms.jsonl")
        summary = read_json(path / "run_summary.json")
    else:
        rows = read_jsonl(path)
        summary = read_json(path.parent / "run_summary.json")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("problem_id")), str(row.get("arm")))].append(row)
    if summary:
        assigned = [str(value) for value in summary.get("assigned_problems") or []]
    else:
        assigned = sorted({problem_id for problem_id, _arm in grouped})
    return {"rows": rows, "grouped": grouped, "summary": summary, "assigned": assigned}


def build_tables(loaded, tokenizer):
    """Per arm and problem, the scored row or a status; plus the arm's missing list."""
    assigned = list(loaded["assigned"])
    grouped = loaded["grouped"]
    tables, statuses = {}, {}
    for arm in ARMS:
        table, missing, failed, duplicate = {}, [], [], []
        for problem_id in assigned:
            candidates = grouped.get((problem_id, arm), [])
            valid = [row for row in candidates if _valid_run_row(row)]
            if len(valid) > 1:
                duplicate.append(problem_id)
                table[problem_id] = None
                continue
            if not valid:
                if candidates:
                    failed.append(problem_id)
                else:
                    missing.append(problem_id)
                table[problem_id] = None
                continue
            table[problem_id] = row_metrics(valid[0], tokenizer)
        readable = not missing and not failed and not duplicate
        statuses[arm] = {
            "missing": missing, "failed": failed, "duplicate": duplicate,
            "readable": readable,
            "reason": None if readable else
            f"arm {arm}: {len(missing)} missing, {len(failed)} failed, "
            f"{len(duplicate)} duplicated problem(s)",
        }
        tables[arm] = table
    return tables, statuses


class Estimator:
    """Cached paired estimates on any problem subset; one seed for every interval."""

    def __init__(self, tables, reps=REPS, seed=SEED):
        self.tables = tables
        self.reps = int(reps)
        self.seed = int(seed)
        self._ratio_cache = {}
        self._share_cache = {}

    def ratio(self, arm, comparator, problems):
        key = (arm, comparator, tuple(problems))
        if key not in self._ratio_cache:
            arm_values = [self.tables[arm][problem_id]["late_wait"] for problem_id in problems]
            comp_values = [self.tables[comparator][problem_id]["late_wait"]
                           for problem_id in problems]
            self._ratio_cache[key] = ratio_bootstrap(
                arm_values, comp_values, reps=self.reps, seed=self.seed)
        return self._ratio_cache[key]

    def share(self, arm, comparator, problems, extra_arms=()):
        key = (arm, comparator, tuple(problems), tuple(extra_arms))
        if key not in self._share_cache:
            result = share_bootstrap(
                [self.tables[arm][problem_id]["n_old"] for problem_id in problems],
                [self.tables[arm][problem_id]["n_numbers"] for problem_id in problems],
                [self.tables[comparator][problem_id]["n_old"] for problem_id in problems],
                [self.tables[comparator][problem_id]["n_numbers"] for problem_id in problems],
                reps=self.reps, seed=self.seed)
            result["extra_arm_counts"] = {
                extra: sum(self.tables[extra][problem_id]["n_numbers"] for problem_id in problems)
                for extra in extra_arms}
            self._share_cache[key] = result
        return self._share_cache[key]


def _prediction(name, estimate, verdict, rule, *, unread=None, extra=None):
    return {"prediction": name, "estimate": estimate, "verdict": verdict, "rule": rule,
            "unread_reason": unread, "extra": extra or {}}


def _estimate_summary(result):
    if result is None:
        return None
    return {key: result.get(key) for key in
            ("point", "paired_difference", "ci95", "n_problems", "status", "reason",
             "n_infinite", "n_undefined", "n_redrawn", "arm_old", "arm_numbers",
             "comparator_old", "comparator_numbers", "arm_share", "comparator_share",
             "arm_mean", "comparator_mean")}


def _subset_name(key):
    if key == "full":
        return "full assigned set"
    if key == "exclude_original_wait_so_then":
        return "original word not Wait/So/Then"
    return "original word not in Part 178's reflection family"


# --------------------------------------------------------------------------------------
# Premise check
# --------------------------------------------------------------------------------------
PREMISE_UNREADABLE = {"outcome": "premise check", "status": "not run",
                      "counts": None, "branch": "not run"}
READER_UNREADABLE = {"outcome": "reader description", "status": "not collected",
                     "by_arm": None, "calibration": None}


def premise_row(path):
    """The premise check is the outcome table's first row (design: Limits, Weaver)."""
    if not path or not Path(path).is_file():
        return {"outcome": "premise check", "status": "not run",
                "detail": "no reader labels file was given or it does not exist",
                "counts": None, "branch": "not run"}
    payload = read_json(path)
    if isinstance(payload, dict):
        items = payload.get("labels", payload.get("items", payload.get("rows", [])))
    else:
        items = payload
    counts = Counter()
    unknown = 0
    if isinstance(items, dict):
        items = list(items.values())
    for item in items or []:
        label = item.get("label") if isinstance(item, dict) else item
        label = str(label).strip().casefold() if label is not None else ""
        if label in ("yes", "no", "unclear"):
            counts[label] += 1
        else:
            unknown += 1
    yes, no, unclear = counts["yes"], counts["no"], counts["unclear"]
    if yes >= 20:
        branch = "coherence at the cut established"
    elif no > 20:
        branch = "traces mostly rated incoherent"
    else:
        branch = "coherence at the cut not established"
    return {"outcome": "premise check", "status": "run",
            "counts": {"yes": yes, "no": no, "unclear": unclear, "unknown": unknown,
                       "n": yes + no + unclear + unknown},
            "branch": branch,
            "rule": "yes>=20 established; else no>20 mostly incoherent; else not established",
            "note": "a positive result is about the emitted text, not about hesitation"}


def reader_outcome_row(path):
    """The descriptive two-reader outcome, produced by reader179.py, or not collected.

    The reader outcome is collected only when calibration passed (neither reader all-same
    and kappa >= 0.6); reader179 writes that decision into its file and this scorer reports
    it without re-deriving it.  A missing file is reported as not collected, never as an
    empty result.
    """
    if not path or not Path(path).is_file():
        return {"outcome": "reader description", "status": "not collected",
                "detail": "no reader outcome file was given or it does not exist",
                "by_arm": None, "calibration": None}
    payload = read_json(path) or {}
    status = str(payload.get("status") or "not collected")
    return {"outcome": "reader description", "status": status,
            "detail": payload.get("reason"),
            "readers": payload.get("readers"),
            "calibration": payload.get("calibration"),
            "items": payload.get("items"),
            "by_arm": payload.get("by_arm"),
            "rule": "revisits only if both readers say so; an item with either reader "
                    "unread counts as neither revisits nor not; unread counted per arm"}


def _optional_row(builder, path, unreadable):
    """Build an optional descriptive row; a malformed file degrades only that row.

    The nine verdicts depend on neither the premise file nor the reader outcome, so a
    corrupt or half-written file must never abort the score (code review r2, F4).
    """
    try:
        return builder(path)
    except Exception as error:  # unreadable JSON, wrong shape, an interrupted write
        row = dict(unreadable)
        row["detail"] = f"unreadable file: {type(error).__name__}: {error}"
        return row


# --------------------------------------------------------------------------------------
# Predictions and descriptive tables
# --------------------------------------------------------------------------------------
def _arm_unread(statuses, arms):
    for arm in arms:
        status = statuses.get(arm, {})
        if not status.get("readable"):
            return status.get("reason") or f"arm {arm} is not readable"
    return None


def build_predictions(estimator, statuses, assigned, gates_ok, gates_reason):
    """Every registered prediction, with its exact disjoint rule and its estimate.

    Estimates are computed on the complete cases for the prediction's own arms.  When an
    arm has a missing or failed row the verdict is unread and that complete-case estimate
    is description only, as the design's Outcomes section requires.
    """
    predictions = {}

    def blocked():
        return "gates are not all passed" if not gates_ok else None

    def complete(arms):
        return [problem_id for problem_id in assigned
                if all(estimator.tables[arm].get(problem_id) for arm in arms)]

    def with_cases(summary, subset, reason):
        if summary is None:
            return None
        value = dict(summary)
        value["complete_cases"] = len(subset)
        value["complete_case_dropped"] = len(assigned) - len(subset)
        value["description_only"] = bool(reason)
        return value

    def add(name, estimate, verdict, rule, *, unread=None, extra=None):
        predictions[name] = _prediction(name, estimate, verdict, rule, unread=unread, extra=extra)

    def pair(result):
        if not result or result.get("status") != "read" or not result.get("ci95"):
            return None
        return {"point": result["point"], "lower": result["ci95"]["lower"],
                "upper": result["ci95"]["upper"]}

    # 179.1 and 179.W1: the same W/O late-wait ratio and the same held rule; W1's failed
    # clause is the interval entirely below 1.25, exactly 179.1's upper-bound clause.
    subset = complete(("W", "O"))
    wo = estimator.ratio("W", "O", subset)
    reason = blocked() or _arm_unread(statuses, ("W", "O"))
    wo_pair = pair(wo)
    wo_estimate = with_cases(_estimate_summary(wo), subset, reason)
    add("179.1", wo_estimate,
        "unread" if reason else rule_179_1(wo.get("point"),
                                           (wo.get("ci95") or {}).get("lower"),
                                           (wo.get("ci95") or {}).get("upper")),
        "held if point ratio >= 1.25 and lower > 1.0; failed if upper < 1.25; "
        "otherwise inconclusive", unread=reason)
    add("179.W1", wo_estimate,
        "unread" if reason else rule_w1(wo.get("point"),
                                         (wo.get("ci95") or {}).get("lower"),
                                         (wo.get("ci95") or {}).get("upper")),
        "held if point ratio >= 1.25 and lower > 1.0; failed if the interval lies "
        "entirely below 1.25; otherwise inconclusive", unread=reason)

    subset = complete(("W", "S", "T"))
    ws = estimator.ratio("W", "S", subset)
    wt = estimator.ratio("W", "T", subset)
    reason = blocked() or _arm_unread(statuses, ("W", "S", "T"))
    estimate_179_2 = {"W_over_S": _estimate_summary(ws), "W_over_T": _estimate_summary(wt),
                      "complete_cases": len(subset),
                      "complete_case_dropped": len(assigned) - len(subset),
                      "description_only": bool(reason)}
    add("179.2", estimate_179_2,
        "unread" if reason else rule_179_2(pair(ws), pair(wt)),
        "both W/S and W/T meet 179.1's held rule; failed if either upper bound < 1.25; "
        "otherwise inconclusive", unread=reason)

    subset = complete(("S", "O"))
    so = estimator.ratio("S", "O", subset)
    reason = blocked() or _arm_unread(statuses, ("S", "O"))
    so_pair = pair(so)
    add("179.3", with_cases(_estimate_summary(so), subset, reason),
        "unread" if reason else rule_179_3(so_pair and so_pair["lower"],
                                            so_pair and so_pair["upper"]),
        "held if the interval lies inside [0.67, 1.5]; failed if entirely outside; "
        "otherwise inconclusive", unread=reason,
        extra={"excludes_1.0": None if so_pair is None else
               (so_pair["lower"] > 1.0 or so_pair["upper"] < 1.0)})

    subset = complete(("W", "O"))
    share_wo = estimator.share("W", "O", subset)
    n_w = sum(estimator.tables["W"][problem_id]["n_numbers"] for problem_id in subset)
    n_o = sum(estimator.tables["O"][problem_id]["n_numbers"] for problem_id in subset)
    reason = blocked() or _arm_unread(statuses, ("W", "O"))
    share_wo_summary = with_cases(_estimate_summary(share_wo), subset, reason)
    add("179.4", share_wo_summary,
        "unread" if reason else rule_179_4(share_wo.get("point"),
                                            (share_wo.get("ci95") or {}).get("lower"),
                                            (share_wo.get("ci95") or {}).get("upper"),
                                            n_w, n_o),
        "held if point difference >= 0.10 and lower > 0; failed if upper < 0.10; "
        "otherwise inconclusive; unread if fewer than 300 numbers in either arm",
        unread=reason, extra={"numbers_W": n_w, "numbers_O": n_o})
    add("179.W4", share_wo_summary,
        "unread" if reason else rule_w4(share_wo.get("point"),
                                         (share_wo.get("ci95") or {}).get("lower"),
                                         (share_wo.get("ci95") or {}).get("upper"), n_w, n_o),
        "held if point < 0.10 and upper < 0.10; failed if point >= 0.10 and lower > 0; "
        "otherwise inconclusive", unread=reason,
        extra={"numbers_W": n_w, "numbers_O": n_o})

    subset = complete(("T", "O"))
    share_to = estimator.share("T", "O", subset)
    n_t = sum(estimator.tables["T"][problem_id]["n_numbers"] for problem_id in subset)
    n_o_t = sum(estimator.tables["O"][problem_id]["n_numbers"] for problem_id in subset)
    reason = blocked() or _arm_unread(statuses, ("T", "O"))
    share_to_pair = pair(share_to)
    add("179.5", with_cases(_estimate_summary(share_to), subset, reason),
        "unread" if reason else rule_179_5(share_to_pair and share_to_pair["lower"],
                                            share_to_pair and share_to_pair["upper"],
                                            n_t, n_o_t),
        "held if the interval lies inside [-0.10, 0.10]; failed if entirely outside; "
        "otherwise inconclusive; unread if fewer than 300 numbers in either arm",
        unread=reason, extra={"numbers_T": n_t, "numbers_O": n_o_t,
                              "excludes_0": None if share_to_pair is None else
                              (share_to_pair["lower"] > 0 or share_to_pair["upper"] < 0)})

    subset = complete(("W", "S", "O"))
    ws_w2 = estimator.ratio("W", "S", subset)
    wo_w2 = estimator.ratio("W", "O", subset)
    ws_pair, wo_pair = pair(ws_w2), pair(wo_w2)
    reason = blocked() or _arm_unread(statuses, ("W", "S", "O"))
    add("179.W2", {"W_over_S": _estimate_summary(ws_w2), "W_over_O": _estimate_summary(wo_w2),
                   "complete_cases": len(subset),
                   "complete_case_dropped": len(assigned) - len(subset),
                   "description_only": bool(reason)},
        "unread" if reason else rule_w2(wo_pair, ws_pair),
        "Weaver's three-step rule: (1) failed if the W/S interval lies entirely inside "
        "[0.9, 1.1], checked first; (2) held if the W/S lower bound exceeds 1.1 and the "
        "W/O point minus the W/S point is at least half the W/S interval width; "
        "(3) otherwise inconclusive", unread=reason, extra=w2_detail(wo_pair, ws_pair))

    subset = complete(("W", "S", "T"))
    share_w3 = estimator.share("S", "T", subset, extra_arms=("W",))
    n_w3 = sum(estimator.tables["W"][problem_id]["n_numbers"] for problem_id in subset)
    n_s = sum(estimator.tables["S"][problem_id]["n_numbers"] for problem_id in subset)
    n_t3 = sum(estimator.tables["T"][problem_id]["n_numbers"] for problem_id in subset)
    reason = blocked() or _arm_unread(statuses, ("W", "S", "T"))
    w3_pair = pair(share_w3)
    add("179.W3", with_cases(_estimate_summary(share_w3), subset, reason),
        "unread" if reason else rule_w3(share_w3.get("point"),
                                         w3_pair and w3_pair["lower"],
                                         w3_pair and w3_pair["upper"],
                                         n_w3, n_s, n_t3),
        "held if S minus T point > 0 and lower > 0; failed if W-T at most W-S "
        "(S-T point <= 0); unread if fewer than 300 numbers in any of W, S, T",
        unread=reason, extra={"numbers_W": n_w3, "numbers_S": n_s, "numbers_T": n_t3})
    return predictions

def prediction_estimate(estimator, key, problems):
    """Recompute one prediction's estimate on a problem subset (description only)."""
    if key == "179.1" or key == "179.W1":
        return {"W_over_O": _estimate_summary(estimator.ratio("W", "O", problems))}
    if key == "179.2":
        return {"W_over_S": _estimate_summary(estimator.ratio("W", "S", problems)),
                "W_over_T": _estimate_summary(estimator.ratio("W", "T", problems))}
    if key == "179.3":
        return {"S_over_O": _estimate_summary(estimator.ratio("S", "O", problems))}
    if key in ("179.4", "179.W4"):
        return {"W_minus_O": _estimate_summary(estimator.share("W", "O", problems))}
    if key == "179.5":
        return {"T_minus_O": _estimate_summary(estimator.share("T", "O", problems))}
    if key == "179.W2":
        return {"W_over_S": _estimate_summary(estimator.ratio("W", "S", problems)),
                "W_over_O": _estimate_summary(estimator.ratio("W", "O", problems))}
    if key == "179.W3":
        return {"S_minus_T": _estimate_summary(
            estimator.share("S", "T", problems, extra_arms=("W",)))}
    return None


def build_descriptives(tables, statuses, assigned, estimator):
    """Cut kind, placed-id split, original words and every prediction's subset estimates."""
    descriptives = {}

    cut_counts = Counter()
    leading_counts = Counter()
    word_counts = Counter()
    for problem_id in assigned:
        row = next((tables[arm][problem_id] for arm in ARMS
                    if tables[arm].get(problem_id)), None)
        if row is None:
            continue
        cut_counts[str(row.get("cut_kind"))] += 1
        leading_counts[str(row.get("leading_form"))] += 1
        word_counts[str(row.get("original_word"))] += 1
    descriptives["cut_kind"] = dict(sorted(cut_counts.items()))
    descriptives["leading_form"] = dict(sorted(leading_counts.items()))
    descriptives["original_word"] = dict(sorted(word_counts.items()))

    split = {}
    for arm in ARMS:
        rows = [tables[arm][pid] for pid in assigned if tables[arm].get(pid)]
        for flag in (True, False):
            group = [row for row in rows if bool(row["placed_id_in_prefix"]) is bool(flag)]
            split.setdefault(arm, {})["in_prefix" if flag else "not_in_prefix"] = {
                "n": len(group),
                "late_wait_total": sum(row["late_wait"] for row in group),
                "late_wait_mean": (sum(row["late_wait"] for row in group) / len(group))
                if group else None,
            }
    descriptives["late_wait_by_placed_id_in_prefix"] = split

    # Design: the rows where `wait` is absent from the prefix, i.e. W's placed id (Wait) is
    # not already in the presence-penalty set.  Review finding 10: this is W's flag alone,
    # not the intersection with O's flag (O's placed id is the original token, a different
    # question).  The key names the definition so the split cannot be misread.
    absent = [pid for pid in assigned
              if tables["W"].get(pid) and not tables["W"][pid]["placed_id_in_prefix"]]
    if absent:
        ratio = estimator.ratio("W", "O", absent)
        descriptives["W_over_O_when_wait_absent_from_prefix"] = {
            "defined_by": "W's placed id (Wait) absent from the generated prefix",
            "n_problems": len(absent), "estimate": _estimate_summary(ratio)}
    else:
        descriptives["W_over_O_when_wait_absent_from_prefix"] = None

    by_kind = {}
    for kind in sorted(set(descriptives["cut_kind"])):
        subset = [pid for pid in assigned
                  if all(tables[arm].get(pid) and tables[arm][pid]["cut_kind"] == kind
                         for arm in ("W", "O"))]
        by_kind[kind] = {"n_problems": len(subset),
                         "W_over_O": _estimate_summary(estimator.ratio("W", "O", subset))
                         if subset else None}
    descriptives["W_over_O_by_cut_kind"] = by_kind

    subsets = {
        "full": list(assigned),
        "exclude_original_wait_so_then": [
            pid for pid in assigned
            if all(tables[arm].get(pid) and
                   str(tables[arm][pid]["original_word"]).casefold() not in EXCLUDED_ORIGINAL_WORDS
                   for arm in ARMS)],
        "exclude_reflection_family": [
            pid for pid in assigned
            if all(tables[arm].get(pid) and
                   str(tables[arm][pid]["original_word"]).casefold() not in words178.REFLECTION_FAMILY
                   for arm in ARMS)],
    }
    subset_estimates = {}
    for key in PREDICTION_KEYS:
        subset_estimates[key] = {}
        for subset_key, problems in subsets.items():
            try:
                subset_estimates[key][subset_key] = {
                    "label": _subset_name(subset_key), "n_problems": len(problems),
                    "estimate": prediction_estimate(estimator, key, problems)}
            except Exception as error:  # a description that cannot be computed is null
                subset_estimates[key][subset_key] = {
                    "label": _subset_name(subset_key), "n_problems": len(problems),
                    "estimate": None, "error": str(error)}
    descriptives["subset_estimates"] = subset_estimates
    descriptives["reflection_family"] = sorted(words178.REFLECTION_FAMILY)
    descriptives["excluded_original_words"] = sorted(EXCLUDED_ORIGINAL_WORDS)
    return descriptives


def arm_outcome_rows(tables, statuses, assigned):
    """One descriptive row per arm for the outcome table."""
    rows = []
    for arm in ARMS:
        values = [tables[arm][pid] for pid in assigned if tables[arm].get(pid)]
        late_total = sum(row["late_wait"] for row in values)
        late_tokens = sum(row["late_tokens"] for row in values)
        late_openers = sum(row["late_openers"] for row in values)
        ended = [row for row in values if row["ended"]]
        numbers = sum(row["n_numbers"] for row in values)
        old = sum(row["n_old"] for row in values)
        rows.append({
            "outcome": "late wait count", "arm": arm,
            "problems_scored": len(values), "problems_assigned": len(assigned),
            "late_wait_total": late_total,
            "late_wait_mean_per_problem": (late_total / len(values)) if values else None,
            "late_tokens_reached": late_tokens,
            "late_wait_per_1000_tokens": (1000.0 * late_total / late_tokens) if late_tokens else None,
            "late_openers": late_openers,
            "late_wait_per_1000_openers": (1000.0 * late_total / late_openers) if late_openers else None,
            "late_openers_per_1000_tokens": (1000.0 * late_openers / late_tokens) if late_tokens else None,
            "first64_wait_total": sum(row["first64_wait"] for row in values),
            "first64_openers": sum(row["first64_openers"] for row in values),
            "first64_tokens_reached": sum(row["first64_tokens"] for row in values),
            "ended_share": (len(ended) / len(values)) if values else None,
            "ended_median_length": median(row["continuation_length"] for row in ended) if ended else None,
            "all_median_length": median(row["continuation_length"] for row in values) if values else None,
            "old_numbers": old, "numbers": numbers,
            "old_number_share": (old / numbers) if numbers else None,
            "new_numbers": numbers - old,
            "rows_without_number": sum(1 for row in values if not row["has_number"]),
            "thought_length_median": median(row["thought_length"] for row in values
                                            if row["thought_length"] is not None)
            if any(row["thought_length"] is not None for row in values) else None,
            "thought_length_rows": sum(1 for row in values
                                       if row["thought_length"] is not None),
            # Review finding 11: the convention is stated in the row itself.
            "thought_length_convention": (
                "tokens from the placed token to the first opener after it, counting that "
                "opener's first token (first-opener cont_index + 1); rows with no later "
                "opener are excluded and counted in thought_length_rows"),
            "status": statuses[arm]["reason"] or "read",
        })
    return rows


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def load_tokenizer(path=None, model=DEFAULT_MODEL, revision=DEFAULT_REVISION):
    from transformers import AutoTokenizer

    if path:
        path = Path(path)
        if path.is_dir():
            return AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        try:
            return AutoTokenizer.from_pretrained(str(path))
        except (OSError, ValueError):
            return AutoTokenizer.from_pretrained(str(path.parent), local_files_only=True)
    snapshots = sorted(Path(CACHED_SNAPSHOT).glob("*")) if Path(CACHED_SNAPSHOT).is_dir() else []
    if snapshots:
        return AutoTokenizer.from_pretrained(str(snapshots[-1]), local_files_only=True)
    return AutoTokenizer.from_pretrained(model, revision=revision)


def score(run_path, tokenizer, *, premise_labels=None, reader_outcome=None,
          reps=REPS, seed=SEED, out=None):
    """Score one run.  ``tokenizer`` is an object; the CLI loads one."""
    loaded = load_run(run_path)
    summary = loaded["summary"] or {}
    assigned = list(loaded["assigned"])
    tables, statuses = build_tables(loaded, tokenizer)
    estimator = Estimator(tables, reps=reps, seed=seed)

    gate_names = ("gate1_placed_ids", "gate2_cut_yield", "gate3_bf16_vs_cpu",
                  "gate5_same_token", "sampler_fixtures")
    gates = summary.get("gates") or {}
    gate_status = {name: gates.get(name, {"passed": None, "missing": True}) for name in gate_names}
    registered_ok, registered_reason = registered_run_status(summary)
    gates_ok = (bool(gates) and registered_ok and
                all(bool(gate_status[name].get("passed")) for name in gate_names))
    if gates_ok:
        gates_reason = None
    elif not registered_ok:
        gates_reason = registered_reason
    else:
        gates_reason = "the run summary is missing or a registered gate failed"

    premise = _optional_row(premise_row, premise_labels, PREMISE_UNREADABLE)
    reader = _optional_row(reader_outcome_row, reader_outcome, READER_UNREADABLE)
    try:
        predictions = build_predictions(estimator, statuses, assigned, gates_ok, gates_reason)
    except Exception as error:  # a verdict the scorer cannot compute is never held
        predictions = {
            key: _prediction(key, None, "unread", "rule not computable",
                             unread=f"scorer error: {type(error).__name__}: {error}")
            for key in PREDICTION_KEYS}
    try:
        descriptives = build_descriptives(tables, statuses, assigned, estimator)
    except Exception as error:  # descriptions are optional; a verdict never depends on them
        descriptives = {"error": f"{type(error).__name__}: {error}"}

    outcome_table = [premise] + arm_outcome_rows(tables, statuses, assigned) + [reader]
    result = {
        "part": 179,
        "design": design_provenance(),
        "inputs": {"run": str(run_path),
                   "premise_labels": str(premise_labels) if premise_labels else None,
                   "reader_outcome": str(reader_outcome) if reader_outcome else None,
                   "run_summary_present": bool(loaded["summary"]),
                   "rows": len(loaded["rows"])},
        "registered_run": {"ok": bool(registered_ok), "reason": registered_reason,
                           "traces": summary.get("traces"),
                           "limit": summary.get("limit")},
        "config": {"replicates": int(reps), "seed": int(seed),
                   "order_statistic": "ceil(0.025 n) and ceil(0.975 n), 1-indexed, +inf sorted "
                                      "last, undefined dropped",
                   "nonfinite_limit": NONFINITE_LIMIT, "min_numbers": MIN_NUMBERS},
        "gates": gate_status,
        "gates_ok": gates_ok,
        "premise": premise,
        "reader": reader,
        "outcome_table": outcome_table,
        "assignments": {"assigned_problems": assigned, "n_assigned": len(assigned),
                        "arm_status": statuses},
        "predictions": predictions,
        "descriptives": descriptives,
    }
    if out is not None:
        write_json(out, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="run directory with arms.jsonl and run_summary.json, or the JSONL")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "part179" / "score.json")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer snapshot directory or model id; defaults to the local "
                             "Qwen3.5-0.8B cache")
    parser.add_argument("--premise-labels", type=Path, default=None)
    parser.add_argument("--reader-outcome", type=Path, default=None,
                        help="reader_outcome.json written by reader179.py")
    parser.add_argument("--replicates", type=int, default=REPS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    tokenizer = load_tokenizer(args.tokenizer)
    result = score(args.run, tokenizer, premise_labels=args.premise_labels,
                   reader_outcome=args.reader_outcome,
                   reps=args.replicates, seed=args.seed, out=args.out)
    print(json.dumps({"predictions": {key: row["verdict"]
                                      for key, row in result["predictions"].items()},
                      "premise": result["premise"].get("branch"),
                      "reader": result["reader"].get("status"),
                      "registered_run": result["registered_run"]["ok"],
                      "gates_ok": result["gates_ok"]}, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
