#!/usr/bin/env python3
"""Part 179 tests: Gate 2 cut fixtures, Gate 4 numbers, Gate 6 scoring, bootstrap and
every prediction rule, deliberate one-line sabotages that turn each gate red, and a tiny
Qwen3.5 CPU smoke through cut -> run -> score with Gate 5.

Synthetic data only.  The smoke uses the real cached Qwen3.5-0.8B tokenizer and a tiny
randomly initialised Qwen3.5-family model built from the real model's config with layers
and width shrunk; no real weight is loaded and no real trace is read.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import re
import sys
import urllib.error
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # python -I leaves the project root off sys.path
from part178 import run178, words178  # noqa: E402
from part179 import cut179, reader179, run179, score179  # noqa: E402

CACHE_GLOB = "/mnt/e/neuron-probe/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"


# --------------------------------------------------------------------------------------
# Synthetic tokenizers and helpers
# --------------------------------------------------------------------------------------
PIECE_RE = re.compile(r"\n| ?[A-Za-z]+|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9]|\s+")


class PieceTokenizer:
    """Whitespace-and-punctuation tokenizer: a single leading space attaches to a word.

    Each piece is one token with exact character offsets, so the Gate 6 scoring fixtures
    can place an opener at a named continuation token.  It is not a model tokenizer and
    has no chat template; the tiny smoke uses the real cached Qwen tokenizer instead.
    """

    def __init__(self):
        self.pad_token_id, self.eos_token_id, self.unk_token_id = 0, 1, 2
        self.pieces = {0: "", 1: "<eos>", 2: "<unk>"}
        self.ids = {"<eos>": 1, "<unk>": 2}
        self._next = 3

    def _id(self, piece):
        if piece not in self.ids:
            self.ids[piece] = self._next
            self.pieces[self._next] = piece
            self._next += 1
        return self.ids[piece]

    def tokenize(self, text):
        ids, offsets = [], []
        for match in PIECE_RE.finditer(str(text)):
            ids.append(self._id(match.group(0)))
            offsets.append((match.start(), match.end()))
        if "".join(self.pieces[token_id] for token_id in ids) != str(text):
            raise AssertionError("PieceTokenizer lost text")
        return ids, offsets

    def tok(self, text):
        ids, _offsets = self.tokenize(str(text))
        return ids[0] if ids else self._id("")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False, **kwargs):
        ids, offsets = self.tokenize(text)
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def encode(self, text):
        ids, offsets = self.tokenize(text)
        return type("Encoding", (), {"ids": ids, "offsets": offsets})()

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join(self.pieces.get(int(token_id), "") for token_id in ids)

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        if isinstance(ids, int):
            return self.pieces.get(int(ids), "")
        return [self.pieces.get(int(token_id), "") for token_id in ids]

    def convert_tokens_to_ids(self, token):
        return self.ids.get(str(token), self.unk_token_id)


def synthetic_offsets(tokens):
    """Ids = position, text = concatenation, offsets = cumulative character ranges."""
    text = "".join(tokens)
    ids = list(range(len(tokens)))
    offsets, cursor = [], 0
    for piece in tokens:
        offsets.append((cursor, cursor + len(piece)))
        cursor += len(piece)
    assert cursor == len(text)
    return text, ids, offsets


def run_gate2_case(case, namespace=None):
    module = namespace or {"find_cut": cut179.find_cut}
    text, ids, offsets = synthetic_offsets(case["tokens"])
    return module["find_cut"](text, ids, offsets, lambda index: case["tokens"][index],
                              onset_token=case["onset_token"])


def load_mutated(path, old, new):
    """Execute one module with a one-line change; used by the sabotage fixtures."""
    source = Path(path).read_text(encoding="utf-8")
    assert old in source, f"anchor not found in {path}: {old!r}"
    mutated = source.replace(old, new, 1)
    namespace = {"__name__": f"mutated_{Path(path).stem}", "__file__": str(Path(path))}
    exec(compile(mutated, str(path), "exec"), namespace)
    return namespace


def _reject_constant(name):
    raise AssertionError(f"non-strict JSON constant written: {name}")


# --------------------------------------------------------------------------------------
# Gate 2: cut fixtures
# --------------------------------------------------------------------------------------
def test_gate2_all_frozen_cut_fixtures():
    cases = cut179.gate2_fixture_cases()
    assert len(cases) >= 8
    for case in cases:
        result = run_gate2_case(case)
        assert result["cut"] == case["expected_cut"], (case["name"], result)


def test_gate2_cut_kind_and_leading_form():
    # Amendment 2: "opener at exactly 512" is generated-token index 511.
    line = run_gate2_case({"tokens": ["a"] * 510 + ["\n", "Wait", " now", "."],
                           "onset_token": None, "expected_cut": 511})
    space = run_gate2_case({"tokens": ["a"] * 510 + [".", " Wait", " now", "."],
                            "onset_token": None, "expected_cut": 511})
    assert line["cut"] == space["cut"] == 511
    assert line["cut_kind"] == "newline" and line["leading_form"] == "none"
    assert space["cut_kind"] == "space" and space["leading_form"] == "space"


def test_gate2_onset2k_is_a_character_index_converted_to_a_token():
    # Amendment 2: the eligible opener sits at index 511 (generated position 512).
    tokens = ["a"] * 510 + [".", " Wait", " now", "."]
    text, ids, offsets = synthetic_offsets(tokens)
    cases = [(offsets[512][0], 511), (offsets[509][0], None)]
    for char_index, expected in cases:
        onset_token = words178._token_for_char(offsets, char_index)
        result = cut179.find_cut(text, ids, offsets, lambda index: tokens[index],
                                 onset_token=onset_token)
        assert result["cut"] == expected, (char_index, onset_token)
    assert cut179.find_cut(text, ids, offsets, lambda index: tokens[index],
                           onset_token=None)["cut"] == 511


def test_gate2_skipped_kinds_are_counted():
    result = run_gate2_case({"tokens": ["a"] * 511 + [".", " wait", " now", ".",
                                                      " ", "**", "Wait", "**", " now", "."],
                              "onset_token": None, "expected_cut": None})
    assert result["skipped"]["lowercase"] == 1
    assert result["skipped"]["markup"] == 1


def test_gate2_sabotage_turns_the_512_fixture_red():
    mutated = load_mutated(HERE / "cut179.py",
                           "if token_index < int(floor):",
                           "if token_index <= int(floor):")
    case = next(item for item in cut179.gate2_fixture_cases()
                if item["name"] == "opener at exactly 512")
    assert run_gate2_case(case)["cut"] == 511  # Amendment 2: position 512 = index 511
    assert run_gate2_case(case, mutated)["cut"] is None


def test_cut_trace_records_skipped_kinds_and_arm_ids():
    tokenizer = PieceTokenizer()
    text = ("we check the value again. " * 90) + "Then we stop."
    ids = tokenizer.tokenize(text)[0]
    row = {"problem_id": "synthetic", "generated_ids": ids, "finish_reason": "cap",
           "end_token_ids": [1], "generated_text": text}
    record = cut179.cut_trace(row, tokenizer)
    assert record["cut"] == 540, record
    assert record["cut_reason"] == "eligible"
    assert record["original_word"] == "then"
    assert record["leading_form"] == "space"
    assert record["arm_single_token"] == {"W": True, "S": True, "T": True}
    assert record["skipped"]["lowercase"] == 4   # starts at 516..534
    assert record["skipped"]["before_floor"] == 86
    assert record["dropped"] is False


def test_visible_generated_ids_strips_only_a_trailing_end_token():
    row = {"generated_ids": [5, 6, 1], "finish_reason": "end-of-turn", "end_token_ids": [1, 2]}
    assert cut179.visible_generated_ids(row) == [5, 6]
    row = {"generated_ids": [5, 1, 6], "finish_reason": "cap", "end_token_ids": [1, 2]}
    assert cut179.visible_generated_ids(row) == [5, 1, 6]


# --------------------------------------------------------------------------------------
# Gate 4: number reader
# --------------------------------------------------------------------------------------
def test_gate4_number_fixtures():
    cases = {
        "42": ["42"],
        "3.5": ["3.5"],
        "1,000": ["1000"],
        "$x^2$": ["2"],
        "x2": ["2"],
        "007": ["7"],
        "0": ["0"],
        "000123": ["123"],
        "3.50": ["3.50"],
        "1,000.5": ["1000.5"],
        "12.34.56": [],
        "a 2, then 10.": ["2", "10"],
        "the answer is 3.": ["3"],
        "1,000.": ["1000"],
    }
    for text, expected in cases.items():
        assert score179.numbers_in_text(text) == expected, text


def test_gate4_sabotage_keeps_leading_zeros_and_turns_red():
    mutated = load_mutated(HERE / "score179.py",
                           'values.append(raw.lstrip("0") or "0")',
                           'values.append(raw)')
    assert score179.numbers_in_text("007") == ["7"]
    assert mutated["numbers_in_text"]("007") == ["007"]


def test_gate4_sabotage_breaks_the_comma_fixture():
    mutated = load_mutated(HERE / "score179.py",
                           '.replace(",", "")',
                           '')
    assert score179.numbers_in_text("1,000") == ["1000"]
    assert mutated["numbers_in_text"]("1,000") != ["1000"]


# --------------------------------------------------------------------------------------
# Gate 6: scoring context fixtures
# --------------------------------------------------------------------------------------
def _context(tokenizer, continuation_pieces, placed_piece="x",
             prefix="Consider the step.\n"):
    prefix_ids = tokenizer.tokenize(prefix)[0]
    continuation_ids = [tokenizer.tok(piece) for piece in continuation_pieces]
    context = score179.scoring_context(prefix_ids, tokenizer.tok(placed_piece),
                                       continuation_ids, tokenizer)
    return context, score179.window_counts(context["events"], len(continuation_ids))


def test_gate6_wait_wait_fixture_counts_no_wait_opener():
    tokenizer = PieceTokenizer()
    continuation = [" wait", " before", " dividing", ".", " Then", " divide", "."]
    context, counts = _context(tokenizer, continuation, placed_piece="Wait")
    wait_events = [event for event in context["events"] if event["word"] == "wait"]
    assert len(wait_events) == 1 and wait_events[0]["cont_index"] == -1
    assert counts["first64_wait"] == 0 and counts["late_wait"] == 0


def test_gate6_identical_ids_after_different_placed_words():
    tokenizer = PieceTokenizer()
    continuation = [" x"] * 69 + [".", " Wait", " y"]
    _context_wait, counts_wait = _context(tokenizer, continuation, placed_piece="Wait")
    _context_so, counts_so = _context(tokenizer, continuation, placed_piece="So")
    assert counts_wait["late_wait"] == counts_so["late_wait"] == 1
    assert counts_wait["late_openers"] == counts_so["late_openers"]


def test_gate6_opener_at_70_counts_and_at_40_does_not():
    tokenizer = PieceTokenizer()
    at_70 = [" x"] * 69 + [".", " Wait", " y"]
    at_40 = [" x"] * 39 + [".", " Wait", " y"]
    _context_70, counts_70 = _context(tokenizer, at_70)
    _context_40, counts_40 = _context(tokenizer, at_40)
    assert counts_70["late_wait"] == 1
    assert counts_70["first64_wait"] == 0
    assert counts_40["late_wait"] == 0
    assert counts_40["first64_wait"] == 1


def test_gate6_late_window_boundary_is_position_65():
    tokenizer = PieceTokenizer()
    at_63 = [" x"] * 62 + [".", " Wait", " y"]   # index 63 -> not late
    at_64 = [" x"] * 63 + [".", " Wait", " y"]   # index 64 -> position 65, late
    _context_63, counts_63 = _context(tokenizer, at_63)
    _context_64, counts_64 = _context(tokenizer, at_64)
    assert counts_63["late_wait"] == 0 and counts_63["first64_wait"] == 1
    assert counts_64["late_wait"] == 1 and counts_64["first64_wait"] == 0


def test_gate6_upper_window_edge_is_position_512():
    # Review finding 4: an opener at continuation index 511 (position 512) is counted and
    # one at index 512 (position 513) is not.  WINDOW_END = 513 turns this red.
    tokenizer = PieceTokenizer()
    at_511 = [" x"] * 510 + [".", " Wait", " y"]   # index 511 -> position 512, late
    at_512 = [" x"] * 511 + [".", " Wait", " y"]   # index 512 -> position 513, not late
    _context_511, counts_511 = _context(tokenizer, at_511)
    _context_512, counts_512 = _context(tokenizer, at_512)
    assert counts_511["late_wait"] == 1
    assert counts_512["late_wait"] == 0


def test_gate6_placed_span_sabotage_turns_the_wait_wait_fixture_red():
    tokenizer = PieceTokenizer()
    continuation = [" wait", " before", " dividing", ".", " Then", " divide", "."]
    mutated = load_mutated(HERE / "score179.py",
                           'first = [event for event in events if 0 <= event["cont_index"] < LATE_FIRST_INDEX]',
                           'first = [event for event in events if -1 <= event["cont_index"] < LATE_FIRST_INDEX]')
    prefix_ids = tokenizer.tokenize("Consider the step.\n")[0]
    continuation_ids = [tokenizer.tok(piece) for piece in continuation]
    context = mutated["scoring_context"](prefix_ids, tokenizer.tok("Wait"), continuation_ids,
                                         tokenizer)
    counts = mutated["window_counts"](context["events"], len(continuation_ids))
    assert counts["first64_wait"] == 1  # the placed span would be counted; red


def test_gate6_window_sabotage_turns_the_70_fixture_red():
    tokenizer = PieceTokenizer()
    continuation = [" x"] * 69 + [".", " Wait", " y"]
    mutated = load_mutated(HERE / "score179.py", "WINDOW_END = 512", "WINDOW_END = 70")
    prefix_ids = tokenizer.tokenize("Consider the step.\n")[0]
    continuation_ids = [tokenizer.tok(piece) for piece in continuation]
    context = mutated["scoring_context"](prefix_ids, tokenizer.tok("x"), continuation_ids,
                                         tokenizer)
    counts = mutated["window_counts"](context["events"], len(continuation_ids))
    assert counts["late_wait"] == 0  # an opener at position 71 (index 70) is no longer late


# --------------------------------------------------------------------------------------
# Bootstrap fixtures
# --------------------------------------------------------------------------------------
def test_bootstrap_order_statistics_are_never_interpolated():
    result = score179.order_stat_interval([float(value) for value in range(1, 1001)])
    assert result["lower"] == 25.0 and result["lower_rank"] == 25
    assert result["upper"] == 975.0 and result["upper_rank"] == 975


def test_bootstrap_zero_comparator_is_unread():
    result = score179.ratio_bootstrap([1, 2, 0], [0, 0, 0])
    assert result["status"] == "unread"
    assert "comparator" in result["reason"]


def test_bootstrap_exactly_50_nonfinite_of_2000_is_read_with_finite_upper():
    samples = [1.0] * 1950 + [float("inf")] * 50
    result = score179.summarise_ratio_samples(1.2, samples, reps=2000, seed=179)
    assert result["status"] == "read"
    assert result["n_infinite"] == 50
    assert math.isfinite(result["ci95"]["upper"])
    assert result["ci95"]["upper"] == 1.0


def test_bootstrap_51_nonfinite_of_2000_is_unread():
    samples = [1.0] * 1949 + [float("inf")] * 51
    result = score179.summarise_ratio_samples(1.2, samples, reps=2000, seed=179)
    assert result["status"] == "unread"
    assert "51 of 2000" in result["reason"]


def test_bootstrap_sabotage_threshold_turns_51_into_read():
    mutated = load_mutated(HERE / "score179.py", "NONFINITE_LIMIT = 0.025", "NONFINITE_LIMIT = 0.03")
    samples = [1.0] * 1949 + [float("inf")] * 51
    result = mutated["summarise_ratio_samples"](1.2, samples, reps=2000, seed=179)
    assert result["status"] == "read"  # red under the registered 2.5% rule


def test_bootstrap_is_paired_for_ratio_and_share():
    # The review's finding 4: replace either denominator draw with a fresh draw and this
    # goes red.  Arm == comparator must give a point of 1.0 and an interval of [1.0, 1.0].
    values = [0, 0, 1, 2, 0, 3, 0, 1, 0, 4]
    ratio = score179.ratio_bootstrap(values, list(values), reps=200, seed=179)
    assert ratio["point"] == 1.0
    assert ratio["ci95"]["lower"] == 1.0 and ratio["ci95"]["upper"] == 1.0
    # The share bootstrap is paired the same way: a zero difference and a [0, 0] interval.
    old = [1, 0, 1, 2, 0, 1, 0, 1]
    numbers = [2, 0, 2, 3, 1, 2, 1, 2]
    share = score179.share_bootstrap(old, numbers, list(old), list(numbers),
                                     reps=200, seed=179)
    assert share["point"] == 0.0
    assert share["ci95"]["lower"] == 0.0 and share["ci95"]["upper"] == 0.0


def test_bootstrap_51_undefined_of_2000_is_unread():
    # The undefined half of the 2.5% rule (the suite pinned only the infinite half).
    samples = [None] * 51 + [1.0] * 1949
    result = score179.summarise_ratio_samples(1.2, samples, reps=2000, seed=179)
    assert result["status"] == "unread"
    assert result["n_undefined"] == 51 and result["n_infinite"] == 0
    assert "51 of 2000" in result["reason"]
    # Exactly 50 undefined is still read (the boundary the design fixes).
    boundary = score179.summarise_ratio_samples(1.2, [None] * 50 + [1.0] * 1950,
                                                reps=2000, seed=179)
    assert boundary["status"] == "read"


def test_bootstrap_infinite_upper_is_allowed_and_never_below():
    # The order-statistic rule keeps +infinity in the sorted rest, so an upper bound can
    # be infinite; such an interval is never called "below" any bar (the 2.5% read gate
    # makes this branch unreachable at 2,000 resamples, but the rule itself allows it).
    result = score179.order_stat_interval([0.5] * 9 + [float("inf")])
    assert result["n_used"] == 10
    assert result["lower"] == 0.5
    assert result["upper"] == float("inf")
    assert not (result["upper"] < 1.25)


def test_share_bootstrap_redraws_zero_pooled_counts():
    # Only problem 0 holds numbers, so most draws have a zero pooled count and are redrawn.
    result = score179.share_bootstrap([1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0],
                                      reps=200)
    assert result["status"] == "read"
    assert result["n_redrawn"] > 0
    assert result["point"] == 1.0
    assert result["n_undefined"] == 0


def test_share_bootstrap_full_data_zero_is_unread():
    result = score179.share_bootstrap([0, 0], [0, 0], [0, 0], [2, 2])
    assert result["status"] == "unread"
    assert "zero" in result["reason"]


# --------------------------------------------------------------------------------------
# Prediction rules: both sides of every bar
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("point,lower,upper,expected", [
    (1.25, 1.01, 2.0, "held"),
    (1.30, 1.0, 2.0, "inconclusive"),      # lower must be above 1.0
    (1.24, 1.01, 2.0, "inconclusive"),     # point bar
    (1.10, 0.90, 1.24, "failed"),          # upper below 1.25
    (1.10, 0.90, 1.25, "inconclusive"),    # upper exactly 1.25 is not below
    (1.25, 1.0, 1.5, "inconclusive"),
])
def test_rule_179_1_and_w1(point, lower, upper, expected):
    assert score179.rule_179_1(point, lower, upper) == expected
    assert score179.rule_w1(point, lower, upper) == expected


def test_rule_179_2():
    def pair(point, lower, upper):
        return {"point": point, "lower": lower, "upper": upper}

    assert score179.rule_179_2(pair(1.3, 1.05, 2.0), pair(1.4, 1.1, 2.2)) == "held"
    assert score179.rule_179_2(pair(1.3, 1.05, 2.0), pair(1.1, 0.9, 1.2)) == "failed"
    assert score179.rule_179_2(pair(1.3, 1.05, 2.0), pair(1.1, 0.9, 1.3)) == "inconclusive"
    assert score179.rule_179_2(None, pair(1.4, 1.1, 2.2)) == "unread"


@pytest.mark.parametrize("lower,upper,expected", [
    (0.67, 1.5, "held"),
    (0.8, 1.2, "held"),
    (0.66, 1.0, "inconclusive"),
    (0.5, 0.66, "failed"),
    (1.51, 2.0, "failed"),
    (0.5, 1.0, "inconclusive"),
])
def test_rule_179_3(lower, upper, expected):
    assert score179.rule_179_3(lower, upper) == expected


def test_rule_179_4():
    assert score179.rule_179_4(0.10, 0.01, 0.2, 300, 400) == "held"
    assert score179.rule_179_4(0.10, 0.0, 0.2, 300, 400) == "inconclusive"
    assert score179.rule_179_4(0.05, 0.01, 0.09, 300, 400) == "failed"
    assert score179.rule_179_4(0.2, 0.0, 0.09, 300, 400) == "failed"
    assert score179.rule_179_4(0.2, 0.01, 0.3, 299, 400) == "unread"
    assert score179.rule_179_4(0.2, 0.01, 0.3, 300, 299) == "unread"


def test_rule_179_5():
    assert score179.rule_179_5(-0.10, 0.10, 300, 300) == "held"
    assert score179.rule_179_5(-0.2, 0.05, 300, 300) == "inconclusive"
    assert score179.rule_179_5(0.11, 0.2, 300, 300) == "failed"
    assert score179.rule_179_5(-0.2, -0.11, 300, 300) == "failed"
    assert score179.rule_179_5(-0.2, -0.11, 299, 300) == "unread"


def test_rule_w2_three_steps_and_alden_tie():
    def pair(point, lower, upper):
        return {"point": point, "lower": lower, "upper": upper}

    # (1) failed when the W/S interval lies entirely inside [0.9, 1.1], checked first.
    assert score179.rule_w2(pair(1.6, 1.2, 2.0), pair(1.0, 0.95, 1.05)) == "failed"
    assert score179.rule_w2(pair(1.6, 1.2, 2.0), pair(1.0, 0.9, 1.1)) == "failed"
    # (2) held when lower > 1.1 and gap >= half the width.
    assert score179.rule_w2(pair(1.6, 1.2, 2.0), pair(1.25, 1.15, 1.35)) == "held"
    # gap 0.05 is below half of 0.2.
    assert score179.rule_w2(pair(1.30, 1.2, 2.0), pair(1.25, 1.15, 1.35)) == "inconclusive"
    # Lower bound must exceed 1.1.
    assert score179.rule_w2(pair(1.6, 1.2, 2.0), pair(1.10, 1.10, 1.30)) == "inconclusive"
    # Alden's exact tie: zero-width W/S and equal points are HELD by the literal rule.
    tie = pair(1.2, 1.2, 1.2)
    assert score179.rule_w2(tie, tie) == "held"
    assert score179.w2_detail(tie, tie)["raw_gap_WO_minus_WS"] == 0.0


def test_rule_w2_sabotage_strict_gap_turns_alden_tie_red():
    mutated = load_mutated(HERE / "score179.py",
                           "(point_wo - point_ws) >= 0.5 * width",
                           "(point_wo - point_ws) > 0.5 * width")
    tie = {"point": 1.2, "lower": 1.2, "upper": 1.2}
    assert mutated["rule_w2"](tie, tie) == "inconclusive"


def test_rule_w3():
    assert score179.rule_w3(0.05, 0.01, 0.1, 300, 300, 300) == "held"
    assert score179.rule_w3(0.05, -0.01, 0.1, 300, 300, 300) == "inconclusive"
    assert score179.rule_w3(0.0, -0.05, 0.05, 300, 300, 300) == "failed"
    assert score179.rule_w3(-0.01, -0.05, 0.02, 300, 300, 300) == "failed"
    assert score179.rule_w3(0.05, 0.01, 0.1, 300, 299, 300) == "unread"


def test_rule_w4():
    assert score179.rule_w4(0.09, -0.2, 0.099, 300, 300) == "held"
    assert score179.rule_w4(0.09, -0.2, 0.10, 300, 300) == "inconclusive"
    assert score179.rule_w4(0.10, 0.01, 0.2, 300, 300) == "failed"
    assert score179.rule_w4(0.10, 0.0, 0.2, 300, 300) == "inconclusive"
    assert score179.rule_w4(0.09, -0.2, 0.099, 299, 300) == "unread"


def test_rule_sabotage_turns_the_179_1_boundary_red():
    mutated = load_mutated(HERE / "score179.py",
                           "point >= 1.25 and lower > 1.0",
                           "point >= 1.25 and lower >= 1.0")
    assert score179.rule_179_1(1.3, 1.0, 2.0) == "inconclusive"
    assert mutated["rule_179_1"](1.3, 1.0, 2.0) == "held"  # red


# --------------------------------------------------------------------------------------
# Scoring a synthetic run: premise first row and missing-arm unread
# --------------------------------------------------------------------------------------
def _synthetic_run(tmp_path, arms=("O", "W", "S", "T"), gate2=None, traces=200,
                   config=None):
    """A scorer fixture shaped like the registered run summary.

    ``traces`` is what the summary records (the registered run is 200), not the number of
    synthetic rows: the guard under test reads the summary.  ``config`` overrides one or
    more of the pinned generation fields, for the off-config guard (code review r2, F1).
    """
    tokenizer = PieceTokenizer()
    problems = ["p0", "p1", "p2", "p3"]
    rows = []
    for index, problem_id in enumerate(problems):
        prefix_ids = tokenizer.tokenize("Consider the step.\n")[0]
        continuation = [" x"] * 70 + [".", " Wait", " y"]
        continuation_ids = [tokenizer.tok(piece) for piece in continuation]
        for arm in arms:
            placed = {"O": "x", "W": "Wait", "S": "So", "T": "Then"}[arm]
            rows.append({
                "part": 179, "arm": arm, "problem_id": problem_id, "status": "ok",
                "finish_reason": "cap", "ended_token_id": None,
                "prefix_ids": prefix_ids, "placed_id": tokenizer.tok(placed),
                "placed_id_in_prefix": False, "cut_kind": "newline", "leading_form": "none",
                "original_word": "consider",
                "generated_ids": continuation_ids,
                "n_numbers": 0, "n_old": 0, "has_number": False,
            })
    (tmp_path / "arms.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    gates = {name: {"passed": True} for name in
             ("gate1_placed_ids", "gate2_cut_yield", "gate3_bf16_vs_cpu",
              "gate5_same_token", "sampler_fixtures")}
    gates["gate2_cut_yield"] = gate2 or {"passed": True, "applicable": True,
                                         "traces": int(traces), "cuts": len(problems)}
    generation = dict(score179.REGISTERED_GENERATION)
    generation.update(config or {})
    summary = {"part": 179, "assigned_problems": problems,
               "traces": int(traces), "limit": None, "gates": gates, **generation}
    (tmp_path / "run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return tokenizer


def test_score_premise_row_is_first_and_missing_arm_is_unread(tmp_path):
    tokenizer = _synthetic_run(tmp_path, arms=("O", "W", "S"))  # no T, no O2
    result = score179.score(tmp_path, tokenizer)
    assert result["outcome_table"][0]["outcome"] == "premise check"
    assert result["outcome_table"][0]["status"] == "not run"
    # 179.1 uses W and O only and is computable; the T arm is missing, so every
    # prediction that uses T is unread.
    assert result["predictions"]["179.1"]["verdict"] != "unread"
    assert "arm T" in result["predictions"]["179.2"]["unread_reason"]
    assert result["predictions"]["179.5"]["verdict"] == "unread"
    assert result["predictions"]["179.W3"]["verdict"] == "unread"
    assert result["gates_ok"] is True


def test_score_premise_labels_file_branch(tmp_path):
    tokenizer = _synthetic_run(tmp_path)
    labels = tmp_path / "premise.json"
    labels.write_text(json.dumps({"labels": ["yes"] * 25 + ["no"] * 10 + ["unclear"] * 5}),
                      encoding="utf-8")
    result = score179.score(tmp_path, tokenizer, premise_labels=labels)
    assert result["outcome_table"][0]["counts"] == {"yes": 25, "no": 10, "unclear": 5,
                                                    "unknown": 0, "n": 40}
    assert result["outcome_table"][0]["branch"] == "coherence at the cut established"


def test_score_writes_strict_json_with_infinity_string(tmp_path):
    tokenizer = _synthetic_run(tmp_path)
    out = tmp_path / "score.json"
    score179.score(tmp_path, tokenizer, out=out)
    assert json.loads(out.read_text(encoding="utf-8"))["part"] == 179

    # Review finding 3: write a result that really holds a +inf bound through the same
    # writer, then check the raw file.  Part 165's convention is the quoted string
    # "Infinity"; a bare Infinity literal is non-strict JSON and turns this red.
    inf_out = tmp_path / "infinite.json"
    score179.write_json(inf_out, {"ci95": {"lower": 1.0, "upper": float("inf")}})
    raw = inf_out.read_text(encoding="utf-8")
    assert '"Infinity"' in raw                              # the quoted-string convention
    assert "Infinity" not in raw.replace('"Infinity"', "")  # no unquoted Infinity literal
    parsed = json.loads(raw, parse_constant=_reject_constant)  # strict parse
    assert parsed["ci95"]["upper"] == "Infinity"
    # The identity (json_safe removed) writes a bare Infinity, which must fail both checks.
    identity = json.dumps({"ci95": {"lower": 1.0, "upper": float("inf")}}, indent=2)
    with pytest.raises(AssertionError):
        json.loads(identity, parse_constant=_reject_constant)


def test_score_pilot_or_short_run_is_nine_unread(tmp_path):
    # Review finding 1: a 16-trace pilot records Gate 2 as passed, applicable false.  Its
    # verdicts must be unread, as must a run recording fewer than 200 traces.
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    tokenizer = _synthetic_run(
        pilot, gate2={"passed": True, "applicable": False, "traces": 16}, traces=16)
    result = score179.score(pilot, tokenizer)
    assert result["gates_ok"] is False
    assert result["registered_run"]["ok"] is False
    assert "fewer than the registered 200" in result["registered_run"]["reason"]
    assert set(result["predictions"]) == set(score179.PREDICTION_KEYS)
    assert all(row["verdict"] == "unread" for row in result["predictions"].values())

    # Even a summary recording 200 traces is not scorable when Gate 2 is not applicable.
    na = tmp_path / "not_applicable"
    na.mkdir()
    _synthetic_run(na, gate2={"passed": True, "applicable": False, "traces": 200},
                   traces=200)
    result = score179.score(na, tokenizer)
    assert "Gate 2 is not applicable" in result["registered_run"]["reason"]
    assert all(row["verdict"] == "unread" for row in result["predictions"].values())

    short = tmp_path / "short"
    short.mkdir()
    _synthetic_run(short, gate2={"passed": True, "applicable": True, "traces": 199},
                   traces=199)
    result = score179.score(short, tokenizer)
    assert result["registered_run"]["ok"] is False
    assert "fewer than the registered 200" in result["registered_run"]["reason"]
    assert all(row["verdict"] == "unread" for row in result["predictions"].values())


@pytest.mark.parametrize("override", [
    {"max_new_tokens": 64},           # the review's measured 64-token run
    {"max_new_tokens": None},         # a summary that does not record it at all
    {"batch": 4},
    {"dtype": "fp32"},
    {"attn_implementation": "sdpa"},
    {"model": "Qwen/Qwen3.5-4B"},
    {"revision": "0" * 40},
    {"presence_penalty": 1.0},
    {"temperature": 1.0},
    {"top_k": 50},
    {"top_p": 1.0},
])
def test_score_off_config_run_is_nine_unread(tmp_path, override):
    # Code review r2, F1: 200 traces are not enough.  The registered run is the design's
    # pinned rig (512 tokens, batch 16, the pinned model/revision, bf16, eager attention,
    # Part 178's sampler); any mismatch is nine unread, so a 64-token run cannot be held.
    tokenizer = _synthetic_run(tmp_path, config=override)
    result = score179.score(tmp_path, tokenizer)
    assert result["registered_run"]["ok"] is False
    assert result["gates_ok"] is False
    assert set(result["predictions"]) == set(score179.PREDICTION_KEYS)
    assert all(row["verdict"] == "unread" for row in result["predictions"].values())
    field = next(iter(override))
    assert field in result["registered_run"]["reason"]


def test_score_duplicate_row_makes_the_arm_unread(tmp_path):
    # Review finding 4: a duplicated (problem, arm) makes that arm unread.
    tokenizer = _synthetic_run(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "arms.jsonl").read_text().splitlines()
            if line.strip()]
    duplicate = next(row for row in rows if row["problem_id"] == "p0" and row["arm"] == "W")
    with open(tmp_path / "arms.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(duplicate) + "\n")
    result = score179.score(tmp_path, tokenizer)
    status = result["assignments"]["arm_status"]["W"]
    assert status["duplicate"] == ["p0"] and status["readable"] is False
    assert result["predictions"]["179.1"]["verdict"] == "unread"
    assert "duplicated" in result["predictions"]["179.1"]["unread_reason"]
    # Predictions that do not use W stay computable on this synthetic run.
    assert result["predictions"]["179.3"]["verdict"] != "unread"


def test_score_records_both_design_hashes(tmp_path):
    # Review finding 7: the registered v4.6 hash and the live amended file's hash.
    tokenizer = _synthetic_run(tmp_path)
    out = tmp_path / "score.json"
    score179.score(tmp_path, tokenizer, out=out)
    payload = json.loads(out.read_text(encoding="utf-8"))
    design = payload["design"]
    assert design["sha256"] == ("28d4e9c6c9236864ef8560b0334d724117b7d0db60a72363b1dd127f524192d1")
    assert design["registered_sha256"] == design["sha256"]
    live = hashlib.sha256((ROOT / "PART179-DESIGN.md").read_bytes()).hexdigest()
    assert design["current_sha256"] == live
    assert design["amended"] is True  # the worktree file carries Amendments 1 and 2


def test_outcome_rows_state_the_thought_length_convention(tmp_path):
    # Review finding 11: the convention is stated in the outcome row itself.
    tokenizer = _synthetic_run(tmp_path)
    result = score179.score(tmp_path, tokenizer)
    rows = [row for row in result["outcome_table"] if row.get("outcome") == "late wait count"]
    assert rows and all("thought_length_convention" in row for row in rows)
    assert all("cont_index + 1" in row["thought_length_convention"] for row in rows)
    assert all("thought_length_rows" in row for row in rows)


def test_descriptive_wait_absent_subset_uses_ws_flag_alone(tmp_path):
    # Review finding 10: the design's split is rows where Wait is absent from the prefix
    # (W's flag), not the intersection of W's and O's flags.
    tokenizer = _synthetic_run(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "arms.jsonl").read_text().splitlines()
            if line.strip()]
    for row in rows:
        if row["problem_id"] == "p0" and row["arm"] == "O":
            row["placed_id_in_prefix"] = True  # O's original token is in the prefix
    (tmp_path / "arms.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = score179.score(tmp_path, tokenizer)
    split = result["descriptives"]["W_over_O_when_wait_absent_from_prefix"]
    assert split is not None
    assert split["defined_by"].startswith("W's placed id")
    assert split["n_problems"] == 4  # all four have Wait absent; p0 has O's flag true


def test_score_reports_malformed_optional_files_without_aborting(tmp_path):
    # Code review r2, F4: a half-written premise or reader file is one unreadable row,
    # never a dead score.  The nine verdicts depend on neither file.
    tokenizer = _synthetic_run(tmp_path)
    premise = tmp_path / "premise.json"
    premise.write_text("{not json", encoding="utf-8")
    reader_file = tmp_path / "reader_outcome.json"
    reader_file.write_text("[1,2,", encoding="utf-8")
    out = tmp_path / "score.json"
    result = score179.score(tmp_path, tokenizer, premise_labels=premise,
                            reader_outcome=reader_file, out=out)
    premise_row = result["outcome_table"][0]
    assert premise_row["status"] == "not run" and premise_row["branch"] == "not run"
    assert "unreadable file" in premise_row["detail"]
    assert result["reader"]["status"] == "not collected"
    assert "unreadable file" in result["reader"]["detail"]
    assert result["gates_ok"] is True
    assert set(result["predictions"]) == set(score179.PREDICTION_KEYS)
    assert result["predictions"]["179.1"]["verdict"] != "unread"
    assert out.is_file() and json.loads(out.read_text(encoding="utf-8"))["part"] == 179


def test_score_reports_reader_outcome_or_not_collected(tmp_path):
    tokenizer = _synthetic_run(tmp_path)
    result = score179.score(tmp_path, tokenizer)
    assert result["outcome_table"][-1]["outcome"] == "reader description"
    assert result["reader"]["status"] == "not collected"
    path = tmp_path / "reader_outcome.json"
    path.write_text(json.dumps({"status": "collected",
                                "calibration": {"collected": True, "kappa": 0.8},
                                "by_arm": {"W": {"items": 4, "revisits": 2}}}),
                    encoding="utf-8")
    result = score179.score(tmp_path, tokenizer, reader_outcome=path)
    assert result["reader"]["status"] == "collected"
    assert result["reader"]["by_arm"]["W"]["revisits"] == 2


# --------------------------------------------------------------------------------------
# Reader179: frozen prompt/parser, premise drawer, calibration and two-reader outcome
# --------------------------------------------------------------------------------------
def _design_block(title):
    text = (ROOT / "PART179-DESIGN.md").read_text(encoding="utf-8")
    section = text.split(title, 1)[1]
    start = section.index("```") + 3
    end = section.index("```", start)
    return " ".join(section[start:end].split())


def test_reader_prompt_matches_the_frozen_appendix_a():
    assert " ".join(reader179.SYSTEM_PROMPT.split()) == _design_block("System:")
    assert " ".join(reader179.USER_TEMPLATE.split()) == _design_block("User:")


def test_reader_parser_accepts_only_the_frozen_answer():
    assert reader179.parse_label('{"label": "revisits"}')["label"] == "revisits"
    assert reader179.parse_label('  ```json\n{"label": "other"}\n```  ')["label"] == "other"
    assert reader179.parse_label('```{"label": "proceeds"}```')["label"] == "proceeds"
    for reply in ('{"label": "maybe"}', '{"label": "other", "why": "x"}', 'prose',
                  '', '{"label": 1}', '[{"label": "other"}]', '{"Label": "other"}'):
        parsed = reader179.parse_label(reply)
        assert parsed["status"] == "unread" and parsed["label"] is None
        assert parsed["raw"] == (reply or "")


def test_reader_transport_retries_twice_and_never_retries_a_parsed_answer():
    calls = {"n": 0}

    def flaky(reader, system, user):
        calls["n"] += 1
        if calls["n"] < 3:
            return {"ok": False, "status": 503, "error": "busy"}
        return {"ok": True, "text": '{"label": "revisits"}'}

    result = reader179.ask_label("deepseek", "s", "u", transport=flaky, pause=0,
                                 sleep=lambda seconds: None)
    assert result["status"] == "ok" and result["label"] == "revisits"
    assert result["attempts"] == 3 and calls["n"] == 3

    calls["n"] = 0

    def down(reader, system, user):
        calls["n"] += 1
        return {"ok": False, "status": 500, "error": "down"}

    result = reader179.ask_label("deepseek", "s", "u", transport=down, pause=0,
                                 sleep=lambda seconds: None)
    assert result["status"] == "unread" and result["attempts"] == 3 and calls["n"] == 3

    calls["n"] = 0

    def parsed_but_unwanted(reader, system, user):
        calls["n"] += 1
        return {"ok": True, "text": '{"label": "maybe"}'}

    result = reader179.ask_label("deepseek", "s", "u", transport=parsed_but_unwanted,
                                 pause=0, sleep=lambda seconds: None)
    assert result["status"] == "unread" and calls["n"] == 1
    assert result["raw"] == '{"label": "maybe"}'  # the raw reply is kept


def test_reader_missing_key_or_auth_error_is_not_retried_and_never_shows_the_key(monkeypatch):
    # Code review r2, F3: a missing key or a 401/403 fails at once with the real reason;
    # only a transport error (no status) or 429/5xx gets the two retries.
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    with pytest.raises(reader179.ReaderConfigError, match="OPENCODE_GO_API_KEY"):
        reader179.deepseek_key()
    sleeps = []
    result = reader179.ask_label("deepseek", "s", "u",
                                 transport=reader179.deepseek_transport,
                                 sleep=sleeps.append)
    assert result["status"] == "unread" and result["attempts"] == 1
    assert "OPENCODE_GO_API_KEY" in result["reason"]  # the useful message survives
    assert sleeps == []

    calls = {"n": 0}

    def unauthorized(reader, system, user):
        calls["n"] += 1
        return {"ok": False, "status": 401, "error": "unauthorized"}

    result = reader179.ask_label("deepseek", "s", "u", transport=unauthorized,
                                 sleep=sleeps.append)
    assert result["attempts"] == 1 and calls["n"] == 1 and sleeps == []
    assert "unauthorized" in result["reason"]

    def config_error(reader, system, user):
        calls["n"] += 1
        raise reader179.ReaderConfigError("key missing")

    calls["n"] = 0
    result = reader179.ask_label("deepseek", "s", "u", transport=config_error,
                                 sleep=sleeps.append)
    assert result["attempts"] == 1 and calls["n"] == 1 and sleeps == []

    # A 429 is a transport condition and keeps the two retries.
    calls["n"] = 0

    def rate_limited(reader, system, user):
        calls["n"] += 1
        if calls["n"] < 3:
            return {"ok": False, "status": 429, "error": "slow down"}
        return {"ok": True, "text": '{"label": "proceeds"}'}

    result = reader179.ask_label("deepseek", "s", "u", transport=rate_limited,
                                 sleep=sleeps.append)
    assert result["status"] == "ok" and result["attempts"] == 3 and calls["n"] == 3
    assert sleeps == [30.0, 30.0]

    # A key echoed by an HTTP error body is redacted from what is kept.
    secret = "sk-part179-secret-123"
    monkeypatch.setenv("OPENCODE_GO_API_KEY", secret)

    def refuse(url, body, headers, timeout=reader179.TIMEOUT_SECONDS):
        raise urllib.error.HTTPError(
            url, 401, "unauthorized", None,
            io.BytesIO(b'{"error": "bad key sk-part179-secret-123"}'))

    monkeypatch.setattr(reader179, "_http_json", refuse)
    response = reader179.deepseek_transport("deepseek", "s", "u")
    assert response["ok"] is False and response["status"] == 401
    assert secret not in json.dumps(response)
    assert "<key>" in response["error"]


def _reader_stage_fixture(tmp_path, tokenizer):
    """A small run directory, problem file and R8-shaped trace file for --stage all."""
    problems = {f"p{index}": f"Problem {index}" for index in range(4)}
    problems_path = tmp_path / "problems.json"
    problems_path.write_text(json.dumps(
        {"problems": [{"problem_id": key, "problem": value}
                      for key, value in problems.items()]}), encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prefix = tokenizer.tokenize("Consider the step.\n")[0]
    rows = []
    for problem_id in problems:
        for arm in score179.ARMS:
            placed = {"O": "x", "W": "Wait", "S": "So", "T": "Then"}[arm]
            rows.append({"part": 179, "arm": arm, "problem_id": problem_id,
                         "status": "ok", "finish_reason": "cap",
                         "prefix_ids": prefix, "prompt_ids_len": len(prefix),
                         "placed_id": tokenizer.tok(placed),
                         "generated_ids": [tokenizer.tok(" y"), tokenizer.tok(".")]})
    (run_dir / "arms.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    traces = []
    for index in range(40):
        # The first sentence start is the opener; the next sentence is what the reader
        # labels, so alpha/proceeds-like halves give a mixed calibration set.
        # Amendment 4: calibration sentences follow the opener AT THE CUT (index >= 511), so
        # each trace is long enough to have one there.
        body = "revisit alpha one" if index < 20 else "compute beta two"
        text = ("we check the value again. " * 120) + "Then " + body + ". Go on."
        traces.append({"problem_id": list(problems)[index % len(problems)],
                       "generated_ids": tokenizer.tokenize(text)[0],
                       "generated_text": text})
    traces_path = tmp_path / "traces.jsonl"
    traces_path.write_text("".join(json.dumps(row) + "\n" for row in traces),
                           encoding="utf-8")
    return problems_path, run_dir, traces_path


def test_reader_stage_all_collects_the_outcome_only_when_calibration_passed(
        tmp_path, monkeypatch):
    # Code review r2, F2: --stage all must pass the inner calibration decision, or the
    # documented one-command pipeline always writes "not collected".
    tokenizer = PieceTokenizer()
    problems_path, run_dir, traces_path = _reader_stage_fixture(tmp_path, tokenizer)
    mode = {"all_same": True}

    def stub(reader, system, user):
        if system == reader179.PREMISE_SYSTEM_PROMPT:
            return {"ok": True, "text": '{"label": "yes"}'}
        if mode["all_same"]:
            return {"ok": True, "text": '{"label": "revisits"}'}
        label = "revisits" if "alpha" in user else "proceeds"
        return {"ok": True, "text": json.dumps({"label": label})}

    monkeypatch.setattr(score179, "load_tokenizer", lambda _tokenizer: tokenizer)
    monkeypatch.setattr(reader179, "transport_for", lambda reader: stub)
    out_dir = tmp_path / "readers"
    argv = ["--stage", "all", "--run", str(run_dir), "--traces", str(traces_path),
            "--problems", str(problems_path), "--out", str(out_dir)]

    assert reader179.main(argv) == 0
    payload = json.loads((out_dir / "reader_outcome.json").read_text(encoding="utf-8"))
    assert payload["status"] == "not collected"
    assert "all 40" in payload["reason"]
    assert (out_dir / "premise.json").is_file()
    assert (out_dir / "calibration.json").is_file()

    mode["all_same"] = False
    assert reader179.main(argv) == 0
    payload = json.loads((out_dir / "reader_outcome.json").read_text(encoding="utf-8"))
    assert payload["calibration"]["collected"] is True
    assert payload["status"] == "collected" and payload["items"] == 16
    assert payload["by_arm"] is not None
    # A calibration payload passed whole (the --stage all shape) is accepted too.
    whole = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    direct = reader179.collect_reader_outcome(
        run_dir, {f"p{index}": f"Problem {index}" for index in range(4)}, tokenizer,
        tmp_path / "direct", calibration=whole, transports={"deepseek": stub,
                                                            "haiku": stub})
    assert direct["status"] == "collected" and direct["items"] == 16


def test_reader_outcome_skips_failed_rows_and_dedupes_a_resumed_slot(tmp_path):
    # Code review r2, F6: a failed row and a resumed (problem, arm) must not become extra
    # reader items; the descriptive rate is one item per problem and arm.
    tokenizer = _synthetic_run(tmp_path)
    rows = [json.loads(line) for line in
            (tmp_path / "arms.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    failed = dict(next(row for row in rows
                       if row["problem_id"] == "p0" and row["arm"] == "W"))
    failed.update({"status": "failed", "finish_reason": None, "generated_ids": [],
                   "placed_id": None, "sentence": ""})
    resumed = dict(next(row for row in rows
                        if row["problem_id"] == "p1" and row["arm"] == "W"))
    with open(tmp_path / "arms.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(failed) + "\n")
        handle.write(json.dumps(resumed) + "\n")
    problems = {f"p{index}": f"Problem {index}" for index in range(4)}
    payload = reader179.collect_reader_outcome(
        tmp_path, problems, tokenizer, tmp_path / "readers",
        calibration={"collected": True}, dry_run=True)
    assert payload["items"] == 16
    assert payload["skipped_rows"] == {"invalid": 1, "duplicate_slots": 1}
    keys = [(item["problem_id"], item["arm"]) for item in payload["labelled_items"]]
    assert len(keys) == len(set(keys)) == 16
    assert all(item["sentence"] for item in payload["labelled_items"])


def test_premise_drawer_is_seed_179_and_blind_to_arm_and_continuation():
    tokenizer = PieceTokenizer()
    problems = {f"p{index:02d}": f"Problem {index}" for index in range(60)}
    rows = [{"problem_id": problem_id,
             "prefix_ids": tokenizer.tokenize(f"step {index} ")[0], "prompt_ids_len": 0}
            for index, problem_id in enumerate(sorted(problems))]
    draw = reader179.draw_premise_items(rows, problems, tokenizer)
    assert draw["seed"] == 179 and draw["requested"] == 40 and draw["drawn"] == 40
    again = reader179.draw_premise_items(rows, problems, tokenizer)
    assert [item["problem_id"] for item in draw["items"]] == \
           [item["problem_id"] for item in again["items"]]
    for item in draw["items"]:
        assert set(item) == {"problem_id", "problem", "prefix"}  # no arm, no continuation
    with pytest.raises(ValueError, match="refuses"):
        reader179.draw_premise_items([{"problem_id": "p0", "prefix_ids": [1],
                                       "generated_ids": [2]}], problems, tokenizer)


def test_calibration_draw_and_kappa_rules():
    tokenizer = PieceTokenizer()
    problems = {f"p{index:02d}": f"Problem {index}" for index in range(45)}
    traces = []
    for index in range(45):
        text = ("we check the value again. " * 120) + "Wait, check step one. Then go on."
        ids = tokenizer.tokenize(text)[0]
        traces.append({"problem_id": f"p{index:02d}", "generated_ids": ids,
                       "generated_text": text})
    draw = reader179.calibration_items_from_traces(traces, problems, tokenizer)
    assert draw["drawn"] == 40 and draw["available"] == 45
    assert all(item["sentence"] for item in draw["items"])
    assert all(item["source"] == "part178-R8-at-cut" for item in draw["items"])

    labels = ["revisits"] * 20 + ["proceeds"] * 20
    perfect = reader179.calibration_result({"deepseek": labels, "haiku": list(labels)})
    assert perfect["collected"] is True and perfect["kappa"] == 1.0
    same = reader179.calibration_result({"deepseek": ["revisits"] * 40,
                                         "haiku": ["proceeds"] * 40})
    assert same["collected"] is False and same["either_reader_all_same"] is True
    low = reader179.calibration_result({
        "deepseek": ["revisits"] * 20 + ["proceeds"] * 20,
        "haiku": ["proceeds"] * 20 + ["revisits"] * 20})
    assert low["kappa"] is not None and low["kappa"] < 0.6 and low["collected"] is False
    unread = reader179.calibration_result({
        "deepseek": labels,
        "haiku": ["revisits"] * 19 + [None] + ["proceeds"] * 20})
    assert unread["kappa"] < 1.0  # an unread calibration item counts as a disagreement
    assert unread["collected"] is True  # one disagreement does not sink a 0.9 kappa


def test_kappa_is_binary_revisits_versus_not():
    # Cold check r1 finding 1: `other` and `proceeds` are both "not revisits", so readers that
    # agree on the binary split have kappa 1.0 even where their three-way labels differ.
    a = ["revisits", "proceeds", "other", "proceeds"]
    b = ["revisits", "other", "other", "proceeds"]
    assert reader179.cohen_kappa(list(zip(a, b))) == 1.0
    assert reader179.cohen_kappa(list(zip(a, ["revisits", None, "other", "proceeds"]))) < 1.0


def test_two_reader_outcome_counts_revisits_only_when_both_and_unread_per_arm():
    items = [
        {"arm": "O", "readers": {"deepseek": {"label": "revisits"},
                                 "haiku": {"label": "revisits"}}},
        {"arm": "O", "readers": {"deepseek": {"label": "revisits"},
                                 "haiku": {"label": "proceeds"}}},
        {"arm": "O", "readers": {"deepseek": {"label": "revisits"},
                                 "haiku": {"label": None}}},
        {"arm": "W", "readers": {"deepseek": {"label": "other"},
                                 "haiku": {"label": "other"}}},
    ]
    by_arm = reader179.two_reader_outcome(items)
    assert by_arm["O"] == {"items": 3, "revisits": 1, "not_revisits": 1, "unread": 1,
                           "unread_by_reader": {"deepseek": 0, "haiku": 1}}
    assert by_arm["W"]["items"] == 1 and by_arm["W"]["not_revisits"] == 1
    assert by_arm["S"]["items"] == 0


# --------------------------------------------------------------------------------------
# Tiny Qwen3.5 smoke: cut -> run (all arms, O2) -> score, Gate 5 on identical inputs
# --------------------------------------------------------------------------------------
def _real_tokenizer_or_skip():
    snapshots = sorted(glob.glob(CACHE_GLOB))
    if not snapshots:
        pytest.skip(f"no cached Qwen3.5-0.8B snapshot at {CACHE_GLOB}")
    from transformers import AutoTokenizer
    snapshot = snapshots[-1]
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, snapshot


def _tiny_model(tokenizer, snapshot):
    import torch
    from transformers import (Qwen3_5Config, Qwen3_5ForConditionalGeneration,
                              Qwen3_5TextConfig, Qwen3_5VisionConfig)

    real = json.loads(Path(snapshot, "config.json").read_text(encoding="utf-8"))
    text = real["text_config"]
    # Layers and width shrunk from the real 24-layer, hidden-1024 config; the family's
    # structural fields (hybrid layer types, gated attention, tied embeddings) are kept.
    text_config = Qwen3_5TextConfig(
        vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
        linear_key_head_dim=32, linear_value_head_dim=32,
        linear_num_key_heads=4, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
        max_position_embeddings=8192, eos_token_id=[248044, 248046], pad_token_id=248044,
        bos_token_id=1, mtp_num_hidden_layers=0,
        attention_bias=False, tie_word_embeddings=True,
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)))
    vision_config = Qwen3_5VisionConfig(depth=1, hidden_size=16, intermediate_size=32,
                                        num_heads=2, out_hidden_size=64,
                                        num_position_embeddings=64)
    torch.manual_seed(179)
    model = Qwen3_5ForConditionalGeneration(
        Qwen3_5Config(text_config=text_config, vision_config=vision_config)).eval()
    model.requires_grad_(False)
    return model


def _smoke_traces(tokenizer, count=4):
    traces, problems = [], {}
    openers = ["Then", "Wait", "So", "Hence"]
    for index in range(count):
        problem_id = f"smoke-{index}"
        problem = f"Synthetic smoke problem {index}: what is 1 plus 1?"
        problems[problem_id] = problem
        prompt = run178._prompt_ids(tokenizer, problem, True)
        text = ("we check the value again. " * (90 + 2 * index)) + openers[index] + " we stop."
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        traces.append({
            "part": 178, "set": "R8", "model": run179.MODEL, "revision": run179.REVISION,
            "attn_implementation": "eager", "thinking": True, "problem_id": problem_id,
            "generated_ids": ids,
            "generated_text": tokenizer.decode(ids, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False),
            "finish_reason": "cap", "end_token_ids": [248044, 248046], "end_token_id": None,
            "prompt_ids_sha256": prompt["prompt_ids_sha256"], "prompt_mode_valid": True,
            "think_token_id": prompt["think_token_id"],
            "think_close_token_id": prompt["think_close_token_id"],
        })
    return traces, problems


def test_tiny_qwen35_smoke_cut_run_score_and_gate5(tmp_path):
    tokenizer, snapshot = _real_tokenizer_or_skip()
    model = _tiny_model(tokenizer, snapshot)
    traces, problems = _smoke_traces(tokenizer)
    args = type("Args", (), {})()
    args.device = "cpu"
    args.out = tmp_path
    args.batch = 4
    args.max_new_tokens = 4
    args.limit = 4
    args.model = run179.MODEL
    args.revision = run179.REVISION
    args.traces = None
    args.problems = None
    summary = run179.run(args, config={
        "tokenizer": tokenizer, "model_object": model, "reference_model": model,
        "traces": traces, "problems": problems, "out": tmp_path, "device": "cpu",
        "batch": 4, "max_new_tokens": 4, "limit": 4, "gates": True, "dtype": "fp32"})
    assert summary["cuts"] == 4 and summary["assigned"] == 4 and summary["dropped"] == 0
    assert all(gate.get("passed") for gate in summary["gates"].values()), summary["gates"]
    assert summary["gates"]["gate5_same_token"]["passed"] is True

    rows = [json.loads(line) for line in (tmp_path / "arms.jsonl").read_text().splitlines()
            if line.strip()]
    assert len(rows) == 20
    by_key = {(row["problem_id"], row["arm"]): row for row in rows}
    for trace in traces:
        problem_id = trace["problem_id"]
        original_word = next(row["original_word"] for row in rows
                             if row["problem_id"] == problem_id)
        leading_form = next(row["leading_form"] for row in rows
                            if row["problem_id"] == problem_id)
        original_id = next(row["original_first_token_id"] for row in rows
                           if row["problem_id"] == problem_id)
        # Each arm placed its own token, and O/O2 the original one.
        for arm, word in (("W", "Wait"), ("S", "So"), ("T", "Then")):
            expected = tokenizer(cut179.LEADING_TEXT[leading_form] + word,
                                 add_special_tokens=False)["input_ids"]
            assert len(expected) == 1
            assert by_key[(problem_id, arm)]["placed_id"] == expected[0]
            assert by_key[(problem_id, arm)]["placed_text"] == cut179.LEADING_TEXT[leading_form] + word
        assert by_key[(problem_id, "O")]["placed_id"] == original_id
        assert by_key[(problem_id, "O2")]["placed_id"] == original_id
        # The prefix is the prompt plus exactly the generated ids before the cut.
        for arm in ("O", "W", "S", "T", "O2"):
            row = by_key[(problem_id, arm)]
            assert len(row["prefix_ids"]) == row["prompt_ids_len"] + row["cut"]
        # Gate 5: O2 equals O token for token, in the same batch slot and shape.
        o_row, o2_row = by_key[(problem_id, "O")], by_key[(problem_id, "O2")]
        assert o2_row["generated_ids"] == o_row["generated_ids"]
        assert (o2_row["batch_index"], o2_row["batch_slot"], o2_row["batch_size"]) == \
               (o_row["batch_index"], o_row["batch_slot"], o_row["batch_size"])
        # Shared seed and an identical placed id give an identical continuation, which is
        # the design's reason for reporting the original-Wait/So/Then rows separately.
        match_arm = {"wait": "W", "so": "S", "then": "T"}.get(original_word)
        if match_arm:
            assert (by_key[(problem_id, match_arm)]["generated_ids"] ==
                    by_key[(problem_id, "O")]["generated_ids"])
        # Rank and probability are recorded per arm before generation.
        for arm in ("O", "W", "S", "T"):
            assert by_key[(problem_id, arm)]["placed_rank"] >= 1
            assert 0.0 <= by_key[(problem_id, arm)]["placed_prob"] <= 1.0

    result = score179.score(tmp_path, tokenizer, out=tmp_path / "score.json")
    print("SMOKE " + json.dumps({
        "cuts": summary["cuts"], "assigned": summary["assigned"],
        "gates": {name: gate.get("passed") for name, gate in summary["gates"].items()},
        "placed_ids": {row["problem_id"]: {arm: by_key[(row["problem_id"], arm)]["placed_id"]
                                            for arm in ("O", "W", "S", "T", "O2")}
                       for row in rows if row["arm"] == "O"},
        "verdicts": {key: value["verdict"] for key, value in result["predictions"].items()},
        "premise": result["outcome_table"][0]["status"],
        "outcome_rows": len(result["outcome_table"]),
    }, sort_keys=True))
    assert result["part"] == 179
    # A 4-trace smoke is a pilot: it is not the registered 200-trace run, so no verdict is
    # read (review finding 1), and four-token continuations could not establish a bar.
    assert result["gates_ok"] is False
    assert result["registered_run"]["ok"] is False
    assert result["outcome_table"][0]["outcome"] == "premise check"
    assert set(result["predictions"]) == set(score179.PREDICTION_KEYS)
    for verdict in result["predictions"].values():
        assert verdict["verdict"] in ("held", "failed", "inconclusive", "unread")
        assert verdict["verdict"] != "held"
    assert (tmp_path / "score.json").is_file()


def test_gate3_bf16_against_float32_reference():
    tokenizer, snapshot = _real_tokenizer_or_skip()
    import torch
    reference = _tiny_model(tokenizer, snapshot)
    with torch.no_grad():
        reference.lm_head.weight.mul_(20.0)  # spread the random logits past the 0.12 margin
    bf16 = _tiny_model(tokenizer, snapshot).to(torch.bfloat16).eval()
    bf16.load_state_dict(reference.state_dict())
    prepared = [{"problem_id": f"p{index}",
                 "prefix_ids": tokenizer("Consider the step. " * 20,
                                         add_special_tokens=False)["input_ids"]}
                for index in range(4)]
    result = run179.gate3_forward_check(bf16, reference, prepared, "cpu",
                                        tokenizer.pad_token_id, margin=0.12)
    assert result["passed"] is True
    assert result["confident_rows"] >= 1
    assert all(row["agree"] for row in result["detail"] if row["checked"])


def test_run_arm_regenerates_a_failed_batch_once(tmp_path):
    tokenizer, snapshot = _real_tokenizer_or_skip()
    model = _tiny_model(tokenizer, snapshot)
    original_generate = model.generate
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("synthetic first-attempt failure")
        return original_generate(*args, **kwargs)

    model.generate = flaky
    prefix = tokenizer("Consider the step. ", add_special_tokens=False)["input_ids"]
    prepared = [{"problem_id": f"r{index}", "cut": 1, "prefix_ids": list(prefix),
                 "generated_prefix_ids": list(prefix),
                 "cut_kind": "space", "leading_form": "space",
                 "original_first_token_id": tokenizer(" x")["input_ids"][0],
                 "original_first_token_text": " x", "original_word": "x",
                 "wait_opener_in_prefix": False, "wait_opener_in_generated_prefix": False,
                 "wait_opener_in_prompt": False, "onset2k_char": None, "onset_token": None,
                 "prompt_ids_len": len(prefix),
                 "placed_ids": {"O": tokenizer(" x")["input_ids"][0],
                                "W": tokenizer(" Wait")["input_ids"][0],
                                "S": tokenizer(" So")["input_ids"][0],
                                "T": tokenizer(" Then")["input_ids"][0]},
                 "placed_rank": {"W": 1}, "placed_prob": {"W": 0.5},
                 "placed_logit": {"W": 1.0}}
                for index in range(2)]
    # Review note: the retry test writes into its own temp dir, never the package dir.
    out = tmp_path / "_retry_test.jsonl"
    fingerprint = run179.config_fingerprint("tiny", "test", 2, 2, "design-test",
                                            dtype="fp32", device="cpu")
    result = run179._run_arm(model, tokenizer, prepared, "W", out, "cpu",
                             tokenizer.pad_token_id,
                             {"model": "tiny", "revision": "test", "dtype": "fp32",
                              "tokenizer": tokenizer, "max_new_tokens": 2, "batch": 2,
                              "fingerprint": fingerprint, "design_sha256": "design-test"},
                             existing=set(), batch=2, max_new_tokens=2)
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    assert result["written"] == 2 and result["failed"] == 0
    assert calls["n"] == 2  # first attempt failed, the pinned retry succeeded
    assert all(row["regenerated"] is True for row in rows)
    assert all(row["finish_reason"] in ("end-of-turn", "cap") for row in rows)
    assert all(row["config_fingerprint"] == fingerprint for row in rows)
    assert all(row["batch_config"] == 2 for row in rows)


def test_resume_refuses_rows_from_a_different_config(tmp_path):
    tokenizer = PieceTokenizer()
    row = {"problem_id": "p0", "arm": "W", "status": "ok", "finish_reason": "cap",
           "generated_ids": [tokenizer.tok(" x")], "placed_id": tokenizer.tok(" Wait"),
           "config_fingerprint": "old-fingerprint"}
    out = tmp_path / "arms.jsonl"
    out.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="resume refused"):
        run179._existing_keys(out, "new-fingerprint")
    assert run179._existing_keys(out, "old-fingerprint") == {("p0", "W")}
    # Every pinned field moves the fingerprint: model, revision, tokens, batch, design.
    base = run179.config_fingerprint("m", "r", 512, 16, "d", dtype="fp32", device="cpu")
    assert base != run179.config_fingerprint("m2", "r", 512, 16, "d",
                                             dtype="fp32", device="cpu")
    assert base != run179.config_fingerprint("m", "r2", 512, 16, "d",
                                             dtype="fp32", device="cpu")
    assert base != run179.config_fingerprint("m", "r", 256, 16, "d",
                                             dtype="fp32", device="cpu")
    assert base != run179.config_fingerprint("m", "r", 512, 8, "d",
                                             dtype="fp32", device="cpu")
    assert base != run179.config_fingerprint("m", "r", 512, 16, "d2",
                                             dtype="fp32", device="cpu")
    # Code review r2, F5: dtype, device class and attention implementation are pinned too.
    pinned = run179.config_fingerprint("m", "r", 512, 16, "d", dtype="bf16",
                                       device="xpu", attn="eager")
    assert pinned != run179.config_fingerprint("m", "r", 512, 16, "d", dtype="fp32",
                                               device="xpu", attn="eager")
    assert pinned != run179.config_fingerprint("m", "r", 512, 16, "d", dtype="bf16",
                                               device="cpu", attn="eager")
    assert pinned != run179.config_fingerprint("m", "r", 512, 16, "d", dtype="bf16",
                                               device="xpu", attn="sdpa")
    # The device's index is not part of its class, so a card change alone does not refuse.
    assert pinned == run179.config_fingerprint("m", "r", 512, 16, "d", dtype="bf16",
                                               device="xpu:1", attn="eager")


def test_gate5_is_checked_before_the_full_run(tmp_path):
    """Review finding 2: O and O2 on the first 16 rows, Gate 5, and only then the rest."""
    tokenizer, snapshot = _real_tokenizer_or_skip()
    model = _tiny_model(tokenizer, snapshot)
    traces, problems = _smoke_traces(tokenizer)
    args = type("Args", (), {})()
    args.device = "cpu"
    args.out = tmp_path
    args.batch = 4
    args.max_new_tokens = 2
    args.limit = 4
    args.model = run179.MODEL
    args.revision = run179.REVISION
    args.traces = None
    args.problems = None
    original_generate = model.generate
    calls = {"n": 0}

    def nondeterministic(*call_args, **call_kwargs):
        calls["n"] += 1
        output = original_generate(*call_args, **call_kwargs)
        if calls["n"] == 2:  # the O2 call must differ from O on identical inputs
            output = output.clone()
            output[0, -1] = (int(output[0, -1]) + 1) % len(tokenizer)
        return output

    model.generate = nondeterministic
    with pytest.raises(run179.GateFailure, match="Gate 5"):
        run179.run(args, config={
            "tokenizer": tokenizer, "model_object": model, "reference_model": model,
            "traces": traces, "problems": problems, "out": tmp_path, "device": "cpu",
            "batch": 4, "max_new_tokens": 2, "limit": 4, "gates": True, "dtype": "fp32"})
    rows = [json.loads(line) for line in (tmp_path / "arms.jsonl").read_text().splitlines()
            if line.strip()]
    assert {row["arm"] for row in rows} == {"O", "O2"}  # W/S/T never ran
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["gates"]["gate5_same_token"]["passed"] is False
    assert summary["gates"]["gate5_same_token"]["mismatches"]


def test_run_gates_false_records_gate3_as_none_and_the_scorer_refuses(tmp_path):
    """Review finding 8: a skipped Gate 3 is ``passed: None`` and gates_ok refuses it."""
    tokenizer = PieceTokenizer()
    args = type("Args", (), {})()
    with pytest.raises(run179.GateFailure):
        run179.run(args, config={
            "tokenizer": tokenizer, "model_object": object(), "traces": [], "problems": {},
            "out": tmp_path, "device": "cpu", "batch": 4, "max_new_tokens": 2,
            "limit": None, "gates": False, "dtype": "fp32"})
    summary = json.loads((tmp_path / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["gates"]["gate3_bf16_vs_cpu"]["passed"] is None
    assert summary["gates"]["gate3_bf16_vs_cpu"]["skipped"] is True
    result = score179.score(tmp_path, tokenizer)
    assert result["gates_ok"] is False
    assert all(row["verdict"] == "unread" for row in result["predictions"].values())


def test_placed_sampler_penalizes_the_trace_prefix_and_placed_token():
    import torch

    logits = torch.tensor([[3.0, 2.9, 2.8, 0.0]])
    processor = run179.PlacedCpuSampler(
        [torch.Generator(device="cpu").manual_seed(179)], prompt_width=1, end_token_ids=(),
        pad_token_id=0, initial_seen=[[0, 1]])
    input_ids = torch.tensor([[0]])
    processor(input_ids, logits)
    assert bool(processor.seen_mask[0, 0]) and bool(processor.seen_mask[0, 1])
    assert not bool(processor.seen_mask[0, 2])
    # Without an initial seen list the first call penalizes nothing (the prompt rule).
    plain = run179.PlacedCpuSampler(
        [torch.Generator(device="cpu").manual_seed(179)], prompt_width=1, end_token_ids=(),
        pad_token_id=0, initial_seen=[[]])
    plain(input_ids, logits)
    assert not bool(plain.seen_mask.any())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
