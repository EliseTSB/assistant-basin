#!/usr/bin/env python3
"""Part 179 cut selection. Pure text/token functions; no torch import. (Design: Method, Cut, Eligible cut)

The design fixes two things that this module implements and nothing else:

* **Cut**: the first opener whose first token sits at generated position 512 or later and
  before the trace's ``onset2k`` converted to a token position.  The cut is just before
  that opener's first token.  Amendment 2 fixes the convention: positions are 1-based, so
  generated position 512 is 0-based index 511 (``CUT_FLOOR``).
* **Eligible cut**: that opener's word must be one token whose text is the word in title
  case with one of three leading forms (nothing, one space, one newline).  Lower-case
  openers, openers carrying markup and openers split over several tokens are skipped and
  counted by kind; the next opener is taken.

Nothing here reads a real trace at import time.  ``cut_trace`` is the only function that
needs a tokenizer, and it is only called by the runner on traces handed to it.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # python -I leaves script folders off sys.path
from part178 import words178  # noqa: E402

# Design: Method, Cut, as amended by Amendment 2 (2026-12-02): positions are 1-based
# throughout, so "generated position 512" is the 512th generated token, 0-based index 511.
CUT_FLOOR = 511
# Design: Method, Arms.  O places the original token; W/S/T place these words with the
# leading form copied from the original first token at the cut.
ARM_WORDS = {"W": "Wait", "S": "So", "T": "Then"}
PLACED_ARMS = ("W", "S", "T")
LEADING_FORMS = ("none", "space", "newline")
LEADING_TEXT = {"none": "", "space": " ", "newline": "\n"}
# Every skip the design names, plus the two mechanical skips the code needs (a token
# position past the generated ids, and a token whose own text does not equal the opener
# word with an allowed leading form).  The last is what a newline-leading arm string would
# hit on a tokenizer with no "\nWord" token: the row is then dropped by Gate 1.
SKIP_KINDS = ("before_floor", "at_or_after_onset", "lowercase", "not_title", "markup",
              "multi_token", "token_text_mismatch", "past_end")


def _decode(tokenizer, ids):
    """Decode one or more ids exactly as Part 178 did (no special-token filtering)."""
    try:
        return tokenizer.decode(list(map(int, ids)), skip_special_tokens=False,
                                clean_up_tokenization_spaces=False)
    except TypeError:
        return tokenizer.decode(list(map(int, ids)))


def encode_text(tokenizer, text):
    """Token ids for a string encoded on its own; the prefix ids are never re-encoded."""
    return list(words178._input_ids(tokenizer, text))


def visible_generated_ids(row):
    """Generated ids with a genuine trailing end token removed.

    Part 178 kept the stopping token in ``generated_ids`` and removed it from the text it
    stored.  The design counts tokens of the continuation, not the stop marker, so the
    same removal is used here and by the scorer.  An end id that is not last is left in
    place: it can only have been written as text for this part's purposes.
    """
    ids = [int(value) for value in row.get("generated_ids", []) or []]
    end_ids = tuple(int(value) for value in (row.get("end_token_ids") or ()))
    if ids and row.get("finish_reason") == "end-of-turn" and ids[-1] in end_ids:
        ids = ids[:-1]
    return ids


def trace_text(row, tokenizer):
    """Return the generated text and the visible generated ids, checking a stored text."""
    ids = visible_generated_ids(row)
    text = _decode(tokenizer, ids) if ids else str(row.get("generated_text") or "")
    stored = row.get("generated_text")
    matches = None if stored is None else (str(stored) == text)
    return text, ids, matches


def _constituent_tokens(offsets, start, end):
    return [index for index, (token_start, token_end) in enumerate(offsets)
            if token_end > start and token_start < end]


def leading_form_from_text(token_text, surface):
    """Match a token's own text to ``surface`` with one of the three leading forms.

    Returns ``(form, None)`` for a match and ``(None, "token_text_mismatch")`` otherwise.
    """
    for form in LEADING_FORMS:
        if token_text == LEADING_TEXT[form] + surface:
            return form, None
    return None, "token_text_mismatch"


def cut_kind(text, span):
    """Kind of text before the cut: sentence start after a newline, after a space, other.

    Design: Limits, "the kind of text before each cut (sentence start after a newline,
    after a space, other)".  The character examined is the one immediately before the
    opener word, not before any stripped markup: markup openers are skipped anyway.  A
    trace whose cut sits at position 0 of its generated text is ``start``.
    """
    position = int(span.get("marker_start", span["start"]))
    if position <= 0:
        return "start"
    previous = text[position - 1]
    if previous == "\n":
        return "newline"
    if previous.isspace():
        return "space"
    return "other"


def find_cut(text, ids, offsets, decode_id, onset_token=None, floor=CUT_FLOOR):
    """Find the design's eligible cut on one generated trace.

    ``text`` is the generated text, ``ids`` the visible generated ids and ``offsets`` the
    character offsets ``words178.token_offsets`` produced for those ids.  ``decode_id``
    maps one id to its own text.  ``onset_token`` is the trace's ``onset2k`` converted to
    a token position, or None.

    Returns a dict with ``cut`` (an index into ``ids``) and the cut span, or ``cut`` None
    and a ``reason``.  ``skipped`` counts every opener looked at, by kind.
    """
    skipped = Counter({kind: 0 for kind in SKIP_KINDS})
    spans = words178.opener_spans(text)
    scanned = 0
    for span in spans:
        token_index = int(words178._token_for_char(offsets, int(span["start"])))
        if token_index < int(floor):
            skipped["before_floor"] += 1
            continue
        scanned += 1
        if token_index >= len(ids):
            skipped["past_end"] += 1
            break
        if onset_token is not None and token_index >= int(onset_token):
            skipped["at_or_after_onset"] += 1
            return {"cut": None, "reason": "onset", "skipped": dict(skipped),
                    "openers_scanned": scanned, "blocking_span": _span_record(span, token_index)}
        # Design: markup (`**`, `- `, `1. `, `(`) is skipped.  opener_spans strips it;
        # the stripped characters sit between marker_start and the word start.
        gap = text[int(span.get("marker_start", span["start"])):int(span["start"])]
        if gap.strip():
            skipped["markup"] += 1
            continue
        if len(_constituent_tokens(offsets, int(span["start"]), int(span["end"]))) != 1:
            skipped["multi_token"] += 1
            continue
        surface = str(span["text"])
        if surface.islower():
            skipped["lowercase"] += 1
            continue
        if not surface.istitle():
            skipped["not_title"] += 1
            continue
        token_text = _decode_id_one(decode_id, int(ids[token_index]))
        form, reason = leading_form_from_text(token_text, surface)
        if form is None:
            skipped[reason] += 1
            continue
        return {"cut": token_index, "reason": "eligible", "skipped": dict(skipped),
                "openers_scanned": scanned, "cut_span": _span_record(span, token_index),
                "cut_kind": cut_kind(text, span), "leading_form": form,
                "token_text": token_text}
    return {"cut": None, "reason": "no_opener", "skipped": dict(skipped),
            "openers_scanned": scanned}


def _decode_id_one(decode_id, token_id):
    value = decode_id(token_id)
    if isinstance(value, (list, tuple)):
        return "".join(str(item) for item in value)
    return str(value)


def _span_record(span, token_index):
    return {"word": str(span["word"]), "surface": str(span["text"]),
            "char_start": int(span["start"]), "char_end": int(span["end"]),
            "marker_start": int(span.get("marker_start", span["start"])),
            "token_index": int(token_index)}


def arm_strings(leading_form, words=None):
    """The three placed strings for one leading form: same form plus Wait, So, Then."""
    words = dict(ARM_WORDS if words is None else words)
    return {arm: LEADING_TEXT[leading_form] + word for arm, word in words.items()}


def arm_token_ids(tokenizer, leading_form):
    """Encode each arm string on its own and report whether it is exactly one token."""
    result = {}
    for arm, value in arm_strings(leading_form).items():
        ids = encode_text(tokenizer, value)
        result[arm] = {"string": value, "ids": ids, "one_token": len(ids) == 1,
                       "placed_id": int(ids[0]) if len(ids) == 1 else None}
    return result


def arm_chain_ok(arm_ids):
    """Gate 1: every placed arm string must encode to exactly one token."""
    return all(bool(arm_ids[arm]["one_token"]) for arm in PLACED_ARMS)


def cut_trace(row, tokenizer, floor=CUT_FLOOR):
    """Apply the Cut and Eligible-cut rules to one Part 178 trace row.

    The returned record is what the design says to record per row; the runner adds the
    prompt and the per-arm placed-id facts.  A trace with no eligible cut is excluded and
    the caller counts it.
    """
    text, ids, text_matches = trace_text(row, tokenizer)
    offsets = words178.token_offsets(text, tokenizer, kept_ids=ids) if ids else []
    offset_ids, offsets = offsets if ids else ([], [])
    if ids and offset_ids != ids:
        raise ValueError("token offsets did not retain the generated ids")
    onset = words178.onset2k(text, tokenizer=tokenizer, kept_ids=ids) if ids else None
    onset_char = int(onset["char_index"]) if onset and onset.get("char_index") is not None else None
    onset_token = None
    if onset_char is not None and offsets:
        onset_token = int(words178._token_for_char(offsets, onset_char))
    found = find_cut(text, ids, offsets, lambda token_id: _decode(tokenizer, [token_id]),
                     onset_token=onset_token, floor=floor)
    record = {"problem_id": str(row.get("problem_id", row.get("id", ""))),
              "generated_tokens": len(ids),
              "text_matches_stored": text_matches,
              "onset2k_char": onset_char, "onset_token": onset_token,
              "skipped": dict(found["skipped"]), "openers_scanned": int(found["openers_scanned"]),
              "cut": found["cut"] if found["cut"] is not None else None,
              "cut_reason": found["reason"]}
    if found["cut"] is None:
        return record
    token_index = int(found["cut"])
    span = found["cut_span"]
    token_id = int(ids[token_index])
    record.update({
        "cut_unique_char": int(span["char_start"]),
        "cut_kind": found["cut_kind"],
        "leading_form": found["leading_form"],
        "original_first_token_id": token_id,
        "original_first_token_text": found["token_text"],
        "original_word": span["word"],
        "original_surface": span["surface"],
        "wait_opener_in_generated_prefix": any(
            item["word"] == "wait"
            for item in words178.opener_spans(text[:int(span["char_start"])])),
    })
    arms = arm_token_ids(tokenizer, found["leading_form"])
    record["arm_strings"] = {arm: arms[arm]["string"] for arm in PLACED_ARMS}
    record["arm_ids"] = {arm: arms[arm]["ids"] for arm in PLACED_ARMS}
    record["arm_single_token"] = {arm: arms[arm]["one_token"] for arm in PLACED_ARMS}
    record["arm_placed_ids"] = {arm: arms[arm]["placed_id"] for arm in PLACED_ARMS}
    record["dropped"] = not arm_chain_ok(arms)
    return record


def gate2_fixture_cases():
    """Synthetic cases frozen for Gate 2, expressed as generated-token pieces.

    Each case gives ``tokens`` (the visible generated ids' own texts, concatenated to the
    generated text), ``onset_token`` (or None) and ``expected_cut`` (a token index or
    None).  The test builds the text, ids and offsets directly, so the named generated
    positions are exact and no tokenizer enters the fixture.  Filler tokens are the
    single character ``a``.
    """
    def filler(count):
        return ["a"] * int(count)

    # Amendment 2: positions are 1-based, so "opener at exactly 512" is token index 511
    # and "one before" is index 510.  A token boundary is a generated position.
    return [
        {"name": "opener before 512", "tokens": filler(509) + [".", " Wait", " now", "."],
         "onset_token": None, "expected_cut": None},
        {"name": "opener at exactly 512", "tokens": filler(510) + [".", " Wait", " now", "."],
         "onset_token": None, "expected_cut": 511},
        {"name": "onset2k present after the cut", "tokens": filler(510) + [".", " Wait", " now", "."],
         "onset_token": 514, "expected_cut": 511},
        {"name": "onset2k present before the cut", "tokens": filler(510) + [".", " Wait", " now", "."],
         "onset_token": 509, "expected_cut": None},
        {"name": "line-start opener at 512", "tokens": filler(510) + ["\n", "Wait", " now", "."],
         "onset_token": None, "expected_cut": 511},
        {"name": "space-start opener at 512", "tokens": filler(510) + [".", " Wait", " now", "."],
         "onset_token": None, "expected_cut": 511},
        {"name": "lower-case opener skipped", "tokens": filler(510) + [".", " wait", " now", "."],
         "onset_token": None, "expected_cut": None},
        {"name": "markup opener skipped", "tokens": filler(510) + [".", " ", "**", "Wait", "**", " now", "."],
         "onset_token": None, "expected_cut": None},
        {"name": "multi-token opener skipped", "tokens": filler(510) + [".", " Wai", "t", " now", "."],
         "onset_token": None, "expected_cut": None},
        {"name": "eligible opener after skipped ones",
         "tokens": filler(510) + [".", " wait", " now", ".", " Then", " go", "."],
         "onset_token": None, "expected_cut": 514},
    ]


__all__ = ["CUT_FLOOR", "ARM_WORDS", "PLACED_ARMS", "SKIP_KINDS", "cut_trace", "find_cut",
           "visible_generated_ids", "trace_text", "arm_strings", "arm_token_ids",
           "arm_chain_ok", "leading_form_from_text", "cut_kind", "gate2_fixture_cases"]
