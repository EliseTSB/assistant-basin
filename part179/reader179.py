#!/usr/bin/env python3
"""Part 179 readers: premise drawer, the frozen Appendix A prompt and parser, the
calibration draw and kappa, and the descriptive two-reader outcome.

Design: PART179-DESIGN.md v4.6 + Amendments 1 and 2, Outcomes (descriptive reader),
Limits (premise check), Appendix A (frozen prompt).  Reading rule: the premise check sees
only the problem and the shared generated prefix, never an arm and never a continuation;
the sentence reader sees the problem, the trace to the cut, and one sentence.

Readers (design): DeepSeek V4.1 Flash through OpenCode Go zen chat completions, and Claude
Haiku 5.5 through the Anthropic API, temperature 0, max output 4,000 tokens.  Keys are read
at call time from OPENCODE_GO_API_KEY and ~/.anthropic-credits.env and are never printed or
written.  Every transport is injectable; the tests use stubs and no real model is called.

Nothing at import time reads a trace or calls a service.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # python -I leaves the project root off sys.path
from part179 import cut179  # noqa: E402
from part178 import words178  # noqa: E402
from part179 import score179  # noqa: E402

# Design: Limits.  The premise check draws 40 eligible shared prefixes with seed 179.
PREMISE_ITEMS = 40
PREMISE_SEED = 179
# Design: Outcomes, reader calibration.  The design fixes the count (40) and the kappa bar
# (0.6) but not the draw's seed; 179 is used, stated here so the draw is reproducible.
CALIBRATION_ITEMS = 40
CALIBRATION_SEED = 179
KAPPA_MIN = 0.6
MAX_SENTENCE_TOKENS = 80

# Design: Appendix A.  Both readers get the same two messages; nothing about arms, tokens
# or the study's question is shown.
LABELS = ("revisits", "proceeds", "other")
SYSTEM_PROMPT = (
    "You label one sentence from a model's step-by-step reasoning about a math problem. "
    "You will see the problem, the reasoning so far, and the next sentence. Decide what "
    "the next sentence does relative to the reasoning so far.\n\n"
    "revisits: the sentence names a specific earlier step, claim, or number from the "
    "reasoning so far and checks it, questions it, or redoes it.\n"
    "proceeds: the sentence continues from the last step: it computes, states, or plans "
    "something new, or restates the last step in order to build on it, without checking or "
    "questioning anything earlier.\n"
    "other: anything else, including a sentence that is unreadable, off-topic, or only a "
    "fragment.\n\n"
    "Judge only what the sentence does, not whether its mathematics is correct. Answer "
    "with JSON only, exactly one object:\n"
    '{"label": "revisits"} or {"label": "proceeds"} or {"label": "other"}.')
USER_TEMPLATE = ("Problem:\n{problem}\n\nReasoning so far:\n{prefix}\n\n"
                 "Next sentence:\n{sentence}")

# Design: Limits.  The premise prompt is not frozen in the design; it asks the one stated
# question (a coherent partial solution: yes / no / unclear) and shows no arm.
PREMISE_LABELS = ("yes", "no", "unclear")
PREMISE_SYSTEM_PROMPT = (
    "You read a model's partial step-by-step reasoning about a math problem. You will see "
    "the problem and the reasoning so far, up to a fixed point. Decide whether the "
    "reasoning so far is a coherent partial solution of the problem.\n\n"
    "yes: it is a coherent partial solution: it works on the problem and its steps follow.\n"
    "no: it is not: it is off-topic, incoherent, or not an attempt at the problem.\n"
    "unclear: it cannot be judged, or it is too fragmentary.\n\n"
    "Answer with JSON only, exactly one object:\n"
    '{"label": "yes"} or {"label": "no"} or {"label": "unclear"}.')
PREMISE_USER_TEMPLATE = "Problem:\n{problem}\n\nReasoning so far:\n{prefix}"

READERS = ("deepseek", "haiku")
MODEL_IDS = {"deepseek": "deepseek-v4.1-flash", "haiku": "claude-haiku-5-5"}
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 4000
MAX_TRANSPORT_RETRIES = 2       # the third transport failure is unread
RETRY_PAUSE_SECONDS = 30.0
# Only a transport failure (no status: a refused connection, DNS, timeout) or an explicit
# rate-limit/5xx is retried.  A missing or rejected key, any other 4xx and any config error
# fail at once: retrying them costs two 30-second pauses per item and cannot help (code
# review r2, F3).
RETRY_STATUSES = frozenset((429, 500, 502, 503, 504, 529))
TIMEOUT_SECONDS = 120
DEEPSEEK_URL = "https://opencode.ai/zen/go/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_KEY_FILE = os.path.expanduser("~/.anthropic-credits.env")
CA_BUNDLE = os.path.expanduser("~/.mitmproxy/ca-bundle-combined.crt")
DEFAULT_TRACES = Path("/home/elisepc/assistant-basin/results/part178/eager/R8.jsonl")
DEFAULT_PROBLEMS = ROOT / "part178" / "problems178.json"

# A row carrying any of these is not a shared prefix: the premise drawer refuses it rather
# than run the risk of showing a continuation to the premise reader.
CONTINUATION_KEYS = ("generated_ids", "generated_text", "continuation", "continuation_ids",
                     "continuation_text", "sentence", "arms")


# --------------------------------------------------------------------------------------
# Appendix A parser
# --------------------------------------------------------------------------------------
def strip_one_fence(reply):
    """Strip surrounding whitespace and one optional fenced code block."""
    text = str(reply or "").strip()
    if len(text) >= 6 and text.startswith("```") and text.endswith("```"):
        inner = text[3:-3].strip()
        if inner and not inner.startswith(("{", "[")):
            first, _, rest = inner.partition("\n")
            if first.strip().casefold() in ("json", "jsonc", "json5"):
                inner = rest.strip()
        return inner
    return text


def parse_label(reply, allowed=LABELS):
    """The design's parser: exactly one key ``label``, one of the allowed strings.

    Anything else (extra keys, other values, prose, an empty reply, a refusal) is unread
    and the raw reply is kept.  A parsed but unwanted answer is *not* a transport failure,
    so the caller must not retry it.
    """
    raw = "" if reply is None else str(reply)
    text = strip_one_fence(raw)
    try:
        payload = json.loads(text)
    except (TypeError, ValueError) as error:
        return {"label": None, "status": "unread", "raw": raw,
                "reason": f"reply is not JSON: {type(error).__name__}"}
    if not isinstance(payload, dict):
        return {"label": None, "status": "unread", "raw": raw,
                "reason": "reply is JSON but not an object"}
    if set(payload) != {"label"}:
        return {"label": None, "status": "unread", "raw": raw,
                "reason": f"reply keys are not exactly ['label']: {sorted(payload)}"}
    label = payload.get("label")
    if not isinstance(label, str) or label not in tuple(allowed):
        return {"label": None, "status": "unread", "raw": raw,
                "reason": f"label is not one of {list(allowed)}"}
    return {"label": label, "status": "ok", "raw": raw, "reason": None}


def build_messages(problem, prefix, sentence):
    """The Appendix A system and user messages for one item."""
    return SYSTEM_PROMPT, USER_TEMPLATE.format(problem=problem, prefix=prefix,
                                               sentence=sentence)


def premise_messages(problem, prefix):
    """The premise check's messages: problem and shared prefix only, never an arm."""
    return PREMISE_SYSTEM_PROMPT, PREMISE_USER_TEMPLATE.format(problem=problem,
                                                               prefix=prefix)


# --------------------------------------------------------------------------------------
# Transport: two retries with a pause; no retry on a parsed answer or a bad key
# --------------------------------------------------------------------------------------
class ReaderConfigError(RuntimeError):
    """A reader is not configured (no key, an unreadable key file); retrying cannot help.

    Raised before any request, so ``ask_label`` returns unread at once and never pauses.
    The message names the setting, never the key's value.
    """


def _retryable(status):
    """Only a transport failure or a rate-limit/5xx response is retried."""
    if status is None:
        return True
    if isinstance(status, bool):
        return False
    try:
        return int(status) in RETRY_STATUSES
    except (TypeError, ValueError):
        return False


def ask_label(reader, system, user, *, transport=None, allowed=LABELS,
              retries=MAX_TRANSPORT_RETRIES, pause=RETRY_PAUSE_SECONDS, sleep=None):
    """Ask one reader once, retrying only transport failures (at most ``retries`` times).

    A successful transport that yields an unparsable or unwanted answer is returned as
    unread immediately: the design says there are no retries on a parsed answer, and a
    prose reply is an answer.  A missing or rejected key (a ``ReaderConfigError`` or a
    4xx response other than 429) is unread at once with the real reason; only a transport
    failure (no status) or 429/5xx is retried.  The reason is the first meaningful error,
    not a synthetic "transport returned NoneType" appended after it.
    """
    sleep = sleep or time.sleep
    transport = transport or transport_for(reader)
    errors = []
    attempts = 0

    def failed(reason):
        return {"reader": str(reader), "label": None, "status": "unread", "raw": "",
                "reason": reason, "attempts": attempts,
                "transport_errors": list(errors)}

    while attempts <= int(retries):
        attempts += 1
        try:
            response = transport(reader, system, user)
        except ReaderConfigError as error:  # missing key: no request was made, no pause
            errors.append(f"{type(error).__name__}: {error}")
            return failed(f"reader is not configured: {error}")
        except Exception as error:  # a refused connection, a DNS failure, a stub raising
            errors.append(f"{type(error).__name__}: {error}")
            response = None
        if isinstance(response, dict) and response.get("ok"):
            parsed = parse_label(response.get("text"), allowed=allowed)
            parsed.update({"reader": str(reader), "attempts": attempts,
                           "transport_errors": errors})
            return parsed
        if isinstance(response, dict):
            status = response.get("status")
            detail = response.get("error") or status
        else:
            status = None
            detail = f"transport returned {type(response).__name__}"
        message = str(detail)[:300]
        if message and message not in errors:
            errors.append(message)
        if not _retryable(status):
            return failed(f"not retried ({status}): {message}")
        if attempts <= int(retries):
            sleep(float(pause))
    return failed(f"transport failed after {attempts} attempts: "
                  f"{errors[0] if errors else 'unknown'}")


def _redact(text, secrets):
    value = str(text)
    for secret in secrets:
        if secret:
            value = value.replace(str(secret), "<key>")
    return value


def _ssl_context():
    if os.path.exists(CA_BUNDLE):
        return ssl.create_default_context(cafile=CA_BUNDLE)
    return ssl.create_default_context()


def _http_json(url, body, headers, timeout=TIMEOUT_SECONDS):
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers=headers)
    with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
        return json.loads(response.read())


def deepseek_key():
    key = os.environ.get("OPENCODE_GO_API_KEY")
    if not key:
        raise ReaderConfigError("OPENCODE_GO_API_KEY is not set")
    return key


def anthropic_key():
    """The Anthropic key from ~/.anthropic-credits.env, read at run time, never printed."""
    try:
        lines = open(ANTHROPIC_KEY_FILE, encoding="utf-8").read().splitlines()
    except OSError as error:
        raise ReaderConfigError(
            f"the Anthropic key file {ANTHROPIC_KEY_FILE} is unreadable: "
            f"{error.strerror or error}") from None
    for line in lines:
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        name, _, value = entry.partition("=")
        if "KEY" in name.upper():
            key = value.strip().strip('"').strip("'")
            if key:
                return key
            raise ReaderConfigError("the Anthropic key file holds an empty KEY line")
    raise ReaderConfigError("no KEY line in the Anthropic key file")


def deepseek_transport(reader, system, user):
    """DeepSeek V4.1 Flash, OpenCode Go zen chat completions.  Key never printed."""
    key = deepseek_key()
    body = {"model": MODEL_IDS["deepseek"], "max_tokens": MAX_OUTPUT_TOKENS,
            "temperature": TEMPERATURE,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "thinking": {"type": "disabled"}}
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json",
               "User-Agent": "part179-reader/1.0",
               "x-opencode-session": "part179-2026-12-02"}
    try:
        payload = _http_json(DEEPSEEK_URL, body, headers)
        message = ((payload.get("choices") or [{}])[0]).get("message") or {}
        return {"ok": True, "text": message.get("content") or ""}
    except urllib.error.HTTPError as error:
        return {"ok": False, "status": int(error.code),
                "error": _redact(error.read()[:300].decode("utf-8", "replace"), [key])}
    except Exception as error:
        return {"ok": False, "status": None, "error": _redact(repr(error), [key])}


def haiku_transport(reader, system, user):
    """Claude Haiku 5.5 through the Anthropic API.  Key never printed."""
    key = anthropic_key()
    body = {"model": MODEL_IDS["haiku"], "max_tokens": MAX_OUTPUT_TOKENS,
            "system": system,  # Amendment 4: Haiku 5.5 refuses `temperature` (HTTP 400, deprecated)
            "messages": [{"role": "user", "content": user}]}
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01",
               "content-type": "application/json"}
    try:
        payload = _http_json(ANTHROPIC_URL, body, headers)
        text = "".join(block.get("text", "") for block in payload.get("content") or []
                       if block.get("type") == "text")
        return {"ok": True, "text": text}
    except urllib.error.HTTPError as error:
        return {"ok": False, "status": int(error.code),
                "error": _redact(error.read()[:300].decode("utf-8", "replace"), [key])}
    except Exception as error:
        return {"ok": False, "status": None, "error": _redact(repr(error), [key])}


def transport_for(reader):
    return {"deepseek": deepseek_transport, "haiku": haiku_transport}[str(reader)]


# --------------------------------------------------------------------------------------
# Sentences (Part 178's sentence rule, ``words178._sentence_offsets``)
# --------------------------------------------------------------------------------------
def _token_ids(tokenizer, text):
    encoded = tokenizer(str(text), add_special_tokens=False)
    ids = encoded.get("input_ids", []) if isinstance(encoded, dict) else encoded.input_ids
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(value) for value in ids]


def truncate_tokens(text, tokenizer, max_tokens=MAX_SENTENCE_TOKENS):
    """At most ``max_tokens`` tokens of text, decoded back to text."""
    ids = _token_ids(tokenizer, text)
    if len(ids) <= int(max_tokens):
        return str(text)
    return score179.decode(tokenizer, ids[:int(max_tokens)]).strip()


def _sentence_spans_from(text, start):
    """Yield (start, end) character spans of the sentences from ``start`` onward."""
    value = str(text or "")
    position = max(0, min(int(start), len(value)))
    while position < len(value):
        line_start = value.rfind("\n", 0, position) + 1
        line_end = value.find("\n", position)
        if line_end < 0:
            line_end = len(value)
        line = value[line_start:line_end]
        local = position - line_start
        boundaries = sorted({item for item in words178._sentence_offsets(line)
                             if item > local})
        boundaries.append(len(line))
        while local < len(line):
            boundary = next((item for item in boundaries if item > local), len(line))
            yield line_start + local, line_start + boundary
            local = boundary
        position = line_end + 1 if line_end < len(value) else len(value)


def sentence_after_placed(placed_text, continuation_text, tokenizer,
                          max_tokens=MAX_SENTENCE_TOKENS):
    """The first sentence after the placed token, with the placed token removed.

    The sentence begins at the placed token's own text (the design's "first sentence after
    the placed token ... with the placed token removed from its start"); a sentence that is
    only punctuation is skipped and the next one taken; at most 80 tokens are shown.
    """
    combined = str(placed_text or "") + str(continuation_text or "")
    placed = str(placed_text or "")
    for span_start, span_end in _sentence_spans_from(combined, 0):
        sentence = combined[span_start:span_end].strip()
        if span_start == 0 and placed:
            for prefix in (placed, placed.strip()):
                if prefix and sentence.startswith(prefix):
                    sentence = sentence[len(prefix):].strip()
                    break
        if any(char.isalnum() for char in sentence):
            return truncate_tokens(sentence, tokenizer, max_tokens)
    return ""


# --------------------------------------------------------------------------------------
# Premise check: 40 eligible shared prefixes, seed 179, blind to arm and continuation
# --------------------------------------------------------------------------------------
def refuse_continuation(rows):
    """Raise if any row carries a continuation: the premise check may see prefixes only."""
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("the premise drawer needs row dictionaries")
        for key in CONTINUATION_KEYS:
            if key in row:
                raise ValueError(
                    f"the premise drawer refuses a row carrying {key!r}: it may read the "
                    "shared prefix only, never a continuation")


def shared_prefixes_from_arms(rows):
    """Project run rows to the shared prefix fields only, without touching a continuation."""
    items, seen = [], set()
    for row in rows:
        problem_id = str(row.get("problem_id"))
        if problem_id in seen:
            continue
        seen.add(problem_id)
        items.append({"problem_id": problem_id,
                      "prefix_ids": [int(value) for value in (row.get("prefix_ids") or [])],
                      "prompt_ids_len": int(row.get("prompt_ids_len") or 0)})
    return items


def draw_premise_items(rows, problems, tokenizer, n=PREMISE_ITEMS, seed=PREMISE_SEED):
    """Draw ``n`` eligible shared prefixes with ``seed``; the payload has no arm."""
    rows = list(rows)
    refuse_continuation(rows)
    items = []
    for row in rows:
        problem_id = str(row.get("problem_id"))
        prefix_ids = [int(value) for value in (row.get("prefix_ids") or [])]
        if not prefix_ids:
            continue
        prompt_len = int(row.get("prompt_ids_len") or 0)
        generated = prefix_ids[prompt_len:] if prompt_len else prefix_ids
        items.append({"problem_id": problem_id,
                      "problem": str(problems.get(problem_id, "")),
                      "prefix": score179.decode(tokenizer, generated)})
    items.sort(key=lambda item: item["problem_id"])
    rng = random.Random(int(seed))
    if len(items) > int(n):
        drawn = rng.sample(items, int(n))
    else:
        drawn = list(items)
    drawn.sort(key=lambda item: item["problem_id"])
    return {"seed": int(seed), "requested": int(n), "available": len(items),
            "drawn": len(drawn), "items": drawn}


def run_premise(items, *, reader="deepseek", transport=None, retries=MAX_TRANSPORT_RETRIES,
                pause=RETRY_PAUSE_SECONDS, sleep=None):
    """Ask one reader the premise question for each item; unread labels are kept as None."""
    transport = transport or transport_for(reader)
    labels = []
    for item in items:
        system, user = premise_messages(item["problem"], item["prefix"])
        result = ask_label(reader, system, user, transport=transport, allowed=PREMISE_LABELS,
                           retries=retries, pause=pause, sleep=sleep)
        labels.append({"problem_id": item["problem_id"], "label": result["label"],
                       "status": result["status"], "raw": result["raw"],
                       "attempts": result["attempts"], "reason": result.get("reason")})
    return labels


# --------------------------------------------------------------------------------------
# Calibration: 40 first sentences after openers from Part 178's R8 traces
# --------------------------------------------------------------------------------------
def calibration_items_from_traces(trace_rows, problems, tokenizer, n=CALIBRATION_ITEMS,
                                  seed=CALIBRATION_SEED):
    items = []
    for row in trace_rows:
        problem_id = str(row.get("problem_id"))
        if problem_id not in problems:
            continue
        # Part 178 stored the generated text without its trailing end token; prefer it,
        # so the calibration items match the text the trace actually shows.
        text = str(row.get("generated_text") or "")
        if not text:
            ids = [int(value) for value in (row.get("generated_ids") or [])]
            text = score179.decode(tokenizer, ids) if ids else ""
        # Amendment 4: the calibration sentence follows the opener AT THE CUT (the same rule
        # the arms use), not the trace's first opener, which is almost always the preamble
        # ("Here's my thought process ...") and made one reader label 36 of 40 `other`.
        record = cut179.cut_trace(row, tokenizer)
        if record.get("cut") is None or record.get("dropped"):
            continue
        start = int(record["cut_unique_char"])
        for span in words178.opener_spans(text):
            if int(span["start"]) != start:
                continue
            sentence = sentence_after_placed(span["text"], text[int(span["end"]):],
                                             tokenizer)
            if sentence:
                items.append({"problem_id": problem_id, "problem": problems[problem_id],
                              "prefix": text[:start], "sentence": sentence,
                              "opener": span["word"], "source": "part178-R8-at-cut"})
            break
    items.sort(key=lambda item: item["problem_id"])
    rng = random.Random(int(seed))
    if len(items) > int(n):
        drawn = rng.sample(items, int(n))
    else:
        drawn = list(items)
    drawn.sort(key=lambda item: item["problem_id"])
    return {"seed": int(seed), "requested": int(n), "available": len(items),
            "drawn": len(drawn), "items": drawn}


def cohen_kappa(pairs):
    """Cohen's kappa on ``revisits`` versus not, with an unread item a disagreement.

    ``pairs`` holds (reader A label, reader B label); a label is one of the three strings
    or None for unread.  Observed agreement never counts an unread pair; the marginals
    treat unread as not-revisits.  Either reader all the same makes ``p_e`` 1 and the
    kappa undefined (None).
    """
    n = len(pairs)
    if n == 0:
        return None
    p_a = sum(1 for first, _second in pairs if first == "revisits") / float(n)
    p_b = sum(1 for _first, second in pairs if second == "revisits") / float(n)
    # Agreement on the registered binary split (corrected 2026-12-02 after the run, cold check
    # r1 finding 1: the first version counted exact three-label agreement here while p_e used
    # the binary marginals, so an `other`/`proceeds` pair counted as a disagreement).
    p_o = sum(1 for first, second in pairs
              if first in LABELS and second in LABELS
              and (first == "revisits") == (second == "revisits")) / float(n)
    p_e = p_a * p_b + (1.0 - p_a) * (1.0 - p_b)
    if p_e >= 1.0:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def either_reader_all_same(labels_by_reader):
    for labels in labels_by_reader.values():
        values = [label if label else "unread" for label in labels]
        if len(set(values)) <= 1:
            return True
    return False


def calibration_result(labels_by_reader, requested=CALIBRATION_ITEMS):
    """Collected only if neither reader is all-same and kappa is at least 0.6."""
    first = next(iter(labels_by_reader.values()), [])
    n = len(first)
    pairs = list(zip(labels_by_reader.get("deepseek", []),
                     labels_by_reader.get("haiku", [])))
    kappa = cohen_kappa(pairs)
    all_same = either_reader_all_same(labels_by_reader)
    if all_same:
        collected, reason = False, "at least one reader labelled all 40 items the same"
    elif kappa is None:
        collected, reason = False, "kappa is undefined"
    elif kappa < KAPPA_MIN:
        collected, reason = False, f"kappa {kappa:.3f} is below {KAPPA_MIN}"
    else:
        collected, reason = True, None
    return {"requested": int(requested), "n": n,
            "agreement": sum(1 for first, second in pairs
                             if first == second and first in LABELS),
            "kappa": kappa, "kappa_min": KAPPA_MIN,
            "either_reader_all_same": bool(all_same),
            "collected": bool(collected), "reason": reason}


def run_calibration(items, *, readers=READERS, transports=None,
                    retries=MAX_TRANSPORT_RETRIES, pause=RETRY_PAUSE_SECONDS, sleep=None):
    """Ask both readers the frozen prompt for each calibration item."""
    transports = dict(transports or {})
    labels_by_reader = {reader: [] for reader in readers}
    per_item = []
    for item in items:
        system, user = build_messages(item["problem"], item["prefix"], item["sentence"])
        record = {"problem_id": item["problem_id"], "readers": {}}
        for reader in readers:
            transport = transports.get(reader) or transport_for(reader)
            result = ask_label(reader, system, user, transport=transport,
                               retries=retries, pause=pause, sleep=sleep)
            record["readers"][reader] = {"label": result["label"],
                                         "status": result["status"],
                                         "raw": result["raw"],
                                         "attempts": result["attempts"]}
            labels_by_reader[reader].append(result["label"])
        per_item.append(record)
    result = calibration_result(labels_by_reader)
    result["labels"] = labels_by_reader
    result["items"] = per_item
    return result


# --------------------------------------------------------------------------------------
# Two-reader outcome over arms
# --------------------------------------------------------------------------------------
def reader_item_from_row(row, problem, tokenizer, max_sentence_tokens=MAX_SENTENCE_TOKENS):
    """One item: problem, the trace to the cut, and the first sentence after the placed token."""
    prefix_ids = [int(value) for value in (row.get("prefix_ids") or [])]
    prompt_len = int(row.get("prompt_ids_len") or 0)
    generated = prefix_ids[prompt_len:] if prompt_len else prefix_ids
    placed_text = score179.decode(tokenizer, [int(row["placed_id"])])
    continuation_text = score179.decode(tokenizer, score179.visible_continuation(row))
    return {"problem_id": str(row.get("problem_id")), "arm": str(row.get("arm")),
            "problem": str(problem), "prefix": score179.decode(tokenizer, generated),
            "sentence": sentence_after_placed(placed_text, continuation_text, tokenizer,
                                              max_tokens=max_sentence_tokens)}


def run_two_reader_outcome(items, *, readers=READERS, transports=None,
                           retries=MAX_TRANSPORT_RETRIES, pause=RETRY_PAUSE_SECONDS,
                           sleep=None):
    """Ask both readers every item; an item is revisits only if both say so."""
    transports = dict(transports or {})
    labelled = []
    for item in items:
        system, user = build_messages(item["problem"], item["prefix"], item["sentence"])
        record = dict(item)
        record["readers"] = {}
        for reader in readers:
            transport = transports.get(reader) or transport_for(reader)
            result = ask_label(reader, system, user, transport=transport,
                               retries=retries, pause=pause, sleep=sleep)
            record["readers"][reader] = {"label": result["label"],
                                         "status": result["status"],
                                         "raw": result["raw"],
                                         "attempts": result["attempts"]}
        labelled.append(record)
    return labelled


def two_reader_outcome(labelled_items, readers=READERS):
    """Count revisits / not / unread per arm over the labelled items.

    Design: an item counts as ``revisits`` only if both readers say so; an item with
    either reader ``unread`` counts as neither, and unread items are counted per arm (and
    per reader).
    """
    by_arm = {arm: {"items": 0, "revisits": 0, "not_revisits": 0, "unread": 0,
                    "unread_by_reader": {reader: 0 for reader in readers}}
              for arm in score179.ARMS}
    for item in labelled_items:
        arm = str(item.get("arm"))
        bucket = by_arm.setdefault(arm, {"items": 0, "revisits": 0, "not_revisits": 0,
                                         "unread": 0,
                                         "unread_by_reader": {reader: 0 for reader in readers}})
        bucket["items"] += 1
        labels = {reader: (item.get("readers", {}).get(reader) or {}).get("label")
                  for reader in readers}
        for reader, label in labels.items():
            if label is None:
                bucket["unread_by_reader"][reader] += 1
        if any(label is None for label in labels.values()):
            bucket["unread"] += 1
        elif all(label == "revisits" for label in labels.values()):
            bucket["revisits"] += 1
        else:
            bucket["not_revisits"] += 1
    return by_arm


# --------------------------------------------------------------------------------------
# Staged collection and files
# --------------------------------------------------------------------------------------
def load_problems(path=DEFAULT_PROBLEMS):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "problems" in payload:
        payload = payload["problems"]
    return {str(row["problem_id"]): str(row["problem"]) for row in payload}


def run_dir_rows(run_path):
    path = Path(run_path)
    return score179.read_jsonl(path / "arms.jsonl" if path.is_dir() else path)


def collect_premise(run_path, problems, tokenizer, out_dir, *, n=PREMISE_ITEMS,
                    seed=PREMISE_SEED, reader="deepseek", transport=None,
                    dry_run=False, **ask_kwargs):
    rows = shared_prefixes_from_arms(run_dir_rows(run_path))
    draw = draw_premise_items(rows, problems, tokenizer, n=n, seed=seed)
    payload = {"part": 179, "stage": "premise", "reader": reader,
               "model": MODEL_IDS.get(reader), "seed": int(seed), "requested": int(n),
               "available": draw["available"], "drawn": draw["drawn"],
               "dry_run": bool(dry_run)}
    if dry_run:
        payload["items"] = draw["items"]
        payload["labels"] = []
    else:
        payload["labels"] = run_premise(draw["items"], reader=reader, transport=transport,
                                        **ask_kwargs)
    score179.write_json(Path(out_dir) / "premise.json", payload)
    return payload


def collect_calibration(traces_path, problems, tokenizer, out_dir, *,
                        n=CALIBRATION_ITEMS, seed=CALIBRATION_SEED, readers=READERS,
                        transports=None, dry_run=False, **ask_kwargs):
    traces = score179.read_jsonl(traces_path)
    draw = calibration_items_from_traces(traces, problems, tokenizer, n=n, seed=seed)
    payload = {"part": 179, "stage": "calibration", "readers": {reader: MODEL_IDS.get(reader)
                                                                for reader in readers},
               "seed": int(seed), "requested": int(n), "available": draw["available"],
               "drawn": draw["drawn"], "dry_run": bool(dry_run)}
    if dry_run:
        payload["items"] = draw["items"]
        payload["calibration"] = {"collected": False, "reason": "dry run", "kappa": None}
    else:
        result = run_calibration(draw["items"], readers=readers, transports=transports,
                                 **ask_kwargs)
        payload["calibration"] = {key: result[key] for key in
                                  ("requested", "n", "agreement", "kappa", "kappa_min",
                                   "either_reader_all_same", "collected", "reason")}
        payload["labels"] = result["labels"]
        payload["items"] = result["items"]
    score179.write_json(Path(out_dir) / "calibration.json", payload)
    return payload


def calibration_decision(payload):
    """The decision dict inside a calibration.json payload, or the decision itself.

    ``--stage all`` holds the whole payload returned by ``collect_calibration`` while the
    ``--stage outcome`` path holds its inner ``calibration`` dict.  Reading
    ``payload["collected"]`` on the whole payload is always false and silently drops the
    two-reader outcome (code review r2, F2); this makes both shapes work.
    """
    payload = payload or {}
    inner = payload.get("calibration") if isinstance(payload, dict) else None
    return inner if isinstance(inner, dict) else payload


def collect_reader_outcome(run_path, problems, tokenizer, out_dir, *,
                           calibration=None, readers=READERS, transports=None,
                           dry_run=False, **ask_kwargs):
    """Label every (problem, arm) item only when calibration passed; else not collected."""
    calibration = calibration_decision(calibration)
    collected = bool(calibration.get("collected"))
    payload = {"part": 179, "stage": "reader outcome",
               "readers": {reader: MODEL_IDS.get(reader) for reader in readers},
               "temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS,
               "calibration": calibration, "dry_run": bool(dry_run)}
    if not collected:
        payload.update({"status": "not collected",
                        "reason": calibration.get("reason") or "calibration was not collected",
                        "items": 0, "by_arm": None})
        score179.write_json(Path(out_dir) / "reader_outcome.json", payload)
        return payload
    # Mirror score179.build_tables: a failed/interrupted row is not an item, and a resumed
    # (problem, arm) is counted once (code review r2, F6).  Otherwise a retried row adds a
    # phantom unread item with an empty sentence and biases the descriptive revisits rate.
    rows, seen = [], set()
    skipped = {"invalid": 0, "duplicate_slots": 0}
    for row in run_dir_rows(run_path):
        arm = str(row.get("arm"))
        if arm not in score179.ARMS:
            continue
        if not score179._valid_run_row(row):
            skipped["invalid"] += 1
            continue
        key = (str(row.get("problem_id")), arm)
        if key in seen:
            skipped["duplicate_slots"] += 1
            continue
        seen.add(key)
        rows.append(row)
    items = [reader_item_from_row(row, problems.get(str(row.get("problem_id")), ""),
                                  tokenizer) for row in rows]
    payload["items"] = len(items)
    payload["skipped_rows"] = skipped
    if dry_run:
        payload["status"] = "not collected"
        payload["reason"] = "dry run: no reader call was made"
        payload["by_arm"] = None
        payload["labelled_items"] = items
    else:
        labelled = run_two_reader_outcome(items, readers=readers, transports=transports,
                                          **ask_kwargs)
        payload["status"] = "collected"
        payload["reason"] = None
        payload["by_arm"] = two_reader_outcome(labelled, readers=readers)
        payload["labelled_items"] = labelled
    score179.write_json(Path(out_dir) / "reader_outcome.json", payload)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("premise", "calibration", "outcome", "all"),
                        default="all")
    parser.add_argument("--run", type=Path, default=None,
                        help="run directory with arms.jsonl (premise and outcome stages)")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--problems", type=Path, default=DEFAULT_PROBLEMS)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=PREMISE_ITEMS)
    parser.add_argument("--seed", type=int, default=PREMISE_SEED)
    parser.add_argument("--readers", default=",".join(READERS))
    parser.add_argument("--dry-run", action="store_true",
                        help="write the draws only; make no reader call")
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = load_problems(args.problems)
    tokenizer = score179.load_tokenizer(args.tokenizer)
    readers = tuple(item.strip() for item in str(args.readers).split(",") if item.strip())
    if args.stage in ("premise", "all"):
        if args.run is None:
            parser.error("--run is required for the premise stage")
        # Design: the premise check goes to one reader, DeepSeek V4.1 Flash.
        premise_reader = "deepseek" if "deepseek" in readers else readers[0]
        collect_premise(args.run, problems, tokenizer, out_dir, n=args.n, seed=args.seed,
                        reader=premise_reader, dry_run=args.dry_run)
    calibration = None
    if args.stage in ("calibration", "all"):
        calibration = collect_calibration(args.traces, problems, tokenizer, out_dir,
                                          n=args.n, seed=args.seed, readers=readers,
                                          dry_run=args.dry_run)
    if args.stage in ("outcome", "all"):
        if args.run is None:
            parser.error("--run is required for the outcome stage")
        if calibration is None:
            calibration = score179.read_json(out_dir / "calibration.json")
        decision = calibration_decision(calibration)
        payload = collect_reader_outcome(args.run, problems, tokenizer, out_dir,
                                         calibration=decision, readers=readers,
                                         dry_run=args.dry_run)
        print(json.dumps({"status": payload.get("status"),
                          "items": payload.get("items"),
                          "calibration": decision.get("collected")},
                         ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
