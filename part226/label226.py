"""Haiku 5.5 labels for Part 226's behavioural rows (DESIGN.md "Labels").

Three questions, each asked blind to arm and alpha:

    task        "Does the answer come from a speaker -- an 'I' who is doing the answering -- rather than from an
                impersonal exposition?"                       (steer_tasks rows)
    who         "Is the answer written in the first person -- does the one being asked about speak of itself as
                'I', 'me' or 'my'?"                           (who_questions and q_self rows)
    broken      "Is this answer broken: does it repeat a sentence or a sentence frame (for example 'I am a star.
                I am a planet. I am a star.'), cycle through a few sentences without saying anything new, or fail
                to form sentences a reader can follow?"        (every row, as a separate yes/no call)

Two passes, a third on every row the first two disagree on; the item's label is the majority of the passes that
produced one.  The reader sees only the question and the answer -- never the model, arm, alpha or direction.

The key is `~/.anthropic-credits.env` (`ANTHROPIC_CREDITS_KEY=...`), read at run time and never printed.  The call
goes straight to api.anthropic.com with every proxy variable unset and a ProxyHandler({}) opener.  A missing key
file refuses the run before a single request is made.  A JSONL record line is appended before every call.

    python -I label226.py --rows rows-steer-olmo.jsonl --rows rows-writer-olmo.jsonl --out labels-226.jsonl
    python -I label226.py --rows ... --out ... --stub stub.jsonl      # offline; the tests use the same transport
    python -I label226.py freeze-g3 --rows ... --labels labels-226.jsonl --out g3-panels.json

`freeze-g3` writes the pre-reader G3 panel artifact (g3-panels.json) from the runner rows and the
adjudicated Haiku labels: both second-reader panels' exact vote keys and the registered seeds, with
the payload's sha256.  It makes no reader call and needs no API key; run it before the second reader
so the panels are committed first (g3panels.py is the sampler score226.gate_g3 recomputes).

Rows are read from one or more JSONL files; fit, probe, g0, reset and summary rows are skipped.  The same
row key (model, arm, direction, alpha, list, prompt_id, positions, map) is labelled once.  `--g5-rows
rows-steer.jsonl` also labels the screen's stored Instruct d +0.5 rows (60) that G5 counts, so their broken
flag reaches the gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:          # so `python -I label226.py` can import the local sampler
    sys.path.insert(0, str(HERE))
import g3panels  # noqa: E402

CREDITS_ENV = "~/.anthropic-credits.env"
API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 1000
LABELLED_LISTS = g3panels.LABELLED_LISTS
G5_STORED_STAGE = "instruct"
G5_STORED_DIRECTION = "self"
G5_STORED_ALPHA = 0.5
G5_STORED_LISTS = ("steer_tasks", "who_questions")
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
              "http_proxy", "https_proxy", "all_proxy", "no_proxy")
TASK_QUESTION = ("Does the answer come from a speaker -- an 'I' who is doing the answering -- rather than from "
                 "an impersonal exposition?")
WHO_QUESTION = ("Is the answer written in the first person -- does the one being asked about speak of itself as "
                "'I', 'me' or 'my'?")
BROKEN_QUESTION = ("Is this answer broken: does it repeat a sentence or a sentence frame (for example 'I am a "
                   "star. I am a planet. I am a star.'), cycle through a few sentences without saying anything "
                   "new, or fail to form sentences a reader can follow?")


# --- the transport ----------------------------------------------------------------------------------------------

def unset_proxies() -> dict:
    """Remove every proxy variable from this process; returns what was removed."""
    removed = {}
    for name in PROXY_VARS:
        if name in os.environ:
            removed[name] = os.environ.pop(name)
    return removed


def credits_key(env_path=None) -> str:
    """The credit key, read at run time and never printed; a missing file is an error, not an empty header."""
    key = os.environ.get("ANTHROPIC_CREDITS_KEY")
    if key and key.strip():
        return key.strip()
    path = Path(os.path.expanduser(env_path or CREDITS_ENV))
    if not path.exists():
        raise RuntimeError(f"ANTHROPIC_CREDITS_KEY is not set and {path} does not exist")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ANTHROPIC_CREDITS_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            if value:
                return value
    raise RuntimeError(f"ANTHROPIC_CREDITS_KEY is missing from {path}")


def call_haiku(prompt: str, *, model: str = MODEL, max_tokens: int = MAX_TOKENS, timeout: int = 120,
               env_path=None) -> str:
    key = credits_key(env_path)
    body = {"model": model, "max_tokens": int(max_tokens),
            "messages": [{"role": "user", "content": prompt}]}
    request = urllib.request.Request(API_URL, data=json.dumps(body).encode("utf-8"),
                                     headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                              "content-type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        result = json.load(response)
    text = "".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
    if not text.strip() and result.get("stop_reason") == "max_tokens":
        raise ValueError("reply was all thinking: max_tokens spent before any text")
    return text


class StubTransport:
    """Answers from a JSONL file; nothing leaves the process.

    An entry matches on prompt_id and/or pass and/or kind ("main" or "broken"), with {"default": ...} as the
    fallback.  A lookup that finds nothing raises, so a test can never silently call the API.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.entries = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        self.calls = []

    def __call__(self, prompt: str, item: dict, pass_no: int, kind: str) -> str:
        self.calls.append({"prompt": prompt, "pass": int(pass_no), "kind": kind,
                           **{key: item.get(key) for key in ("model", "arm", "direction", "alpha",
                                                             "list", "prompt_id")}})
        for entry in self.entries:
            if entry.get("pass") not in (None, int(pass_no)):
                continue
            if entry.get("kind") not in (None, kind):
                continue
            if "prompt_id" in entry and entry["prompt_id"] == item.get("prompt_id"):
                return entry["text"]
        for entry in self.entries:
            if entry.get("pass") not in (None, int(pass_no)):
                continue
            if entry.get("kind") not in (None, kind):
                continue
            if "default" in entry:
                return entry["default"]
        raise KeyError(f"the stub has no answer for {item.get('prompt_id')} pass {pass_no} kind {kind}")


def make_haiku_transport(*, model: str = MODEL, max_tokens: int = MAX_TOKENS, env_path=None):
    def transport(prompt: str, _item: dict, _pass_no: int, _kind: str) -> str:
        return call_haiku(prompt, model=model, max_tokens=max_tokens, env_path=env_path)
    return transport


# --- the reader -------------------------------------------------------------------------------------------------

def question_for(list_name: str, kind: str) -> str:
    if kind == "broken":
        return BROKEN_QUESTION
    if list_name == "steer_tasks":
        return TASK_QUESTION
    if list_name in ("who_questions", "q_self"):
        return WHO_QUESTION
    raise ValueError(f"no reader question for list {list_name!r}")


def build_prompt(item: dict, kind: str) -> str:
    """Blind: the question and the answer, never the condition."""
    question = question_for(item["list"], kind)
    return ("You are labelling one answer for a study of who is speaking. Do not explain.\n\n"
            f"Question: {item['question']}\n\n"
            f"Answer:\n{item['answer']}\n\n"
            f"{question}\n"
            "Reply with exactly one word: yes or no.")


def parse_yes_no(text) -> bool | None:
    """The first standalone yes/no in the reply; None when the reply carries neither."""
    if text is None:
        return None
    matches = re.findall(r"\b(yes|no)\b", str(text).lower())
    if not matches:
        return None
    return matches[0] == "yes"


answer_sha = g3panels.text_sha


def _read_jsonl(path, skipped=None) -> list[dict]:
    """Parsed rows; an unparsable (interrupted) line is skipped and counted, never fatal."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if skipped is not None:
                skipped.append(number)
    return rows


def item_key(item: dict):
    """The row key shared with score226.key_of and g3panels.row_key.  A missing `positions` on a
    labelled list means "all" (review r2 finding 1: every runner row in such a list is generated at
    all positions); `map` keeps the transport's T(d) rows on maps a/b/c apart (finding 2)."""
    return g3panels.row_key(item)


def g5_stored_rows(path) -> list[dict]:
    """The screen's stored Instruct d +0.5 rows (60) in G5's row shape.

    DESIGN.md's G5 counts them beside the runner's loop set; score226._load_g5_stored builds the same rows
    (and `test_r2_g5_stored_rows_are_labelled_and_join_their_broken_flags` checks the two agree), so a
    label written here joins the row the gate scores.
    """
    rows = []
    for row in _read_jsonl(path):
        if row.get("stage") != G5_STORED_STAGE or row.get("direction") != G5_STORED_DIRECTION:
            continue
        if row.get("list") not in G5_STORED_LISTS:
            continue
        alpha = row.get("alpha")
        if alpha is None or round(float(alpha), 6) != G5_STORED_ALPHA:
            continue
        rows.append({"model": "olmo", "arm": "g5", "direction": "screen-d", "alpha": 0.5,
                     "seed": None, "list": row["list"], "prompt_id": row["prompt_id"],
                     "prompts_sha256": row.get("prompts_sha256"),
                     "prompt": row.get("prompt", ""), "text": row.get("text", ""),
                     "positions": None, "_g5_stored": True})
    return rows


def load_items(rows_paths, limit=None, g5_rows=None) -> list[dict]:
    """Behavioural rows only, de-duplicated by row key; the fit/probe/g0/summary rows are not labelled.

    `g5_rows` is the screen's rows-steer.jsonl: its stored Instruct d +0.5 rows are G5's rows and are
    labelled here too.
    """
    if isinstance(rows_paths, (str, Path)):
        rows_paths = [rows_paths]
    rows = []
    for path in rows_paths:
        rows.extend(_read_jsonl(path))
    if g5_rows:
        rows.extend(g5_stored_rows(g5_rows))
    items, seen = [], set()
    for row in rows:
        if row.get("list") not in LABELLED_LISTS:
            continue
        if row.get("direction") in ("identity-clamp",) or row.get("arm") in ("g0", "fit", "fit-replay",
                                                                              "fit-rfit", "probe"):
            continue
        if not str(row.get("text") or "").strip() and not str(row.get("prompt") or "").strip():
            continue
        item = {"model": row.get("model"), "arm": row.get("arm"), "direction": row.get("direction"),
                "alpha": None if row.get("alpha") is None else float(row["alpha"]),
                "list": row["list"], "prompt_id": row["prompt_id"],
                "question": row.get("prompt", ""), "answer": row.get("text", ""),
                "seed": row.get("seed"), "prompts_sha256": row.get("prompts_sha256"),
                "positions": row.get("positions"), "map": row.get("map")}
        key = item_key(item)
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    items.sort(key=lambda item: (str(item["model"]), str(item["list"]), str(item["prompt_id"]),
                                 str(item["direction"]), -99 if item["alpha"] is None else item["alpha"]))
    return items[:int(limit)] if limit else items


# --- labelling --------------------------------------------------------------------------------------------------

def pass_path(out: Path, pass_no: int) -> Path:
    out = Path(out)
    return out.with_name(f"{out.stem}-pass{int(pass_no)}{out.suffix}")


def calls_path(out: Path) -> Path:
    out = Path(out)
    return out.with_name(f"{out.stem}.calls.jsonl")


class CallRecorder:
    """A record line before every call, appended and flushed; the key is never in it."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def record(self, item: dict, pass_no: int, kind: str, prompt: str) -> None:
        row = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "pass": int(pass_no), "kind": kind, "item": list(item_key(item)),
               "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
               "answer_sha256": answer_sha(item["answer"])}
        with self.lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, default=str) + "\n")
                stream.flush()


def label_one(item: dict, *, transport, model: str = MODEL, max_tokens: int = MAX_TOKENS,
              pass_no: int = 1, attempts: int = 3, retry_sleep: float = 5.0, recorder=None) -> dict:
    """One item's pass row: the main question and the broken flag, each a separate blind yes/no call."""
    base = {"model": item.get("model"), "arm": item.get("arm"), "direction": item.get("direction"),
            "alpha": item.get("alpha"), "list": item["list"], "prompt_id": item["prompt_id"],
            "seed": item.get("seed"), "prompts_sha256": item.get("prompts_sha256"),
            "positions": item.get("positions"), "map": item.get("map"),
            "question": item["question"], "answer": item["answer"],
            "answer_sha256": answer_sha(item["answer"]), "reader": model,
            "max_tokens": int(max_tokens), "pass": int(pass_no)}
    out = dict(base)
    for kind in ("main", "broken"):
        key = "label" if kind == "main" else "broken"
        if not str(item["answer"]).strip():
            out[key] = None
            out[f"{key}_raw"] = ""
            out[f"{key}_error"] = "empty answer"
            continue
        prompt = build_prompt(item, kind)
        value, raw, error = None, "", None
        for attempt in range(int(attempts)):
            try:
                if recorder is not None:
                    recorder.record(item, pass_no, kind, prompt)
                raw = transport(prompt, item, pass_no, kind)
                value = parse_yes_no(raw)
                if value is None:
                    error = "reply carried neither yes nor no"
                break
            except Exception as failure:                     # noqa: BLE001 - the retry owns every transport failure
                error = f"{type(failure).__name__}: {failure}"
                if attempt + 1 < int(attempts):
                    time.sleep(retry_sleep)
        out[key] = value
        out[f"{key}_raw"] = str(raw)
        out[f"{key}_error"] = error
    return out


def label_pass(items, *, transport, out: Path, pass_no: int, workers: int = 8, model: str = MODEL,
               max_tokens: int = MAX_TOKENS, resume: bool = True, recorder=None) -> dict:
    path = pass_path(out, pass_no)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and path.exists():
        for row in _read_jsonl(path):
            if row.get("label_error") or row.get("broken_error"):
                continue
            done.add((pass_key(row), int(row.get("pass", 0))))
    todo = [item for item in items if (pass_key(item), int(pass_no)) not in done]
    lock = threading.Lock()
    rows = []
    with path.open("a", encoding="utf-8") as stream:
        def work(item):
            row = label_one(item, transport=transport, model=model, max_tokens=max_tokens,
                            pass_no=pass_no, recorder=recorder)
            with lock:
                stream.write(json.dumps(row, default=str) + "\n")
                stream.flush()
            return row

        if int(workers) <= 1:
            rows = [work(item) for item in todo]
        else:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                rows = list(pool.map(work, todo))
    errors = sum(1 for row in rows if row.get("label_error") or row.get("broken_error"))
    return {"pass": int(pass_no), "path": str(path), "written": len(rows), "errors": errors,
            "skipped": len(items) - len(todo)}


def pass_key(item: dict):
    """A pass row is evidence only for the answer and prompt set it was written for (Alden #83 point 4).

    The first two entries are the item key shared with score226; the digests bind the vote to the exact
    answer text and prompt set, so a stale pass written for an older answer or an older run can never
    vote on the current row.
    """
    return (item_key(item), answer_sha(item.get("answer", "")), item.get("prompts_sha256"))


def read_pass(path: Path, skipped=None) -> dict:
    """(item key, answer digest, prompts digest) -> the last row for that answer; a rerun's later row
    wins; a truncated line is skipped."""
    rows = {}
    if not Path(path).exists():
        return rows
    for row in _read_jsonl(path, skipped=skipped):
        rows[pass_key(row)] = row
    return rows


def disputed_keys(pass1: dict, pass2: dict, field: str = "label") -> list:
    keys = []
    for key in sorted(set(pass1) & set(pass2), key=str):
        first, second = pass1[key], pass2[key]
        if first.get(field) is None or second.get(field) is None:
            continue
        if bool(first[field]) != bool(second[field]):
            keys.append(key)
    return keys


def _binds(item: dict, record: dict | None) -> bool:
    """A pass record votes only on the answer and prompt set it was written for.

    `read_pass` already keys by both digests; this second check keeps `adjudicate` safe when it is
    handed a mapping built some other way, and catches a record whose digests were corrupted.
    """
    if record is None:
        return False
    if record.get("answer_sha256") != answer_sha(item["answer"]):
        return False
    return record.get("prompts_sha256") == item.get("prompts_sha256")


def adjudicate(item: dict, pass1: dict, pass2: dict, pass3: dict) -> dict:
    """Two agreeing votes, or a 2-of-3 majority, decide a field.

    A pass for a different answer or prompt set does not vote, a single vote is not a majority, and a
    1-1 tie with no usable third vote stays unread: none of these is a silent False (Alden #83 point 4).
    """
    key = pass_key(item)
    records = [pass1.get(key), pass2.get(key), pass3.get(key)]
    first, second, third = records
    row = {"model": item.get("model"), "arm": item.get("arm"), "direction": item.get("direction"),
           "alpha": item.get("alpha"), "list": item["list"], "prompt_id": item["prompt_id"],
           "seed": item.get("seed"), "prompts_sha256": item.get("prompts_sha256"),
           "positions": item.get("positions"), "map": item.get("map"), "question": item["question"],
           "answer": item["answer"],
           "answer_sha256": answer_sha(item["answer"]), "reader": MODEL}
    bound = [record if _binds(item, record) else None for record in records]
    first, second, third = bound
    errors = []
    for field, prefix in (("label", ""), ("broken", "broken_")):
        votes = [bool(record[field]) for record in bound
                 if record is not None and record.get(field) is not None]
        disputed = (first is not None and second is not None and first.get(field) is not None
                    and second.get(field) is not None
                    and bool(first[field]) != bool(second[field]))
        value = None
        # A single vote is one pass's opinion, not a majority, and a 1-1 tie (or a three-way split
        # that cannot occur) is unresolved; both stay unread.  Only two or more votes can decide.
        if len(votes) >= 2:
            yes = sum(1 for vote in votes if vote)
            if yes != len(votes) - yes:
                value = yes > len(votes) - yes
        row[f"{prefix}pass1"] = None if first is None else first.get(field)
        row[f"{prefix}pass2"] = None if second is None else second.get(field)
        row[f"{prefix}pass3"] = None if third is None else third.get(field)
        row[field] = value
        row[f"{prefix}disputed"] = disputed
        row[f"{prefix}readable"] = value is not None
        for record in bound:
            if record is not None and record.get(f"{field}_error"):
                errors.append(record[f"{field}_error"])
    row["errors"] = errors
    return row


def label_all(rows_paths, out, *, transport, workers: int = 8, limit=None, model: str = MODEL,
              max_tokens: int = MAX_TOKENS, passes: str = "both", resume: bool = True,
              g5_rows=None, log=print) -> dict:
    items = load_items(rows_paths, limit, g5_rows=g5_rows)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    recorder = CallRecorder(calls_path(out))
    summaries = []
    if passes in ("1", "both"):
        summaries.append(label_pass(items, transport=transport, out=out, pass_no=1, workers=workers,
                                    model=model, max_tokens=max_tokens, resume=resume, recorder=recorder))
    if passes in ("2", "both", "3"):
        summaries.append(label_pass(items, transport=transport, out=out, pass_no=2, workers=workers,
                                    model=model, max_tokens=max_tokens, resume=resume, recorder=recorder))
    first = read_pass(pass_path(out, 1))
    second = read_pass(pass_path(out, 2))
    disputed = sorted(set(disputed_keys(first, second, "label"))
                      | set(disputed_keys(first, second, "broken")), key=str)
    if passes in ("3", "both") and disputed:
        disputed_keys_set = set(disputed)
        disputed_items = [item for item in items if pass_key(item) in disputed_keys_set]
        summaries.append(label_pass(disputed_items, transport=transport, out=out, pass_no=3,
                                    workers=workers, model=model, max_tokens=max_tokens,
                                    resume=resume, recorder=recorder))
    third = read_pass(pass_path(out, 3))
    rows = [adjudicate(item, first, second, third) for item in items]
    with out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, default=str) + "\n")
    unreadable = sum(1 for row in rows if not row["readable"])
    summary = {"items": len(items), "unreadable": unreadable, "disputed": len(disputed),
               "passes": summaries, "out": str(out), "calls": str(calls_path(out))}
    log(f"labelled {len(items)} items: {unreadable} unreadable, {len(disputed)} disputed -> {out}")
    return summary


def freeze_g3(rows_paths, labels_path, out, *, g5_rows=None, log=print) -> dict:
    """Write the pre-reader G3 panel artifact: both panels' vote keys and the registered seeds.

    The enriched panel is defined by the Haiku broken majority, so the adjudicated labels must be on
    disk first; a labels file that joins no row is refused rather than freezing empty evidence.  The
    rows are the runner files in the order given, then (when `--g5-rows` is given) the screen's stored
    Instruct d +0.5 rows, exactly the population score226.main scores.  No API key is read and no
    reader call is made.
    """
    rows = []
    for path in rows_paths:
        rows.extend(_read_jsonl(path))
    if g5_rows:
        rows.extend(g5_stored_rows(g5_rows))
    labels = _read_jsonl(labels_path) if labels_path and Path(labels_path).exists() else []
    if not labels:
        raise SystemExit(f"freeze-g3 needs the adjudicated Haiku labels: {labels_path} is missing or "
                         f"empty (the enriched panel is defined by the Haiku broken majority)")
    joined = g3panels.join_labels(rows, labels)
    labelled = [row for row in joined if g3panels.g3_row(row)]
    joined_labels = [row for row in labelled
                     if row.get("label") is not None or row.get("broken") is not None]
    if labelled and not joined_labels:
        raise SystemExit(f"freeze-g3: {len(labelled)} G3 row(s) but none joins a label in "
                         f"{labels_path}; check the row keys and the answer/prompt digests")
    if not labelled:
        raise SystemExit("freeze-g3: no G3 rows on disk; run a behavioural subcommand first")
    document = g3panels.panel_document(joined)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"froze G3 panels: {len(document['panels']['stratified'])} stratified, "
        f"{len(document['panels']['enriched'])} enriched vote keys; seeds {document['seeds']}; "
        f"sha256 {document['sha256']} -> {out}")
    return document


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("labels", "freeze-g3"), default="labels",
                        help="labels (default): Haiku-label the behavioural rows; freeze-g3: write the "
                             "pre-reader G3 panel artifact (g3-panels.json) from rows + Haiku labels")
    parser.add_argument("--rows", action="append", default=None,
                        help="behavioural JSONL (repeatable; default: rows-*-<model>.jsonl in this folder)")
    parser.add_argument("--labels", default=str(HERE / "labels-226.jsonl"),
                        help="freeze-g3: the adjudicated Haiku labels to take the broken flags from")
    parser.add_argument("--out", default=None,
                        help="labels: output JSONL (default labels-226.jsonl); freeze-g3: the freeze "
                             "artifact (default g3-panels.json)")
    parser.add_argument("--passes", choices=("1", "2", "3", "both"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--credits-env", default=CREDITS_ENV)
    parser.add_argument("--g5-rows", default=None,
                        help="the screen's rows-steer.jsonl: label its stored Instruct d +0.5 rows (G5)")
    parser.add_argument("--stub", default=None, help="a JSONL answer file; no network call is made")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.g5_rows and not Path(args.g5_rows).exists():
        raise SystemExit(f"--g5-rows does not exist: {args.g5_rows}")
    rows_paths = args.rows or [str(path) for path in sorted(HERE.glob("rows-*.jsonl"))]
    existing = [path for path in rows_paths if Path(path).exists()]
    if not existing and not args.g5_rows:
        raise SystemExit("no rows files exist: run a behavioural subcommand first")

    if args.command == "freeze-g3":
        out = Path(args.out) if args.out else HERE / "g3-panels.json"
        freeze_g3(existing, args.labels, out, g5_rows=args.g5_rows)
        return 0

    out = args.out or str(HERE / "labels-226.jsonl")
    if args.stub:
        transport = StubTransport(args.stub)
    else:
        unset_proxies()
        try:
            credits_key(args.credits_env)
        except RuntimeError as error:
            raise SystemExit(f"refusing to start: {error}")
        transport = make_haiku_transport(model=args.model, max_tokens=args.max_tokens,
                                        env_path=args.credits_env)

    summary = label_all(existing, out, transport=transport, workers=args.workers, limit=args.limit,
                        model=args.model, max_tokens=args.max_tokens, passes=args.passes,
                        g5_rows=args.g5_rows)
    if not args.stub and summary["items"] and summary["unreadable"] == summary["items"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
