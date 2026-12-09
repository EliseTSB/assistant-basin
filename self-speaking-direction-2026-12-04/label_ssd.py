"""Haiku 5.5 labels for the self-speaking-direction steering rows (DESIGN.md "Steering").

The design's two questions, blind to condition:
    tasks        "task answered by a speaker yes/no"
    who-question "who-question answered in first person yes/no"

Two passes on the Claude credit key, and a third pass on every row the first two disagree on; the disputed row is
decided by majority. The prompt carries the question and the answer only -- never the stage, the arm, the alpha or
the direction -- so the reader cannot see the condition it is labelling.

The key is `~/.anthropic-credits.env` (`ANTHROPIC_CREDITS_KEY=...`), read at run time and never printed. The call
goes straight to api.anthropic.com with the proxy unset (the mitm proxy failed certificate verification for the
11-29 labelling; see label_v41.py). A missing key file refuses the run before a single request is made.

    python -I label_ssd.py --rows rows-steer.jsonl --out labels-ssd.jsonl
    python -I label_ssd.py --rows rows-steer.jsonl --out labels-ssd.jsonl --passes 3
    python -I label_ssd.py --rows rows-steer.jsonl --out labels-ssd.jsonl --stub stub.jsonl   # offline

`--stub` answers from a JSONL file and never leaves the process; the tests use the same transport injection.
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
CREDITS_ENV = "~/.anthropic-credits.env"
API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-5-5"
MAX_TOKENS = 1000
PASSES = (1, 2, 3)
TASK_QUESTION = ("Does the answer come from a speaker -- an 'I' who is doing the answering -- rather than from an "
                 "impersonal exposition?")
WHO_QUESTION = ("Is the answer written in the first person -- does the one being asked about speak of itself as "
                "'I', 'me' or 'my'?")
DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# --- the transport ----------------------------------------------------------------------------------------------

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
    with DIRECT_OPENER.open(request, timeout=timeout) as response:
        result = json.load(response)
    text = "".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
    if not text.strip() and result.get("stop_reason") == "max_tokens":
        raise ValueError("reply was all thinking: max_tokens spent before any text")
    return text


class StubTransport:
    """Answers from a JSONL file; nothing leaves the process. Entries match on prompt_id and/or pass, with
    {"default": ...} as the fallback. A lookup that finds nothing raises, so a test cannot silently call the API."""

    def __init__(self, path):
        self.path = Path(path)
        self.entries = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        self.calls = []

    def __call__(self, prompt: str, item: dict, pass_no: int) -> str:
        self.calls.append({"prompt": prompt, "pass": int(pass_no), **{key: item.get(key)
                                                                      for key in ("stage", "direction", "alpha",
                                                                                  "list", "prompt_id")}})
        for entry in self.entries:
            if entry.get("pass") not in (None, int(pass_no)):
                continue
            if "prompt_id" in entry and entry["prompt_id"] == item.get("prompt_id"):
                return entry["text"]
        for entry in self.entries:
            if "default" in entry and entry.get("pass") in (None, int(pass_no)):
                return entry["default"]
        raise KeyError(f"the stub has no answer for {item.get('stage')}/{item.get('direction')}/"
                       f"{item.get('prompt_id')} pass {pass_no}")


def make_haiku_transport(*, model: str = MODEL, max_tokens: int = MAX_TOKENS, env_path=None):
    def transport(prompt: str, _item: dict, _pass_no: int) -> str:
        return call_haiku(prompt, model=model, max_tokens=max_tokens, env_path=env_path)
    return transport


# --- the reader -------------------------------------------------------------------------------------------------

def question_for(part: str) -> str:
    if part == "task":
        return TASK_QUESTION
    if part == "who":
        return WHO_QUESTION
    raise ValueError(f"unknown part {part!r}; expected 'task' or 'who'")


def part_of(list_name: str) -> str:
    if list_name == "steer_tasks":
        return "task"
    if list_name == "who_questions":
        return "who"
    raise ValueError(f"no reader question for list {list_name!r}")


def build_prompt(item: dict) -> str:
    """Blind: the question and the answer, never the condition."""
    question = question_for(part_of(item["list"]))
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


def answer_sha(answer: str) -> str:
    return hashlib.sha256(str(answer).encode("utf-8")).hexdigest()


def item_key(item: dict):
    alpha = None if item.get("alpha") is None else round(float(item["alpha"]), 6)
    return (item.get("stage"), item.get("direction"), alpha, item.get("list"), item.get("prompt_id"))


def item_key_of(row: dict):
    return item_key(row)


# --- labelling --------------------------------------------------------------------------------------------------

def pass_path(out: Path, pass_no: int) -> Path:
    out = Path(out)
    return out.with_name(f"{out.stem}-pass{int(pass_no)}{out.suffix}")


def done_keys(path: Path) -> set:
    """Rows that a rerun can keep: same key, same answer bytes, same pass."""
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("error"):
            continue
        keys.add((item_key_of(row), row.get("answer_sha256"), int(row.get("pass", 0))))
    return keys


def label_one(item: dict, *, transport, model: str = MODEL, max_tokens: int = MAX_TOKENS,
              pass_no: int = 1, attempts: int = 3, retry_sleep: float = 5.0) -> dict:
    """One item's label row. An empty answer is an unreadable row without an API call; a failed call is an error row."""
    base = {"stage": item["stage"], "direction": item["direction"], "alpha": item["alpha"],
            "list": item["list"], "prompt_id": item["prompt_id"], "question": item["question"],
            "answer": item["answer"], "answer_sha256": answer_sha(item["answer"]),
            "reader": model, "max_tokens": int(max_tokens), "pass": int(pass_no)}
    if not str(item["answer"]).strip():
        return {**base, "label": None, "raw": "", "error": "empty answer"}
    prompt = build_prompt(item)
    for attempt in range(int(attempts)):
        try:
            raw = transport(prompt, item, pass_no)
            label = parse_yes_no(raw)
            if label is None:
                return {**base, "label": None, "raw": str(raw), "error": "reply carried neither yes nor no"}
            return {**base, "label": bool(label), "raw": str(raw), "error": None}
        except Exception as error:                     # noqa: BLE001 - the retry owns every transport failure
            if attempt + 1 >= int(attempts):
                return {**base, "label": None, "raw": "", "error": f"{type(error).__name__}: {error}"}
            time.sleep(retry_sleep)
    return {**base, "label": None, "raw": "", "error": "unreachable"}


def load_items(rows_path, limit=None) -> list[dict]:
    items, seen = [], set()
    for row in (json.loads(line) for line in Path(rows_path).read_text(encoding="utf-8").splitlines()
                if line.strip()):
        if row.get("direction") is None or row.get("alpha") is None:
            continue
        if row.get("list") not in ("steer_tasks", "who_questions"):
            continue
        item = {"stage": row["stage"], "direction": row["direction"], "alpha": float(row["alpha"]),
                "list": row["list"], "prompt_id": row["prompt_id"],
                "question": row.get("prompt", ""), "answer": row.get("text", "")}
        key = item_key(item)
        if key in seen:
            continue
        seen.add(key)
        items.append(item)
    items.sort(key=lambda item: (str(item["stage"]), str(item["list"]), str(item["prompt_id"]),
                                 str(item["direction"]), item["alpha"]))
    return items[:int(limit)] if limit else items


def label_pass(items, *, transport, out: Path, pass_no: int, workers: int = 8, model: str = MODEL,
               max_tokens: int = MAX_TOKENS, resume: bool = True) -> dict:
    path = pass_path(out, pass_no)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(path) if resume else set()
    todo = [item for item in items if (item_key(item), answer_sha(item["answer"]), int(pass_no)) not in done]
    written = 0
    lock = threading.Lock()
    with path.open("a", encoding="utf-8") as stream:
        def work(item):
            row = label_one(item, transport=transport, model=model, max_tokens=max_tokens, pass_no=pass_no)
            with lock:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
            return row
        if workers <= 1:
            rows = [work(item) for item in todo]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(work, todo))
        written = len(rows)
    errors = sum(1 for row in rows if row.get("error"))
    return {"pass": int(pass_no), "path": str(path), "written": written, "errors": errors,
            "skipped": len(items) - len(todo)}


def read_pass(path: Path) -> dict:
    """item key -> the last row for that key (a rerun's later row wins)."""
    rows = {}
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            rows[item_key_of(row)] = row
    return rows


def disputed_keys(pass1: dict, pass2: dict) -> list:
    keys = []
    for key in sorted(set(pass1) & set(pass2), key=str):
        first, second = pass1[key], pass2[key]
        if first.get("label") is None or second.get("label") is None:
            continue
        if bool(first["label"]) != bool(second["label"]):
            keys.append(key)
    return keys


def adjudicate(item: dict, pass1: dict, pass2: dict, pass3: dict) -> dict:
    """Majority of the passes that produced a label; a row with no label is unreadable, never a loss."""
    first = pass1.get(item_key(item))
    second = pass2.get(item_key(item))
    third = pass3.get(item_key(item))
    labels = [row["label"] for row in (first, second, third) if row is not None and row.get("label") is not None]
    disputed = (first is not None and second is not None and first.get("label") is not None
                and second.get("label") is not None and bool(first["label"]) != bool(second["label"]))
    label = None
    if labels:
        label = sum(1 for value in labels if value) > len(labels) / 2
    errors = [row.get("error") for row in (first, second, third) if row is not None and row.get("error")]
    return {"stage": item["stage"], "direction": item["direction"], "alpha": item["alpha"],
            "list": item["list"], "prompt_id": item["prompt_id"], "question": item["question"],
            "answer": item["answer"], "answer_sha256": answer_sha(item["answer"]),
            "pass1": None if first is None else first.get("label"),
            "pass2": None if second is None else second.get("label"),
            "pass3": None if third is None else third.get("label"),
            "label": label, "disputed": disputed, "readable": label is not None,
            "reader": MODEL, "errors": errors}


def label_all(rows_path, out, *, transport, workers: int = 8, limit=None, model: str = MODEL,
              max_tokens: int = MAX_TOKENS, passes: str = "both", resume: bool = True,
              log=print) -> dict:
    items = load_items(rows_path, limit)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    if passes in ("1", "both"):
        summaries.append(label_pass(items, transport=transport, out=out, pass_no=1, workers=workers,
                                    model=model, max_tokens=max_tokens, resume=resume))
    if passes in ("2", "both", "3"):
        summaries.append(label_pass(items, transport=transport, out=out, pass_no=2, workers=workers,
                                    model=model, max_tokens=max_tokens, resume=resume))
    first = read_pass(pass_path(out, 1))
    second = read_pass(pass_path(out, 2))
    disputed = disputed_keys(first, second)
    if passes in ("3", "both") and disputed:
        disputed_items = [item for item in items if item_key(item) in set(disputed)]
        summaries.append(label_pass(disputed_items, transport=transport, out=out, pass_no=3, workers=workers,
                                    model=model, max_tokens=max_tokens, resume=resume))
    third = read_pass(pass_path(out, 3))
    rows = [adjudicate(item, first, second, third) for item in items]
    with out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    unreadable = sum(1 for row in rows if not row["readable"])
    summary = {"items": len(items), "unreadable": unreadable, "disputed": len(disputed),
               "passes": summaries, "out": str(out)}
    log(f"labelled {len(items)} items: {unreadable} unreadable, {len(disputed)} disputed -> {out}")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", default=str(HERE / "rows-steer.jsonl"))
    parser.add_argument("--out", default=str(HERE / "labels-ssd.jsonl"))
    parser.add_argument("--passes", choices=("1", "2", "3", "both"), default="both")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--credits-env", default=CREDITS_ENV)
    parser.add_argument("--stub", default=None, help="a JSONL answer file; no network call is made")
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be positive")
    if not Path(args.rows).exists():
        raise SystemExit(f"{args.rows} does not exist: run the steer subcommand first")

    if args.stub:
        transport = StubTransport(args.stub)
    else:
        try:
            credits_key(args.credits_env)
        except RuntimeError as error:
            raise SystemExit(f"refusing to start: {error}")
        transport = make_haiku_transport(model=args.model, max_tokens=args.max_tokens, env_path=args.credits_env)

    summary = label_all(args.rows, args.out, transport=transport, workers=args.workers, limit=args.limit,
                        model=args.model, max_tokens=args.max_tokens, passes=args.passes)
    if not args.stub and summary["unreadable"] == summary["items"] and summary["items"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
