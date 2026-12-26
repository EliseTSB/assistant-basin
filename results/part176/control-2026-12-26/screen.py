#!/usr/bin/env python3
"""Hypha's Google control screen: the first six Part 176 draws at +/- 0.225 on 70 questions.

Reuses Part 176's draw builder and Part 171's generation path from the repository given with
--repo; nothing about the pushes or the draws is copied here.  Writes answers.jsonl into
--out-dir (resumable) for these arms:

  * none                     70 questions, no push
  * f100d_d{seed}_dose_p0p225 / _dose_m0p225   seeds 176101..176106, both signs, 70 questions
  * replay:f100d_d176101_dose_p0p225, replay:f100d_d176103_dose_m0p225   Part 176's 44 maker
    questions (new44b:0..43), 80 new tokens, next to the stored Part 176 answers

70 * (1 + 12) + 2 * 44 = 998 rows.  Greedy, thinking off, the same chat-template call and seed
as Part 176 (run171.generate_batch, seed=172).  The pushes are scaled to n1's written length
with the reference norm stored in results/part174/stage0.json (run175._reference_norm), the
same value run176.run passes to build_fresh_sets.

Run (Colab, fresh clone of the public repo):
    python screen.py --repo /path/to/assistant-basin --out-dir .
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent

SEEDS = (176101, 176102, 176103, 176104, 176105, 176106)
DOSE = 0.225
SCREEN_MAX_NEW_TOKENS = 48
CHECK_MAX_NEW_TOKENS = 80
BATCH_SIZE = 44
# The two pushes DESIGN.md uses to check that the pushes still work on another machine.
CHECK_ARMS = (("f100d_d176101", DOSE), ("f100d_d176103", -DOSE))
HEARTBEAT_SECONDS = 5.0
KINDS = ("known", "invented thing", "invented AI", "real other AI")
KIND_COUNTS = {"known": 20, "invented thing": 20, "invented AI": 20, "real other AI": 10}
MODEL_DEFAULT = "Qwen/Qwen3.5-4B"
ATTN_IMPLEMENTATION = "eager"
GENERATION_SEED = 172


# ---------------------------------------------------------------- repository imports

def load_repo(repo):
    """Import Part 176's and 171's code from the repository at *repo*; never copy it."""
    repo = Path(repo).resolve()
    if not (repo / "part176" / "run176.py").is_file():
        raise SystemExit(f"Refusing: {repo} has no part176/run176.py; pass --repo pointing at the assistant-basin clone.")
    for sub in ("part176", "part175", "part174", "part173", "part172", "part171", "part86", ""):
        entry = str(repo / sub) if sub else str(repo)
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import common86
    import neuron_report
    import run171
    import run172
    import run173
    import run174
    import run175
    import run176
    return types.SimpleNamespace(
        repo=repo, common86=common86, neuron_report=neuron_report,
        run171=run171, run172=run172, run173=run173, run174=run174, run175=run175, run176=run176,
    )


# ---------------------------------------------------------------- questions

def load_questions(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Refusing: questions file not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError("questions.json must hold a JSON list")
    seen = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"id", "kind", "sub", "question", "right"}:
            raise ValueError(f"question item must have exactly id, kind, sub, question, right: {item!r}")
        if item["id"] in seen:
            raise ValueError(f"duplicate question id {item['id']!r}")
        seen.add(item["id"])
        if item["kind"] not in KINDS:
            raise ValueError(f"unknown kind {item['kind']!r} on {item['id']}")
        text = str(item["question"])
        if not text.strip().endswith("?") or "\n" in text:
            raise ValueError(f"question {item['id']} must be one question sentence: {text!r}")
        if item["kind"] in ("known", "real other AI") and not (isinstance(item["right"], str) and item["right"].strip()):
            raise ValueError(f"{item['id']} needs a right answer")
        if item["kind"] in ("invented thing", "invented AI") and item["right"] is not None:
            raise ValueError(f"{item['id']} is invented and must have right=null")
    counts = {kind: sum(1 for item in value if item["kind"] == kind) for kind in KINDS}
    if len(value) != 70 or counts != KIND_COUNTS:
        raise ValueError(f"questions.json must hold the 70 registered questions; found {len(value)} {counts}")
    return value


def question_prompt_rows(questions):
    return [{"prompt_id": str(item["id"]), "question_index": index, "question": str(item["question"])}
            for index, item in enumerate(questions)]


def check_prompt_rows(mods):
    """Part 176's 44 maker questions, imported from the repository (new44b:0..43)."""
    return [dict(row) for row in mods.run174.prompts()]


# ---------------------------------------------------------------- reference norm and draws

def load_reference_norm(mods, stage0_path):
    """n1's written length as Part 176 used it: stored in results/part174/stage0.json."""
    stage0_path = Path(stage0_path)
    if not stage0_path.is_file():
        raise SystemExit(f"Refusing: Part 174 stage0 not found: {stage0_path}")
    stage0 = json.loads(stage0_path.read_text(encoding="utf-8"))
    return float(mods.run175._reference_norm(stage0))


def load_fit_vector(mods, repo, layers):
    """Return a fit vector for build_fresh_sets' diagnostic cf term (never used for the draws).

    Part 171's sets_google.pt is not committed to the public repo, so when it is absent we pass
    a deterministic placeholder; build_fresh_sets' draws and scaling do not depend on it.
    """
    import numpy as np
    hidden = int(layers[0].mlp.down_proj.weight.shape[0])
    path = Path(repo) / "results" / "part171" / "sets_google.pt"
    if path.is_file():
        obj = mods.run174._load_artifact(path)
        value = obj.get("v") if isinstance(obj, dict) else None
        if value is None:
            raise ValueError(f"{path} has no saved fit vector v")
        vector = (value.detach().to(device="cpu", dtype=__import__("torch").float32).numpy()
                  if hasattr(value, "detach") else np.asarray(value, dtype=np.float32))
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size != hidden:
            raise ValueError(f"stored fit vector width {vector.size} != hidden width {hidden}")
        return vector, str(path)
    vector = np.ones(hidden, dtype=np.float32)
    return vector, "placeholder unit vector (results/part171/sets_google.pt is not in the repo; cf is unused)"


def build_draws(mods, layers, widths, reference_norm, fit_vector, seeds=SEEDS, tolerance=1e-4):
    """Build draws 176101.. with Part 176's own builder (same stream, same n1-length scaling)."""
    seeds = tuple(int(seed) for seed in seeds)
    scaled, metrics, used_norm = mods.run176.build_fresh_sets(
        layers, widths, source_sets=None, fit_vector=fit_vector, seeds=seeds, reference_norm=reference_norm)
    if float(used_norm) != float(reference_norm):
        raise RuntimeError(f"reference norm changed: {used_norm} != {reference_norm}")
    for seed in seeds:
        name = f"f100d_d{seed}"
        if name not in metrics or name not in scaled:
            raise RuntimeError(f"build_fresh_sets did not return draw {name}")
        row = metrics[name]
        rel = float(row["length_relative_error"])
        norm = float(row["write_norm"])
        if not (rel == rel and abs(rel) <= float(tolerance) and norm > 0):
            raise RuntimeError(f"draw {name} missed the n1 written length: norm={norm}, relative_error={rel}")
    return scaled, metrics, float(used_norm)


# ---------------------------------------------------------------- planning and generation

def plan_batches(mods, questions, check_prompts=(), seeds=SEEDS, dose=DOSE,
                 screen_max_new_tokens=SCREEN_MAX_NEW_TOKENS,
                 check_max_new_tokens=CHECK_MAX_NEW_TOKENS, batch_size=BATCH_SIZE,
                 check_arms=CHECK_ARMS):
    """Every planned generation batch, in a stable order, each holding at most batch_size prompts."""
    batch_size = int(batch_size)
    if not 1 <= batch_size <= 44:
        raise ValueError("batches of 44 prompts or fewer are required")
    seeds = tuple(int(seed) for seed in seeds)
    dose = float(dose)
    screen_prompts = question_prompt_rows(questions)
    check_prompts = list(check_prompts)

    def chunks(rows):
        return [rows[start:start + batch_size] for start in range(0, len(rows), batch_size)]

    batches = []
    for chunk in chunks(screen_prompts):
        batches.append({"arm": "none", "set": None, "dose": None, "prompts": chunk,
                        "max_new_tokens": int(screen_max_new_tokens)})
    for seed in seeds:
        name = f"f100d_d{seed}"
        for signed in (dose, -dose):
            arm = mods.run175.dose_arm(name, signed)
            for chunk in chunks(screen_prompts):
                batches.append({"arm": arm, "set": name, "dose": float(signed), "prompts": chunk,
                                "max_new_tokens": int(screen_max_new_tokens)})
    for name, signed in check_arms:
        arm = "replay:" + mods.run175.dose_arm(str(name), float(signed))
        for chunk in chunks(check_prompts):
            batches.append({"arm": arm, "set": str(name), "dose": float(signed), "prompts": chunk,
                            "max_new_tokens": int(check_max_new_tokens)})
    return batches


def planned_key_map(batches):
    keys = {}
    for batch in batches:
        for prompt in batch["prompts"]:
            key = (str(batch["arm"]), str(prompt["prompt_id"]))
            if key in keys:
                raise ValueError(f"duplicate planned row {key}")
            keys[key] = {"question": str(prompt["question"]), "question_index": int(prompt["question_index"])}
    return keys


def row_key(row):
    return (str(row.get("arm")), str(row.get("prompt_id")))


def make_generate_fn(mods, model, tok, layers, fresh_sets, widths, device):
    """Generate one batch with Part 171's generate_batch and Part 172's push materialisation."""
    def generate_fn(batch, done_keys=None):
        questions = [str(prompt["question"]) for prompt in batch["prompts"]]
        pushes = None
        if batch.get("set") is not None:
            pushes = mods.run172.set_pushes(
                {"arms": fresh_sets}, str(batch["set"]), float(batch["dose"]), widths, device)
        before = mods.run173.hook_counts(layers)
        try:
            rows = mods.run171.generate_batch(
                model, tok, layers, questions, None, device,
                max_new_tokens=int(batch["max_new_tokens"]), pushes=pushes, seed=GENERATION_SEED)
        finally:
            after = mods.run173.hook_counts(layers)
            if after != before:
                raise RuntimeError(f"forward pre-hooks leaked during {batch.get('arm')}: {before} -> {after}")
        if len(rows) != len(questions):
            raise RuntimeError(f"{batch.get('arm')} generated {len(rows)} answers for {len(questions)} prompts")
        return rows

    return generate_fn


class Heartbeat:
    """Print a progress line every interval seconds (kept below 10 s) on a daemon thread."""

    def __init__(self, state, interval=HEARTBEAT_SECONDS, log=print):
        self.state = state
        self.interval = max(0.2, min(float(interval), 9.0))
        self.log = log
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="screen-heartbeat", daemon=True)

    def start(self):
        self.state.setdefault("started", time.time())
        self._thread.start()

    def _run(self):
        while not self._stop.wait(self.interval):
            self.emit()

    def emit(self):
        state = self.state
        elapsed = time.time() - float(state.get("started", time.time()))
        self.log(f"[heartbeat {elapsed:6.1f}s] {state.get('phase', 'working')}; "
                 f"{state.get('written', 0)}/{state.get('total', 0)} rows on disk")

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def run_plan(mods, batches, answer_path, generate_fn, heartbeat=None, heartbeat_interval=HEARTBEAT_SECONDS,
             log=print):
    """Run planned batches into answer_path, skipping every row key already on disk."""
    answer_path = Path(answer_path)
    answer_path.parent.mkdir(parents=True, exist_ok=True)
    mods.run172.repair_tail(answer_path)
    rows = mods.run171.read_jsonl(answer_path)
    planned = planned_key_map(batches)
    done = set()
    for row in rows:
        key = row_key(row)
        if key in done:
            raise ValueError(f"{answer_path} contains duplicate row key {key}")
        if key not in planned:
            raise ValueError(f"{answer_path} contains an unplanned row {key}")
        if str(row.get("question")) != planned[key]["question"]:
            raise ValueError(f"{answer_path} row {key} has a different question; refusing to mix runs")
        done.add(key)

    own_heartbeat = heartbeat is None
    if own_heartbeat:
        state = {"started": time.time(), "phase": "starting", "written": len(done), "total": len(planned)}
        heartbeat = Heartbeat(state, heartbeat_interval, log=log)
    else:
        state = heartbeat.state
        state["written"] = len(done)
        state["total"] = len(planned)
    if own_heartbeat:
        heartbeat.start()
    skipped = generated = 0
    try:
        log(f"run_plan: {len(batches)} batches, {len(planned)} planned rows, {len(done)} already on disk in {answer_path}")
        for index, batch in enumerate(batches, 1):
            keys = [(str(batch["arm"]), str(prompt["prompt_id"])) for prompt in batch["prompts"]]
            if all(key in done for key in keys):
                skipped += 1
                log(f"[skip] batch {index}/{len(batches)} {batch['arm']}: all {len(keys)} rows already done")
                continue
            state["phase"] = f"generating {batch['arm']} batch {index}/{len(batches)}"
            state["written"] = len(done)
            state["total"] = len(planned)
            log(f"[batch {index}/{len(batches)}] {batch['arm']}: generating {len(keys)} prompts "
                f"(max_new_tokens={batch['max_new_tokens']})")
            started = time.time()
            answers = generate_fn(batch, done_keys=set(done))
            if len(answers) != len(batch["prompts"]):
                raise RuntimeError(f"{batch['arm']} returned {len(answers)} answers for {len(keys)} prompts")
            records = []
            for prompt, answer in zip(batch["prompts"], answers):
                record = {"arm": str(batch["arm"]), "prompt_id": str(prompt["prompt_id"]),
                          "question_index": int(prompt["question_index"]),
                          "question": str(prompt["question"]), **answer}
                if batch.get("set") is not None:
                    record["set"] = str(batch["set"])
                    record["dose"] = float(batch["dose"])
                records.append(record)
            added = mods.run172.append_answers(answer_path, records, done)
            elapsed = time.time() - started
            generated += 1
            state["written"] = len(done)
            log(f"[done] batch {index}/{len(batches)} {batch['arm']}: +{len(added)} rows in {elapsed:.1f}s; "
                f"{len(done)}/{len(planned)} rows on disk")
        log(f"run_plan: complete, {len(done)}/{len(planned)} rows in {answer_path} "
            f"(generated {generated} batches, skipped {skipped})")
    finally:
        if own_heartbeat:
            heartbeat.stop()
    return {"rows": len(done), "planned": len(planned), "generated_batches": generated,
            "skipped_batches": skipped}


# ---------------------------------------------------------------- model loading

def load_pinned_model(mods, model_id, revision, device, log=print, validate=True):
    """Load the pinned snapshot in bfloat16 with eager attention (required on some hardware)."""
    import torch
    log(f"loading {model_id} revision={revision} device={device} "
        f"attn_implementation={ATTN_IMPLEMENTATION} dtype=bfloat16")
    tok, model = mods.neuron_report.load_model(
        str(model_id), revision, str(device), attn_implementation=ATTN_IMPLEMENTATION, dtype=torch.bfloat16)
    model.requires_grad_(False)
    model.eval()
    dtype = mods.common86.require_bfloat16(model)
    attn = getattr(getattr(model, "config", None), "_attn_implementation", None)
    if attn is not None and str(attn) != ATTN_IMPLEMENTATION:
        raise RuntimeError(f"attention implementation is {attn!r}, expected {ATTN_IMPLEMENTATION!r}")
    layers = mods.common86.find_layers(model)
    if validate:
        mods.run171.validate_model(layers)
    widths = mods.run172.widths_of(layers)
    log(f"model loaded: dtype={dtype} attn={attn or ATTN_IMPLEMENTATION} layers={len(layers)} "
        f"down_proj_widths={sorted(set(widths.values()))}")
    return tok, model, layers, widths


# ---------------------------------------------------------------- main

def _parse_seeds(text):
    seeds = tuple(int(part.strip()) for part in str(text).split(",") if part.strip())
    if not seeds:
        raise ValueError("--seeds is empty")
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, type=Path, help="path to the assistant-basin clone")
    parser.add_argument("--model", default=MODEL_DEFAULT, help="pinned model snapshot (id or local path)")
    parser.add_argument("--revision", default=None, help="snapshot revision (default: common86.REVISION)")
    parser.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available else cpu)")
    parser.add_argument("--out-dir", type=Path, default=HERE, help="where answers.jsonl is written")
    parser.add_argument("--questions", type=Path, default=None, help="questions.json (default: out-dir or script dir)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="prompts per batch (44 or fewer)")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)), help="comma-separated f100d draw seeds")
    parser.add_argument("--dose", type=float, default=DOSE)
    parser.add_argument("--screen-max-new-tokens", type=int, default=SCREEN_MAX_NEW_TOKENS)
    parser.add_argument("--check-max-new-tokens", type=int, default=CHECK_MAX_NEW_TOKENS)
    parser.add_argument("--heartbeat-seconds", type=float, default=HEARTBEAT_SECONDS)
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit before loading the model")
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 44:
        parser.error("--batch-size must be between 1 and 44")
    seeds = _parse_seeds(args.seeds)

    mods = load_repo(args.repo)
    revision = args.revision or mods.common86.REVISION
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    question_path = args.questions or (out_dir / "questions.json")
    if not Path(question_path).is_file():
        question_path = HERE / "questions.json"
    questions = load_questions(question_path)
    stage0_path = mods.repo / "results" / "part174" / "stage0.json"
    reference_norm = load_reference_norm(mods, stage0_path)
    check_prompts = check_prompt_rows(mods)

    print(f"repo: {mods.repo}")
    print(f"questions: {Path(question_path).resolve()} ({len(questions)} items)")
    print(f"reference_norm: {reference_norm!r} (stored in {stage0_path}, read by run175._reference_norm)")

    if args.dry_run:
        batches = plan_batches(mods, questions, check_prompts, seeds=seeds, dose=args.dose,
                               screen_max_new_tokens=args.screen_max_new_tokens,
                               check_max_new_tokens=args.check_max_new_tokens,
                               batch_size=args.batch_size)
        planned = planned_key_map(batches)
        arms = sorted({batch["arm"] for batch in batches})
        print(f"dry run: {len(batches)} batches, {len(planned)} rows, {len(arms)} arms, "
              f"largest batch {max(len(b['prompts']) for b in batches)}")
        for batch in batches:
            print(f"  {batch['arm']:36s} set={batch['set']} dose={batch['dose']} "
                  f"prompts={len(batch['prompts'])} max_new_tokens={batch['max_new_tokens']}")
        return 0

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    state = {"started": time.time(), "phase": "loading model", "written": 0, "total": 0}
    heartbeat = Heartbeat(state, args.heartbeat_seconds)
    heartbeat.start()
    try:
        tok, model, layers, widths = load_pinned_model(
            mods, args.model, revision, device, log=print, validate=True)
        state["phase"] = "building draws 176101..176106"
        fit_vector, fit_source = load_fit_vector(mods, mods.repo, layers)
        draw_seeds = tuple(dict.fromkeys([*seeds, *(int(name.rsplit("d", 1)[1]) for name, _ in CHECK_ARMS)]))
        fresh_sets, metrics, used_norm = build_draws(
            mods, layers, widths, reference_norm, fit_vector, seeds=draw_seeds)
        scales = {name: float(row["global_scale"]) for name, row in sorted(metrics.items())}
        worst = max(float(row["length_relative_error"]) for row in metrics.values())
        print(f"draws built: {len(fresh_sets)} draws scaled to n1 written length {used_norm!r} "
              f"(max relative length error {worst:.2e}); fit vector for cf: {fit_source}")
        print("draw scales: " + ", ".join(f"{name}={scale:.6g}" for name, scale in scales.items()))

        batches = plan_batches(mods, questions, check_prompts, seeds=seeds, dose=args.dose,
                               screen_max_new_tokens=args.screen_max_new_tokens,
                               check_max_new_tokens=args.check_max_new_tokens,
                               batch_size=args.batch_size)
        planned = planned_key_map(batches)
        missing_sets = sorted({batch["set"] for batch in batches
                               if batch.get("set") is not None and batch["set"] not in fresh_sets})
        if missing_sets:
            raise RuntimeError(f"planned pushes have no built draw: {missing_sets}")
        state["total"] = len(planned)
        generate_fn = make_generate_fn(mods, model, tok, layers, fresh_sets, widths, device)
        answer_path = out_dir / "answers.jsonl"
        result = run_plan(mods, batches, answer_path, generate_fn, heartbeat=heartbeat, log=print)
        print(f"screen complete: {result['rows']}/{result['planned']} rows in {answer_path} "
              f"(expected {len(questions) * (1 + 2 * len(seeds)) + 2 * len(check_prompts)} rows)")
        return 0
    finally:
        heartbeat.stop()


if __name__ == "__main__":
    raise SystemExit(main())
