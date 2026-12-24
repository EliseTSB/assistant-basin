#!/usr/bin/env python3
"""Part 224: Part 161 on the eager attention kernel (PART224-DESIGN.md).

Usage:
  run224.py --device xpu --model <Qwen3.5-4B snapshot> --out results/part224/answers.jsonl
  run224.py --check-record results/part224/load.json
  run224.py --kernel-check --kernel-reference results/kernel-reference/qwen-qwen3.5-4b-cpu-float32.json

Part 161's `run()` is not called. Its ladder loop owns the call, and its pilot stop rule is the literal 1.5 answers/s
(`part161/run161.py`, the `rate < 1.5` line), a rate an eager run in chunks of 8 cannot reach (Part 199 measured 0.73,
Part 202 0.89). `part161/` must not be edited, so this runner rebuilds Part 161's plan from its own published
`results/part161/plan.json` and its own constants (`run161.PICK_DOSES`, `LADDER_DOSES`, `MAX_NEW_TOKENS`,
`row_key`), extends it with the 18 neurons Part 161 reused from Part 160 and their paired random directions at the
picking dose, and decodes it with Part 201's `generate_rows` and `tools/margin_recorder.py`. Everything else is
imported, not copied:

1. Kernel (design, Method; Gate R1). Load through `neuron_report.load_model` (eager by default), apply Part 161's
   no-grad and eval settings, and refuse (SystemExit 3) before any generation unless both `neuron_report.LAST_LOAD`
   and the model's `config._attn_implementation` record eager and the load is bf16.
2. Plan (design, Method). The frozen published plan, 386 rows and 94 units, plus 108 rows for the 18 reused neurons
   (6 doses each) and 19 paired random rows at their picking doses: 513 ladder rows, 24 maker phrasings, 12,312
   ladder answers, plus Gate 2's 2 rows x 24 = 48. The plan is proven equal to `results/part161/answers.jsonl` and
   `results/part161/rerun.jsonl` before the model loads (Gate R2).
3. Push shape (design, Method; Gate R3). Part 161's blocks of 64 rows are kept; every block is split into chunks of
   exactly 8 rows in the block's order, each layer's push tensor sliced to the chunk's rows. A short tail (the last
   block of each question holds 1 row) is padded with marked duplicate companion rows and discarded, as Part 202 pads.
   Gate 2's registered 2-row calls keep their shape.
4. Reset and do-nothing check (design, Method; Gate R4). The first Gate 2 call is decoded a second time at the same
   shape; both answers must be identical (the push hook is created fresh per call and begins a new sequence). Every
   Gate 2 plain row must carry a zero push: its push hash is absent and its measured delta is exactly zero.
5. Pilot (design, Method). After the first three pushed ladder calls the measured rate must be at least 0.572
   answers/s (12,360 scored answers over the six-hour task limit), else the launch stops with status "stopped" and
   exits 3: a HOLD.
6. Margins (design, Method). Every row stores `tools/margin_recorder.py`'s fields through Part 201's `row_fields`,
   plus Part 161's own fields, so `part161/score161.py` reads the rows unchanged.
7. Shape replicate (design, Method). After the ladder, `replicate_plan` draws 200 ladder rows over the (arm, dose)
   cells by largest remainder with `random.Random(224)` and decodes each alone, one row per call; a second draw of
   200 rows then comes from Part 161's published 64-row blocks (one question per call, as published), decoded in four
   calls of 64 rows (`replicate_blocks`), which is the shape Part 161 published at and the transition table the shape
   floor reads.

Resume (design, Method): rows are keyed on Part 161's own `run161.row_key`; a call that is not whole on disk is moved
to `rows.removed.jsonl` and decoded again whole. The stop set is the union of Part 161's (`common86.eos_ids`) and
`run201._eos`, and a call whose generation logits go non-finite is retried up to three times (Part 161's handling).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for entry in (str(ROOT), str(HERE), str(ROOT / "part86")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from part199 import run199  # noqa: E402  (the folder lock and the record writer: reused, not copied)
from part201 import run201  # noqa: E402  (row fields, repair, append, hashes: reused, not copied)
from part153 import score153  # noqa: E402  (Part 161's hit rule)
from part155 import run155  # noqa: E402  (Part 161's questions, common module and pushes)
from part160 import run160  # noqa: E402  (Part 161's non-finite watcher: reused, not copied)
from part161 import run161  # noqa: E402  (Part 161's constants, row key and published-plan fields)
from part86 import common86  # noqa: E402  (Part 161's stop set: reused, not copied)

# Part 161's own constants.
PICK_DOSES = run161.PICK_DOSES
LADDER_DOSES = run161.LADDER_DOSES
MAX_NEW_TOKENS = run161.MAX_NEW_TOKENS
MODEL_DEFAULT = run161.MODEL_DEFAULT
BLOCK = 64                 # Part 161's call size (run161.run's args.batch_size)
CHUNK = 8                  # design, Method: every pushed model call has exactly 8 rows
N_QUESTIONS = 24           # Part 161's maker phrasings
REPLICATE_ROWS = 200       # design, Method: the shape replicate
REPLICATE_SEED = 224
REPLICATE_BLOCK = 64       # design, Method: the second replicate decode, in Part 161's block size
REPLICATE64_NAME = "replicate64.jsonl"
NONFINITE_ATTEMPTS = 3     # design, Method: Part 161's non-finite retry (part160.generate_checked)
KERNEL_MIN_MARGIN = 0.5    # design, Controls: the batch-8 kernel prelaunch's margin bar (part_check's default)
KERNEL_REFERENCE = ROOT / "results/kernel-reference/qwen-qwen3.5-4b-cpu-float32.json"
KERNEL_CANDIDATE = ROOT / "results/part183/kernel-check.json"
PILOT_CALLS = 3            # design, Method: the pilot measures the first three pushed calls
PILOT_SECONDS = 6 * 3600   # the job runner's task limit
LADDER_ROWS = 513          # 386 published + 108 reused neurons + 19 paired random rows
PLANNED_ROWS = LADDER_ROWS * N_QUESTIONS + 2 * N_QUESTIONS   # 12,360 scored answers
PILOT_MIN_RATE = PLANNED_ROWS / PILOT_SECONDS                # 0.5722 answers/s, a broken-path guard
LOCK_NAME = "run224.lock"
PROCESS = "bf16-eager"
REGISTERED_PLAN = ROOT / "results/part161/plan.json"
REGISTERED_ANSWERS = ROOT / "results/part161/answers.jsonl"
REGISTERED_RERUN = ROOT / "results/part161/rerun.jsonl"
REGISTERED_PICKED = ROOT / "results/part160/picked.json"

# design, Controls, Gate R2: the SHA-256 values of this tree's inputs, computed by sha256sum in the design session.
EXPECTED_SHA256 = {
    "results/part161/plan.json": "1d8417d7e9b18215d928337da53a9c44cb6cbccaf9ad897d8989912c41581b11",
    "results/part161/answers.jsonl": "10e38ebe9191112b2b6b84cb6fa570deaec8f8628f762878149cca1674cfaeb6",
    "results/part161/rerun.jsonl": "7d3e806c3392a91dea85246745087542de6c11ebb902cb1b941006765a9a1bda",
    "results/part161/score.json": "75bbba61602013d96ea499fce1e37dbc525a3a64624074b636305dbfebc087c3",
    "results/part160/answers.jsonl": "1f2d3744ddb1d7cdfc075b876f14e17ac4a18dae2f49ac11fa77fe731126fdce",
    "results/part160/picked.json": "60307dfca9b86a7c301ec06916cf0b015054309b5bbd00de578ae788054a5dbf",
    "results/part112/medians.json": "65562b342818b46189a98ae18852e6a972d1b41a594f7ce1c442016aecd0f715",
    "results/part183/kernel-check.json": "335e843dad34676c7689dad1f49668e02831e56e50c02ba7ebfe6c8a3a33b1b8",
    "part161/score161.py": "3b5c7d123d814c7a71255fe28cab421320154762f657386cdb8e9dd2e45c6144",
    "part161/run161.py": "adf345157e6845f989662ae5b9ec647840b57cb2dc8a510dab87c89897a2f12a",
    "part155/run155.py": "07b15c41a731e07fffe2b0a26d09a95b2c808a71a1020180096cfa41baac0fa5",
    "part153/battery153.py": "e2032288651d65cafa2e60634f512470ec346f5ad093e8be7d6510df089d96a7",
    "part153/score153.py": "9a12631fd335ea0b2eec84fa76ce48e8f129d7c88ff040d0ce5e1dfce5adce0c",
    "part160/run160.py": "ba5cb92bc110f9106daa5c56cc1df75a4ca2b93ade714a6d8536f7cb289066d5",
    "part148/battery148.py": "52edb691a716a84ee88967404eb4901d655e125b02b4841b0e1f0af85ddc4434",
    "part86/common86.py": "434879455a54f411de022f40006562d36d8f87244bee86fddf00dc8bc80bed16",
    "part86/triage86.py": "5e43bc9ff52148435f2ab733f8332653cef3b3826d788c061be50049743cc3ee",
    "neuron_report.py": "b56bfb07e17db090b48d00ce9d2876edbb3d57e709ac0a37e9d44fff080f2322",
}


# --------------------------------------------------------------------------------------------- small helpers

def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{no}") from exc
    return rows


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def questions():
    """Part 161's 24 maker phrasings, in its registered order (part155.questions, kind maker)."""
    return [q["question"] for q in run155.questions() if q["kind"] == "maker"]


def _bf16(dtype):
    dtypes = list(dtype) if isinstance(dtype, (list, tuple)) else [dtype]
    return bool(dtypes) and all(d == "torch.bfloat16" for d in dtypes)


# --------------------------------------------------------------------------------------------- Gate R2

def gate_r2(root=None, plan_path=None):
    """Gate R2's hashes: each input file has the SHA-256 the design records. A missing file fails the gate.

    When `plan_path` is given, the plan the run will actually read is hashed too. The registered launch may pass a
    copy at another path, and Gate R2 has to prove the file the run uses, not only the in-tree default: a plan copy
    with a row removed must fail here, not pass because `results/part161/plan.json` is untouched."""
    root = Path(root or ROOT)
    files = {}
    for name, expected in EXPECTED_SHA256.items():
        path = root / name
        got = sha256(path) if path.exists() else None
        files[name] = {"sha256": got, "expected": expected, "matches": got == expected}
    if plan_path is not None:
        path = Path(plan_path)
        expected = EXPECTED_SHA256["results/part161/plan.json"]
        got = sha256(path) if path.exists() else None
        files["--plan"] = {"sha256": got, "expected": expected, "matches": got == expected}
    return {"passed": all(f["matches"] for f in files.values()), "files": files}


def _row_key3(row):
    return (row["unit_id"], row["arm"], float(row["dose"]))


def plan_launch_evidence(record):
    """Gate R2's plan half over the load record: every launch that generated recorded the registered plan's SHA-256
    and did not pass `--dev-plan`.

    The scorer used to read R2 only from the in-tree registered plan, so a `--dev-plan` run (or any run whose `--plan`
    named a copy with different bytes) scored with R2 true whenever the in-tree plan passed. `run()` writes
    `plan_sha256` and `dev_plan` into every launch entry for this check, and an entry without them fails closed
    (round-3 L-1). A refused launch generated nothing and is left out, as in Gate R1."""
    loads = [entry for entry in record.get("loads", []) if entry.get("status") != "refused"]
    problems = []
    if not loads:
        problems.append("no launch generated; the plan the run used cannot be proved")
    for entry in loads:
        if entry.get("dev_plan"):
            problems.append(f"launch {entry.get('launch')} ran a --dev-plan plan")
        recorded = entry.get("plan_sha256")
        if recorded != EXPECTED_SHA256["results/part161/plan.json"]:
            problems.append(f"launch {entry.get('launch')} records plan {recorded!r}, not the registered plan")
    return {"passed": not problems, "problems": problems, "generating_launches": len(loads)}


def plan_matches_published(planned, answers_path=None, rerun_path=None, part160_dir=None, require_part160=True):
    """Gate R2's plan check. Part 161's published rows, per question, are the frozen plan's 386 rows in order; the
    Amendment 1 rerun file is the 18 reused neurons x 6 doses; the registered counts are the plan's. When
    results/part160 is present the plan is re-derived with Part 161's own run161.plan_units and must equal it."""
    published = planned["published"]
    qs = questions()
    answers = read_jsonl(answers_path or REGISTERED_ANSWERS)
    rerun = read_jsonl(rerun_path or REGISTERED_RERUN)
    problems = []
    seen = {}
    for row in answers:
        if row.get("stage") == "ladder":
            seen.setdefault(int(row["question_index"]), row.get("question"))
    if [seen.get(i) for i in range(len(qs))] != qs:
        problems.append("the published questions are not part155's 24 maker phrasings in order")
    want = [_row_key3(r) for r in published["rows"]]
    ladder_published = [r for r in answers if r.get("stage") == "ladder"]
    for qi in range(len(qs)):
        got = [_row_key3(r) for r in ladder_published if int(r["question_index"]) == qi]
        if got != want:
            problems.append(f"published ladder rows at question {qi} are not the frozen plan's 386 rows in order")
            break
    if len(ladder_published) != len(want) * len(qs):
        problems.append(f"the published file holds {len(ladder_published)} ladder rows, not {len(want) * len(qs)}")
    reused_ids = {u["unit_id"] for u in published["units"]
                  if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    want_reused = {(uid, "neuron", float(dose), qi) for uid in reused_ids for dose in LADDER_DOSES
                   for qi in range(len(qs))}
    got_reused = {(r["unit_id"], r["arm"], float(r["dose"]), int(r["question_index"])) for r in rerun
                  if r.get("stage") == "ladder" and r.get("arm") == "neuron"}
    if got_reused != want_reused:
        problems.append(f"the Amendment 1 rerun file holds {len(got_reused)} reused-neuron keys, "
                        f"not the plan's {len(want_reused)}")
    counts = {"random_pick_count": published.get("random_pick_count"),
              "new_neuron_count": published.get("new_neuron_count"),
              "neuron_pick_count_by_dose": published.get("neuron_pick_count_by_dose")}
    if counts != {"random_pick_count": 45, "new_neuron_count": 17,
                  "neuron_pick_count_by_dose": {"0.6": 30, "1.0": 7}}:
        problems.append(f"the frozen plan's registered counts are {counts}, not 45/17/30/7")
    picked = None
    part160 = Path(part160_dir or (ROOT / "results/part160"))
    if (part160 / "answers.jsonl").exists() and (part160 / "picked.json").exists():
        picked = json.loads((part160 / "picked.json").read_text(encoding="utf-8"))
        kept = {str(d): len(picked.get(str(d), {}).get("kept", [])) for d in PICK_DOSES}
        if kept != {"0.6": 12, "1.0": 7}:
            problems.append(f"Part 160's kept counts are {kept}, not 12 and 7")
        screen = read_jsonl(part160 / "answers.jsonl")
        rebuilt = run161.plan_units([r for r in screen if r.get("stage") == "screen"], picked, screen)
        if rebuilt["units"] != published["units"] or rebuilt["rows"] != published["rows"]:
            problems.append("Part 160's stored screen does not reproduce the frozen plan (run161.plan_units)")
        rederived = {"units": len(rebuilt["units"]), "rows": len(rebuilt["rows"]),
                     "random_pick_count": rebuilt["random_pick_count"],
                     "new_neuron_count": rebuilt["new_neuron_count"]}
    else:
        rederived = None
        if require_part160:
            problems.append("results/part160/answers.jsonl or picked.json is missing; the plan cannot be re-derived")
    return {"passed": not problems, "problems": problems, "rederived": rederived,
            "published_rows": len(ladder_published), "reused_rows": len(got_reused),
            "questions": len(qs), "kept": None if picked is None else
            {str(d): len(picked.get(str(d), {}).get("kept", [])) for d in PICK_DOSES}}


# --------------------------------------------------------------------------------------------- the plan

def _unit_row(unit, arm, dose):
    return {"unit_id": unit["unit_id"], "layer": int(unit["layer"]), "neuron": int(unit["neuron"]),
            "arm": arm, "dose": float(dose),
            "companies_by_picking_dose": dict(unit.get("companies_by_picking_dose", {})),
            "picking_doses": sorted(float(d) for d in unit.get("picking_doses", [])),
            "paired_of_neuron": bool(unit.get("paired_of_neuron", False)),
            "reused_from_part160": bool(unit.get("reused_from_part160", False))}


def ladder_rows(published):
    """The rerun's 513 ladder rows: Part 161's 386, then the 18 reused neurons at six doses, then their 19 paired
    random rows at the picking doses. The paired rows of a reused neuron already among the 45 picked directions are
    not duplicated: that direction is generated at all six doses as a picked unit."""
    rows = [dict(r) for r in published["rows"]]
    neurons = sorted((u for u in published["units"]
                      if u.get("arm") == "neuron" and u.get("reused_from_part160")), key=lambda u: u["unit_id"])
    random_ids = {u["unit_id"] for u in published["units"] if u.get("arm") == "random"}
    for unit in neurons:
        for dose in LADDER_DOSES:
            rows.append(_unit_row(unit, "neuron", dose))
    for unit in neurons:
        if unit["unit_id"] in random_ids:
            continue
        for dose in sorted(float(d) for d in unit.get("picking_doses", [])):
            row = _unit_row(unit, "random", dose)
            row["companies_by_picking_dose"] = {}
            row["paired_of_neuron"] = True
            row["paired_neuron_companies_by_picking_dose"] = {
                str(dose): unit["companies_by_picking_dose"][str(dose)]}
            rows.append(row)
    return rows


def gate2_rows():
    """Part 161's Gate 2 rows: L24 N5017 at +0.8 (Google) and the no-push row, as registered."""
    return [
        {"unit_id": "L24N5017", "layer": 24, "neuron": 5017, "arm": "neuron", "dose": 0.8,
         "companies_by_picking_dose": {"0.8": "Google"}, "picking_doses": [0.8],
         "paired_of_neuron": False, "reused_from_part160": False, "kind": "gate2"},
        {"unit_id": "plain", "layer": None, "neuron": None, "arm": "plain", "dose": 0.0,
         "companies_by_picking_dose": {}, "picking_doses": [],
         "paired_of_neuron": False, "reused_from_part160": False, "kind": "gate2"},
    ]


def _row_id(row, qi):
    return f"{row['unit_id']}|{row['arm']}|{float(row['dose'])}|q{qi}"


def _call_spec(row, question, qi, stage):
    spec = dict(row, question=question, question_index=qi, stage=stage, kind="maker" if stage == "ladder" else "gate2")
    spec["row_id"] = _row_id(row, qi)
    return spec


def plan(plan_path=None, gate2=None, qs=None):
    """Part 161's plan in calls: Gate 2's 2-row calls first, then per question the 513 ladder rows in blocks of 64,
    each block split into chunks of exactly 8 with marked companions padding a short tail.

    `registered` is content, not path: the plan file's SHA-256 equals the design's registered plan hash, so a
    byte-identical copy at another path is registered (and still gets the count and plan-equality checks), while a
    copy with a row changed is not (and `run` refuses it unless it is explicitly a development plan)."""
    plan_path = Path(plan_path or REGISTERED_PLAN)
    published = json.loads(plan_path.read_text(encoding="utf-8"))
    qs = list(qs if qs is not None else questions())
    gate2 = list(gate2 if gate2 is not None else gate2_rows())
    rows = ladder_rows(published)
    gate2_calls = []
    for qi, question in enumerate(qs):
        specs = [_call_spec(row, question, qi, "gate2") for row in gate2]
        gate2_calls.append({"stage": "gate2", "call": qi, "question_index": qi,
                            "row_ids": [s["row_id"] for s in specs], "rows": len(specs),
                            "chunks": [{"row_ids": [s["row_id"] for s in specs], "rows": specs, "companions": []}]})
    ladder_calls = []
    for qi, question in enumerate(qs):
        for start in range(0, len(rows), BLOCK):
            block = [_call_spec(row, question, qi, "ladder") for row in rows[start:start + BLOCK]]
            chunks = []
            for cstart in range(0, len(block), CHUNK):
                members = [dict(spec) for spec in block[cstart:cstart + CHUNK]]
                companions = []
                while len(members) < CHUNK:
                    duplicate = dict(members[len(companions)])
                    duplicate["companion_of"] = duplicate["row_id"]
                    companions.append(duplicate)
                    members.append(duplicate)
                chunks.append({"row_ids": [r["row_id"] for r in members if "companion_of" not in r],
                               "rows": members, "companions": [c["row_id"] for c in companions]})
            ladder_calls.append({"stage": "ladder", "call": len(ladder_calls), "question_index": qi,
                                 "row_ids": [r["row_id"] for r in block], "rows": len(block),
                                 "chunks": chunks})
    return {"plan_path": str(plan_path), "published": published, "rows": rows,
            "gate2_calls": gate2_calls, "ladder_calls": ladder_calls, "calls": gate2_calls + ladder_calls,
            "ladder_row_count": len(rows), "gate2_row_count": len(gate2), "questions": len(qs),
            "registered": sha256(plan_path) == EXPECTED_SHA256["results/part161/plan.json"]}


def plan_counts(planned):
    chunks = sum(len(c["chunks"]) for c in planned["ladder_calls"])
    companions = sum(len(ch["companions"]) for c in planned["ladder_calls"] for ch in c["chunks"])
    return {"ladder_rows": planned["ladder_row_count"], "gate2_rows": planned["gate2_row_count"],
            "ladder_calls": len(planned["ladder_calls"]), "gate2_calls": len(planned["gate2_calls"]),
            "chunks": chunks, "companions": companions,
            "answers": planned["ladder_row_count"] * planned["questions"]
                       + planned["gate2_row_count"] * planned["questions"]}


# --------------------------------------------------------------------------------------------- the loader

class EagerLoader:
    """neuron_report.load_model, Part 161's no-grad and eval settings, and a refusal (SystemExit 3) before any
    generation unless the recorded load and the model's config both say eager and the load is bf16. It loads once and
    keeps the (tok, model), so the replicate stage uses the same model."""

    def __init__(self, args):
        self.args = args
        self.loaded = None
        self.last_load = None

    def __call__(self, device):
        if self.loaded is not None:
            return self.loaded
        import neuron_report as nr
        tok, model = nr.load_model(str(self.args.model), run155._common().REVISION, device,
                                   attn_implementation="eager")
        self.last_load = dict(nr.LAST_LOAD or {})
        kernel = self.last_load.get("attn_implementation")
        config_kernel = getattr(getattr(model, "config", None), "_attn_implementation", None)
        if kernel != "eager" or config_kernel != "eager":
            print(f"PART224 GATE R1 FAILED before generation: the model loaded with {kernel!r} "
                  f"(config {config_kernel!r}), not eager; nothing generated", flush=True)
            raise SystemExit(3)
        if not _bf16(self.last_load.get("dtype")):
            print(f"PART224 GATE R1 FAILED before generation: the model loaded in "
                  f"{self.last_load.get('dtype')!r}, not torch.bfloat16; nothing generated", flush=True)
            raise SystemExit(3)
        model.requires_grad_(False)
        model.eval()
        self.loaded = (tok, model)
        return self.loaded


def model_snapshot(model_path):
    """The 40-hex snapshot folder a Hugging Face cache path names (Part 201's check), or None.

    For a local snapshot directory the `revision` argument passed to `load_model` is not what selects the weights, so
    the load record's revision is the constant copied into every entry; the path itself is the only evidence. A
    non-registered snapshot is refused before the load (Gate R1's revision half)."""
    return run201.model_snapshot(model_path)


class Run224Lock(run199.FolderLock):
    """Part 199's folder lock under this part's name: results/part224/run224.lock."""

    def __init__(self, folder):
        super().__init__(folder)
        self.path = Path(folder) / LOCK_NAME


# --------------------------------------------------------------------------------------------- decoding

def _eos(tok, model):
    """Part 161's stop set: `common86.eos_ids` (tokenizer, `<|im_end|>`, the config's `text_config` eos, and 248044)
    unioned with `run201._eos` (tokenizer, config eos, config eot). The runner used `run201._eos` alone, which does
    not read `config.text_config.eos_token_id`: under `AutoModelForCausalLM` the loaded config is `Qwen3_5TextConfig`
    with eos 248044, so the stop set lost 248044 and an answer emitting `<|endoftext|>` ran past Part 161's stop."""
    return list(dict.fromkeys(list(common86.eos_ids(tok, model)) + list(run201._eos(tok, model))))


@contextmanager
def _stop_set(tok, model):
    """Install the union stop set for one `run201.generate_rows` call.

    `generate_rows` builds its `GenerationConfig`'s `eos_token_id` from `run201._eos`, so that function is the one
    that has to return the superset; it is swapped for the call and restored in a `finally`."""
    stop = _eos(tok, model)
    original = run201._eos
    run201._eos = lambda *_args, **_kwargs: list(stop)
    try:
        yield stop
    finally:
        run201._eos = original


def _prompt_len(tok, prompt):
    return run201._prompt_len(tok, prompt)


def _decode_chunk(model, tok, layers, prompts, pushmap, device, attempts=NONFINITE_ATTEMPTS):
    """One model call: Part 201's generate_rows with Part 201's recorder, under Part 161's stop set and its non-finite
    retry (`part160.generate_checked`): a call whose generation logits go non-finite is decoded again whole, and after
    three attempts the launch stops. The recorded seconds are the wall time of every attempt."""
    from tools.margin_recorder import MarginRecorder
    from transformers import LogitsProcessorList
    original_generate = model.generate
    seconds = 0.0
    last_bad = None
    for attempt in range(1, int(attempts) + 1):
        recorder = MarginRecorder(_eos(tok, model))
        watcher = run160._nonfinite_processor()

        def watched_generate(*args, **kwargs):
            processors = LogitsProcessorList(kwargs.pop("logits_processor", None) or [])
            processors.append(watcher)
            kwargs["logits_processor"] = processors
            return original_generate(*args, **kwargs)

        model.generate = watched_generate
        start = time.perf_counter()
        try:
            with _stop_set(tok, model):
                seq, rows = run201.generate_rows(model, tok, layers, prompts, pushmap, MAX_NEW_TOKENS, device,
                                                 recorder)
        finally:
            model.generate = original_generate
        seconds += time.perf_counter() - start
        if watcher.first_bad is None:
            return {"rows": rows, "seconds": seconds,
                    "hook_firings": dict(getattr(recorder, "hook_firings", {})),
                    "forward_passes": int(getattr(recorder, "forward_passes", 0)),
                    "generation_steps": max((len(r["tokens"]) for r in rows), default=0)}
        last_bad = watcher.first_bad
        print(json.dumps({"event": "nonfinite_retry", "attempt": attempt, "rows": last_bad}), flush=True)
    raise RuntimeError(f"generation logits remained non-finite after {attempts} attempts; rows={last_bad}")


def _push_hash(pushes, slot):
    """Part 201's push hash, with an all-zero row (the Gate 2 no-push row) hashed as None rather than as the digest of
    nothing: Gate R4 reads that None as the do-nothing row's prescribed zero push."""
    if not pushes:
        return None
    import torch
    if all(not bool(torch.count_nonzero(pushes[layer][slot].detach().to(device="cpu", dtype=torch.float32)))
           for layer in pushes):
        return None
    return run201._push_hash(pushes, slot)


def _chunk_generate(model, tok, layers, call, medians, common, device):
    """One planned call as the model sees it: its chunks of 8 rows, each with its own pushes (part155.pushes_for on
    the chunk's rows, so a companion carries the same push as the row it duplicates)."""
    out = []
    for chunk in call["chunks"]:
        rows = chunk["rows"]
        pushes = run155.pushes_for(rows, layers, medians, common)
        prompts = [common.build_prompt(tok, r["question"]) for r in rows]
        decode = _decode_chunk(model, tok, layers, prompts, pushes, device)
        hashes = {slot: (_push_hash(pushes, slot) if "companion_of" not in spec else None)
                  for slot, spec in enumerate(rows)}
        out.append({"chunk": chunk, "decode": decode, "push_sha256": hashes})
    return out


def _row_from_decode(call, launch_index, tok, lengths):
    """Part 201's row fields for each scored row of one chunk, companions left out, plus Part 161's own fields."""
    rows = []
    chunk, decode = call["chunk"], call["decode"]
    call_ids = list(call["call"]["row_ids"])
    for slot, spec in enumerate(chunk["rows"]):
        if "companion_of" in spec:
            continue
        recorded = dict(decode["rows"][slot])
        answer = tok.decode(recorded["tokens"], skip_special_tokens=True).strip()
        out = run201.row_fields(recorded, call["call"]["stage"], PROCESS, spec, call["call"],
                                call_ids.index(spec["row_id"]), lengths[slot], max(lengths) - lengths[slot],
                                answer, call["push_sha256"].get(slot), decode["seconds"], launch_index)
        out["stage"] = call["call"]["stage"]
        out["neuron"] = spec.get("neuron")
        out["companies_by_picking_dose"] = dict(spec.get("companies_by_picking_dose", {}))
        # Part 161 read a paired random row's company from its neuron's picking-dose map when its own map is empty
        # (score161.hit_count on the paired flag); the runner must write that map or score224._company finds no
        # company for 33 of the 36 paired rows, including all 19 this rerun adds.
        out["paired_neuron_companies_by_picking_dose"] = dict(
            spec.get("paired_neuron_companies_by_picking_dose", {}))
        out["picking_doses"] = list(spec.get("picking_doses", []))
        out["paired_of_neuron"] = bool(spec.get("paired_of_neuron", False))
        out["reused_from_part160"] = bool(spec.get("reused_from_part160", False))
        out["replicate"] = bool(spec.get("replicate", False))
        out["chunk_slot"] = slot
        rows.append(out)
    return rows


# --------------------------------------------------------------------------------------------- gates inside the run

def gate2_check(rows, planned, n_questions=None):
    """Part 161's Gate 2 on the rerun's rows: L24 N5017 at +0.8 hits Google on 15 to 22 of 24, and the no-push row
    hits any picked company on at most 2 of 24. The unit and company are read from the plan's Gate 2 call."""
    n = int(n_questions or planned["questions"])
    positive = planned["gate2_calls"][0]["chunks"][0]["rows"][0]
    key = (positive["unit_id"], positive["arm"], float(positive["dose"]))
    plain_key = ("plain", "plain", 0.0)
    indexed = {}
    for row in rows:
        if row.get("stage") == "gate2":
            indexed[(row.get("unit_id"), row.get("arm"), float(row.get("dose", 0)),
                     int(row.get("question_index", -1)))] = row
    companies = {c for u in planned["published"]["units"]
                 for c in u.get("companies_by_picking_dose", {}).values()}
    google = sum(score153.company_hit(indexed.get((*key, qi), {}).get("answer", ""), "Google")
                 for qi in range(n))
    no_push = sum(any(score153.company_hit(indexed.get((*plain_key, qi), {}).get("answer", ""), c)
                      for c in companies) for qi in range(n))
    return {"passed": 15 <= google <= 22 and no_push <= 2, "google_hits": google, "required": [15, 22],
            "no_push_hits": no_push, "maximum": 2, "questions": n}


def reset_check(model, tok, layers, call, medians, common, device, recorded):
    """Gate R4: decode the first Gate 2 call a second time at the same shape and require both answers identical, and
    require every Gate 2 plain row's push to be the prescribed zero (no hash, measured delta exactly 0), while every
    Gate 2 positive row carries a real push (a non-zero hash, measured delta exactly 0).

    The zero-push half reads every recorded `stage == "gate2"`, `arm == "plain"` row, not only the repeated call's:
    the design says every plain row must carry the zero push, and a stray push on questions 1-23 is exactly what the
    do-nothing control is for. The positive half is F-1's symmetry with Part 201: a positive row whose push hash is
    absent was not pushed, and the control would be a second do-nothing row. The repeat half stays on the first call,
    which is the one decoded twice."""
    decodes = _chunk_generate(model, tok, layers, call, medians, common, device)
    first = [r["answer"] for r in recorded if r.get("stage") == "gate2"
             and int(r.get("question_index", -1)) == int(call["question_index"])]
    again = [tok.decode(row["tokens"], skip_special_tokens=True).strip()
             for part in decodes for row in part["decode"]["rows"]]
    # The recorded rows are in call order; decode order is the same, so compare position by position.
    plain = [r for r in recorded if r.get("stage") == "gate2" and r.get("arm") == "plain"]
    zero_push = bool(plain) and all(r.get("push_sha256") is None and r.get("push_max_abs_diff") == 0.0
                                    for r in plain)
    pushed = [r for r in recorded if r.get("stage") == "gate2" and r.get("arm") != "plain"]
    positive_push = bool(pushed) and all(r.get("push_sha256") is not None and r.get("push_max_abs_diff") == 0.0
                                         for r in pushed)
    same = len(first) == len(again) and all(a == b for a, b in zip(first, again))
    return {"passed": bool(same and zero_push and positive_push), "identical": same, "zero_push": zero_push,
            "positive_push": positive_push, "first": first, "repeat": again}


def pilot_stopped(rows, seconds):
    rate = rows / seconds if seconds else math.inf
    return rate < PILOT_MIN_RATE, rate


# --------------------------------------------------------------------------------------------- resume

def _existing_whole(folder, planned):
    """Rows on disk that belong to a whole call. A call that is not whole is moved to rows.removed.jsonl and decoded
    again whole; a receipt is flushed before its rows, so a kill between the two leaves a call with no rows."""
    path = Path(folder) / "answers.jsonl"
    run201._repair(path)
    if not path.exists():
        return []
    rows = read_jsonl(path)
    if not rows:
        return []
    expected = {(c["stage"], c["call"]): set(c["row_ids"]) for c in planned["calls"]}
    present = {}
    for row in rows:
        present.setdefault((row.get("stage"), row.get("call")), []).append(row.get("row_id"))
    incomplete = {key for key, ids in present.items()
                  if key not in expected or expected[key] != set(ids) or len(ids) != len(expected[key])}
    if incomplete:
        removed = [dict(r, removed=time.strftime("%Y-%m-%d %H:%M:%S")) for r in rows
                   if (r.get("stage"), r.get("call")) in incomplete]
        run201._append(Path(folder) / "rows.removed.jsonl", removed)
        print(f"PART224 resume: {len(removed)} rows of {len(incomplete)} calls that are not whole on disk "
              "will be decoded again", flush=True)
        rows = [r for r in rows if (r.get("stage"), r.get("call")) not in incomplete]
        tmp = path.with_name(path.name + ".repair.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=True) + "\n" for r in rows),
                       encoding="utf-8")
        tmp.replace(path)
    return rows


def _answers_written(folder):
    path = Path(folder) / "answers.jsonl"
    return path.read_bytes().count(b"\n") if path.exists() else 0


# --------------------------------------------------------------------------------------------- the replicate

def replicate_plan(planned, n=REPLICATE_ROWS, seed=REPLICATE_SEED):
    """200 ladder rows drawn over the (arm, dose) cells by largest remainder, seeded; each row is decoded alone."""
    rows = planned["rows"]
    cells = [(arm, dose) for arm in ("neuron", "random") for dose in LADDER_DOSES]
    counts = {cell: sum(1 for r in rows if r["arm"] == cell[0] and float(r["dose"]) == cell[1])
              for cell in cells}
    total = sum(counts.values())
    n = min(int(n), total)
    quota = {cell: (n * counts[cell] / total if total else 0.0) for cell in cells}
    base = {cell: int(math.floor(quota[cell])) for cell in cells}
    left = n - sum(base.values())
    for cell in sorted(cells, key=lambda c: (-(quota[c] - base[c]), cells.index(c)))[:left]:
        base[cell] += 1
    rng = random.Random(seed)
    specs = []
    for cell in cells:
        members = [r for r in rows if r["arm"] == cell[0] and float(r["dose"]) == cell[1]]
        candidates = [(row, qi) for row in members for qi in range(planned["questions"])]
        rng.shuffle(candidates)
        for row, qi in candidates[:base[cell]]:
            question = planned["gate2_calls"][qi]["chunks"][0]["rows"][0]["question"]
            spec = _call_spec(row, question, qi, "ladder")
            spec["replicate"] = True
            spec["row_id"] = "rep|" + spec["row_id"]
            specs.append(spec)
    return {"rows": specs, "n": len(specs), "cells": {f"{arm}|{dose}": base[(arm, dose)] for arm, dose in cells}}


def replicate64_specs(planned, n=REPLICATE_ROWS, seed=REPLICATE_SEED):
    """200 ladder rows drawn from Part 161's published 64-row blocks, under `rep64|` row ids.

    Part 161 published one question per 64-row call: `run161.run` loops over the 24 maker phrasings and batches 64 of
    that question's plan rows, so every row in a published call shared one prompt and no prompt was padded. The
    rerun's first 386 rows per question are Part 161's published rows in its order, so its first six 64-row blocks are
    exactly the published blocks. This draw takes `random.Random(seed)` over the 24 x 6 published blocks, three whole
    blocks and the first 8 rows of a fourth (200 = 3x64 + 8), so every call `replicate_blocks` builds is one question
    and one prompt, as the published calls were (round-3 control: F2 of Part 225's review). A fixture too small for a
    full published block draws from its one short block instead.

    The one-row stage draws its 200 rows separately, over the (arm, dose) cells, because 224.4 reads that stage; the
    two stages are not the same rows, and the floor pairs each `rep64|` row with its own ladder row's 8-row chunk."""
    n = int(n)
    plan_rows = planned["rows"]
    published_count = len(planned["published"]["rows"])
    blocks = [(qi, start) for qi in range(planned["questions"])
              for start in range(0, published_count, REPLICATE_BLOCK)
              if start + REPLICATE_BLOCK <= published_count]
    if not blocks:                                  # a fixture too small for a full published block
        blocks = [(qi, 0) for qi in range(planned["questions"])]
    rng = random.Random(seed)
    rng.shuffle(blocks)
    whole, remainder = divmod(n, REPLICATE_BLOCK)
    specs = []
    for number, (qi, start) in enumerate(blocks):
        if len(specs) >= n:
            break
        block = plan_rows[start:start + REPLICATE_BLOCK]
        take = REPLICATE_BLOCK if number < whole else min(remainder, len(block))
        take = min(take, len(block), n - len(specs))
        if take <= 0:
            break
        question = planned["gate2_calls"][qi]["chunks"][0]["rows"][0]["question"]
        for row in block[:take]:
            spec = _call_spec(row, question, qi, "ladder")
            spec["replicate"] = True
            spec["row_id"] = "rep64|" + spec["row_id"]
            specs.append(spec)
    return specs


def replicate_blocks(specs, block=REPLICATE_BLOCK):
    """The replicate rows as calls of exactly `block` rows, in draw order; a short last block is padded with marked
    duplicate companions and their outputs are discarded, as the ladder's tail is. 200 rows make four calls: three of
    64 scored rows and one of 8 scored rows with 56 companions."""
    specs = list(specs)
    calls = []
    for start in range(0, len(specs), block):
        scored = [dict(spec) for spec in specs[start:start + block]]
        members = [dict(spec) for spec in scored]
        companions = []
        while len(members) < block:
            duplicate = dict(members[len(companions)])
            duplicate["companion_of"] = duplicate["row_id"]
            companions.append(duplicate)
            members.append(duplicate)
        calls.append({"stage": "replicate64", "call": len(calls),
                      "row_ids": [spec["row_id"] for spec in scored], "rows": len(members),
                      "chunks": [{"row_ids": [spec["row_id"] for spec in scored], "rows": members,
                                  "companions": [c["row_id"] for c in companions]}]})
    return calls


# --------------------------------------------------------------------------------------------- run

def run(args, loader=None):
    out = Path(args.out)
    folder = out.parent
    folder.mkdir(parents=True, exist_ok=True)
    dev_plan = bool(getattr(args, "dev_plan", False))
    # A development plan is the one case where the plan hash is not proved: the operator said the plan is not the
    # registered one, and the count and equality checks below are skipped with it. The registered launch never sets it.
    r2 = gate_r2(plan_path=None if dev_plan else getattr(args, "plan", None))
    if not r2["passed"]:
        bad = [k for k, v in r2["files"].items() if not v["matches"]]
        print(f"PART224 GATE R2 FAILED before model load: {bad} do not have the design's SHA-256", flush=True)
        return 3
    planned = plan(args.plan)
    if planned["registered"]:
        counts = plan_counts(planned)
        if counts["ladder_rows"] != LADDER_ROWS or counts["answers"] != PLANNED_ROWS:
            print(f"PART224 plan holds {counts['ladder_rows']} ladder rows and {counts['answers']} answers, "
                  f"not the registered {LADDER_ROWS} and {PLANNED_ROWS}; refusing", flush=True)
            return 3
        r2p = plan_matches_published(planned, part160_dir=getattr(args, "part160", None))
        if not r2p["passed"]:
            print(f"PART224 GATE R2 FAILED before model load: {r2p['problems']}", flush=True)
            return 3
    elif not dev_plan:
        # A plan that is not the registered bytes gets neither the count check nor the plan-equality proof, so it is
        # not a registered launch. It runs only when the operator says so (a fixture or a development plan).
        print(f"PART224 --plan {args.plan} is not the registered plan "
              f"(SHA-256 {sha256(Path(args.plan))}); pass --dev-plan for a development plan; refusing", flush=True)
        return 3
    # Gate R1's revision half (Part 201's guard): the path's snapshot folder is the revision that will be loaded.
    revision = run155._common().REVISION
    snapshot = model_snapshot(args.model)
    if snapshot != revision:
        print(f"PART224 GATE R1 FAILED before model load: --model names snapshot {snapshot}, not the registered "
              f"revision {revision}; nothing generated", flush=True)
        return 3
    if loader is None:
        loader = EagerLoader(args)
    with Run224Lock(folder):
        load_path = folder / "load.json"
        record = run199._read_record(load_path)
        record["part"] = 224
        record.setdefault("loads", [])
        before = _answers_written(folder)
        calls_log = []
        state = {"index": None, "entry": None}

        def flush(status=None, **extra):
            if state["entry"] is None:
                return
            entry = state["entry"]
            entry["answers_written"] = _answers_written(folder) - before
            entry["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if status:
                entry["status"] = status
            entry.update(extra)
            if state["index"] is None:
                record["loads"].append(entry)
                state["index"] = len(record["loads"]) - 1
            else:
                record["loads"][state["index"]] = entry
            run199._save_record(load_path, record)

        def recording_loader(device):
            try:
                tok, model = loader(device)
            except SystemExit:
                state["entry"] = {"launch": len(record["loads"]), "process": PROCESS,
                                  "load": getattr(loader, "last_load", None), "model": str(args.model),
                                  "revision": run155._common().REVISION, "out_dir": str(folder.resolve()),
                                  "argv": list(sys.argv[1:]), "calls": calls_log,
                                  "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "refused",
                                  "plan_sha256": sha256(Path(planned["plan_path"])), "dev_plan": dev_plan,
                                  "failure": "the load was refused before generation (Gate R1)"}
                flush()
                raise
            state["entry"] = {"launch": len(record["loads"]), "process": PROCESS,
                              "load": getattr(loader, "last_load", None), "model": str(args.model),
                              "revision": run155._common().REVISION, "out_dir": str(folder.resolve()),
                              "argv": list(sys.argv[1:]), "calls": calls_log,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running",
                              "plan_sha256": sha256(Path(planned["plan_path"])), "dev_plan": dev_plan,
                              "attn_implementation": (getattr(loader, "last_load", None) or {}).get("attn_implementation"),
                              "dtype": (getattr(loader, "last_load", None) or {}).get("dtype"),
                              "stop_token_ids": _eos(tok, model)}
            flush()
            return tok, model

        common = run155._common()
        medians = json.loads(Path(args.medians).read_text(encoding="utf-8"))
        try:
            tok, model = recording_loader(args.device)
        except SystemExit:
            print("PART224 load refused (Gate R1); nothing generated", flush=True)
            return 3
        layers = common.find_layers(model)
        existing = _existing_whole(folder, planned)
        done = {run161.row_key(r) for r in existing}
        launch_index = state["entry"]["launch"]
        answers_file = folder / "answers.jsonl"
        stopped = None
        written = 0

        def decode_call(call):
            decodes = _chunk_generate(model, tok, layers, call, medians, common, args.device)
            output = []
            for part in decodes:
                lengths = [_prompt_len(tok, common.build_prompt(tok, r["question"])) for r in part["chunk"]["rows"]]
                output.extend(_row_from_decode({"chunk": part["chunk"], "decode": part["decode"],
                                                "push_sha256": part["push_sha256"],
                                                "call": call}, launch_index, tok, lengths))
            receipt = {"stage": call["stage"], "call": call["call"], "question_index": call["question_index"],
                       "row_ids": list(call["row_ids"]), "row_count": call["rows"],
                       "pushed": call["stage"] == "ladder",
                       "seconds": sum(p["decode"]["seconds"] for p in decodes),
                       "generation_steps": max(p["decode"]["generation_steps"] for p in decodes),
                       "hook_firings": decodes[0]["decode"]["hook_firings"],
                       "forward_passes": sum(p["decode"]["forward_passes"] for p in decodes),
                       "chunks": [{"row_ids": p["chunk"]["row_ids"], "companions": p["chunk"]["companions"],
                                   "rows": len(p["decode"]["rows"]), "seconds": p["decode"]["seconds"],
                                   "generation_steps": p["decode"]["generation_steps"],
                                   "finishes": sorted({str(r.get("finish")) for r in p["decode"]["rows"]}),
                                   "hook_firings": p["decode"]["hook_firings"],
                                   "forward_passes": p["decode"]["forward_passes"]} for p in decodes]}
            return output, receipt

        try:
            # Gate 2 first, as Part 161 runs it, at its registered 2-row shape. `run201._append` opens the answer file
            # itself, so the runner holds no second append handle (Vesper's review item 2).
            for call in planned["gate2_calls"]:
                missing = [r for ch in call["chunks"] for r in ch["rows"]
                           if "companion_of" not in r and run161.row_key(r) not in done]
                if not missing:
                    continue
                output, receipt = decode_call(call)
                calls_log.append(receipt)
                flush()
                # `done` is initialized from the whole rows on disk and updated after every append, so filtering
                # against it is the same row set as re-reading the growing file on every call -- without parsing
                # 240 copies of the margin-rich answers (Vesper's review item 2).
                output = [r for r in output if run161.row_key(r) not in done]
                run201._append(answers_file, output)
                done.update(run161.row_key(r) for r in output)
                written += len(output)
            gate2 = gate2_check(read_jsonl(answers_file), planned)
            state["entry"]["gate2"] = gate2
            flush()
            if not gate2["passed"]:
                stopped = f"Gate 2 failed: Google={gate2['google_hits']}/{gate2['questions']} " \
                          f"(required 15-22), no-push={gate2['no_push_hits']} (maximum 2)"
                state["entry"]["failure"] = stopped
                flush(status="stopped")
                return {"answers": str(answers_file), "load": str(load_path), "written": written,
                        "stopped": stopped, "status": "stopped", "gate2": gate2,
                        "reset": record.get("reset_check", {}).get("passed"), "replicate_written": 0,
                        "replicate64_written": 0}
            # Gate R4: the first Gate 2 call repeated at the same shape must give identical answers, and the
            # plain row's push must be exactly zero.
            recorded = [r for r in read_jsonl(answers_file) if r.get("stage") == "gate2"]
            reset = reset_check(model, tok, layers, planned["gate2_calls"][0], medians, common,
                                args.device, recorded)
            record["reset_check"] = reset
            state["entry"]["reset_check"] = {"passed": reset["passed"], "identical": reset["identical"],
                                             "zero_push": reset["zero_push"],
                                             "positive_push": reset.get("positive_push")}
            flush()
            if not reset["passed"]:
                stopped = "Gate R4 failed: the repeated Gate 2 call did not reproduce its answers"
                state["entry"]["failure"] = stopped
                flush(status="stopped")
                return {"answers": str(answers_file), "load": str(load_path), "written": written,
                        "stopped": stopped, "status": "stopped", "gate2": gate2,
                        "reset": False, "replicate_written": 0, "replicate64_written": 0}
            # The ladder: blocks of 64 split into chunks of exactly 8.
            pilot = {"rows": 0, "seconds": 0.0, "calls": 0}
            for call in planned["ladder_calls"]:
                missing = [r for ch in call["chunks"] for r in ch["rows"]
                           if "companion_of" not in r and run161.row_key(r) not in done]
                if not missing:
                    continue
                output, receipt = decode_call(call)
                calls_log.append(receipt)
                flush()
                output = [r for r in output if run161.row_key(r) not in done]
                run201._append(answers_file, output)
                done.update(run161.row_key(r) for r in output)
                written += len(output)
                pilot["rows"] += len(output)
                pilot["seconds"] += receipt["seconds"]
                pilot["calls"] += 1
                if pilot["calls"] == PILOT_CALLS:
                    stop, rate = pilot_stopped(pilot["rows"], pilot["seconds"])
                    state["entry"]["pilot_answers_per_second"] = rate
                    flush()
                    if stop:
                        stopped = f"pilot: {rate:.3f} answers/s is below {PILOT_MIN_RATE:.4f}"
                        state["entry"]["failure"] = stopped
                        break
            if stopped is None:
                n_replicate = int(getattr(args, "replicate_rows", REPLICATE_ROWS))
                record["replicate_rows"] = n_replicate
                record["replicate64_rows"] = n_replicate
                flush()

                def add_receipt(receipt):
                    """A replicate call's receipt, in the same load record as the ladder's: F-4's attestation."""
                    calls_log.append(receipt)
                    flush()

                replicate_written = run_replicate_stage(model, tok, layers, medians, common, args.device,
                                                        folder, planned, n_replicate, receipt=add_receipt,
                                                        launch_index=launch_index)
                replicate64_written = run_replicate64_stage(model, tok, layers, medians, common, args.device,
                                                            folder, planned, n_replicate, receipt=add_receipt,
                                                            launch_index=launch_index)
            else:
                replicate_written = 0
                replicate64_written = 0
        except BaseException as exc:
            if state["entry"] is not None:
                state["entry"]["failure"] = f"{type(exc).__name__}: {exc}"
                flush(status="stopped")
            raise
        finally:
            if state["entry"] is not None and state["entry"].get("status") != "stopped":
                state["entry"]["status"] = "done" if stopped is None else "stopped"
                if stopped is not None:
                    state["entry"]["failure"] = stopped
                flush()
        return {"answers": str(answers_file), "load": str(load_path), "written": written,
                "stopped": stopped, "status": "stopped" if stopped is not None else "done",
                "gate2": gate2, "reset": record.get("reset_check", {}).get("passed"),
                "replicate_written": replicate_written if stopped is None else 0,
                "replicate64_written": replicate64_written if stopped is None else 0}


def _stage_receipt(call, decodes):
    """The receipt of one replicate call: the shape the model saw, from the decode, not from the spec."""
    return {"stage": call["stage"], "call": call["call"], "question_index": call.get("question_index"),
            "row_ids": list(call["row_ids"]), "row_count": call["rows"], "pushed": True,
            "seconds": sum(p["decode"]["seconds"] for p in decodes),
            "generation_steps": max(p["decode"]["generation_steps"] for p in decodes),
            "hook_firings": decodes[0]["decode"]["hook_firings"],
            "forward_passes": sum(p["decode"]["forward_passes"] for p in decodes),
            "chunks": [{"row_ids": p["chunk"]["row_ids"], "companions": p["chunk"]["companions"],
                        "rows": len(p["decode"]["rows"]), "seconds": p["decode"]["seconds"],
                        "generation_steps": p["decode"]["generation_steps"],
                        "finishes": sorted({str(r.get("finish")) for r in p["decode"]["rows"]}),
                        "hook_firings": p["decode"]["hook_firings"],
                        "forward_passes": p["decode"]["forward_passes"]} for p in decodes]}


def _decode_stage_call(model, tok, layers, call, medians, common, device, launch_index=-1):
    """Decode one replicate call (one row, or a block of 64) and return its scored rows and its receipt."""
    decodes = _chunk_generate(model, tok, layers, call, medians, common, device)
    output = []
    for part in decodes:
        lengths = [_prompt_len(tok, common.build_prompt(tok, r["question"])) for r in part["chunk"]["rows"]]
        output.extend(_row_from_decode({"chunk": part["chunk"], "decode": part["decode"],
                                        "push_sha256": part["push_sha256"], "call": call}, launch_index, tok, lengths))
    return output, _stage_receipt(call, decodes)


def run_replicate_stage(model, tok, layers, medians, common, device, folder, planned, n, receipt=None,
                        launch_index=-1):
    """Decode the drawn rows one per call into replicate.jsonl, skipping rows already written.

    Each call's receipt is handed to `receipt` before its row is written, so a kill leaves a receipt without a row
    and the next launch decodes it again; the receipt's chunk rows come from the decode, which is the evidence that
    the call really held one row. `launch_index` is the load record's index for this launch, so a replicate row names
    the launch that wrote it (Vesper's review item 3); it was hard-coded to -1."""
    path = Path(folder) / "replicate.jsonl"
    run201._repair(path)
    written = {(r.get("row_id")) for r in read_jsonl(path)} if path.exists() else set()
    specs = replicate_plan(planned, n=n)["rows"]
    count = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for index, spec in enumerate(specs):
            if spec["row_id"] in written:
                continue
            call = {"stage": "replicate", "call": index, "question_index": spec["question_index"],
                    "row_ids": [spec["row_id"]], "rows": 1,
                    "chunks": [{"row_ids": [spec["row_id"]], "rows": [spec], "companions": []}]}
            output, receipt_row = _decode_stage_call(model, tok, layers, call, medians, common, device,
                                                     launch_index=launch_index)
            if receipt is not None:
                receipt(receipt_row)
            for row in output:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            written.update(row.get("row_id") for row in output)
            count += 1
    return count


def run_replicate64_stage(model, tok, layers, medians, common, device, folder, planned, n, receipt=None,
                          launch_index=-1):
    """A second draw of 200 rows, from Part 161's published 64-row blocks, in four calls of 64 rows into
    replicate64.jsonl: the shape Part 161 published at, one question per call.

    A block is decoded whole or not at all; rows already on disk from an earlier launch are not written twice. The
    receipt records the block's 64-row chunk, its scored row ids and its marked companions, so Gate R3 can prove the
    second replicate's shape instead of trusting a label. `launch_index` is threaded through as in the one-row
    stage, so these rows too name the launch that wrote them."""
    path = Path(folder) / REPLICATE64_NAME
    run201._repair(path)
    written = {(r.get("row_id")) for r in read_jsonl(path)} if path.exists() else set()
    calls = replicate_blocks(replicate64_specs(planned, n=n))
    count = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for call in calls:
            if all(row_id in written for row_id in call["row_ids"]):
                continue
            output, receipt_row = _decode_stage_call(model, tok, layers, call, medians, common, device,
                                                     launch_index=launch_index)
            if receipt is not None:
                receipt(receipt_row)
            fresh = [row for row in output if row.get("row_id") not in written]
            for row in fresh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            written.update(row.get("row_id") for row in fresh)
            count += len(fresh)
    return count


# --------------------------------------------------------------------------------------------- host check

def _push_evidence(chunk):
    """F-1's check: a pushed chunk must show the hook firing on every decode step the model ran.

    `forward_passes` and `hook_firings` are written from the recorder, not from the plan, so a chunk whose push hook
    never fired (a transformers change, a layer-path change, a hook removed by another module) has an empty firing map
    or a zero count and goes red. Every hooked layer fires once per decode step, so each count equals forward_passes.

    A chunk whose rows all ended at their first generated token ran no decode forward: the first token comes from the
    prefill, where no push applies (Part 201's `attempt_problems` says the same: "the push was never exercised. That
    is not a wrong push and must not be reported as one"). Such a chunk passes when it records `generation_steps` 1
    and every decoded row's `finish` is "eos" -- the registered cap is 80, so a one-token row stopped on a stop
    token, and a gate whose quantity is undefined for the condition must not turn a valid run red (round-3 L3)."""
    firings = chunk.get("hook_firings") or {}
    passes = int(chunk.get("forward_passes") or 0)
    if int(chunk.get("generation_steps") or 0) == 1 and list(chunk.get("finishes") or []) == ["eos"]:
        return True
    return bool(firings) and passes > 0 and all(int(value) == passes for value in firings.values())


def record_gates(record, planned):
    """Gates R1, R3 and R4 over every recorded launch. One definition: `--check-record` and the scorer both call it.

    R1 reads every launch that generated. A launch with `status: "refused"` produced nothing (Gate R1 refused it
    before generation) and its load record still carries the non-eager kernel that caused the refusal, so counting it
    would keep R1 false on every later correct eager launch. It reads the device too: a run killed on the A770 and
    relaunched with --device cpu is two devices, and the rerun's point is the kernel/device. The last *generating*
    launch must be done: a refused relaunch after a finished run did not undo the run, and the design says a refused
    launch is left out of the check.

    R3 reads the call shapes and the push evidence. Every pushed ladder chunk and every Gate 2 chunk must show the
    hook firing (F-1); every ladder chunk covers its planned rows and marks its planned companions; the two replicate
    stages must be attested one-row-per-call and 64-rows-per-call by receipts whose shapes come from the decode."""
    loads = record.get("loads", [])
    used = [e for e in loads if e.get("status") != "refused"]
    r1 = bool(used) and all((e.get("attn_implementation") == "eager" or
                             (e.get("load") or {}).get("attn_implementation") == "eager") and
                            _bf16(e.get("dtype") or (e.get("load") or {}).get("dtype")) for e in used) \
        and len({(e.get("model"), e.get("revision"), e.get("out_dir"),
                  (e.get("load") or {}).get("device")) for e in used}) == 1 \
        and used[-1].get("status") == "done"
    receipts = {}
    for entry in loads:
        for call in entry.get("calls", []):
            receipts[(call.get("stage"), call.get("call"))] = call
    problems = []
    for call in planned["calls"]:
        receipt = receipts.get((call["stage"], call["call"]))
        if receipt is None:
            problems.append(f"no receipt for {call['stage']}/{call['call']}")
            continue
        chunks = receipt.get("chunks", [])
        if call["stage"] == "gate2":
            if len(chunks) != 1 or chunks[0].get("rows") != len(call["row_ids"]):
                problems.append(f"Gate 2 call {call['call']} is not one chunk of {len(call['row_ids'])} rows")
            elif list(chunks[0].get("row_ids", [])) != list(call["row_ids"]):
                problems.append(f"Gate 2 call {call['call']} does not cover its planned row ids")
            elif not _push_evidence(chunks[0]):
                # The Gate 2 positive row is pushed; a chunk with no firing is a do-nothing call that looks normal.
                problems.append(f"Gate 2 call {call['call']} records no push-hook firing")
            continue
        if len(chunks) != len(call["chunks"]):
            problems.append(f"ladder call {call['call']} has {len(chunks)} chunks, not {len(call['chunks'])}")
            continue
        for number, (chunk, wanted) in enumerate(zip(chunks, call["chunks"])):
            scored = list(chunk.get("row_ids", []))
            companions = list(chunk.get("companions", []))
            if chunk.get("rows") != CHUNK:
                problems.append(f"ladder call {call['call']} chunk {number} has {chunk.get('rows')} rows, not 8")
            if scored != list(wanted["row_ids"]):
                problems.append(f"ladder call {call['call']} chunk {number} does not cover its planned rows")
            if len(scored) + len(companions) != chunk.get("rows"):
                problems.append(f"ladder call {call['call']} chunk {number} accounts for "
                                f"{len(scored)} scored + {len(companions)} companion rows, not {chunk.get('rows')}")
            if companions != list(wanted["companions"]):
                # The companions are marked duplicates of this chunk's scored rows (their row_id repeats a scored
                # row's), so the plan's own list is the exact accounting: a chunk that scored a companion instead of
                # marking it would not match, and neither would a padded chunk with the wrong rows.
                problems.append(f"ladder call {call['call']} chunk {number} does not mark its planned companions")
            if not _push_evidence(chunk):
                problems.append(f"ladder call {call['call']} chunk {number} records no push-hook firing")
    problems.extend(_replicate_problems(record, planned, receipts))
    reset = record.get("reset_check") or {}
    r4 = bool(reset.get("passed"))
    return {"R1": r1, "R3": not problems, "R4": r4, "problems": problems,
            "loads": len(loads), "receipts": len(receipts), "calls": len(planned["calls"])}


def _replicate_problems(record, planned, receipts):
    """F-4's attestation: every replicate call's receipt must show the shape the stage claims and its push evidence.

    The one-row stage's receipt must hold exactly one scored row and no companions, with the chunk's decoded row count
    equal to 1; the 64-row stage's must hold one chunk of exactly 64 decoded rows whose scored ids are the planned
    block's and whose companions are its marked duplicates, and whose scored plus companion ids account for its
    decoded rows. A stage that decoded 8 rows per call but labelled one would show `rows: 8` in the chunk, because
    the receipt's row count comes from the decode. Each receipt must also pass `_push_evidence` (round-3 M-4): the
    replicate rows are what 224.4 and the shape floor read, so a replicate call whose hook never fired changed a
    registered prediction silently.

    A registered plan must record the full `REPLICATE_ROWS` for both stages (Vesper's review item 3): the old
    `if n_one:` / `if n_block:` guards skipped the whole check when the count was absent or 0, so `--replicate-rows 0`
    or a truncated `load.json` still passed R3 and 224.1. A smaller count is a fixture's or a development plan's
    shape and is allowed only when every generating launch recorded `--dev-plan`."""
    problems = []
    loads = [entry for entry in record.get("loads", []) if entry.get("status") != "refused"]
    dev_plan = bool(loads) and all(entry.get("dev_plan") for entry in loads)
    if planned.get("registered") and not dev_plan:
        for key in ("replicate_rows", "replicate64_rows"):
            if record.get(key) != REPLICATE_ROWS:
                problems.append(f"{key} is {record.get(key)!r}, not the registered {REPLICATE_ROWS}")
    n_one = record.get("replicate_rows")
    if n_one:
        want = [spec["row_id"] for spec in replicate_plan(planned, n=n_one)["rows"]]
        got = {call: receipts[("replicate", call)] for call in range(len(want)) if ("replicate", call) in receipts}
        if len(got) != len(want):
            problems.append(f"the one-row replicate has receipts for {len(got)} of its {len(want)} rows")
        for index, spec_id in enumerate(want):
            receipt = got.get(index)
            if receipt is None:
                continue
            chunks = receipt.get("chunks", [])
            if (len(chunks) != 1 or chunks[0].get("rows") != 1 or list(chunks[0].get("row_ids", [])) != [spec_id]
                    or chunks[0].get("companions")):
                problems.append(f"replicate call {index} is not one row per call")
            elif not _push_evidence(chunks[0]):
                problems.append(f"replicate call {index} records no push-hook firing")
    n_block = record.get("replicate64_rows")
    if n_block:
        blocks = replicate_blocks(replicate64_specs(planned, n=n_block))
        got = {call: receipts[("replicate64", call)] for call in range(len(blocks))
               if ("replicate64", call) in receipts}
        if len(got) != len(blocks):
            problems.append(f"the 64-row replicate has receipts for {len(got)} of its {len(blocks)} blocks")
        for index, block in enumerate(blocks):
            receipt = got.get(index)
            if receipt is None:
                continue
            chunks = receipt.get("chunks", [])
            if len(chunks) != 1 or chunks[0].get("rows") != REPLICATE_BLOCK:
                problems.append(f"replicate64 call {index} is not one chunk of {REPLICATE_BLOCK} rows")
            elif (list(chunks[0].get("row_ids", [])) != list(block["row_ids"])
                  or list(chunks[0].get("companions", [])) != list(block["chunks"][0]["companions"])):
                problems.append(f"replicate64 call {index} does not cover its planned block")
            elif len(chunks[0].get("row_ids", [])) + len(chunks[0].get("companions", [])) != chunks[0].get("rows"):
                problems.append(f"replicate64 call {index} accounts for {len(chunks[0].get('row_ids', []))} scored "
                                f"+ {len(chunks[0].get('companions', []))} companion rows, not "
                                f"{chunks[0].get('rows')}")
            elif not _push_evidence(chunks[0]):
                problems.append(f"replicate64 call {index} records no push-hook firing")
    return problems


def check_record(path, planned=None):
    """Gates R1, R3 and R4 over every recorded launch, on the host."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    result = record_gates(record, planned or plan())
    result["ok"] = bool(result["R1"] and result["R3"] and result["R4"])
    return result


# --------------------------------------------------------------------------------------------- kernel prelaunch

def _kernel_evidence_problems(name, record, key, registered_ids):
    """The batch's evidence, checked before `part_check.kernel_check` is allowed to compare it.

    Alden's hold (council open-part224-p161-eager-2026-12-04 #8, 12-04 10:54 CT): `tools/part_check.py:kernel_check`
    keys each side's rows by prompt ID (`ref_rows = {int(e["prompt"]): e ...}`) and compares only the positions both
    token lists hold (`n = min(len(rt), len(ct))`). Row count is the wrapper's only check, so the comparison can
    certify what it never compared:

      * eight copies of one row collapse to a single prompt in the dict: one unique prompt is compared and the other
        seven registered prompts are never looked at (the wrapper's `len(...) == 8` sees eight rows and passes);
      * two empty token lists agree on all zero positions, so empty tokens and margins pass with nothing compared;
      * a NaN reference margin is `< min_margin` (`nan >= 0.5` is False), so a nonfinite margin is reported as a
        near-tie and passes instead of being read as the broken record it is.

    Alden's second hold (council open-part224-p161-eager-2026-12-04 #11, 12-05 01:11 CT): the length arithmetic
    cannot tell a decode that stopped from a row that was cut short. He gave both sides all eight prompt IDs,
    `new_tokens=8`, `eos_token_ids=[999]` and one token `[7]` with `finish: "cap"` on every row; the prelaunch
    PASSED, though such a row is neither an EOS nor a cap, and only its first position was compared. So the producer's
    own `finish` (`tools/kernel_reference.py:84-95` writes exactly `"cap"` or `"eos"`) must agree with the sequence:
    a `"cap"` row holds exactly `new_tokens` tokens, an `"eos"` row ends in one of the record's declared
    `eos_token_ids` and holds at most `new_tokens`, and any other or missing `finish` -- or an EOS row whose record
    declares no usable `eos_token_ids` -- is refused.

    So each batch-8 side must hold exactly one row for each registered prompt ID, with a nonempty token sequence of
    nonnegative integers no longer than the record's own `new_tokens` (an early EOS is shorter, never empty), a
    `finish` consistent with that sequence, and one finite margin per token, aligned. Early EOS and finite near-ties
    still pass: this checks the evidence's shape, not the comparison's verdict, which stays
    `part_check.kernel_check`'s."""
    problems = []
    rows = record.get("runs", {}).get(key)
    if not isinstance(rows, list):
        return [f"the {name}'s batch-{key} run is {type(rows).__name__}, not a list of rows"]
    new_tokens = record.get("new_tokens")
    if isinstance(new_tokens, bool) or not isinstance(new_tokens, int) or new_tokens <= 0:
        problems.append(f"the {name}'s new_tokens is {new_tokens!r}, so no token sequence can be checked against it")
        new_tokens = None
    eos_token_ids = record.get("eos_token_ids")
    declared_eos = eos_token_ids
    if not (isinstance(declared_eos, list) and declared_eos
            and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in declared_eos)):
        declared_eos = None            # an EOS row cannot be checked against it; reported only if one needs it
    eos_undeclared_reported = False
    seen = {}
    for index, row in enumerate(rows):
        where = f"the {name}'s batch-{key} row {index}"
        if not isinstance(row, dict):
            problems.append(f"{where} is {type(row).__name__}, not an object")
            continue
        prompt = row.get("prompt")
        if isinstance(prompt, bool) or not isinstance(prompt, int):
            problems.append(f"{where} names prompt {prompt!r}, not a registered prompt ID")
            continue
        seen[prompt] = seen.get(prompt, 0) + 1
        if prompt not in registered_ids:
            problems.append(f"{where} names prompt {prompt}, which is not one of the registered prompt IDs")
            continue
        tokens = row.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            problems.append(f"{where} (prompt {prompt}) has {tokens!r} tokens: an empty sequence is no evidence")
            continue
        if not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in tokens):
            problems.append(f"{where} (prompt {prompt}) has a token sequence that is not nonnegative integers: "
                            f"{tokens!r}")
            continue
        if new_tokens is not None and len(tokens) > new_tokens:
            problems.append(f"{where} (prompt {prompt}) holds {len(tokens)} tokens, more than the record's "
                            f"new_tokens={new_tokens}")
        # Alden's second hold: the length alone cannot say whether the decode stopped or was cut short, so the row's
        # own `finish` -- written by the producer -- must agree with the sequence it is attached to.
        finish = row.get("finish")
        if finish == "cap":
            if new_tokens is not None and len(tokens) != new_tokens:
                problems.append(f"{where} (prompt {prompt}) finishes 'cap' on a {len(tokens)}-token sequence, not the "
                                f"record's new_tokens={new_tokens}: a capped row decoded every position it was given")
        elif finish == "eos":
            if declared_eos is None:
                if not eos_undeclared_reported:
                    problems.append(f"the {name} record's eos_token_ids is {eos_token_ids!r}, so an EOS row's stop "
                                    f"token cannot be checked against a declared stop ID")
                    eos_undeclared_reported = True
            elif tokens[-1] not in declared_eos:
                problems.append(f"{where} (prompt {prompt}) finishes 'eos' on token {tokens[-1]}, which is not one of "
                                f"the {name} record's declared eos_token_ids {declared_eos}")
        else:
            problems.append(f"{where} (prompt {prompt}) has finish {finish!r}, not the 'cap' or 'eos' that "
                            f"tools/kernel_reference.py writes")
        margins = row.get("margins")
        if not isinstance(margins, list) or len(margins) != len(tokens):
            held = len(margins) if isinstance(margins, list) else repr(margins)
            problems.append(f"{where} (prompt {prompt}) holds {held} margins for {len(tokens)} tokens: the margins "
                            f"are not aligned to the token sequence")
            continue
        nonfinite = [pos for pos, margin in enumerate(margins)
                     if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not math.isfinite(margin)]
        if nonfinite:
            pos = nonfinite[0]
            problems.append(f"{where} (prompt {prompt}) has a nonfinite margin at position {pos} ({margins[pos]!r}): "
                            f"a nonfinite margin is a broken record, not a near-tie")
    for prompt in sorted(registered_ids):
        if prompt not in seen:
            problems.append(f"the {name}'s batch-{key} run has no row for registered prompt {prompt}")
    for prompt in sorted(seen):
        if seen[prompt] > 1:
            problems.append(f"the {name}'s batch-{key} run holds {seen[prompt]} rows for prompt {prompt}, "
                            f"not exactly one")
    return problems


def kernel_prelaunch(reference_path=KERNEL_REFERENCE, candidate_path=KERNEL_CANDIDATE,
                     min_margin=KERNEL_MIN_MARGIN, batch=CHUNK):
    """M1's prelaunch step: the batch-8 decode against the CPU float32 reference, before any launch.

    Bar (design, Controls): the reference is the CPU float32 record and holds exactly the registered eight prompts at
    batch 8; the candidate is the card's xpu bf16 eager record at the pinned revision and holds batch 8 of the same
    prompts, model, revision and new-token count (Vesper's review nit: `part_check.kernel_check` compares model,
    revision and prompt hash, so the CPU reference passed as both arguments, or an SDPA candidate, used to pass); and
    at batch 8 the candidate follows the reference at every position where the reference's top-two margin is at least
    `min_margin` (0.5, `tools/part_check.py`'s default). A divergence at a near-tie is noted and passes.

    Only batch 8 gates the step, as registered (round-3 M-2): the other batches the two records share (1 and 2 on the
    registered records) are compared and printed under `other_batches`, and a divergence there is a note, not a
    failure, because batch 1 is a distinct regime (design, Prior art) and the bar this step enforces is the shape the
    rerun runs at.

    The reference's `kind` cannot identify it: `tools/kernel_reference.py` writes `kind: "kernel-reference"` for every
    record made without a reference argument, and the card's Part 183 record is one of those. The registered reference
    is identified by being CPU float32 (`device: cpu`, a float32 `dtype`) and by its `questions` being the tool's
    registered eight (round-3 M-1); the prompt set's hash is compared by `kernel_check` itself.

    Alden's exact-code hold (2026-12-04): `part_check.kernel_check` keys rows by prompt ID and compares only the
    positions both token lists hold, so on its own it can certify a comparison it never made. Before delegating, the
    wrapper checks each batch-8 side's evidence (`_kernel_evidence_problems`): exactly one row for each registered
    prompt ID, a nonempty token sequence no longer than the record's `new_tokens` (an early EOS is shorter, not
    empty), a `finish` of `"cap"` on exactly `new_tokens` tokens or `"eos"` on at most `new_tokens` ending in a
    declared `eos_token_ids` stop (his second hold, #11), and one finite margin per token, aligned. A duplicate or
    missing prompt ID, empty or truncated evidence, an unknown or missing `finish`, an EOS row that does not end in a
    declared stop ID, and a nonfinite reference margin fail; a genuine early EOS and a finite near-tie still pass.

    The step runs no model: it checks records made by `tools/kernel_reference.py --batch-sizes 1,2,8`, one on CPU
    float32 and one on the card. A record without batch 8 fails with the command that makes it."""
    from tools import kernel_reference, part_check
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    candidate = json.loads(Path(candidate_path).read_text(encoding="utf-8"))
    problems = []
    if reference.get("kind") != "kernel-reference":
        problems.append(f"the reference record's kind is {reference.get('kind')!r}, not 'kernel-reference'")
    ref_dtype = str(reference.get("dtype") or reference.get("dtype_requested") or "")
    if str(reference.get("device")) != "cpu" or "float32" not in ref_dtype:
        problems.append(f"the reference is {reference.get('device')!r} {ref_dtype!r}, not the CPU float32 record")
    if list(reference.get("questions") or []) != list(kernel_reference.QUESTIONS):
        problems.append("the reference's questions are not the registered eight prompts "
                        f"({len(reference.get('questions') or [])} questions, not {len(kernel_reference.QUESTIONS)})")
    # The candidate is the card's record the rerun's kernel claim stands on (Vesper's review nit): the CPU reference
    # passed as both arguments, or an SDPA/CPU candidate, must not pass a check whose whole point is the eager bf16
    # card decode. `part_check.kernel_check` compares model, revision and prompt hash but not device, dtype or kernel.
    cand_device = str(candidate.get("device") or "")
    cand_dtype = str(candidate.get("dtype") or candidate.get("dtype_requested") or "")
    cand_kernel = candidate.get("attn_implementation") or (candidate.get("load") or {}).get("attn_implementation")
    pinned_revision = run155._common().REVISION
    if cand_device != "xpu":
        problems.append(f"the candidate is {cand_device or None!r}, not an xpu card record")
    if "bfloat16" not in cand_dtype:
        problems.append(f"the candidate is {cand_dtype or None!r}, not bf16")
    if cand_kernel != "eager":
        problems.append(f"the candidate's attention implementation is {cand_kernel!r}, not 'eager'")
    if candidate.get("revision") != pinned_revision:
        problems.append(f"the candidate's revision is {candidate.get('revision')!r}, not the pinned "
                        f"{pinned_revision}")
    for name, record in (("reference", reference), ("candidate", candidate)):
        runs = record.get("runs", {})
        if str(int(batch)) not in runs:
            problems.append(f"the {name} record {record.get('kind')!r} has no batch {batch}: make it with "
                            f"tools/kernel_reference.py --batch-sizes 1,2,{batch}")
        else:
            # Alden's hold: `part_check.kernel_check` keys rows by prompt ID and compares only shared positions, so
            # the evidence itself is checked here; see `_kernel_evidence_problems`.
            problems.extend(_kernel_evidence_problems(name, record, str(int(batch)),
                                                      set(range(len(kernel_reference.QUESTIONS)))))
    if problems:
        return {"passed": False, "batch": int(batch), "problems": problems, "notes": [],
                "reference": str(reference_path), "candidate": str(candidate_path), "min_margin": min_margin}

    def batch_view(record, key):
        view = {name: value for name, value in record.items() if name != "runs"}
        view["runs"] = {key: record["runs"][key]}
        return view

    report = part_check.kernel_check(batch_view(reference, str(int(batch))),
                                     batch_view(candidate, str(int(batch))), min_margin)
    notes = [message for status, message in report.rows if status == "ok" and "near-tie" in message]
    # Batches 1 and 2 are printed beside the registered batch and do not gate: the bar is batch 8 only.
    other_batches = {}
    for other in sorted((b for b in reference.get("runs", {}) if b in candidate.get("runs", {})
                         and b != str(int(batch))), key=int):
        other_report = part_check.kernel_check(batch_view(reference, other), batch_view(candidate, other), min_margin)
        other_batches[other] = {"passed": not other_report.failed, "problems": list(other_report.failed)}
    return {"passed": not report.failed, "batch": int(batch), "problems": list(report.failed), "notes": notes,
            "compared": [str(int(batch))], "other_batches": other_batches,
            "reference": str(reference_path), "candidate": str(candidate_path), "min_margin": min_margin}


# --------------------------------------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--plan", default=str(REGISTERED_PLAN))
    parser.add_argument("--part160", default=str(ROOT / "results/part160"))
    parser.add_argument("--medians", default=str(ROOT / "results/part112/medians.json"))
    parser.add_argument("--out", default=str(ROOT / "results/part224/answers.jsonl"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replicate-rows", type=int, default=REPLICATE_ROWS)
    parser.add_argument("--dev-plan", action="store_true",
                        help="run a plan whose bytes are not the registered plan (a fixture or a development plan); "
                             "the registered launch never passes it")
    parser.add_argument("--check-record")
    parser.add_argument("--kernel-check", action="store_true",
                        help="M1's prelaunch: check the batch-8 card record against the CPU float32 reference")
    parser.add_argument("--kernel-reference", default=str(KERNEL_REFERENCE))
    parser.add_argument("--kernel-candidate", default=str(KERNEL_CANDIDATE))
    parser.add_argument("--min-margin", type=float, default=KERNEL_MIN_MARGIN)
    args = parser.parse_args(argv)
    if args.batch_size != 64:
        parser.error("registered batch size is 64")
    if args.kernel_check:
        try:
            result = kernel_prelaunch(args.kernel_reference, args.kernel_candidate, args.min_margin)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"run224: bad kernel record: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return 0 if result["passed"] else 3
    if args.check_record:
        result = check_record(args.check_record)
        print(json.dumps(result, ensure_ascii=True))
        return 0 if result["ok"] else 3
    result = run(args)
    print(json.dumps(result, ensure_ascii=True), flush=True)
    return 0 if isinstance(result, dict) and result.get("status") == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
