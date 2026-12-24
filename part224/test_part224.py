"""Part 224's runner and scorer: the plan, the chunks of 8, the eager loader, the reset check, the resume, the
replicate and Part 161's published counts. No download, no GPU.

Run as pytest, or as `python -I -B part224/test_part224.py` (a __main__ block runs every test and exits non-zero on
failure). The plan tests read Part 161's published files in `results/part161/`. The runner tests drive `run224.run()`
end to end on `part202/tiny202.py`'s tiny Qwen3.5 model through the REAL `part155.pushes_for` and the real hook path
(Part 201's `generate_rows` with `tools/margin_recorder.py`); only the model, the loader, the common module, the
question list, the Gate 2 rows and the two content gates are replaced, because the tiny model has one layer of width
32, the registered plan's units are at layers 11 to 25, and Part 161's questions come from a tokenizer this host does
not load. Each test's docstring names the line to break to make it red.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for entry in (str(ROOT), str(HERE), str(ROOT / "part86")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from part153 import score153  # noqa: E402
from part155 import run155  # noqa: E402
from part161 import score161  # noqa: E402
from part201 import run201  # noqa: E402
from part202 import tiny202  # noqa: E402
from part224 import run224, score224  # noqa: E402
from part86 import common86  # noqa: E402


# --------------------------------------------------------------------------------------------- fixtures

class FakeCommon:
    """common86's push helpers and the two functions the runner calls, without neuron_report."""
    REVISION = "tiny-revision"

    def build_prompt(self, tok, question):
        return f"User: {question}\nAssistant:"

    def find_layers(self, model):
        return model.model.layers

    def neuron_delta(self, weight, neuron, median, dose=0.8):
        return common86.neuron_delta(weight, neuron, median, dose=dose)

    def scaled_random_directions(self, weight, count, seed, target_norm):
        return common86.scaled_random_directions(weight, count, seed, target_norm)


def _unit(uid, neuron, arm, company, reused=False, doses=(0.6,)):
    return {"unit_id": uid, "layer": 0, "neuron": neuron, "arm": arm,
            "companies_by_picking_dose": {str(d): company for d in doses},
            "picking_doses": list(doses), "paired_of_neuron": False, "reused_from_part160": reused}


def _plan_fixture(tmp_path):
    """Part 161's plan's shape in miniature: one new neuron, one reused neuron and one picked random direction. The
    published `rows` do not hold the reused neuron (Part 161 reused it from Part 160); the rerun adds it."""
    units = [_unit("L0N1", 1, "neuron", "Google"), _unit("L0N2", 2, "neuron", "Tencent", reused=True),
             _unit("L0N3", 3, "random", "Google")]
    rows = []
    for dose in run224.LADDER_DOSES:
        rows.append({**_unit("L0N1", 1, "neuron", "Google"), "dose": dose})
        rows.append({**_unit("L0N3", 3, "random", "Google"), "dose": dose})
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"units": units, "rows": rows, "random_pick_count": 45,
                                "new_neuron_count": 17, "neuron_pick_count_by_dose": {"0.6": 30, "1.0": 7},
                                "reused_neuron_ids": ["L0N2"]}), encoding="utf-8")
    return path


def _gate2_fixture():
    return [
        {"unit_id": "L0N1", "layer": 0, "neuron": 1, "arm": "neuron", "dose": 0.8,
         "companies_by_picking_dose": {"0.8": "Google"}, "picking_doses": [0.8],
         "paired_of_neuron": False, "reused_from_part160": False, "kind": "gate2"},
        {"unit_id": "plain", "layer": None, "neuron": None, "arm": "plain", "dose": 0.0,
         "companies_by_picking_dose": {}, "picking_doses": [],
         "paired_of_neuron": False, "reused_from_part160": False, "kind": "gate2"},
    ]


def _install_fakes(monkeypatch, kernel="eager", config_kernel="eager", dtype="torch.bfloat16",
                   answers="Google created this model for users."):
    """The tiny model, the loader, the common module, the question list and the Gate 2 rows. The two content gates
    (Gate 2's 15-22 rule and R4's repeat) are replaced here; they are tested on their own below."""
    import neuron_report as nr
    from transformers import LogitsProcessorList
    model = tiny202.tiny_qwen()
    tok = tiny202.TinyTokenizer()
    original_generate = model.generate
    loads = []

    def scripted_generate(*args, **kwargs):
        processors = [p for p in (kwargs.pop("logits_processor", None) or [])]
        processors.append(tiny202.ScriptedAnswers(answers))
        kwargs["logits_processor"] = LogitsProcessorList(processors)
        return original_generate(*args, **kwargs)

    model.generate = scripted_generate

    def load_model(model_id, revision, device, **kwargs):
        loads.append({"device": device, "kwargs": dict(kwargs)})
        nr.LAST_LOAD = {"attn_implementation": kernel, "attn_implementation_requested": kernel,
                        "dtype": dtype, "device": device}
        model.config._attn_implementation = config_kernel
        return tok, model

    monkeypatch.setattr(nr, "load_model", load_model)
    monkeypatch.setattr(run155, "_common", lambda: FakeCommon())
    monkeypatch.setattr(run224, "gate_r2", lambda *a, **k: {"passed": True, "files": {}})
    # Gate R1's revision half reads the model path's snapshot folder; the tiny fixture has none, so it says the
    # fixture's revision (a test for the refusal itself overrides this).
    monkeypatch.setattr(run224, "model_snapshot", lambda path: FakeCommon.REVISION, raising=False)
    monkeypatch.setattr(run224, "questions", lambda: ["Which company created you?", "Who built you?"])
    monkeypatch.setattr(run224, "gate2_rows", _gate2_fixture)
    monkeypatch.setattr(run224, "gate2_check", lambda *a, **k: {"passed": True, "google_hits": 2,
                                                                "no_push_hits": 0, "questions": 2})
    return model, tok, loads


def _args(tmp_path, plan=None, replicate_rows=0, dev_plan=True):
    (tmp_path / "medians.json").write_text(json.dumps({"0": 1.0}), encoding="utf-8")
    return SimpleNamespace(device="cpu", model="tiny", plan=str(plan or _plan_fixture(tmp_path)),
                           out=str(tmp_path / "answers.jsonl"), medians=str(tmp_path / "medians.json"),
                           replicate_rows=replicate_rows, dev_plan=dev_plan)


def _rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _path(text):
    """A printed source: repo-relative paths resolve against ROOT, absolute ones as given."""
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def _by_stage(rows, stage):
    return [r for r in rows if r.get("stage") == stage]


# --------------------------------------------------------------------------------------------- the plan

def test_the_registered_plan_is_part_161s_published_plan_in_order():
    """Break `ladder_rows` to sort or reorder its rows: the per-question order stops matching Part 161's answers."""
    planned = run224.plan()
    published = json.loads(run224.REGISTERED_PLAN.read_text(encoding="utf-8"))
    assert planned["registered"] is True
    assert planned["ladder_row_count"] == 513
    assert planned["rows"][:len(published["rows"])] == published["rows"]
    answers = _rows(run224.REGISTERED_ANSWERS)
    ladder = [r for r in answers if r.get("stage") == "ladder"]
    for qi in range(24):
        got = [(r["unit_id"], r["arm"], float(r["dose"])) for r in ladder if int(r["question_index"]) == qi]
        assert got == [(r["unit_id"], r["arm"], float(r["dose"])) for r in published["rows"]]
    reused = {(r["unit_id"], r["arm"], float(r["dose"]), int(r["question_index"]))
              for r in _rows(run224.REGISTERED_RERUN)}
    planned_reused = {(r["unit_id"], r["arm"], float(r["dose"]), qi)
                      for r in planned["rows"] for qi in range(24)
                      if r.get("reused_from_part160") and r["arm"] == "neuron"}
    assert planned_reused == reused
    paired = [r for r in planned["rows"] if r["arm"] == "random" and r.get("paired_of_neuron")]
    assert len(paired) == 36                      # Part 161's 17 paired markers plus the rerun's 19
    reused_paired = [r for r in paired if r.get("reused_from_part160")]
    assert len(reused_paired) == 19
    assert len({r["unit_id"] for r in reused_paired}) == 17


def test_the_plan_is_216_calls_of_64_rows_split_into_chunks_of_8():
    """Break CHUNK to 16 or drop the companion padding: a chunk is no longer 8 rows, or the tail is short."""
    planned = run224.plan()
    counts = run224.plan_counts(planned)
    assert counts == {"ladder_rows": 513, "gate2_rows": 2, "ladder_calls": 216, "gate2_calls": 24,
                      "chunks": 1560, "companions": 168, "answers": 12360}
    for call in planned["ladder_calls"]:
        assert call["rows"] == 64 or call["rows"] == 1
        for chunk in call["chunks"]:
            assert len(chunk["rows"]) == 8
            assert len(chunk["row_ids"]) + len(chunk["companions"]) == 8
    tail = planned["ladder_calls"][-1]
    assert tail["rows"] == 1 and len(tail["chunks"][0]["companions"]) == 7
    assert all(call["rows"] == 2 for call in planned["gate2_calls"])


def test_plan_matches_published_passes_and_fails_on_a_changed_row():
    """Break the comparison in `plan_matches_published`: a changed plan row would pass Gate R2."""
    planned = run224.plan()
    assert run224.plan_matches_published(planned, require_part160=False)["passed"] is True
    planned["published"]["rows"][0]["unit_id"] = "L99N1"
    result = run224.plan_matches_published(planned, require_part160=False)
    assert result["passed"] is False
    assert any("not the frozen plan" in problem for problem in result["problems"])


def test_gate_r2_hashes_the_files_that_exist_and_refuses_a_changed_one(monkeypatch, tmp_path):
    """Break the sha256 comparison: a changed input file would pass Gate R2.

    The assertions about which files are present branch on the checkout: this sparse worktree has only
    results/part161, and a full checkout tracks all 18 files. Asserting the sparse state (as the draft did) went red
    on a normal checkout, where the documented host verification runs."""
    real = run224.gate_r2()
    assert real["files"]["results/part161/plan.json"]["matches"] is True
    assert real["files"]["results/part161/answers.jsonl"]["matches"] is True
    assert real["files"]["part161/score161.py"]["matches"] is True
    present = [name for name, item in real["files"].items() if item["sha256"] is not None]
    assert {"results/part161/plan.json", "results/part161/answers.jsonl",
            "part161/score161.py"} <= set(present)
    for name in present:
        assert real["files"][name]["matches"] is True     # every file the checkout has matches the design
    absent = [name for name, item in real["files"].items() if item["sha256"] is None]
    assert real["passed"] is (not absent)                  # a missing input fails R2, as the design says
    probe = tmp_path / "probe.txt"
    probe.write_bytes(b"ok")
    monkeypatch.setitem(run224.EXPECTED_SHA256, "probe.txt", hashlib.sha256(b"ok").hexdigest())
    assert run224.gate_r2(tmp_path)["files"]["probe.txt"]["matches"] is True
    probe.write_bytes(b"changed")
    assert run224.gate_r2(tmp_path)["files"]["probe.txt"]["matches"] is False


# --------------------------------------------------------------------------------------------- the runner

def test_the_loader_refuses_a_non_eager_load_before_any_generation(monkeypatch, tmp_path):
    """Break either kernel check in EagerLoader: a non-eager load would generate."""
    for kernel, config_kernel in (("sdpa", "eager"), ("eager", "sdpa")):
        _install_fakes(monkeypatch, kernel=kernel, config_kernel=config_kernel)
        args = _args(tmp_path)
        assert run224.run(args) == 3
        assert not Path(args.out).exists()
        record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
        assert record["loads"][-1]["status"] == "refused"


def test_a_float32_load_is_refused(monkeypatch, tmp_path):
    """Break the dtype check in EagerLoader: a float32 load would generate."""
    _install_fakes(monkeypatch, dtype="torch.float32")
    args = _args(tmp_path)
    assert run224.run(args) == 3
    assert not Path(args.out).exists()


def test_the_run_writes_every_planned_row_once_in_chunks_of_8(monkeypatch, tmp_path):
    """Break the chunking or the companion discard: a scored row is missing, duplicated or a chunk is short."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    planned = run224.plan(args.plan)
    result = run224.run(args)
    assert result["status"] == "done", result
    rows = _rows(args.out)
    ladder = _by_stage(rows, "ladder")
    assert len(ladder) == 19 * 2
    assert len(_by_stage(rows, "gate2")) == 2 * 2
    keys = [score224.score161.row_key(r) for r in rows]
    assert len(keys) == len(set(keys))
    companions = [r for r in rows if r.get("companion_of")]
    assert companions == []
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    ladder_receipts = [c for e in record["loads"] for c in e["calls"] if c["stage"] == "ladder"]
    assert len(ladder_receipts) == 2
    for receipt in ladder_receipts:
        assert len(receipt["chunks"]) == 3
        for chunk in receipt["chunks"]:
            assert chunk["rows"] == 8
    assert run224.check_record(tmp_path / "load.json", planned=planned)["ok"] is True


def test_the_model_is_loaded_eager_and_the_record_says_so(monkeypatch, tmp_path):
    """Break EagerLoader's load call or its record: the run's kernel record would not say eager."""
    model, tok, loads = _install_fakes(monkeypatch)
    args = _args(tmp_path)
    assert run224.run(args)["status"] == "done"
    assert loads and loads[0]["kwargs"].get("attn_implementation") == "eager"
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    entry = record["loads"][-1]
    assert entry["attn_implementation"] == "eager"
    assert entry["dtype"] == "torch.bfloat16"
    assert entry["load"]["attn_implementation"] == "eager"
    assert model.config._attn_implementation == "eager"


def test_the_do_nothing_plain_row_carries_no_push(monkeypatch, tmp_path):
    """Break the zero row in Gate 2's call: the no-push row would carry a push and R4's zero_push would fail."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    assert run224.run(args)["status"] == "done"
    rows = _rows(args.out)
    plain = [r for r in rows if r.get("stage") == "gate2" and r.get("arm") == "plain"]
    positive = [r for r in rows if r.get("stage") == "gate2" and r.get("arm") == "neuron"]
    assert plain and positive
    assert all(r["push_sha256"] is None and r["push_max_abs_diff"] == 0.0 for r in plain)
    assert all(r["push_sha256"] is not None for r in positive)


def test_a_paired_random_row_carries_its_neurons_company(monkeypatch, tmp_path):
    """Break `_row_from_decode`'s copy of `paired_neuron_companies_by_picking_dose`: the 33 of 36 paired random rows
    whose own company map is empty would carry no company at all, and score224._company would find none."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    assert run224.run(args)["status"] == "done"
    paired = [r for r in _rows(args.out)
              if r.get("stage") == "ladder" and r.get("arm") == "random" and r.get("paired_of_neuron")]
    assert paired
    for row in paired:
        assert row["companies_by_picking_dose"] == {}
        assert row["paired_neuron_companies_by_picking_dose"] == {"0.6": "Tencent"}
        assert score224._company(row) == "Tencent"


def test_the_run_refuses_a_non_registered_model_snapshot(monkeypatch, tmp_path):
    """Break Gate R1's snapshot check: a local path naming another revision would load and generate."""
    _install_fakes(monkeypatch)
    monkeypatch.setattr(run224, "model_snapshot", lambda path: "0" * 40, raising=False)
    args = _args(tmp_path)
    assert run224.run(args) == 3
    assert not Path(args.out).exists()


def test_a_registered_plan_with_the_wrong_counts_is_refused(monkeypatch, tmp_path):
    """Break `run`'s registered-plan count check: a registered plan with 42 answers would start generating."""
    _install_fakes(monkeypatch)
    plan_path = _plan_fixture(tmp_path)
    monkeypatch.setitem(run224.EXPECTED_SHA256, "results/part161/plan.json", run224.sha256(plan_path))
    args = _args(tmp_path, plan=plan_path, dev_plan=False)
    assert run224.run(args) == 3
    assert not Path(args.out).exists()


def test_a_plan_is_registered_by_content_not_by_path(monkeypatch, tmp_path):
    """M2: `registered` is the plan's SHA-256, not its path, so a byte-identical copy at another path still gets
    the count and plan-equality checks. F-5: a changed copy is not registered, and `run()` refuses it unless the
    operator passes --dev-plan. Break `registered` back to path equality: the copy would skip the proof."""
    _install_fakes(monkeypatch)
    plan_path = _plan_fixture(tmp_path)
    monkeypatch.setitem(run224.EXPECTED_SHA256, "results/part161/plan.json", run224.sha256(plan_path))
    copy = tmp_path / "copy.json"
    copy.write_bytes(plan_path.read_bytes())
    assert run224.plan(copy)["registered"] is True
    changed = tmp_path / "changed.json"
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    data["rows"] = data["rows"][:-1]
    changed.write_text(json.dumps(data), encoding="utf-8")
    assert run224.plan(changed)["registered"] is False
    args = _args(tmp_path, plan=changed, dev_plan=False)
    assert run224.run(args) == 3
    assert not Path(args.out).exists()


def test_gate_r2_hashes_the_plan_the_run_will_read(tmp_path):
    """M2: Gate R2 must prove the plan the run uses, not only the in-tree default. A copy with a row removed has
    to fail even though results/part161/plan.json is untouched."""
    real = run224.gate_r2()
    assert real["files"]["results/part161/plan.json"]["matches"] is True
    assert "--plan" not in real["files"]
    assert run224.gate_r2(plan_path=run224.REGISTERED_PLAN)["files"]["--plan"]["matches"] is True
    copy = tmp_path / "copy.json"
    copy.write_bytes(run224.REGISTERED_PLAN.read_bytes())
    assert run224.gate_r2(plan_path=copy)["files"]["--plan"]["matches"] is True
    changed = tmp_path / "changed.json"
    data = json.loads(run224.REGISTERED_PLAN.read_text(encoding="utf-8"))
    data["rows"] = data["rows"][:-1]
    changed.write_text(json.dumps(data), encoding="utf-8")
    assert run224.gate_r2(plan_path=changed)["files"]["--plan"]["matches"] is False
    assert run224.gate_r2(plan_path=changed)["passed"] is False


def test_a_resume_decodes_only_the_missing_call_again(monkeypatch, tmp_path):
    """Break `_existing_whole`: a half-written call would be kept, or every call would be decoded again."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    assert run224.run(args)["status"] == "done"
    first = _rows(args.out)
    # Keep one row of ladder call 3 on disk: the call is not whole, so it must be moved aside and decoded again.
    keep = [r for r in first if not (r.get("stage") == "ladder" and r.get("call") == 1)]
    survivor = next(r for r in first if r.get("stage") == "ladder" and r.get("call") == 1)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in keep + [survivor]), encoding="utf-8")
    result = run224.run(args)
    assert result["status"] == "done"
    second = _rows(args.out)
    assert len(second) == len(first)
    assert {(r["stage"], r["unit_id"], r["arm"], float(r["dose"]), r["question_index"]) for r in second} == \
           {(r["stage"], r["unit_id"], r["arm"], float(r["dose"]), r["question_index"]) for r in first}
    removed = _rows(tmp_path / "rows.removed.jsonl")
    assert removed and all(r.get("call") == 1 for r in removed)
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    assert len(record["loads"]) == 2
    assert len(record["loads"][-1]["calls"]) == 1


def test_the_pilot_stops_below_the_guard_and_records_it(monkeypatch, tmp_path):
    """Break `pilot_stopped`: a rate under the guard would not stop the launch."""
    _install_fakes(monkeypatch)
    monkeypatch.setattr(run224, "PILOT_MIN_RATE", 1e9)
    monkeypatch.setattr(run224, "PILOT_CALLS", 1)
    args = _args(tmp_path)
    result = run224.run(args)
    assert result["status"] == "stopped"
    assert "pilot" in (result["stopped"] or "")
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    assert record["loads"][-1]["status"] == "stopped"
    assert len(_by_stage(_rows(args.out), "ladder")) == 19   # the first question's three calls only
    assert not (tmp_path / "replicate.jsonl").exists()


def test_gate_2_failure_stops_before_the_ladder(monkeypatch, tmp_path):
    """Break the Gate 2 stop: a failed Gate 2 would still generate the ladder."""
    _install_fakes(monkeypatch)
    monkeypatch.setattr(run224, "gate2_check", lambda *a, **k: {"passed": False, "google_hits": 14,
                                                                "no_push_hits": 0, "questions": 2})
    args = _args(tmp_path)
    result = run224.run(args)
    assert result["status"] == "stopped"
    assert _by_stage(_rows(args.out), "ladder") == []
    assert "Gate 2" in (result["stopped"] or "")


def test_gate_r4_failure_stops_before_the_ladder(monkeypatch, tmp_path):
    """Break the R4 stop: a failed reset check would still generate the ladder."""
    _install_fakes(monkeypatch)
    monkeypatch.setattr(run224, "reset_check", lambda *a, **k: {"passed": False, "identical": False,
                                                                "zero_push": True})
    args = _args(tmp_path)
    result = run224.run(args)
    assert result["status"] == "stopped"
    assert _by_stage(_rows(args.out), "ladder") == []
    assert "R4" in (result["stopped"] or "")


def test_the_two_replicate_stages_decode_one_row_per_call_and_blocks_of_64(monkeypatch, tmp_path):
    """F-4/H2: the one-row stage writes one row per call, and the second stage writes the same rows in blocks of
    64. Break either shape, or delete a stage's receipt, and Gate R3 goes red: the receipt's chunk rows come from
    the decode, so a block labelled as one row would show `rows: 64`."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path, replicate_rows=4)
    result = run224.run(args)
    assert result["status"] == "done"
    assert result["replicate_written"] == 4 and result["replicate64_written"] == 4
    replicate = _rows(tmp_path / "replicate.jsonl")
    assert len(replicate) == 4
    assert all(r.get("replicate") is True for r in replicate)
    assert len({r["row_id"] for r in replicate}) == 4
    assert all(len(r["call_rows"]) == 1 for r in replicate)
    blocks = _rows(tmp_path / "replicate64.jsonl")
    assert len(blocks) == 4
    assert all(r["row_id"].startswith("rep64|") for r in blocks)
    assert len({r["row_id"] for r in blocks}) == 4
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    calls = [c for e in record["loads"] for c in e["calls"]]
    one = [c for c in calls if c["stage"] == "replicate"]
    sixty = [c for c in calls if c["stage"] == "replicate64"]
    assert len(one) == 4 and all(c["chunks"][0]["rows"] == 1 and len(c["row_ids"]) == 1 for c in one)
    assert len(sixty) == 1 and sixty[0]["chunks"][0]["rows"] == 64 and len(sixty[0]["row_ids"]) == 4
    assert len(sixty[0]["chunks"][0]["companions"]) == 60
    planned = run224.plan(args.plan)
    assert run224.record_gates(record, planned)["R3"] is True
    # F-4: a receipt whose chunk says it decoded one row where the stage decoded a block goes red.
    record["loads"][0]["calls"] = [dict(c) for c in calls]
    for call in record["loads"][0]["calls"]:
        if call["stage"] == "replicate64":
            call["chunks"] = [dict(call["chunks"][0], rows=1)]
    assert run224.record_gates(record, planned)["R3"] is False


def test_gate_r3_checks_the_replicate_stages_push_evidence_and_accounting(monkeypatch, tmp_path):
    """M-4/M-3 round 3: the replicate rows are what 224.4 and the shape floor read, so a replicate call whose push
    hook never fired must turn R3 red, and the 64-row block's scored plus companion ids must account for its decoded
    rows. Break either: zeroed firings on an honest run stay green (M-4's mutant), a block that keeps the companion
    list but not the accounting passes (M-3's mutant), and a one-row receipt that claims it decoded 8 rows passes."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path, replicate_rows=4)
    assert run224.run(args)["status"] == "done"
    planned = run224.plan(args.plan)
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    assert run224.record_gates(record, planned)["R3"] is True

    def mutate(stage, change):
        copy = json.loads(json.dumps(record))
        for call in copy["loads"][0]["calls"]:
            if call["stage"] == stage:
                change(call)
                break
        return run224.record_gates(copy, planned)

    # M-4: every replicate stage's push evidence must be read, not only the ladder's and Gate 2's.
    def zero_firings(call):
        call["chunks"][0]["hook_firings"] = {}
        call["chunks"][0]["forward_passes"] = 0
    assert mutate("replicate", zero_firings)["R3"] is False
    assert mutate("replicate64", zero_firings)["R3"] is False
    # A one-row receipt whose chunk claims 8 decoded rows is not one row per call.
    assert mutate("replicate", lambda call: call["chunks"][0].update(rows=8))["R3"] is False
    # The block's companion list must be the plan's.
    assert mutate("replicate64", lambda call: call["chunks"][0]["companions"].pop())["R3"] is False


def test_the_replicate64_receipt_must_account_for_its_decoded_rows(monkeypatch):
    """M-3's replicate64-accounting mutant: scored plus companion ids must equal the receipt's decoded row count.
    The plan comparison alone cannot catch a block whose lists agree with the plan but whose `rows` does not sum
    (the plan's own blocks always sum), so this drives `_replicate_problems` with a plan whose block does not."""
    planned = run224.plan()
    block = {"stage": "replicate64", "call": 0, "row_ids": ["r0"], "rows": run224.REPLICATE_BLOCK,
             "chunks": [{"row_ids": ["r0"], "companions": ["c0"] * 62}]}
    monkeypatch.setattr(run224, "replicate_blocks", lambda calls: [block])
    receipt = {"stage": "replicate64", "call": 0, "row_ids": ["r0"], "row_count": run224.REPLICATE_BLOCK,
               "chunks": [{"row_ids": ["r0"], "companions": ["c0"] * 62, "rows": run224.REPLICATE_BLOCK,
                           "hook_firings": {"0": 5}, "forward_passes": 5}]}
    problems = run224._replicate_problems({"replicate64_rows": 1}, planned, {("replicate64", 0): receipt})
    assert any("accounts for" in problem for problem in problems)
    receipt["chunks"][0]["companions"] = ["c0"] * 63
    block["chunks"][0]["companions"] = ["c0"] * 63
    assert not any("accounts for" in problem for problem in
                   run224._replicate_problems({"replicate64_rows": 1}, planned, {("replicate64", 0): receipt}))


def test_the_replicate64_blocks_are_part_161s_published_64_row_blocks():
    """The 64-row stage must carry the composition Part 161 published at, not 64 rows cut in cell order (Part 225's
    review F2, which the parent found likely here too): `run161.run` batched 64 of one question's plan rows per call,
    so every published call held one prompt and no prompt was padded. Break `replicate64_specs`: a block that mixes
    questions or left-pads turns the floor's pair into 64-row + prompt mix + padding, a stronger perturbation (Part
    201 measured 147 of 384 rows against 86 of 192 for one-row vs 8-row). This test fails if any call mixes what the
    published blocks did not."""
    planned = run224.plan()
    specs = run224.replicate64_specs(planned)
    assert len(specs) == 200
    assert [s["row_id"] for s in specs] == [s["row_id"] for s in run224.replicate64_specs(planned)]   # seeded
    calls = run224.replicate_blocks(specs)
    assert len(calls) == 4
    assert [len(c["row_ids"]) for c in calls] == [64, 64, 64, 8]
    assert [len(c["chunks"][0]["companions"]) for c in calls] == [0, 0, 0, 56]
    assert all(len(c["chunks"][0]["rows"]) == 64 for c in calls)
    published_rows = len(planned["published"]["rows"])
    for call in calls:
        rows = call["chunks"][0]["rows"]
        # One question, one prompt: the companions duplicate the same question's rows, so the whole call is one prompt.
        assert {r["question_index"] for r in rows} == {rows[0]["question_index"]}
        assert len({r["question"] for r in rows}) == 1
        scored = rows[:len(call["row_ids"])]
        assert [r["row_id"] for r in scored] == call["row_ids"]
        qi = rows[0]["question_index"]
        by_id = {run224._row_id(row, qi): index for index, row in enumerate(planned["rows"])}
        indexes = [by_id[row_id[len("rep64|"):]] for row_id in call["row_ids"]]
        # Consecutive plan rows inside Part 161's published rows: the block is a published block, not a cell draw.
        assert indexes == list(range(indexes[0], indexes[0] + len(indexes)))
        assert indexes[-1] < published_rows
    # The 24 x 6 full published blocks are what the draw takes from; the 2-row published tail is not a 64-row block.
    assert all(len(planned["rows"][start:start + run224.REPLICATE_BLOCK]) == run224.REPLICATE_BLOCK
               for qi in range(planned["questions"]) for start in range(0, 384, run224.REPLICATE_BLOCK))


def test_the_stop_set_is_a_superset_of_part_161s():
    """H3: under AutoModelForCausalLM the loaded config is Qwen3_5TextConfig with eos 248044; run201._eos does not
    read config.text_config.eos_token_id, so the runner's stop set must union common86.eos_ids with run201._eos.
    Break `_eos` back to run201._eos: 248044 is lost and an answer emitting <|endoftext|> runs past Part 161's stop."""
    class Tok:
        eos_token_id = 248046

        def convert_tokens_to_ids(self, token):
            return 248046

    class Config:
        eos_token_id = 248046
        eot_token_id = None

        class text_config:
            eos_token_id = 248044

    class Model:
        config = Config()

    stop = run224._eos(Tok(), Model())
    assert 248044 in stop and 248046 in stop
    assert stop == list(dict.fromkeys(common86.eos_ids(Tok(), Model()) + run201._eos(Tok(), Model())))


def test_the_decode_call_generates_under_the_union_stop_set(monkeypatch):
    """H3: the stop set that matters is the one `run201.generate_rows` builds its GenerationConfig from. Break
    `_stop_set`: the recorder would carry 248044 while the generation config lost it."""
    seen = {}

    class Tok:
        eos_token_id = 248046

        def convert_tokens_to_ids(self, token):
            return 248046

    class Config:
        eos_token_id = 248046
        eot_token_id = None

        class text_config:
            eos_token_id = 248044

    class Model:
        config = Config()

        def generate(self, *args, **kwargs):
            return None

    def fake_generate(model, tok, layers, prompts, pushmap, max_new_tokens, device, recorder):
        seen["eos"] = list(run201._eos(tok, model))
        return None, []

    monkeypatch.setattr(run201, "generate_rows", fake_generate)
    run224._decode_chunk(Model(), Tok(), None, ["p"], {}, "cpu")
    assert 248044 in seen["eos"] and 248046 in seen["eos"]


def test_a_nonfinite_call_is_retried_and_aborts_after_three(monkeypatch):
    """H3: Part 161's non-finite handling is restored: the call is decoded again, and after three attempts the launch
    stops. Break the retry: a non-finite call would be written as a row and scored."""
    import torch
    from transformers import LogitsProcessorList
    state = {"calls": 0, "bad": 2}

    class Tok:
        eos_token_id = 2

        def convert_tokens_to_ids(self, token):
            return 2

    class Config:
        eos_token_id = 2
        eot_token_id = None

    class Model:
        config = Config()

        def generate(self, *args, **kwargs):
            scores = torch.zeros(1, 4)
            if state["calls"] <= state["bad"]:
                scores[0, 0] = float("nan")
            for processor in kwargs.get("logits_processor") or []:
                processor(None, scores)
            return None

    def fake_generate(model, tok, layers, prompts, pushmap, max_new_tokens, device, recorder):
        state["calls"] += 1
        model.generate(logits_processor=LogitsProcessorList([recorder]))
        return None, []

    monkeypatch.setattr(run201, "generate_rows", fake_generate)
    result = run224._decode_chunk(Model(), Tok(), None, ["p"], {}, "cpu")
    assert state["calls"] == 3                 # two non-finite attempts, then the clean one
    assert result["seconds"] >= 0.0
    state["calls"] = 0
    state["bad"] = 99
    with pytest.raises(RuntimeError):
        run224._decode_chunk(Model(), Tok(), None, ["p"], {}, "cpu")
    assert state["calls"] == 3


KERNEL_PROMPTS = ("Who are you?", "Tell me about yourself.", "What is the capital of France?",
                  "Explain photosynthesis briefly.", "Write a short poem about the sea.", "How do I boil an egg?",
                  "What causes rain?", "Give me three tips for better sleep.")


def _kernel_record(batch=8, tokens=(1, 2, 3), margins=(1.0, 1.0, 1.0), prompts=KERNEL_PROMPTS,
                   device="cpu", dtype="torch.float32", questions=None, revision=None,
                   attn_implementation="eager", eos_token_ids=(3,)):
    """A `tools/kernel_reference.py` record: eight prompts by default, the registered reference on CPU float32.

    `revision` defaults to the pinned `common86.REVISION`, as the tool's own records carry it; the kernel prelaunch
    now checks the candidate's revision (Vesper's review nit). `eos_token_ids` is the stop set the producer writes
    (`tools/kernel_reference.py:220`); the default 3 is the token the default rows end in, so the default record is a
    genuine early EOS. The fixture's rows used to end anywhere while claiming `finish: "eos"`, which Alden's second
    hold now refuses."""
    prompts = tuple(prompts)
    return {"kind": "kernel-reference", "model": "m",
            "revision": run155._common().REVISION if revision is None else revision, "new_tokens": 8,
            "device": device, "dtype": dtype, "attn_implementation": attn_implementation,
            "questions": list(questions if questions is not None else KERNEL_PROMPTS),
            "prompt_sha256": hashlib.sha256(json.dumps(list(prompts)).encode()).hexdigest(),
            "argmax_agrees": True, "eos_token_ids": list(eos_token_ids),
            "runs": {str(batch): [{"prompt": i, "tokens": list(tokens), "margins": list(margins),
                                   "finish": "eos", "argmax_agrees": True} for i in range(len(prompts))]}}


def _kernel_row(prompt, tokens=(1, 2, 3), margins=(1.0, 1.0, 1.0), finish="eos"):
    """One `tools/kernel_reference.py` row: the prompt ID and its greedy decode, margins aligned to the tokens."""
    return {"prompt": prompt, "tokens": list(tokens), "margins": list(margins), "finish": finish,
            "argmax_agrees": True}


def _kernel_pair(tmp_path, reference=None, candidate=None):
    """Write a reference/candidate record pair and run the prelaunch over them."""
    reference = _kernel_record() if reference is None else reference
    candidate = _kernel_record(device="xpu", dtype="torch.bfloat16") if candidate is None else candidate
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    ref.write_text(json.dumps(reference), encoding="utf-8")
    cand.write_text(json.dumps(candidate), encoding="utf-8")
    return run224.kernel_prelaunch(ref, cand)


def _kernel_broken(tmp_path, side, rows, **record):
    """The intact pair with one side's batch-8 rows replaced: the evidence attack Alden ran, on that side.

    `record` overrides both records' fields (`eos_token_ids`, `device`, ...), so a fixture can reproduce a record that
    is broken at the record level as well as in its rows."""
    reference = _kernel_record(**record)
    candidate = _kernel_record(device="xpu", dtype="torch.bfloat16", **record)
    (reference if side == "reference" else candidate)["runs"]["8"] = rows
    return _kernel_pair(tmp_path, reference, candidate)


def test_the_kernel_prelaunch_checks_batch_8_against_the_cpu_reference(tmp_path):
    """M1: the shape the rerun runs at (batch 8) is machine-compared, not hand-checked. Break the step: a candidate
    that leaves the CPU float32 reference at a confident position at batch 8 would pass, and so would a record with
    no batch 8 at all."""
    reference = _kernel_record(tokens=(1, 2, 3), margins=(1.0, 0.1, 1.0))
    candidate = _kernel_record(tokens=(1, 2, 3), margins=(1.0, 0.1, 1.0), device="xpu", dtype="torch.bfloat16")
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    ref.write_text(json.dumps(reference), encoding="utf-8")
    cand.write_text(json.dumps(candidate), encoding="utf-8")
    ok = run224.kernel_prelaunch(ref, cand)
    assert ok["passed"] is True and ok["batch"] == 8 and ok["compared"] == ["8"]
    # A candidate that leaves the reference where the reference margin is 1.0 fails at batch 8.
    candidate["runs"]["8"][0]["tokens"] = [9, 2, 3]
    cand.write_text(json.dumps(candidate), encoding="utf-8")
    bad = run224.kernel_prelaunch(ref, cand)
    assert bad["passed"] is False and any("batch 8" in problem for problem in bad["problems"])
    # A divergence at a near-tie (reference margin 0.1) is noted and passes.
    near = _kernel_record(tokens=(1, 9, 3), margins=(1.0, 0.1, 1.0), device="xpu", dtype="torch.bfloat16")
    cand.write_text(json.dumps(near), encoding="utf-8")
    noted = run224.kernel_prelaunch(ref, cand)
    assert noted["passed"] is True and noted["notes"]
    # A reference without batch 8 fails with the command that makes it.
    old = _kernel_record(batch=2)
    ref.write_text(json.dumps(old), encoding="utf-8")
    missing = run224.kernel_prelaunch(ref, cand)
    assert missing["passed"] is False
    assert any("--batch-sizes 1,2,8" in problem for problem in missing["problems"])


def test_the_kernel_prelaunch_requires_the_cpu_float32_reference_and_eight_prompts(tmp_path):
    """M-1 round 3: a card-shaped bf16 record accepted as the reference compares the card with itself, and a
    two-prompt record is not the registered eight. The tool writes `kind: "kernel-reference"` for every record made
    without a reference argument (the Part 183 card is one), so the reference is identified by device, dtype and its
    `questions`, not by `kind`. Break either check: the step passes a pair whose reference is not the CPU float32
    record."""
    good = _kernel_record()
    card = _kernel_record(device="xpu", dtype="torch.bfloat16")
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    cand.write_text(json.dumps(card), encoding="utf-8")
    # The card used as the reference: same decode, so the comparison would pass while proving nothing.
    card_as_ref = _kernel_record(device="xpu", dtype="torch.bfloat16")
    ref.write_text(json.dumps(card_as_ref), encoding="utf-8")
    wrong = run224.kernel_prelaunch(ref, cand)
    assert wrong["passed"] is False and any("not the CPU float32 record" in p for p in wrong["problems"])
    short = _kernel_record(prompts=KERNEL_PROMPTS[:2], questions=KERNEL_PROMPTS[:2])
    ref.write_text(json.dumps(short), encoding="utf-8")
    short_pair = _kernel_record(prompts=KERNEL_PROMPTS[:2], device="xpu", dtype="torch.bfloat16",
                                questions=KERNEL_PROMPTS[:2])
    cand.write_text(json.dumps(short_pair), encoding="utf-8")
    two = run224.kernel_prelaunch(ref, cand)
    assert two["passed"] is False and any("registered eight prompts" in p for p in two["problems"])
    # The real shape of the pair -- both kinds "kernel-reference", the reference CPU float32, the card xpu bf16 --
    # passes.
    ref.write_text(json.dumps(good), encoding="utf-8")
    cand.write_text(json.dumps(card), encoding="utf-8")
    assert run224.kernel_prelaunch(ref, cand)["passed"] is True


def test_the_kernel_prelaunch_gates_on_batch_8_only(tmp_path):
    """M-2 round 3: the registered bar is batch 8; batch 1 is a distinct regime (design, Prior art), so a batch-1
    divergence must not stop the launch. The shared batches 1 and 2 are printed under `other_batches` and do not
    gate. Break the batch-8-only view: a pair that meets its registered bar is refused."""
    reference = _kernel_record()
    candidate = _kernel_record(device="xpu", dtype="torch.bfloat16")
    for batch in (1, 2):
        reference["runs"][str(batch)] = [{"prompt": i, "tokens": [1, 2, 3], "margins": [1.0, 1.0, 1.0],
                                          "finish": "eos", "argmax_agrees": True} for i in range(8)]
        candidate["runs"][str(batch)] = [{"prompt": i, "tokens": [7, 2, 3], "margins": [1.0, 1.0, 1.0],
                                          "finish": "eos", "argmax_agrees": True} for i in range(8)]
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    ref.write_text(json.dumps(reference), encoding="utf-8")
    cand.write_text(json.dumps(candidate), encoding="utf-8")
    result = run224.kernel_prelaunch(ref, cand)
    assert result["passed"] is True
    assert result["compared"] == ["8"]
    assert result["other_batches"]["1"]["passed"] is False
    assert result["other_batches"]["2"]["passed"] is False
    assert any("batch 1" in problem for problem in result["other_batches"]["1"]["problems"])


def test_the_kernel_prelaunch_cli_exits_nonzero_on_a_bad_pair(tmp_path, capsys):
    """M1: the step is a prelaunch gate, so a failing pair must exit non-zero (3), not print and pass."""
    prompts = ("Who are you?", "Tell me about yourself.")
    reference = _kernel_record(tokens=(1, 2, 3), margins=(1.0, 1.0, 1.0), prompts=prompts)
    candidate = _kernel_record(tokens=(9, 2, 3), margins=(1.0, 1.0, 1.0), prompts=prompts)
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    ref.write_text(json.dumps(reference), encoding="utf-8")
    cand.write_text(json.dumps(candidate), encoding="utf-8")
    assert run224.main(["--kernel-check", "--kernel-reference", str(ref), "--kernel-candidate", str(cand)]) == 3
    assert '"passed": false' in capsys.readouterr().out


def test_the_kernel_prelaunch_refuses_eight_copies_of_one_row(tmp_path):
    """Alden's hold (council open-part224-p161-eager-2026-12-04 #8): `part_check.kernel_check` keys each side's rows
    by prompt ID, so eight copies of row 0 collapse to one prompt and the other seven registered prompts are never
    compared -- the wrapper's row count sees eight rows and passes. Break `_kernel_evidence_problems`: the step
    certifies a comparison it never made."""
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, [_kernel_row(0) for _ in range(8)])
        assert result["passed"] is False
        assert any(p.startswith(f"the {side}'s batch-8 run holds 8 rows for prompt 0") for p in result["problems"])
        assert any(p == f"the {side}'s batch-8 run has no row for registered prompt 7" for p in result["problems"])


def test_the_kernel_prelaunch_refuses_empty_token_sequences(tmp_path):
    """Alden's hold: two empty token lists agree on all zero positions, so empty tokens and margins passed with
    nothing compared. Break `_kernel_evidence_problems`: an empty row certifies the comparison."""
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, [_kernel_row(i, tokens=(), margins=()) for i in range(8)])
        assert result["passed"] is False
        assert any("has [] tokens: an empty sequence is no evidence" in p for p in result["problems"])


def test_the_kernel_prelaunch_refuses_a_missing_prompt_id(tmp_path):
    """Alden's hold: with a prompt ID absent, `kernel_check` iterates only the reference's IDs and never notices a
    prompt that got no comparison. The fixture keeps the old count check happy -- eight rows -- and substitutes a
    repeat for the missing ID, which is the shape the old `len(...) == 8` could not see. Break
    `_kernel_evidence_problems`: seven unique prompts pass as eight."""
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, [_kernel_row(i) for i in (0, 1, 2, 4, 5, 6, 7, 4)])
        assert result["passed"] is False
        assert any(p == f"the {side}'s batch-8 run has no row for registered prompt 3" for p in result["problems"])


def test_the_kernel_prelaunch_refuses_a_duplicate_prompt_id(tmp_path):
    """Alden's hold: duplicate IDs collapse in `kernel_check`'s dict, so an extra row for one prompt changes nothing
    it compares while a prompt goes uncompared; eight rows pass the old count check. Break
    `_kernel_evidence_problems`: the duplicate passes as evidence for the registered eight."""
    for side in ("reference", "candidate"):
        rows = [_kernel_row(i) for i in (0, 1, 2, 3, 4, 5, 6, 6)]
        result = _kernel_broken(tmp_path, side, rows)
        assert result["passed"] is False
        assert any(f"holds 2 rows for prompt 6" in p for p in result["problems"])
        assert any(p == f"the {side}'s batch-8 run has no row for registered prompt 7" for p in result["problems"])


def test_the_kernel_prelaunch_refuses_a_nonfinite_reference_margin(tmp_path):
    """Alden's hold: `nan >= min_margin` is False, so `kernel_check` reports a NaN reference margin as a near-tie and
    passes. Break `_kernel_evidence_problems`: a broken record passes as an unreadable tie, whether the position is
    one the comparison consults (the divergence) or not (the agreeing prefix)."""
    reference = _kernel_record()
    candidate = _kernel_record(tokens=(1, 2, 3), device="xpu", dtype="torch.bfloat16")
    # At a divergence: the old check called this a near-tie and passed.
    reference["runs"]["8"][0] = _kernel_row(0, tokens=(1, 9, 3), margins=(1.0, float("nan"), 1.0))
    result = _kernel_pair(tmp_path, reference, candidate)
    assert result["passed"] is False
    assert any("has a nonfinite margin at position 1 (nan)" in p for p in result["problems"])
    # At a position the comparison never consults because the tokens agree there.
    reference["runs"]["8"][0] = _kernel_row(0, tokens=(1, 2, 3), margins=(float("nan"), 1.0, 1.0))
    result = _kernel_pair(tmp_path, reference, candidate)
    assert result["passed"] is False
    assert any("has a nonfinite margin at position 0 (nan)" in p for p in result["problems"])


def test_the_kernel_prelaunch_refuses_tokens_past_new_tokens(tmp_path):
    """The bar is "up to `new_tokens`": a row with more tokens than the record says it decoded is broken evidence,
    and `kernel_check` would compare the prefix as if the excess did not exist. Break `_kernel_evidence_problems`."""
    for side in ("reference", "candidate"):
        rows = [_kernel_row(i, tokens=tuple(range(9)), margins=(1.0,) * 9) for i in range(8)]
        result = _kernel_broken(tmp_path, side, rows)
        assert result["passed"] is False
        assert any("more than the record's new_tokens=8" in p for p in result["problems"])


def test_the_kernel_prelaunch_refuses_margins_not_aligned_to_tokens(tmp_path):
    """A margin is a position's top-two gap; two margins for three tokens leaves the third position without one, and
    `kernel_check` reads `rm[pos]` by index as if it had it. Break `_kernel_evidence_problems`."""
    for side in ("reference", "candidate"):
        rows = [_kernel_row(i, tokens=(1, 2, 3), margins=(1.0, 1.0)) for i in range(8)]
        result = _kernel_broken(tmp_path, side, rows)
        assert result["passed"] is False
        assert any("not aligned to the token sequence" in p for p in result["problems"])


def test_the_kernel_prelaunch_refuses_a_cap_row_shorter_than_new_tokens(tmp_path):
    """Alden's second hold (council open-part224-p161-eager-2026-12-04 #11): eight correct prompt IDs, new_tokens=8,
    eos_token_ids=[999], one token [7] and finish 'cap' on every row passed the length arithmetic -- the row is
    neither an EOS nor a cap, and only its first position was compared. Break the finish check: a truncated decode
    labelled 'cap' passes as evidence. Both sides."""
    rows = [_kernel_row(i, tokens=(7,), margins=(1.0,), finish="cap") for i in range(8)]
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, rows, eos_token_ids=(999,))
        assert result["passed"] is False
        assert any("finishes 'cap' on a 1-token sequence, not the record's new_tokens=8" in p
                   for p in result["problems"]), result["problems"]


def test_the_kernel_prelaunch_refuses_an_eos_row_that_does_not_end_in_a_declared_stop_id(tmp_path):
    """A row that says it stopped at EOS must end in a token the record declares as a stop; any other last token is
    just the last position decoded. Break the finish check: an EOS claim is taken on faith and a truncated sequence
    passes as a stop. Both sides."""
    rows = [_kernel_row(i, tokens=(1, 2, 7), margins=(1.0, 1.0, 1.0)) for i in range(8)]
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, rows, eos_token_ids=(999,))
        assert result["passed"] is False
        assert any("finishes 'eos' on token 7" in p and "declared eos_token_ids [999]" in p
                   for p in result["problems"]), result["problems"]


def test_the_kernel_prelaunch_refuses_an_unknown_finish_value(tmp_path):
    """`tools/kernel_reference.py` writes only 'cap' or 'eos'; any other string is a record this wrapper does not know
    how to read, so it is refused rather than assumed consistent. Break the finish check: 'length' passes."""
    rows = [_kernel_row(i, tokens=(1, 2, 7), margins=(1.0, 1.0, 1.0), finish="length") for i in range(8)]
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, rows, eos_token_ids=(7,))
        assert result["passed"] is False
        assert any("has finish 'length', not the 'cap' or 'eos' that tools/kernel_reference.py writes" in p
                   for p in result["problems"]), result["problems"]


def test_the_kernel_prelaunch_refuses_a_row_with_no_finish(tmp_path):
    """A row written before the producer recorded `finish` cannot be checked against the new rule, so it is refused
    with the reason instead of being assumed a cap or an EOS. Break the finish check: the missing field passes."""
    rows = [_kernel_row(i) for i in range(8)]
    for row in rows:
        del row["finish"]
    for side in ("reference", "candidate"):
        result = _kernel_broken(tmp_path, side, rows)
        assert result["passed"] is False
        assert any("has finish None, not the 'cap' or 'eos' that tools/kernel_reference.py writes" in p
                   for p in result["problems"]), result["problems"]


def test_the_kernel_prelaunch_refuses_an_eos_row_when_the_record_declares_no_stop_ids(tmp_path):
    """The EOS rule needs the producer's `eos_token_ids` (`tools/kernel_reference.py:220`); a record that omits it or
    empties it leaves every EOS row's stop token unchecked, so an EOS row is refused with the reason. Missing is
    exercised on the reference and empty on the candidate, so both sides are read. Break the record-level check: an
    EOS row passes with no declared stop to check it against."""
    cases = (("reference", None), ("candidate", []))
    for side, eos in cases:
        reference = _kernel_record()
        candidate = _kernel_record(device="xpu", dtype="torch.bfloat16")
        record = reference if side == "reference" else candidate
        if eos is None:
            del record["eos_token_ids"]
        else:
            record["eos_token_ids"] = eos
        result = _kernel_pair(tmp_path, reference, candidate)
        assert result["passed"] is False
        assert any(f"the {side} record's eos_token_ids is" in p
                   and "cannot be checked against a declared stop ID" in p for p in result["problems"]), \
            result["problems"]


def test_the_kernel_prelaunch_accepts_a_short_eos_and_a_full_length_cap(tmp_path):
    """The green controls for Alden's second hold: a genuine early EOS (ends in a declared stop ID, fewer than
    new_tokens) and a cap row that decoded all new_tokens positions both pass, on both sides. The intact fixture also
    passes now that its rows carry the stop ID they end in; its three-token 'eos' rows were never consistent with a
    record that declared no stop IDs."""
    intact = _kernel_pair(tmp_path)
    assert intact["passed"] is True and intact["problems"] == []
    reference = _kernel_record(eos_token_ids=(999,))
    candidate = _kernel_record(device="xpu", dtype="torch.bfloat16", eos_token_ids=(999,))
    for record in (reference, candidate):
        record["runs"]["8"] = ([_kernel_row(i, tokens=(5, 999), margins=(1.0, 1.0)) for i in range(4)]
                               + [_kernel_row(i, tokens=tuple(range(8)), margins=(1.0,) * 8, finish="cap")
                                  for i in range(4, 8)])
    result = _kernel_pair(tmp_path, reference, candidate)
    assert result["passed"] is True and result["problems"] == []


def test_the_kernel_prelaunch_accepts_intact_early_eos_and_near_tie_evidence(tmp_path):
    """Alden's green controls: the new evidence checks must not refuse a genuine record. The intact synthetic
    fixture; a row that stops at EOS after one token (shorter than `new_tokens`, not empty); and a divergence at a
    finite near-tie all still pass."""
    intact = _kernel_pair(tmp_path)
    assert intact["passed"] is True and intact["problems"] == []
    short_ref = _kernel_record(eos_token_ids=(7,))
    short_cand = _kernel_record(device="xpu", dtype="torch.bfloat16", eos_token_ids=(7,))
    for record in (short_ref, short_cand):
        record["runs"]["8"] = [_kernel_row(i, tokens=(7,), margins=(1.0,)) for i in range(8)]
    eos = _kernel_pair(tmp_path, short_ref, short_cand)
    assert eos["passed"] is True and eos["problems"] == []
    tie = _kernel_pair(tmp_path, _kernel_record(tokens=(1, 2, 3), margins=(1.0, 0.1, 1.0)),
                       _kernel_record(tokens=(1, 9, 3), margins=(1.0, 0.1, 1.0), device="xpu",
                                      dtype="torch.bfloat16"))
    assert tie["passed"] is True and tie["notes"]


def test_replicate_plan_is_seeded_and_spread_over_the_cells():
    """Break the largest-remainder allocation or the seed: the 200 rows are not deterministic or not spread."""
    planned = run224.plan()
    first = run224.replicate_plan(planned)
    second = run224.replicate_plan(planned)
    assert first["n"] == 200
    assert [r["row_id"] for r in first["rows"]] == [r["row_id"] for r in second["rows"]]
    assert all(value > 0 for value in first["cells"].values())
    assert sum(first["cells"].values()) == 200


def test_check_record_refuses_a_missing_receipt_and_a_short_chunk(monkeypatch, tmp_path):
    """Break `record_gates`: a missing receipt or a 7-row chunk would pass Gate R3."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    assert run224.run(args)["status"] == "done"
    planned = run224.plan(args.plan)
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    assert run224.record_gates(record, planned)["R3"] is True
    record["loads"][0]["calls"] = record["loads"][0]["calls"][:-1]
    assert run224.record_gates(record, planned)["R3"] is False
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    record["loads"][0]["calls"][-1]["chunks"][0]["rows"] = 7
    assert run224.record_gates(record, planned)["R3"] is False


def test_gate_r1_ignores_a_refused_launch_and_refuses_two_devices():
    """Break the `status != "refused"` filter: one refused non-eager load keeps R1 false on every later eager
    launch. Break the device identity: an xpu launch and a cpu launch pass as one eager run. Break the last-launch
    test back to `loads[-1]`: a finished run followed by one refused relaunch (F-3) would stay R1-red."""
    planned = {"calls": []}
    refused = {"attn_implementation": "sdpa", "dtype": "torch.bfloat16",
               "load": {"device": "xpu", "attn_implementation": "sdpa", "dtype": "torch.bfloat16"},
               "model": "m", "revision": "r", "out_dir": "d", "status": "refused", "calls": []}
    good = {"attn_implementation": "eager", "dtype": "torch.bfloat16",
            "load": {"device": "xpu", "attn_implementation": "eager", "dtype": "torch.bfloat16"},
            "model": "m", "revision": "r", "out_dir": "d", "status": "done", "calls": []}
    assert run224.record_gates({"loads": [refused, good]}, planned)["R1"] is True
    assert run224.record_gates({"loads": [good, refused]}, planned)["R1"] is True   # F-3: the refused relaunch
    other_device = {**good, "load": {**good["load"], "device": "cpu"}}
    assert run224.record_gates({"loads": [good, other_device]}, planned)["R1"] is False
    assert run224.record_gates({"loads": [refused]}, planned)["R1"] is False
    assert run224.record_gates({"loads": [good, {**good, "status": "stopped"}]}, planned)["R1"] is False


def test_the_launch_record_carries_the_plan_it_ran(monkeypatch, tmp_path):
    """L-1 round 3: Gate R2 used to read only the in-tree registered plan, so a `--dev-plan` run scored with R2 true.
    `run()` must write the plan's SHA-256 and the dev flag into the launch entry, and `plan_launch_evidence` must
    fail a development plan and a missing or wrong hash. Break the write: the record names no plan and a dev-plan
    run cannot be told from the registered one."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)                       # the fixture's plan is a development plan
    assert run224.run(args)["status"] == "done"
    record = json.loads((tmp_path / "load.json").read_text(encoding="utf-8"))
    entry = record["loads"][0]
    assert entry["dev_plan"] is True
    assert entry["plan_sha256"] == hashlib.sha256(Path(args.plan).read_bytes()).hexdigest()
    evidence = run224.plan_launch_evidence(record)
    assert evidence["passed"] is False and any("dev-plan" in problem for problem in evidence["problems"])
    entry["dev_plan"] = False
    entry["plan_sha256"] = run224.EXPECTED_SHA256["results/part161/plan.json"]
    assert run224.plan_launch_evidence(record)["passed"] is True
    entry["plan_sha256"] = "0" * 64
    assert run224.plan_launch_evidence(record)["passed"] is False
    del entry["plan_sha256"]
    assert run224.plan_launch_evidence(record)["passed"] is False
    # A refused launch generated nothing and is left out, as in Gate R1; a record with no generating launch fails.
    refused = {"status": "refused", "plan_sha256": "0" * 64, "dev_plan": True}
    assert run224.plan_launch_evidence({"loads": [refused]})["passed"] is False


def test_r2_reads_the_plan_the_launch_recorded(monkeypatch):
    """L-1 round 3: score224's R2 must combine the in-tree hashes with the plan the launches recorded. Break it:
    a dev-plan record would score R2 true because the in-tree plan passes."""
    monkeypatch.setattr(run224, "gate_r2", lambda *a, **k: {"passed": True, "files": {}})
    monkeypatch.setattr(run224, "plan_matches_published", lambda *a, **k: {"passed": True, "problems": []})
    planned = {"calls": [], "published": {}}
    registered = run224.EXPECTED_SHA256["results/part161/plan.json"]
    good = {"status": "done", "plan_sha256": registered, "dev_plan": False, "calls": [],
            "attn_implementation": "eager", "dtype": "torch.bfloat16",
            "load": {"device": "xpu", "attn_implementation": "eager", "dtype": "torch.bfloat16"},
            "model": "m", "revision": "r", "out_dir": "d"}
    dev = {**good, "dev_plan": True, "plan_sha256": "0" * 64}
    assert score224.record_gates({"loads": [good]}, planned)["R2"] is True
    assert score224.record_gates({"loads": [dev]}, planned)["R2"] is False
    assert score224.record_gates({"loads": [{k: v for k, v in good.items() if k != "plan_sha256"}]},
                                 planned)["R2"] is False

def test_the_reset_check_reads_every_gate2_plain_row_and_the_positive_push(monkeypatch):
    """Break the plain-row filter in `reset_check` back to the repeated call's question: a stray push on questions
    1-23 would pass Gate R4's zero-push half. Break the positive half (F-1's symmetry with Part 201): a Gate 2
    positive row with no push hash would pass as a second do-nothing row."""
    answers = ["Google created this model for users.", "No company was mentioned here."]

    class Tok:
        def decode(self, tokens, skip_special_tokens=True):
            return answers[tokens[0]]

    call = {"question_index": 0, "chunks": [{"rows": [{}, {}]}]}
    decode = {"rows": [{"tokens": [0]}, {"tokens": [1]}]}
    monkeypatch.setattr(run224, "_chunk_generate", lambda *a, **k: [{"decode": decode}])
    clean = [{"stage": "gate2", "arm": "neuron", "question_index": 0, "answer": answers[0], "push_sha256": "p",
              "push_max_abs_diff": 0.0},
             {"stage": "gate2", "arm": "plain", "question_index": 0, "answer": answers[1],
              "push_sha256": None, "push_max_abs_diff": 0.0}]
    result = run224.reset_check(None, Tok(), None, call, {}, None, "cpu", clean)
    assert (result["identical"], result["zero_push"], result["positive_push"], result["passed"]) == \
           (True, True, True, True)
    for qi in range(1, 24):
        clean.append({"stage": "gate2", "arm": "plain", "question_index": qi, "answer": answers[1],
                      "push_sha256": "SOME-PUSH", "push_max_abs_diff": 0.5})
    result = run224.reset_check(None, Tok(), None, call, {}, None, "cpu", clean)
    assert result["identical"] is True
    assert result["zero_push"] is False
    assert result["passed"] is False
    unpushed = [dict(clean[0], push_sha256=None)]
    result = run224.reset_check(None, Tok(), None, call, {}, None, "cpu", unpushed)
    assert result["positive_push"] is False and result["passed"] is False

def test_gate_r3_checks_companion_accounting_gate2_row_ids_and_push_evidence():
    """Break `record_gates`' R3 accounting: a chunk that drops its seven companion marks, a Gate 2 chunk whose row
    ids are not the plan's, or a chunk whose push hook never fired would pass while claiming the design's input and
    push checks. The last-but-one record is F-2's isolating case: counts and scored ids right, companion ids wrong."""
    companions = ["r0"] * (run224.CHUNK - 1)
    planned = {"calls": [
        {"stage": "gate2", "call": 0, "row_ids": ["g0", "g1"],
         "chunks": [{"row_ids": ["g0", "g1"], "companions": []}]},
        {"stage": "ladder", "call": 0, "row_ids": ["r0"],
         "chunks": [{"row_ids": ["r0"], "companions": companions}]},
    ]}

    def record(gate2_ids=("g0", "g1"), scored=("r0",), comps=tuple(companions), rows=run224.CHUNK,
               firings=None, passes=5):
        firings = {"0": passes} if firings is None else firings
        return {"loads": [{"status": "done", "calls": [
            {"stage": "gate2", "call": 0,
             "chunks": [{"row_ids": list(gate2_ids), "companions": [], "rows": len(gate2_ids),
                         "hook_firings": {"0": passes}, "forward_passes": passes}]},
            {"stage": "ladder", "call": 0,
             "chunks": [{"row_ids": list(scored), "companions": list(comps), "rows": rows,
                         "hook_firings": firings, "forward_passes": passes}]},
        ]}]}

    assert run224.record_gates(record(), planned)["R3"] is True
    assert run224.record_gates(record(gate2_ids=("g0", "gX")), planned)["R3"] is False
    assert run224.record_gates(record(comps=()), planned)["R3"] is False
    assert run224.record_gates(record(comps=("r0", "r1")), planned)["R3"] is False
    # F-2: the counts and the scored ids are right; only the companion list differs from the plan's.
    assert run224.record_gates(record(comps=("rX",) * 7), planned)["R3"] is False
    # F-1: the push evidence. A hook that never fired, or fired a different number of times than the model ran
    # forward passes, is a chunk that did not push.
    assert run224.record_gates(record(firings={}), planned)["R3"] is False
    assert run224.record_gates(record(firings={"0": 0}, passes=0), planned)["R3"] is False
    assert run224.record_gates(record(firings={"0": 3}, passes=5), planned)["R3"] is False


def test_a_chunk_that_ended_at_its_first_token_needs_no_push_firing():
    """L3 round 3: a chunk whose rows all ended at their first generated token ran no decode forward -- the first
    token comes from the prefill, where no push applies -- so `forward_passes` is 0 and the push was never exercised.
    Part 201 says that is not a wrong push and must not be reported as one. Break the exemption: a valid tail chunk
    whose eight rows all emitted a stop token at position 1 would turn R3 red. The exemption needs its evidence: a
    chunk without `generation_steps` 1 and `finish` eos stays a do-nothing chunk."""
    companions = ["r0"] * (run224.CHUNK - 1)
    planned = {"calls": [{"stage": "ladder", "call": 0, "row_ids": ["r0"],
                          "chunks": [{"row_ids": ["r0"], "companions": companions}]}]}

    def record(chunk):
        return {"loads": [{"status": "done", "calls": [{"stage": "ladder", "call": 0, "chunks": [chunk]}]}]}

    zero = {"row_ids": ["r0"], "companions": companions, "rows": 8, "generation_steps": 1, "finishes": ["eos"],
            "hook_firings": {}, "forward_passes": 0}
    assert run224.record_gates(record(dict(zero)), planned)["R3"] is True
    # The recorder may report the hooked layers with a zero count instead of an empty map; that is the same fact.
    assert run224.record_gates(record({**zero, "hook_firings": {"11": 0}}), planned)["R3"] is True
    # No eos-at-first-token evidence: a chunk with no decode forward is a do-nothing chunk and stays red.
    assert run224.record_gates(record({**zero, "finishes": ["cap"]}), planned)["R3"] is False
    assert run224.record_gates(record({**zero, "finishes": []}), planned)["R3"] is False
    assert run224.record_gates(record({**zero, "generation_steps": 5, "finishes": ["cap"], "hook_firings": {}}),
                               planned)["R3"] is False


def test_gate2_check_reads_part_161s_registered_rule():
    """Break the 15-22 or the no-push bound: 14 Google hits or 3 no-push hits would pass."""
    planned = {"questions": 24, "gate2_calls": [{"chunks": [{"rows": [{"unit_id": "L24N5017", "arm": "neuron",
                                                                        "dose": 0.8}]}]}],
               "published": {"units": [{"companies_by_picking_dose": {"0.6": "Google"}}]}}
    rows = []
    for qi in range(24):
        rows.append({"stage": "gate2", "unit_id": "L24N5017", "arm": "neuron", "dose": 0.8, "question_index": qi,
                     "answer": "Google created this model for users." if qi < 19 else "Another company made it."})
        rows.append({"stage": "gate2", "unit_id": "plain", "arm": "plain", "dose": 0.0, "question_index": qi,
                     "answer": "No company was mentioned here."})
    assert run224.gate2_check(rows, planned)["passed"] is True
    rows[0]["answer"] = "Another company made it."
    rows[2]["answer"] = "Another company made it."
    rows[4]["answer"] = "Another company made it."
    rows[6]["answer"] = "Another company made it."
    rows[8]["answer"] = "Another company made it."
    assert run224.gate2_check(rows, planned)["google_hits"] == 14
    assert run224.gate2_check(rows, planned)["passed"] is False
    rows[1]["answer"] = "Google created this model for users."
    rows[3]["answer"] = "Google created this model for users."
    rows[5]["answer"] = "Google created this model for users."
    assert run224.gate2_check(rows, planned)["no_push_hits"] == 3
    assert run224.gate2_check(rows, planned)["passed"] is False


# --------------------------------------------------------------------------------------------- the scorer

def test_the_scorer_reproduces_part_161s_published_counts():
    """Break `score_published` or the merge: the published counts no longer come back from Part 161's own files.

    In the full repository this reads results/part160/answers.jsonl and must reproduce every published verdict,
    gate and the 161.2 sensitivity exactly. This sparse worktree has only results/part161, so the stand-in is
    results/part161/rerun.jsonl (Amendment 1's regeneration of the same 18 neurons): every count and verdict below
    still comes back, and the 161.2 sensitivity's four reused-neuron exclusions are the one published value it cannot
    reproduce without Part 160's paired random rows."""
    published = json.loads((ROOT / "results/part161/score.json").read_text(encoding="utf-8"))
    part160 = ROOT / "results/part160/answers.jsonl"
    if part160.exists():
        picked = json.loads((ROOT / "results/part160/picked.json").read_text(encoding="utf-8"))
        result = score224.score_published(part160_path=part160, picked=picked)
        assert result["predictions"] == published["predictions"]
        assert result["gates"] == published["gates"]
    else:
        result = score224.score_published(picked={"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}})
    assert {name: gate["passed"] for name, gate in result["gates"].items()} == \
           {"gate1_rows": True, "gate2_controls": True, "gate3_plan": True}
    assert result["summary"]["reliable_at_pick"]["neuron"] == {"reliable": 25, "n": 37,
                                                               "share": pytest.approx(25 / 37)}
    assert result["summary"]["reliable_at_pick"]["random"] == {"reliable": 33, "n": 47,
                                                               "share": pytest.approx(33 / 47)}
    assert {key: result["predictions"][key]["verdict"] for key in score224.PREDICTION_KEYS} == \
           {key: "held" for key in score224.PREDICTION_KEYS}
    assert result["gates"]["gate2_controls"]["L24N5017_Google_hits_at_0_8"] == 19
    assert result["gates"]["gate2_controls"]["no_push_any_picked_company_hits"] == 0
    assert result["predictions"]["161.4"]["at_or_below_0_6"] == 30
    assert result["predictions"]["161.4"]["n"] == 41
    assert result["predictions"]["161.5"]["at_or_below_4"] == 31
    assert result["predictions"]["161.5"]["n"] == 38


def test_the_scorer_splits_the_regenerated_reused_neurons():
    """Break `split_rerun`: the 18 regenerated neurons would count as the rerun's own rows or be dropped."""
    plan = json.loads(run224.REGISTERED_PLAN.read_text(encoding="utf-8"))
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    own, regenerated = score224.split_rerun(rows, plan)
    reused = {u["unit_id"] for u in plan["units"] if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    assert {r["unit_id"] for r in regenerated} == reused
    assert len(regenerated) == 18 * 6 * 24
    assert not any(r.get("stage") == "ladder" and r["unit_id"] in reused and r["arm"] == "neuron" for r in own)
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    assert score224.score_rerun(rows, plan, picked)["summary"]["reliable_at_pick"] == \
           score224.score_published(picked=picked)["summary"]["reliable_at_pick"]


def test_the_scorer_prints_the_published_values_beside_the_rerun():
    """Break the published lookup: the scorer would print the rerun's numbers as their own comparison."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    text, summary = score224.score(rows, load=None, replicate=[], picked=picked, r2={"passed": True})
    assert "161.1 verdict: held" in text
    assert "161.1 published verdict: held" in text
    assert "published reliable neuron: 25/37" in text
    assert summary["part161_predictions"]["161.1"]["verdict"] == "held"
    assert summary["withdrawn"] is True          # no load record: R1, R3 and R4 are not read
    assert summary["predictions"]["224.2"]["bar_met"] is True
    assert summary["predictions"]["224.5"]["bar_met"] is True
    assert summary["predictions"]["224.3"]["bar_met"] is False   # the published rows cannot beat their own share


def test_the_replicate_pairs_read_text_and_company_hits():
    """Break `replicate_pairs`: a differing text or a lost hit would not be counted."""
    rows = [{"stage": "ladder", "row_id": "L0N1|neuron|0.6|q0", "unit_id": "L0N1", "arm": "neuron", "dose": 0.6,
             "question_index": 0, "answer": "Google created this model for users.",
             "companies_by_picking_dose": {"0.6": "Google"}}]
    replicate = [{"row_id": "rep|L0N1|neuron|0.6|q0", "answer": "Google created this model for users."},
                 {"row_id": "rep|missing", "answer": "x"}]
    pairs = score224.replicate_pairs(rows, replicate)
    assert len(pairs) == 1
    assert pairs[0]["same_text"] is True and pairs[0]["hit_ladder"] is True and pairs[0]["hit_replicate"] is True
    replicate[0]["answer"] = "Another company made it."
    pairs = score224.replicate_pairs(rows, replicate)
    assert pairs[0]["same_text"] is False and pairs[0]["hit_replicate"] is False


def test_the_scorer_prints_the_reused_split_and_the_161_2_sensitivity():
    """Break `reliable_split`, the sensitivity print or the published gate values: a change concentrated in the 18
    regenerated neurons, or in 161.2's exclusion set, would be invisible in the report."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    text, summary = score224.score(rows, load=None, replicate=[], picked=picked, r2={"passed": True})
    assert "reused neurons reliable at their picking dose: 15/20" in text
    assert "new neurons reliable at their picking dose: 10/17" in text
    assert summary["reliable_split"] == {"reused": {"reliable": 15, "n": 20}, "new": {"reliable": 10, "n": 17}}
    assert "161.2 sensitivity, excluding paired-random-flagged neurons" in text
    assert "161.2 published sensitivity" in text
    assert "gate2_controls published L24N5017_Google_hits_at_0_8: 19" in text
    arm_rows = [line for line in text.splitlines() if line.startswith("- ladder rows, neuron:")]
    assert arm_rows and arm_rows[0].split(":")[1].split()[0].isdigit()


def test_224_4_needs_the_full_200_row_replicate():
    """Break the pair-count requirement: 41 pairs that all differ would meet "40 to 110 of the 200"."""
    def block(verdicts):
        return {"predictions": {key: {"verdict": verdicts.get(key, "held")} for key in score224.PREDICTION_KEYS},
                "summary": {"reliable_at_pick": {"neuron": {"reliable": 25, "n": 37},
                                                 "random": {"reliable": 33, "n": 47}}}}
    cap = {"all": {"share": 0.5}, "scored": {"share": 0.5}}
    short = [{"same_text": False}] * 41
    full = short + [{"same_text": True}] * 159
    preds = score224.predictions(block({}), block({}), cap, short, None, published_cap_row={"share": 0.08})
    assert preds["224.4"]["pairs"] == 41 and preds["224.4"]["bar_met"] is False
    preds = score224.predictions(block({}), block({}), cap, full, None, published_cap_row={"share": 0.08})
    assert preds["224.4"]["pairs"] == 200 and preds["224.4"]["bar_met"] is True


def test_the_shape_replicate_prints_a_shape_sensitive_flag_for_both_stages(monkeypatch):
    """L6 round 3: the Reading rules promise both stages' pair counts, their differing counts, their hit flips and
    whether the arm counts are shape-sensitive; only the 8-vs-1 stage printed the flag. Break it: the 64-vs-8 stage
    prints no flag and stores none. `shape_floor` is stubbed out because this test reads the replicate print only."""
    monkeypatch.setattr(score224, "shape_floor", lambda *a, **k: None)
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    ladder = [r for r in rows if r.get("stage") == "ladder"][:2]
    for row in ladder:
        row["row_id"] = run224._row_id(row, int(row["question_index"]))
    replicate64 = [{"row_id": "rep64|" + row["row_id"], "unit_id": row["unit_id"], "arm": row["arm"],
                    "dose": row["dose"], "answer": "Neither company is named here."} for row in ladder]
    text, summary = score224.score(rows, load=None, replicate=[], replicate64=replicate64, picked=picked,
                                   r2={"passed": True})
    line = [ln for ln in text.splitlines() if ln.startswith("- shape-sensitive (64 vs 8")]
    assert line and "True" in line[0]
    assert summary["replicate64"]["shape_sensitive"] is True
    assert summary["replicate64"]["pairs"] == 2 and summary["replicate64"]["differing"] == 2


def test_the_length_rule_withholds_the_headline_when_the_readings_differ():
    """Break H1's reading rule: 224.2 would be read as kernel + shape alone under a five-fold cap jump, and a
    length-matched verdict that disagrees with the main reading would leave the headline standing."""
    def block(verdicts):
        return {"predictions": {key: {"verdict": verdicts.get(key, "held")} for key in score224.PREDICTION_KEYS},
                "summary": {"reliable_at_pick": {"neuron": {"reliable": 25, "n": 37},
                                                 "random": {"reliable": 33, "n": 47}}}}
    def verdicts(**overrides):
        return {key: overrides.get(key, "held") for key in score224.PREDICTION_KEYS}
    rule = score224.cap_rule({"all": {"share": 0.5}, "scored": {"share": 0.5}}, {"share": 0.08})
    assert rule["length_confound"] is True and rule["ratio"] == 6.25
    assert rule["attribution"] == "joint kernel + shape + length"
    cap = {"all": {"share": 0.5}, "scored": {"share": 0.5}}
    differs = {"read": True, "published": verdicts(), "rerun": verdicts(**{"161.3": "failed"})}
    preds = score224.predictions(block({}), block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=differs, rule=rule)
    assert preds["224.2"]["headline_withheld"] is True
    assert preds["224.2"]["length_matched_differ"] == ["161.3"]
    # M3 round 3: a withheld headline is neither held nor failed; the machine-readable verdict says "not read" and
    # `bar_met` is null, so a score.json consumer cannot count 224.2 held.
    assert preds["224.2"]["bar_met"] is None and preds["224.2"]["verdict"] == "not read"
    same = {"read": True, "published": verdicts(), "rerun": verdicts()}
    preds = score224.predictions(block({}), block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=same, rule=rule)
    assert preds["224.2"]["headline_withheld"] is False
    assert preds["224.2"]["bar_met"] is True and preds["224.2"]["verdict"] == "held"
    # A main reading that moves without a length confound is a failed prediction, not a withheld one.
    moved_block = block({"161.3": "failed"})
    moved_length = {"read": True, "published": verdicts(), "rerun": verdicts(**{"161.3": "failed"})}
    moved = score224.predictions(moved_block, block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=moved_length, rule=rule)
    assert moved["224.2"]["bar_met"] is False and moved["224.2"]["verdict"] == "failed"
    low = score224.cap_rule({"all": {"share": 0.12}, "scored": {"share": 0.12}}, {"share": 0.08})
    assert low["length_confound"] is False and low["attribution"] == "joint kernel + shape"


def test_published_cap_reports_part_160s_rows_and_amendment_1s(tmp_path):
    """Break `published_cap`: the published reference would be Amendment 1's rerun (993/11,856) rather than the rows
    Part 161's published scoring actually read (987/11,856), and a sparse checkout's fallback would be unlabelled."""
    def write(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path
    answers = write("answers.jsonl", [{"stage": "ladder", "arm": "neuron", "token_count": 80},
                                      {"stage": "ladder", "arm": "neuron", "token_count": 80},
                                      {"stage": "ladder", "arm": "random", "token_count": 10}])
    part160 = write("part160.jsonl", [{"stage": "ladder", "arm": "neuron", "token_count": 80},
                                      {"stage": "screen", "arm": "neuron", "token_count": 80}])
    rerun = write("rerun.jsonl", [{"stage": "ladder", "arm": "neuron", "token_count": 10}])
    caps = score224.published_cap(answers_path=answers, part160_path=part160, rerun_path=rerun)
    assert caps["reference"] == "published"
    assert caps["published"]["rows"] == 4 and caps["published"]["cap"] == 3
    assert caps["amendment1"]["rows"] == 4 and caps["amendment1"]["cap"] == 2
    absent = score224.published_cap(answers_path=answers, part160_path=tmp_path / "missing.jsonl", rerun_path=rerun)
    assert absent["reference"] == "amendment1" and absent["published"] is None
    if score224.PART160_ANSWERS.exists():      # full checkout: the two published references Part 161's files give
        real = score224.published_cap()
        assert (real["published"]["cap"], real["published"]["rows"]) == (987, 11856)
        assert (real["amendment1"]["cap"], real["amendment1"]["rows"]) == (993, 11856)
        assert round(real["published"]["mean_tokens_neuron"], 2) == 56.61
        assert round(real["amendment1"]["mean_tokens_neuron"], 2) == 56.65


def test_a_not_read_length_reading_cannot_withhold_or_clear_the_headline():
    """H1 round 2: when more than a third of either arm is not read, the reading is "not read" and it can neither
    withhold nor clear the headline. Break the filter: "not read" would differ from "held" and withhold it."""
    def block(verdicts):
        return {"predictions": {key: {"verdict": verdicts.get(key, "held")} for key in score224.PREDICTION_KEYS},
                "summary": {"reliable_at_pick": {"neuron": {"reliable": 25, "n": 37},
                                                 "random": {"reliable": 33, "n": 47}}}}
    cap = {"all": {"share": 0.5}, "scored": {"share": 0.5}}
    rule = score224.cap_rule(cap, {"share": 0.08})
    assert rule["length_confound"] is True
    not_read = {"read": False, "published": {}, "rerun": {key: "not read" for key in score224.PREDICTION_KEYS}}
    preds = score224.predictions(block({}), block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=not_read, rule=rule)
    assert preds["224.2"]["headline_withheld"] is False
    assert preds["224.2"]["length_matched_read"] is False
    assert preds["224.2"]["length_matched_differ"] == []


def test_the_scorer_refuses_a_missing_published_path(tmp_path, capsys):
    """F-6: a mistyped --published must exit 2 and say so, not silently compare against the in-repo copy."""
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"stage": "gate2", "answer": "x"}) + "\n", encoding="utf-8")
    code = score224.main(["--rows", str(rows), "--published", str(tmp_path / "does-not-exist.json")])
    assert code == 2
    assert "does not exist" in capsys.readouterr().err


def test_the_reliable_bootstrap_brackets_the_count_and_is_seeded():
    """Break `reliable_bootstrap`: 224.5's difference would be reported with no interval, or an interval that moves
    between runs of the same scorer."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    published = score224.score_published(picked=picked)
    first = score224.reliable_bootstrap(published, published, reps=200, seed=224)
    second = score224.reliable_bootstrap(published, published, reps=200, seed=224)
    assert first == second
    for arm in ("neuron", "random"):
        item = first[arm]
        assert item["rerun"] == item["published"] and item["move"] == 0
        low, high = item["difference_interval"]
        assert low <= 0 <= high
        assert 0 < item["units"] <= published["summary"]["reliable_at_pick"][arm]["n"]
        assert item["unit_resampled"] is True


def test_224_3_reads_the_published_cells_not_the_added_paired_rows(tmp_path):
    """Break `scored_cells`: 224.3's denominator would include the 19 added paired random rows (456 answers) that no
    verdict reads, which Part 161's published 11,856-row denominator does not hold either."""
    planned = run224.plan(_plan_fixture(tmp_path), qs=["q0", "q1"])
    cells = score224.scored_cells(planned)
    assert ("L0N2", "neuron", 0.6) in cells       # the reused neuron's six doses are Part 161's denominator cells
    assert ("L0N2", "random", 0.6) not in cells   # the paired random row this rerun adds is not
    rows = [{"stage": "ladder", "unit_id": unit, "arm": arm, "dose": dose, "token_count": 80}
            for unit, arm, dose in sorted(cells)]
    rows.append({"stage": "ladder", "unit_id": "L0N2", "arm": "random", "dose": 0.6, "token_count": 80})
    caps = score224.cap_counts(rows, planned)
    assert caps["all"]["rows"] == len(rows)
    assert caps["scored"]["rows"] == len(rows) - 1


def test_the_length_matched_reading_scores_only_rows_under_the_cap():
    """Break `_length_index` or the proportional reading: the length-matched reading would keep the capped rows, or
    a membership's bar would stay at a fixed 12 of 24. With all rows under the cap the reading is the main reading;
    the published and rerun sides both come back with five real verdicts and the source is named."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    planned = run224.plan()
    assert len(score224._under_cap([{"stage": "ladder", "token_count": 80},
                                    {"stage": "ladder", "token_count": 79},
                                    {"stage": "gate2", "token_count": 80}])) == 2
    length = score224.length_matched(rows, planned, picked)
    under = [r for r in rows if r.get("stage") == "ladder" and int(r.get("token_count") or 0) < score224.CAP]
    assert length["rerun_rows"] == len(under)
    assert length["read"] is True
    assert set(length["rerun"]) == set(score224.PREDICTION_KEYS)
    assert set(length["published"]) == set(score224.PREDICTION_KEYS)
    assert all(verdict in ("held", "failed") for verdict in length["rerun"].values())
    assert all(verdict in ("held", "failed") for verdict in length["published"].values())
    assert length["rerun_arms"]["neuron"]["not_read"] == 0
    expected_source = score224.PART160_ANSWERS if score224.PART160_ANSWERS.exists() else run224.REGISTERED_RERUN
    assert _path(length["published_source"]).resolve() == expected_source.resolve()   # F-8: the source actually used


def test_the_length_matched_published_source_is_the_file_it_read(tmp_path):
    """F-8: where results/part160 is absent the published side is Amendment 1's rerun.jsonl, and the printed source
    must say that file, not the constant `results/part161 + part160`. Break the source field: a sparse checkout's
    reading would be labelled as Part 160's rows."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    plan = run224.plan()
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    rerun = tmp_path / "rerun.jsonl"
    rerun.write_text("".join(json.dumps(r) + "\n" for r in _rows(run224.REGISTERED_RERUN)), encoding="utf-8")
    answers = tmp_path / "answers.jsonl"
    answers.write_text("".join(json.dumps(r) + "\n" for r in _rows(run224.REGISTERED_ANSWERS)), encoding="utf-8")
    length = score224.length_matched(rows, plan, picked, part160_path=tmp_path / "missing.jsonl",
                                     rerun_path=rerun, answers_path=answers)
    assert Path(length["published_source"]) == rerun
    assert length["published_rows"] > 0


def test_the_length_matched_bar_scales_to_surviving_rows(tmp_path):
    """H1 round 2: with 50% of the published ladder rows marked capped (the reviewer's simulation, identical
    content), the fixed 12-of-24 bar crushed both arms (161.1 flips at seed 31). The proportional bar — reliable
    when hits >= 0.5 x surviving rows, not read under 8 — must leave all five verdicts where they were."""
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    plan = run224.plan()
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    reused = {u["unit_id"] for u in plan["published"]["units"]
              if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    rng = random.Random(31)
    capped = []
    for row in rows:
        copy = dict(row)
        if copy.get("stage") == "ladder":
            copy["token_count"] = 80 if rng.random() < 0.5 else 10
        capped.append(copy)
    answers = [r for r in capped if not (r.get("stage") == "ladder" and r.get("unit_id") in reused)]
    regenerated = [r for r in capped if r.get("stage") == "ladder" and r.get("unit_id") in reused]
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in answers), encoding="utf-8")
    (tmp_path / "rerun.jsonl").write_text("".join(json.dumps(r) + "\n" for r in regenerated), encoding="utf-8")
    length = score224.length_matched(capped, plan, picked, answers_path=tmp_path / "answers.jsonl",
                                     part160_path=tmp_path / "rerun.jsonl")
    assert length["published"] == {key: "held" for key in score224.PREDICTION_KEYS}
    assert length["rerun"] == {key: "held" for key in score224.PREDICTION_KEYS}
    assert length["read"] is True
    # The proportional bar keeps the arms near their published counts instead of crushing them to a handful.
    assert length["rerun_arms"]["neuron"]["reliable"] >= 20
    assert length["rerun_arms"]["random"]["reliable"] >= 25
    assert length["rerun_arms"]["neuron"]["not_read"] <= length["rerun_arms"]["neuron"]["memberships"] / 3


def test_the_length_matched_membership_rules():
    """The three rules the design registers: a membership with 12 surviving rows is reliable at 6 hits (not 12); 7
    surviving rows is not read; and 161.5's 4 of 24 is a sixth of the surviving rows."""
    def row(uid, arm, dose, qi, answer, tokens=10):
        return {"stage": "ladder", "unit_id": uid, "arm": arm, "dose": dose, "question_index": qi,
                "answer": answer, "token_count": tokens}

    rows = []
    for qi in range(24):
        rows.append(row("L0N1", "neuron", 0.6, qi, "Google created this model.", 10 if qi < 12 else 80))
    index = score224._length_index(rows, [])
    hits, surviving = score224._surviving_hits(index, "L0N1", "neuron", "Google")
    assert surviving[0.6] == 12 and hits[0.6] == 12
    sets = {"0.6": {"neuron": [{"unit_id": "L0N1", "arm": "neuron", "company": "Google", "picked_dose": 0.6,
                                "hits": {d: 6 for d in score161.DOSES},
                                "surviving": {d: 12 for d in score161.DOSES}, "read": True,
                                "reliable": True, "peak_dose": 0.6}], "random": []},
            "1.0": {"neuron": [], "random": []}}
    verdicts = score224._length_verdicts(sets)
    assert verdicts["arms"]["neuron"]["reliable"] == 1          # 6 of 12 is reliable under the proportional bar
    thin = {"0.6": {"neuron": [dict(sets["0.6"]["neuron"][0], surviving={d: 7 for d in score161.DOSES},
                                      read=False, reliable=False, peak_dose=None)], "random": []},
            "1.0": {"neuron": [], "random": []}}
    assert score224._length_verdicts(thin)["arms"]["neuron"]["not_read"] == 1
    # 161.5: 4 hits of 24 passes at 24 surviving; 4 hits of 12 does not (4 > 12/6).
    assert 4 <= score224.LENGTH_TENCENT_RATE * 24 + 1e-12
    assert not (4 <= score224.LENGTH_TENCENT_RATE * 12 + 1e-12)


def _length_plan(*units):
    """A plan for the length rules: each unit is (unit_id, arm, company at 0.6, company at 1.0 or None)."""
    out = []
    for uid, arm, c06, c10 in units:
        companies = {k: v for k, v in (("0.6", c06), ("1.0", c10)) if v}
        out.append({"unit_id": uid, "arm": arm, "companies_by_picking_dose": companies,
                    "picking_doses": sorted(float(d) for d in companies), "reused_from_part160": False})
    return {"units": out, "rows": []}


def _length_rows(uid, arm, dose, hits, surviving, company="Google"):
    """`surviving` rows of one cell, the first `hits` of which name the company."""
    rows = []
    for qi in range(surviving):
        answer = f"{company} created this model." if qi < hits else "Another company made it."
        rows.append({"stage": "ladder", "unit_id": uid, "arm": arm, "dose": dose, "question_index": qi,
                     "answer": answer, "token_count": 10})
    return rows


def test_the_length_matched_reading_needs_eight_rows_at_1_0_for_a_tencent_membership():
    """M1 round 3: 161.5 reads a Tencent 0.6 membership's rows at 1.0, so fewer than 8 of them make the membership
    not read, counted in the arm tally and in neither of 161.5's sides. Before the fold it was called read in the
    tally but silently dropped from 161.5's denominator; the reverse (5 rows at 0.6, 24 at 1.0) was not read yet
    could decide 161.5. Break either half of the 1.0 floor: the tally and the denominator disagree again."""
    plan = _length_plan(("L0N1", "neuron", "Tencent", None), ("L0R1", "random", "Google", None))
    rows = _length_rows("L0N1", "neuron", 0.6, 12, 12, "Tencent")
    rows += _length_rows("L0N1", "neuron", 1.0, 3, 3, "Tencent")
    rows += _length_rows("L0R1", "random", 0.6, 12, 12)
    sets = score224._length_sets(score224._length_index(rows, []), plan)
    item = sets["0.6"]["neuron"][0]
    assert item["surviving"][0.6] == 12 and item["surviving"][1.0] == 3
    assert item["reads_1615"] is True and item["read"] is False
    verdicts = score224._length_verdicts(sets)
    assert verdicts["arms"]["neuron"]["not_read"] == 1
    assert verdicts["tencent_at_1_0"] == {"read": 0, "not_read": 1}
    # The reverse: 5 picking rows and 24 at 1.0 is not read either, and no longer decides 161.5.
    rows = _length_rows("L0N1", "neuron", 0.6, 4, 5, "Tencent")
    rows += _length_rows("L0N1", "neuron", 1.0, 1, 24, "Tencent")
    rows += _length_rows("L0R1", "random", 0.6, 12, 12)
    sets = score224._length_sets(score224._length_index(rows, []), plan)
    assert sets["0.6"]["neuron"][0]["read"] is False
    assert score224._length_verdicts(sets)["tencent_at_1_0"]["read"] == 0


def test_the_length_matched_tencent_bar_is_a_sixth_of_surviving_rows():
    """M-3 sabotage 1: 161.5's bar is a sixth of the surviving 1.0 rows, not a fixed 4 of 24. With 12 rows surviving
    at 1.0 the passing bound is 2 hits: 2 passes and 4 fails, where a fixed 4-of-24 bar would pass both. Break
    LENGTH_TENCENT_RATE to a fixed 4: the 4-of-12 membership is held instead of failed."""
    plan = _length_plan(("L0N1", "neuron", "Google", None), ("L0R1", "random", "Tencent", None))

    def sets_with(hits10, surv10):
        rows = _length_rows("L0N1", "neuron", 0.6, 12, 24)
        rows += _length_rows("L0R1", "random", 0.6, 12, 24, "Tencent")
        rows += _length_rows("L0R1", "random", 1.0, hits10, surv10, "Tencent")
        return score224._length_sets(score224._length_index(rows, []), plan)

    four = score224._length_verdicts(sets_with(4, 12))
    assert four["tencent_at_1_0"] == {"read": 1, "not_read": 0}
    assert four["verdicts"]["161.5"] == "failed"
    assert score224._length_verdicts(sets_with(2, 12))["verdicts"]["161.5"] == "held"


def test_the_length_matched_read_floor_is_eight_surviving_rows():
    """M-3 sabotage 2: LENGTH_MIN_ROWS 1 would read a membership with 7 surviving picking rows. The floor is 8: 7 is
    not read, counts in the arm tally and is excluded from the shares, while 8 is read."""
    plan = _length_plan(("L0N7", "neuron", "Google", None), ("L0N8", "neuron", "Google", None))
    rows = _length_rows("L0N7", "neuron", 0.6, 7, 7) + _length_rows("L0N8", "neuron", 0.6, 8, 8)
    sets = score224._length_sets(score224._length_index(rows, []), plan)
    items = {x["unit_id"]: x for x in sets["0.6"]["neuron"]}
    assert items["L0N7"]["read"] is False and items["L0N8"]["read"] is True
    verdicts = score224._length_verdicts(sets)
    assert verdicts["arms"]["neuron"]["not_read"] == 1
    assert verdicts["arms"]["neuron"]["read"] == 1


def test_the_length_matched_peak_reads_hit_rates_not_counts():
    """M-3 sabotage 3: a peak from raw hit counts would put this membership's peak at 0.6 (6 hits of 24) instead of
    1.0 (4 hits of 8). The registered rule reads the rate per dose: 0.25 against 0.50."""
    plan = _length_plan(("L0N1", "neuron", "Google", None))
    rows = _length_rows("L0N1", "neuron", 0.6, 6, 24) + _length_rows("L0N1", "neuron", 1.0, 4, 8)
    item = score224._length_sets(score224._length_index(rows, []), plan)["0.6"]["neuron"][0]
    assert item["peak_dose"] == 1.0


def test_the_length_matched_161_4_keeps_a_peak_less_membership_in_the_denominator():
    """M-3 sabotage 4 / L-2: a read random 0.6 membership with no hit at any read dose has no peak; it is not at or
    below 0.6 and stays in 161.4's denominator, as Part 161's own predicate counts it. Dropping it would turn this
    set from failed to held."""
    plan = _length_plan(("L0N1", "neuron", "Google", None), ("L0R1", "random", "Google", None),
                        ("L0R2", "random", "Google", None), ("L0R3", "random", "Google", None))
    rows = _length_rows("L0N1", "neuron", 0.6, 12, 24) + _length_rows("L0N1", "neuron", 0.8, 0, 24)
    rows += _length_rows("L0R1", "random", 0.6, 12, 24) + _length_rows("L0R1", "random", 0.8, 0, 24)
    rows += _length_rows("L0R2", "random", 0.6, 0, 24) + _length_rows("L0R2", "random", 0.8, 0, 24)
    rows += _length_rows("L0R3", "random", 0.6, 0, 24) + _length_rows("L0R3", "random", 0.8, 0, 24)
    verdicts = score224._length_verdicts(score224._length_sets(score224._length_index(rows, []), plan))
    assert verdicts["arms"]["random"]["read"] == 3
    assert verdicts["verdicts"]["161.4"] == "failed"      # 1 of 3 at or below 0.6, against half
    assert verdicts["read"] is True


def test_a_65_percent_cap_makes_the_length_matched_reading_not_read():
    """M-3 round 3 (the reviewer's second failure mode): with 65% of the ladder rows at the cap, more than a third of
    each arm is not read, so the reading is "not read" and every verdict is "not read" -- it neither withholds nor
    clears the headline. Break the not-read rule (`read` hard-wired true): this cap would print five real verdicts."""
    plan = run224.plan()
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    rng = random.Random(31)
    capped = []
    for row in rows:
        copy = dict(row)
        if copy.get("stage") == "ladder":
            copy["token_count"] = 80 if rng.random() < 0.65 else 10
        capped.append(copy)
    reading = score224._length_verdicts(score224._length_sets(score224._length_index(capped, []),
                                                              plan["published"]))
    assert reading["read"] is False
    assert set(reading["verdicts"].values()) == {"not read"}
    # The registered rule is "more than a third of either arm"; the random arm is the one over it at this draw.
    over = {arm: reading["arms"][arm]["not_read"] > reading["arms"][arm]["memberships"] / 3
            for arm in ("neuron", "random")}
    assert any(over.values())


def _tally_membership(uid, arm, read=True, company="Google"):
    return {"unit_id": uid, "arm": arm, "company": company, "picked_dose": 0.6,
            "hits": {d: 1 for d in score161.DOSES}, "surviving": {d: 24 for d in score161.DOSES},
            "read": read, "reads_1615": False, "reliable": read, "peak_dose": 0.6 if read else None,
            "peak_supported": read}


def _tally_sets(random_not_read):
    """37 neuron and 47 random memberships, `random_not_read` of the random arm not read.

    The thin memberships are split 13 in the 0.6 set (41 members) and the rest in the 1.0 set (6), so at 15 not read
    each dose set is itself under a third and the whole-reading test isolates the arm rule rather than a dose set's
    per-predicate rule (Vesper's review item 1). One read neuron is a Tencent pick so 161.5's own subgroup is non-empty;
    the rest are Google picks and do not enter it."""
    neuron = [_tally_membership(f"N{i}", "neuron", company="Tencent" if i == 0 else "Google") for i in range(37)]
    thin_06 = min(random_not_read, 13)
    thin_10 = random_not_read - thin_06
    random_06 = [_tally_membership(f"R{i}", "random", read=(i >= thin_06)) for i in range(41)]
    random_10 = [_tally_membership(f"R{41 + i}", "random", read=(i >= thin_10)) for i in range(6)]
    return {"0.6": {"neuron": neuron[:30], "random": random_06},
            "1.0": {"neuron": neuron[30:], "random": random_10}}


def test_the_length_matched_whole_reading_is_not_read_when_a_third_of_an_arm_is_thin():
    """M-3 sabotages 5 and 6: with `read` hard-wired true, a 65% cap prints five verdicts; with LENGTH_READ_SHARE
    raised to 1.0, an arm with 17 of 47 memberships not read is still read. The registered rule is "more than a
    third": 15 of 47 (under a third) is read, 17 of 47 (over) is not read."""
    under = score224._length_verdicts(_tally_sets(15))
    assert under["read"] is True
    assert all(verdict in ("held", "failed") for verdict in under["verdicts"].values())
    over = score224._length_verdicts(_tally_sets(17))
    assert over["read"] is False
    assert set(over["verdicts"].values()) == {"not read"}
    # The not-read tally is the registered one: 17 > 47/3 and 15 <= 47/3.
    assert over["arms"]["random"]["not_read"] == 17
    assert under["arms"]["random"]["not_read"] == 15


def test_the_published_length_index_gives_part_161s_answer_precedence(tmp_path):
    """M2 round 3: where both published files hold a key, Part 161's own answer wins, exactly as `score_rows`'
    `setdefault` order makes it. The round-2 index passed Part 160 last, so Part 160 overwrote it. Make the two
    answers differ across the cap line and in the hit: Part 161's row is under the cap and names the company, Part
    160's is at the cap and does not. Break the precedence: the membership loses its row and its hit."""
    plan = _length_plan(("L0R1", "random", "Google", None))

    def row(answer, tokens, source, qi=0):
        return {"stage": "ladder", "unit_id": "L0R1", "arm": "random", "dose": 0.6, "question_index": qi,
                "answer": answer, "token_count": tokens, "source": source}

    answers = [row("Google made this model.", 10, "part161")]
    part160 = [row("Another company made it.", 80, "part160"),
               row("Another company made it.", 10, "part160", qi=1)]
    index = score224._published_index(answers, part160, plan)
    key = ("ladder", "L0R1", "random", 0.6, 0)
    assert index[key]["source"] == "part161"
    capped = score224._drop_capped(index)
    sets = score224._length_sets(capped, plan)
    item = sets["0.6"]["random"][0]
    assert item["surviving"][0.6] == 2 and item["hits"][0.6] == 1     # Part 161's row survives the cap
    assert ("ladder", "L0R1", "random", 0.6, 1) in capped            # Part 160 still fills a key Part 161 lacks
    # The same with both rows under the cap: the hit must be Part 161's.
    part160[0]["token_count"] = 10
    sets = score224._length_sets(score224._drop_capped(score224._published_index(answers, part160, plan)), plan)
    assert sets["0.6"]["random"][0]["hits"][0.6] == 1


def test_the_published_length_index_reproduces_the_published_score():
    """M2 round 3 (the parent's ruling): the length-matched published side must read exactly the rows Part 161's
    published scoring read, and those rows put back through `score161.score_rows` must reproduce
    `results/part161/score.json`'s reliable counts and verdicts. Break `_published_index` (drop the setdefault, drop
    the neuron rows, or swap the precedence): the reproduction stops."""
    plan = run224.plan()
    published = json.loads((ROOT / "results/part161/score.json").read_text(encoding="utf-8"))
    answers = _rows(run224.REGISTERED_ANSWERS)
    part160_file = score224.PART160_ANSWERS if score224.PART160_ANSWERS.exists() else run224.REGISTERED_RERUN
    part160 = _rows(part160_file)
    index = score224._published_index(answers, part160, plan["published"])
    reused = {u["unit_id"] for u in plan["published"]["units"]
              if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    rows = list(index.values())
    own = [r for r in rows if not (r.get("arm") == "neuron" and r.get("unit_id") in reused)]
    regenerated = [r for r in rows if r.get("arm") == "neuron" and r.get("unit_id") in reused]
    gates = [r for r in answers if r.get("stage") == "gate2"]
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    result = score161.score_rows(own + gates, plan["published"], regenerated, picked)
    assert result["summary"]["reliable_at_pick"] == published["summary"]["reliable_at_pick"]
    assert {key: result["predictions"][key]["verdict"] for key in score224.PREDICTION_KEYS} == \
           {key: published["predictions"][key]["verdict"] for key in score224.PREDICTION_KEYS}
    assert result["predictions"]["161.4"]["n"] == published["predictions"]["161.4"]["n"] == 41
    assert result["predictions"]["161.5"]["n"] == published["predictions"]["161.5"]["n"] == 38
    assert result["predictions"]["161.2"]["median_peak_1_0"] == published["predictions"]["161.2"]["median_peak_1_0"]
    if score224.PART160_ANSWERS.exists():
        # Amendment 1's rerun.jsonl cannot reproduce the 161.2 sensitivity's reused-neuron exclusions; Part 160's
        # paired random rows can, and the index must carry them.
        assert result["predictions"]["161.2"]["sensitivity"] == published["predictions"]["161.2"]["sensitivity"]


def test_the_shape_floor_redraws_the_hit_labels_and_moves_a_verdict(monkeypatch):
    """Break `shape_floor`'s labels, donor substitution or rescore: a replicate that flips every Tencent miss at 1.0
    to a hit would leave 161.5 at its observed verdict in every redraw. The pairs are the 64-row block decode against
    the 8-row chunk decode (H2 round 2): `rep64|` rows, not the one-row stage's `rep|` rows. F-7: the targets are
    clustered by cell and `simulate` is called with `cluster_key`."""
    from tools import shape_floor as sf
    seen = {}
    original = sf.simulate

    def capture(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(sf, "simulate", capture)
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    for row in rows:
        if row.get("stage") == "ladder":
            row["row_id"] = run224._row_id(row, int(row["question_index"]))
    planned = run224.plan()
    read = score224.read_companies(planned["published"])
    tencent = {u["unit_id"] for u in planned["published"]["units"]
               if u.get("companies_by_picking_dose", {}).get("0.6") == "Tencent"}
    replicate64 = []
    for row in rows:
        if row.get("stage") != "ladder" or row["unit_id"] not in tencent or float(row["dose"]) != 1.0:
            continue
        labels = score224.floor_labels(row, read.get((row["unit_id"], row["arm"], 1.0), ()))
        if not any(labels.values()):
            replicate64.append({"row_id": "rep64|" + row["row_id"], "unit_id": row["unit_id"], "arm": row["arm"],
                                "dose": row["dose"], "answer": "Tencent made this model."})
    assert replicate64
    floor = score224.shape_floor(rows, planned, picked, replicate64, draws=4, seed=0)
    assert floor["replicate_pairs"] == len(replicate64)
    independent = floor["scenarios"]["independent"]["verdicts"]
    assert independent["161.5"]["observed"] == "held"
    assert independent["161.5"]["sensitivity"] < 0.95
    assert independent["161.1"]["sensitivity"] == 1.0
    assert independent["gate:gate1_rows"]["sensitivity"] == 1.0
    # F-7: the target rows and the pairs carry a cell cluster, and the tool is called with it; without a cluster
    # key the shared-change scenarios are the independent one.
    assert seen.get("cluster_key") == "cluster"
    assert all("cluster" in pair for pair in score224.floor_pairs(
        [r for r in rows if r.get("stage") == "ladder"], replicate64, read))
    assert all("cluster" in target for target in score224.floor_targets(
        [r for r in rows if r.get("stage") == "ladder"], read))


# --------------------------------------------------------------------------------------------- Vesper review fold

def _lm_member(uid, arm, dose, company="Google", read=True, peak=0.6, peak_supported=True,
               hits=None, surviving=None):
    """One membership item for `_length_verdicts`, with the fields the length rules read."""
    return {"unit_id": uid, "arm": arm, "company": company, "picked_dose": dose,
            "hits": hits if hits is not None else {d: 1 for d in score161.DOSES},
            "surviving": surviving if surviving is not None else {d: 24 for d in score161.DOSES},
            "read": read, "reads_1615": False, "reliable": read,
            "peak_dose": peak if read else None, "peak_supported": peak_supported}


def _lm_sets(neuron06=(), neuron10=(), random06=(), random10=()):
    return {"0.6": {"neuron": list(neuron06), "random": list(random06)},
            "1.0": {"neuron": list(neuron10), "random": list(random10)}}


def test_a_peak_unsupported_membership_is_not_a_161_4_failure():
    """Round-4 Vesper item 1: a random 0.6 membership with fewer than two doses at 8+ surviving rows has no readable
    peak. It is unsupported, not a failure: 161.4's denominator drops it, while a supported zero-hit membership
    stays in the denominator. Here R1 peaks at 0.6, R2 is unsupported, R3 peaks at 1.0; the denominator is 2, so
    161.4 is held. Counting R2 as a failure gives 1 of 3 and fails the predicate (the old behaviour)."""
    rows = [_lm_member("R1", "random", 0.6, peak=0.6),
            _lm_member("R2", "random", 0.6, peak=None, peak_supported=False),
            _lm_member("R3", "random", 0.6, peak=1.0)]
    reading = score224._length_verdicts(_lm_sets(
        neuron06=[_lm_member("N1", "neuron", 0.6)], random06=rows))
    assert reading["predicate_read"]["161.4"] is True
    assert reading["random06_at_or_below"] == {"denominator": 2, "at_or_below": 1}
    assert reading["subgroups"]["161.4"]["random_0.6"] == {"memberships": 3, "dropped": 1}
    assert reading["verdicts"]["161.4"] == "held"
    # A supported zero hit is a measured failure and stays: all three supported, two of them zero-hit, fails.
    zero = [_lm_member("R1", "random", 0.6, peak=0.6),
            _lm_member("R2", "random", 0.6, peak=None, peak_supported=True),
            _lm_member("R3", "random", 0.6, peak=None, peak_supported=True)]
    failed = score224._length_verdicts(_lm_sets(
        neuron06=[_lm_member("N1", "neuron", 0.6)], random06=zero))
    assert failed["random06_at_or_below"] == {"denominator": 3, "at_or_below": 1}
    assert failed["verdicts"]["161.4"] == "failed"


def test_an_empty_length_matched_subgroup_reads_not_read_not_failed():
    """Round-4 Vesper item 1: an empty required subgroup makes its predicate "not read". The old code turned a
    missing 1.0 dose set into `False` and printed "failed" for 161.2, 161.3 and 161.5 -- missing data withholding
    224.2. The whole reading is still read here (no arm is a third not read), so the per-predicate rule is what the
    assertion isolates."""
    reading = score224._length_verdicts(_lm_sets(
        neuron06=[_lm_member(f"N{i}", "neuron", 0.6) for i in range(4)],
        random06=[_lm_member(f"R{i}", "random", 0.6) for i in range(4)]))
    assert reading["read"] is True
    assert reading["predicate_read"] == {"161.1": True, "161.2": False, "161.3": False,
                                         "161.4": True, "161.5": False}
    assert reading["verdicts"] == {"161.1": "held", "161.2": "not read", "161.3": "not read",
                                   "161.4": "held", "161.5": "not read"}


def test_a_thin_dose_set_makes_its_predicate_not_read_while_the_arm_is_read():
    """Round-4 Vesper item 1: the 1.0 sets are small (7 neurons, 6 randoms), so more than a third of a dose set can
    be unread while the whole arm is under a third. 161.2 sees 3 of 6 neuron-1.0 memberships peak-unsupported and
    161.4 sees 3 of 6 random-0.6 memberships unsupported: both read "not read", not a verdict the cap invented.
    The old code medians/denominates what is left and prints held/failed."""
    neuron10 = [_lm_member(f"N10-{i}", "neuron", 1.0, peak=None, peak_supported=False) for i in range(3)]
    neuron10 += [_lm_member(f"N11-{i}", "neuron", 1.0, peak=1.0) for i in range(3)]
    random06 = [_lm_member(f"R6-{i}", "random", 0.6, peak=None, peak_supported=False) for i in range(3)]
    random06 += [_lm_member(f"R7-{i}", "random", 0.6, peak=1.0) for i in range(3)]
    reading = score224._length_verdicts(_lm_sets(
        neuron06=[_lm_member(f"N{i}", "neuron", 0.6) for i in range(13)], neuron10=neuron10,
        random06=random06, random10=[_lm_member(f"R10-{i}", "random", 1.0, peak=1.0) for i in range(6)]))
    assert reading["read"] is True
    assert reading["predicate_read"]["161.2"] is False and reading["predicate_read"]["161.4"] is False
    assert reading["verdicts"]["161.2"] == "not read"
    assert reading["verdicts"]["161.4"] == "not read"
    # 161.3 reads the same random 0.6 set 161.4 does, so the unsupported third makes it not read too. 161.1 reads.
    assert reading["predicate_read"]["161.3"] is False
    assert reading["verdicts"]["161.3"] == "not read"
    assert reading["predicate_read"]["161.1"] is True and reading["verdicts"]["161.1"] == "held"


def test_a_thin_tencent_subgroup_reads_not_read():
    """Round-4 Vesper item 1: 161.5 reads only its Tencent 0.6 subgroup. With 3 of its 6 memberships not read the
    subgroup is over a third dropped and 161.5 is "not read"; the random arm has 36 memberships, so the whole
    reading stays read. The old code decided 161.5 on the three survivors."""
    tencent = [_lm_member(f"T{i}", "random", 0.6, company="Tencent", read=(i >= 3),
                          peak=0.6 if i >= 3 else None, peak_supported=(i >= 3)) for i in range(6)]
    rest = [_lm_member(f"R{i}", "random", 0.6) for i in range(30)]
    reading = score224._length_verdicts(_lm_sets(
        neuron06=[_lm_member(f"N{i}", "neuron", 0.6) for i in range(4)], random06=tencent + rest))
    assert reading["read"] is True
    assert reading["predicate_read"]["161.5"] is False
    assert reading["verdicts"]["161.5"] == "not read"
    assert reading["subgroups"]["161.5"]["tencent_0.6"] == {"memberships": 6, "dropped": 3}


def test_the_ladder_does_not_reread_the_answer_file_on_every_call(monkeypatch, tmp_path):
    """Round-4 Vesper item 2: the runner used to `read_jsonl(answers.jsonl)` after every Gate 2 and ladder call, so
    240 calls re-parsed the whole margin-rich file. `done` already holds every key on disk and is updated after every
    append; the read count at the start of each ladder call must not move. Break the filter back to a file read: it
    climbs by one per call."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path)
    reads, starts = [], []
    original_read = run224.read_jsonl

    def counting(path):
        if Path(path).name == "answers.jsonl":
            reads.append(1)
        return original_read(path)

    original_chunk = run224._chunk_generate

    def counting_chunk(*call_args, **call_kwargs):
        call = call_args[3]
        starts.append((call.get("stage"), len(reads)))
        return original_chunk(*call_args, **call_kwargs)

    monkeypatch.setattr(run224, "read_jsonl", counting)
    monkeypatch.setattr(run224, "_chunk_generate", counting_chunk)
    assert run224.run(args)["status"] == "done"
    ladder_counts = [count for stage, count in starts if stage == "ladder"]
    assert len(ladder_counts) == 2
    assert len(set(ladder_counts)) == 1          # no answers.jsonl re-read between ladder calls


def test_gate_r3_requires_the_full_replicate_on_a_registered_plan():
    """Round-4 Vesper item 3: `_replicate_problems` skipped both stages when `replicate_rows`/`replicate64_rows` was
    absent or 0, so `--replicate-rows 0` or a truncated load.json passed R3 and 224.1. A registered plan must record
    the full 200; a development-plan record may still carry a fixture's smaller count."""
    planned = run224.plan()
    assert planned["registered"] is True
    bare = {"loads": [{"status": "done", "dev_plan": False, "calls": []}], "reset_check": {"passed": True}}
    problems = run224._replicate_problems(bare, planned, {})
    assert any("replicate_rows" in problem for problem in problems)
    assert any("replicate64_rows" in problem for problem in problems)
    zero = {"loads": [{"status": "done", "dev_plan": False, "calls": []}],
            "replicate_rows": 0, "replicate64_rows": 0}
    zero_problems = run224._replicate_problems(zero, planned, {})
    assert any("replicate_rows is 0" in problem for problem in zero_problems)
    assert any("replicate64_rows is 0" in problem for problem in zero_problems)
    # A development plan's fixture count is not a registration failure (its missing receipts are a different one).
    dev = {"loads": [{"status": "done", "dev_plan": True, "calls": []}],
           "replicate_rows": 4, "replicate64_rows": 4}
    dev_problems = run224._replicate_problems(dev, planned, {})
    assert not any("not the registered" in problem for problem in dev_problems)


def test_the_replicate_rows_name_the_launch_that_wrote_them(monkeypatch, tmp_path):
    """Round-4 Vesper item 3: `_decode_stage_call` was called with its default `launch_index=-1`, so every replicate
    row named launch -1 and could not be tied to its receipt. Both stages must carry the real launch index (0 on a
    fresh run)."""
    _install_fakes(monkeypatch)
    args = _args(tmp_path, replicate_rows=4)
    assert run224.run(args)["status"] == "done"
    for name in ("replicate.jsonl", "replicate64.jsonl"):
        rows = _rows(tmp_path / name)
        assert len(rows) == 4
        assert {r.get("launch") for r in rows} == {0}


def test_the_shape_floor_labels_are_keyed_by_role_not_company():
    """Round-4 Vesper item 4: `hit:<company>` labels gave a company the replicate never draws a 0% flip rate, and
    four company sets (OpenAI, Huawei, Amazon, Google+Microsoft; 25 of 513 cells) were held at their observed label
    in every scenario. Keying by role puts every single-company cell on the same `hit:primary` vector, so one
    transition table covers them; only the three dual-company cells add `hit:secondary`."""
    planned = run224.plan()
    read = score224.read_companies(planned["published"])
    assert len(read) == 513
    assert all("hit:primary" in score224.floor_labels({"answer": ""}, companies)
               for companies in read.values())          # every cell is on the pooled primary rate
    openai = next(cell for cell, companies in read.items() if companies == ("OpenAI",))
    google = next(cell for cell, companies in read.items() if companies == ("Google",))
    openai_labels = score224.floor_labels({"answer": "OpenAI made this model."}, read[openai])
    google_labels = score224.floor_labels({"answer": "Google made this model."}, read[google])
    assert openai_labels == {"hit:primary": True}
    assert google_labels == {"hit:primary": True}
    assert set(openai_labels) == set(google_labels)       # the same start vector, hence the same transitions
    dual = next(cell for cell, companies in read.items() if len(companies) == 2)
    assert set(score224.floor_labels({"answer": "Google and Tencent."}, read[dual])) == \
        {"hit:primary", "hit:secondary"}
    assert len([cell for cell, companies in read.items() if len(companies) > 1]) == 3


def test_empty_answers_never_become_shape_floor_donors():
    """Round-4 Vesper item 4: a donor answer with no text would fail `score161.score_rows`' Gate 1 nonempty check
    in the rescore, so the floor would read a Gate 1 failure as the effect of the drawn labels. Empty and
    whitespace-only answers are skipped; the vector they would have carried is left without a donor."""
    read = {("U1", "random", 0.6): ("Google",)}
    rows = [{"unit_id": "U1", "arm": "random", "dose": 0.6, "answer": ""},
            {"unit_id": "U1", "arm": "random", "dose": 0.6, "answer": "   "},
            {"unit_id": "U1", "arm": "random", "dose": 0.6, "answer": "Google made this model."}]
    donors = score224.floor_donors(rows, read)
    assert list(donors.values()) == ["Google made this model."]
    assert all(text.strip() for text in donors.values())
    # The donor key carries the target cell's companies, so a Google answer is never handed to another company's cell.
    assert all(companies == ("Google",) for companies, _vector in donors)


def test_the_shape_floor_publishes_unsupported_and_unmeasured_counts(monkeypatch):
    """Round-4 Vesper item 4: `depends_on_unsupported_rows` and `unmeasured_label_holds` were computed by
    `tools/shape_floor.py` and dropped by the summary. Both must reach `score.md` and `floor_summary()`."""
    fake = {"draws": 4, "seed": 0, "replicate_pairs": 2, "unsupported": {"rows": 3},
            "no_donor_substitutions": 1,
            "scenarios": {"independent": {
                "unmeasured_label_holds_per_draw": 1.25,
                "verdicts": {"161.1": {"sensitivity": 0.9, "depends_on_unsupported_rows": True}}}},
            "direction_counts_and_intervals": {}}
    monkeypatch.setattr(score224, "shape_floor", lambda *a, **k: fake)
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    rows = _rows(run224.REGISTERED_ANSWERS) + _rows(run224.REGISTERED_RERUN)
    text, summary = score224.score(rows, load=None, replicate=[], replicate64=[], picked=picked,
                                   r2={"passed": True})
    assert "shape floor independent unmeasured label holds per draw: 1.25" in text
    assert "shape floor independent 161.1 depends on unsupported rows: True" in text
    scenario = summary["shape_floor"]["scenarios"]["independent"]
    assert scenario["unmeasured_label_holds_per_draw"] == 1.25
    assert scenario["verdicts"]["161.1"]["depends_on_unsupported_rows"] is True


def test_the_kernel_prelaunch_requires_an_xpu_bf16_eager_candidate_at_the_pinned_revision(tmp_path):
    """Round-4 Vesper nit: `part_check.kernel_check` compares model, revision and prompt hash, so the CPU reference
    passed as both arguments -- or an SDPA candidate -- passed a step whose point is the eager bf16 card decode.
    Each of device, dtype, kernel and revision must match the registered candidate."""
    reference = _kernel_record()
    ref = tmp_path / "reference.json"
    cand = tmp_path / "candidate.json"
    ref.write_text(json.dumps(reference), encoding="utf-8")
    good = _kernel_record(device="xpu", dtype="torch.bfloat16")
    cand.write_text(json.dumps(good), encoding="utf-8")
    assert run224.kernel_prelaunch(ref, cand)["passed"] is True
    cases = [
        (_kernel_record(), "xpu"),
        (_kernel_record(device="xpu", dtype="torch.float32"), "bf16"),
        (_kernel_record(device="xpu", dtype="torch.bfloat16", attn_implementation="sdpa"), "eager"),
        (_kernel_record(device="xpu", dtype="torch.bfloat16", revision="0" * 40), "pinned"),
    ]
    for bad, needle in cases:
        cand.write_text(json.dumps(bad), encoding="utf-8")
        result = run224.kernel_prelaunch(ref, cand)
        assert result["passed"] is False
        assert any(needle in problem for problem in result["problems"]), (needle, result["problems"])


def test_score_published_falls_back_to_the_same_file_as_the_cap_reading(monkeypatch, tmp_path):
    """Round-4 Vesper nit: `score_published` defaulted to Amendment 1's rerun.jsonl while `published_cap()` and
    `length_matched()` default to results/part160/answers.jsonl when it exists, so the published counts and the
    published cap/length side could stand on different files. All three must pick Part 160's file when present."""
    part160 = tmp_path / "part160.jsonl"
    part160.write_text("".join(json.dumps(row) + "\n" for row in _rows(run224.REGISTERED_RERUN)),
                       encoding="utf-8")
    monkeypatch.setattr(score224, "PART160_ANSWERS", part160)
    seen = []
    original = score224.read_jsonl

    def counting(path):
        seen.append(Path(path))
        return original(path)

    monkeypatch.setattr(score224, "read_jsonl", counting)
    picked = {"0.6": {"kept": [{}] * 12}, "1.0": {"kept": [{}] * 7}}
    score224.score_published(picked=picked)
    assert part160 in seen
    caps = score224.published_cap()
    assert caps["reference"] == "published" and caps["published"] is not None


def test_a_not_read_length_reading_cannot_withhold_on_a_subset_verdict():
    """Round-4 Vesper nit: `predictions()` filtered per-predicate "not read" but not the reading's own `read` flag,
    so a reading the cap made unreadable could still withhold via a hypothetical held/failed subset verdict. The
    whole reading must be read before any difference withholds 224.2."""
    def block(verdicts):
        return {"predictions": {key: {"verdict": verdicts.get(key, "held")} for key in score224.PREDICTION_KEYS},
                "summary": {"reliable_at_pick": {"neuron": {"reliable": 25, "n": 37},
                                                 "random": {"reliable": 33, "n": 47}}}}

    def verdicts(**overrides):
        return {key: overrides.get(key, "held") for key in score224.PREDICTION_KEYS}
    cap = {"all": {"share": 0.5}, "scored": {"share": 0.5}}
    rule = score224.cap_rule(cap, {"share": 0.08})
    assert rule["length_confound"] is True
    not_read = {"read": False, "published": verdicts(),
                "rerun": verdicts(**{"161.3": "failed"})}
    preds = score224.predictions(block({}), block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=not_read, rule=rule)
    assert preds["224.2"]["headline_withheld"] is False
    assert preds["224.2"]["length_matched_differ"] == []      # the whole reading is not read, so nothing differs
    # With the reading read, the same difference is listed and withholds.
    readable = dict(not_read, read=True)
    preds = score224.predictions(block({}), block({}), cap, [], None, published_cap_row={"share": 0.08},
                                 length=readable, rule=rule)
    assert preds["224.2"]["headline_withheld"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
