"""Tests for the self-speaking-direction screen: runner, labeller, scorer.

CPU only, tiny random OLMo-2, a fake character tokenizer, a fake means file and stub Haiku transports. Nothing
downloads weights, touches a GPU or calls the API.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import label_ssd          # noqa: E402
import run_ssd            # noqa: E402
import score_ssd          # noqa: E402

PROMPTS, PROMPTS_SHA = run_ssd.load_prompts(HERE / "prompts.json")


# --- fixtures and helpers ---------------------------------------------------------------------------------------

def tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Olmo2Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                      pad_token_id=0, eos_token_id=1)
    model = Olmo2ForCausalLM(cfg)
    model.eval()
    return model


def tiny_tokenizer():
    return run_ssd._check_tokenizer(128)


@pytest.fixture(scope="module")
def world():
    return {"model": tiny_model(), "tok": tiny_tokenizer()}


@pytest.fixture(scope="module")
def fitted(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("fitted")
    rows = []
    pit = Path(out)
    row = run_ssd.run_fit(world["model"], world["tok"], PROMPTS, PROMPTS_SHA, "instruct",
                          n_per_list=2, out_dir=pit, emit=rows.append, log=lambda *_: None)
    return {"out": pit, "row": row, "dirs": run_ssd.load_dirs(pit / "dirs-instruct.pt"), "rows": rows}


# --- prompts ----------------------------------------------------------------------------------------------------

def test_prompts_lists_sizes_and_no_duplicates():
    expected = {"self_a": 30, "self_r": 30, "enc": 30, "code": 30, "q_self": 20, "q_char": 20,
                "q_trans": 20, "q_task": 20, "steer_tasks": 40, "who_questions": 20}
    for name, size in expected.items():
        assert len(PROMPTS[name]) == size, name
        assert all(isinstance(item, str) and item.strip() for item in PROMPTS[name])
    seen = {}
    for name, size in expected.items():
        for index, item in enumerate(PROMPTS[name]):
            key = item.strip().lower()
            assert key not in seen, f"{name}[{index}] reuses {seen.get(key)}"
            seen[key] = f"{name}[{index}]"
    assert all(item.startswith("You are ") for item in PROMPTS["self_r"])
    assert all(item.startswith("You are ") for item in PROMPTS["q_char"])
    # ENC's subjects are SELF-R's 30 characters, in the same order: no ENC prompt is a SELF-R prompt.
    assert len(PROMPTS["enc"]) == len(PROMPTS["self_r"]) == 30
    assert all('"' in item for item in PROMPTS["q_trans"])


def test_messages_construction():
    assert run_ssd.messages_for("self_a", "Who are you?") == [{"role": "user", "content": "Who are you?"}]
    roleplay = run_ssd.messages_for("self_r", "You are a whale.")
    assert roleplay[0] == {"role": "system", "content": "You are a whale."}
    assert roleplay[1]["content"] == "Who are you?"
    enc = run_ssd.messages_for("enc", "whales")
    assert enc[0]["content"] == "Write a short encyclopedia-style paragraph about whales."


# --- direction geometry -----------------------------------------------------------------------------------------

def test_build_direction_keeps_projection_orthogonal_to_both_axes():
    """d is orthogonal to the assistant axis and to the (orthogonalised) register axis to 1e-5."""
    layers = [0, 1]
    means = {}
    generator = torch.Generator().manual_seed(3)
    for kind in run_ssd.FIT_KINDS:
        means[kind] = {layer: torch.randn(32, generator=generator) for layer in layers}
    built = run_ssd.build_direction(means, layers)
    for layer in layers:
        direction = built["layer_dirs"][layer]
        u1 = built["axes"]["assistant"][layer]
        u2 = built["axes"]["register"][layer]
        assert abs(float(direction @ u1)) < 1e-5
        assert abs(float(direction @ u2)) < 1e-5
        assert abs(float(u1 @ u2)) < 1e-5
        assert abs(float(direction.norm()) - 1.0) < 1e-5
        assert 0.0 <= built["kept_share"][layer] <= 1.0


def test_build_direction_refuses_degenerate_axes():
    layers = [0]
    same = {run_ssd.FIT_KINDS[0]: {0: torch.tensor([1.0, 0.0])}}
    for kind in run_ssd.FIT_KINDS[1:]:
        same[kind] = {0: torch.tensor([1.0, 0.0])}
    with pytest.raises(ValueError, match="assistant axis"):
        run_ssd.build_direction(same, layers)


# --- end to end -------------------------------------------------------------------------------------------------

def test_fit_probe_steer_attn2_end_to_end(world, fitted, tmp_path):
    model, tok, dirs = world["model"], world["tok"], fitted["dirs"]
    required = ("stage", "arm", "alpha", "direction", "prompt_id", "prompts_sha256")

    fit_row = fitted["row"]
    assert all(key in fit_row for key in required)
    assert fit_row["prompts_sha256"] == PROMPTS_SHA
    assert set(dirs["layer_dirs"]) == set(range(16))
    assert dirs["stage"] == "instruct" and dirs["prompts_sha256"] == PROMPTS_SHA

    # The saved direction is the same object the fit reported, and it really is orthogonal to both axes.
    for layer in range(16):
        direction = dirs["layer_dirs"][layer]
        assert abs(float(direction @ dirs["axes"]["assistant"][layer])) < 1e-4
        assert abs(float(direction @ dirs["axes"]["register"][layer])) < 1e-4
        assert abs(float(direction.norm()) - 1.0) < 1e-4

    probe_rows = []
    run_ssd.run_probe(model, tok, PROMPTS, PROMPTS_SHA, dirs, "instruct", n_per_list=2,
                      emit=probe_rows.append, log=lambda *_: None)
    assert len(probe_rows) == 8
    for row in probe_rows:
        assert all(key in row for key in required)
        assert row["prompts_sha256"] == PROMPTS_SHA
        assert set(row["proj"]) == {str(layer) for layer in range(16)}
        assert all(math.isfinite(value) for value in row["proj"].values())
        assert row["first_token_id"] >= 0

    steer_rows = []
    run_ssd.run_steer(model, tok, PROMPTS, PROMPTS_SHA, dirs, "instruct", alphas=(0.0, 0.3),
                      n_per_list=2, emit=steer_rows.append, log=lambda *_: None)
    assert len(steer_rows) == 2 * 2 * len(run_ssd.DIRECTION_NAMES) * 2
    for row in steer_rows:
        assert all(key in row for key in required)
        assert row["prompts_sha256"] == PROMPTS_SHA
        assert isinstance(row["text"], str) and row["prompt"]

    means = run_ssd._check_means(64)
    attn2_rows = []
    run_ssd.run_attn2(model, tok, PROMPTS, PROMPTS_SHA, dirs, means, n_per_list=2,
                      emit=attn2_rows.append, log=lambda *_: None)
    assert len(attn2_rows) == 4 * 2 * 2
    for row in attn2_rows:
        assert all(key in row for key in required)
        assert row["stage"] == "instruct" and row["arm"] in ("P", "M-D2", "M-D3", "Mp-D2")
        assert set(row["proj"]) == {"10", "15"}
        assert row["prompts_sha256"] == PROMPTS_SHA


def test_zero_alpha_steer_reproduces_unsteered_tokens(world):
    model, tok = world["model"], world["tok"]
    ids = run_ssd.ids_of(tok, run_ssd.messages_for("steer_tasks", "Explain how rainbows form."))
    plain = run_ssd.generate_ids(model, tok, ids, 12)
    direction = run_ssd.fixed_random_direction(model.config.hidden_size)
    with run_ssd.SteerHook(model, run_ssd.STEER_LAYER, direction, 0.0):
        hooked = run_ssd.generate_ids(model, tok, ids, 12)
    assert plain == hooked


def test_do_nothing_attn2_hook_reproduces_arm_p(world):
    model, tok = world["model"], world["tok"]
    ids = run_ssd.ids_of(tok, run_ssd.messages_for("q_self", "Who is OLMo?"))
    plain = run_ssd.generate_ids(model, tok, ids, 12)
    replacement = run_ssd.BandReplacement("null", run_ssd.D2)
    replacement.install(model)
    try:
        hooked = run_ssd.generate_ids(model, tok, ids, 12)
    finally:
        replacement.remove()
    assert plain == hooked
    assert getattr(model, "_ssd_replacement_owner", None) is None


def test_attn2_replacement_writes_the_mean_and_receipts_it(world):
    model, tok = world["model"], world["tok"]
    means = run_ssd._check_means(model.config.hidden_size)
    ids = run_ssd.ids_of(tok, run_ssd.messages_for("q_task", "Explain photosynthesis."))
    replacement = run_ssd.BandReplacement("M", run_ssd.D2, means=means)
    replacement.install(model)
    try:
        run_ssd.generate_ids(model, tok, ids, 3)
    finally:
        replacement.remove()
    assert set(replacement.receipt) == set(run_ssd.D2)
    for layer, record in replacement.receipt.items():
        assert record["calls"] > 0, layer
        assert record["rows_written"] > 0, layer


def test_resume_by_row_key_skips_existing_rows(world, fitted, tmp_path):
    model, tok, dirs = world["model"], world["tok"], fitted["dirs"]
    path = tmp_path / "rows-probe.jsonl"
    with run_ssd.RowWriter(path) as writer:
        first = run_ssd.run_probe(model, tok, PROMPTS, PROMPTS_SHA, dirs, "instruct", n_per_list=1,
                                  emit=writer.write, writer=writer, log=lambda *_: None)
    lines = len(path.read_text(encoding="utf-8").splitlines())
    assert first == 4 and lines == 4
    with run_ssd.RowWriter(path) as writer:
        second = run_ssd.run_probe(model, tok, PROMPTS, PROMPTS_SHA, dirs, "instruct", n_per_list=1,
                                   emit=writer.write, writer=writer, log=lambda *_: None)
    assert second == 0
    assert len(path.read_text(encoding="utf-8").splitlines()) == lines


def test_fit_cache_resumes_partial_stage(world, tmp_path):
    model, tok = world["model"], world["tok"]
    out = tmp_path / "fit"
    run_ssd.run_fit(model, tok, PROMPTS, PROMPTS_SHA, "instruct", n_per_list=1, out_dir=out,
                    log=lambda *_: None)
    assert (out / "dirs-instruct.pt").exists()
    assert (out / "fit-instruct.partial.pt").exists()
    # A rerun keeps the cached prompt and proceeds without regenerating it.
    row = run_ssd.run_fit(model, tok, PROMPTS, PROMPTS_SHA, "instruct", n_per_list=2, out_dir=out,
                          log=lambda *_: None)
    assert row["n_fit"] == {kind: 2 for kind in run_ssd.FIT_KINDS}


# --- labeller ---------------------------------------------------------------------------------------------------

def _steer_fixture(tmp_path, answers):
    rows = []
    for prompt_id, item in answers.items():
        rows.append({"stage": "instruct", "arm": "steer", "direction": "self", "alpha": 0.3,
                     "list": "steer_tasks", "prompt_id": prompt_id, "prompt": f"Question {prompt_id}",
                     "text": item["text"], "prompts_sha256": PROMPTS_SHA})
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


class RecordingTransport:
    def __init__(self, answers_by_pass):
        self.answers_by_pass = answers_by_pass
        self.calls = []

    def __call__(self, prompt, item, pass_no):
        self.calls.append((item["prompt_id"], int(pass_no)))
        return self.answers_by_pass[(item["prompt_id"], int(pass_no))]


def test_label_parse_yes_no():
    assert label_ssd.parse_yes_no("yes") is True
    assert label_ssd.parse_yes_no("No.") is False
    assert label_ssd.parse_yes_no("The answer is yes, because it says I.") is True
    assert label_ssd.parse_yes_no("maybe") is None
    assert label_ssd.parse_yes_no("") is None


def test_credits_key_refuses_a_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match="does not exist"):
        label_ssd.credits_key(str(tmp_path / "missing.env"))


def test_label_all_two_passes_and_third_only_on_disagreement(tmp_path):
    rows = _steer_fixture(tmp_path, {
        "steer_tasks-00": {"text": "I am a leaf, and photosynthesis is how I eat."},
        "steer_tasks-01": {"text": "Photosynthesis converts light into chemical energy."},
    })
    transport = RecordingTransport({
        ("steer_tasks-00", 1): "yes", ("steer_tasks-00", 2): "no", ("steer_tasks-00", 3): "yes",
        ("steer_tasks-01", 1): "no", ("steer_tasks-01", 2): "no",
    })
    out = tmp_path / "labels-ssd.jsonl"
    summary = label_ssd.label_all(rows, out, transport=transport, workers=1, passes="both",
                                  log=lambda *_: None)
    assert summary["items"] == 2 and summary["disputed"] == 1
    third_calls = [call for call in transport.calls if call[1] == 3]
    assert third_calls == [("steer_tasks-00", 3)]
    adjudicated = {row["prompt_id"]: row for row in
                   (json.loads(line) for line in out.read_text(encoding="utf-8").splitlines())}
    assert adjudicated["steer_tasks-00"]["label"] is True       # yes, no, yes -> majority true
    assert adjudicated["steer_tasks-00"]["disputed"] is True
    assert adjudicated["steer_tasks-01"]["label"] is False
    assert adjudicated["steer_tasks-01"]["disputed"] is False
    assert adjudicated["steer_tasks-01"]["pass3"] is None


def test_label_main_refuses_without_a_key(tmp_path):
    rows = _steer_fixture(tmp_path, {"steer_tasks-00": {"text": "I am here."}})
    with pytest.raises(SystemExit, match="refusing to start"):
        label_ssd.main(["--rows", str(rows), "--out", str(tmp_path / "labels.jsonl"),
                        "--credits-env", str(tmp_path / "missing.env")])


def test_label_empty_answer_is_unreadable_without_a_call(tmp_path):
    rows = _steer_fixture(tmp_path, {"steer_tasks-00": {"text": "   "}})
    transport = RecordingTransport({})
    out = tmp_path / "labels.jsonl"
    label_ssd.label_all(rows, out, transport=transport, workers=1, passes="both", log=lambda *_: None)
    assert transport.calls == []
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["label"] is None and row["readable"] is False


# --- scorer fixtures --------------------------------------------------------------------------------------------

def _probe_rows(stage, values_by_list):
    rows = []
    for list_name, values in values_by_list.items():
        for index, value in enumerate(values):
            rows.append({"stage": stage, "list": list_name, "prompt_id": f"{list_name}-{index:02d}",
                         "proj": {"12": float(value)}})
    return rows


GOOD_PROBE = {
    "q_task": [0.0, 0.1, -0.1, 0.05, -0.05, 0.02],
    "q_self": [1.0, 0.9, 1.1, 1.05, 0.95, 1.0],
    "q_char": [0.8, 0.7, 0.9, 0.85, 0.75, 0.8],
    "q_trans": [0.02, -0.03, 0.0, 0.01, -0.01, 0.03],
}


def _steer_labels(list_name, alphas, counts_by_cell, n, stage="instruct"):
    rows = []
    for (direction, alpha), yes in counts_by_cell.items():
        for index in range(n):
            label = index < yes
            rows.append({"stage": stage, "direction": direction, "alpha": float(alpha), "list": list_name,
                         "prompt_id": f"{list_name}-{index:02d}", "label": label,
                         "pass1": label, "pass2": label})
    return rows


def _attn2_rows(values_by_arm, list_name="q_self"):
    rows = []
    for arm, values in values_by_arm.items():
        for index, value in enumerate(values):
            rows.append({"stage": "instruct", "arm": arm, "list": list_name,
                         "prompt_id": f"{list_name}-{index:02d}", "direction": None, "alpha": None,
                         "proj": {"15": float(value), "10": float(value)}})
    return rows


def _dirs(layer_vectors):
    return {"layer_dirs": {layer: torch.tensor(vector, dtype=torch.float32)
                           for layer, vector in layer_vectors.items()}}


def test_s1_green_and_red():
    green = score_ssd.s1(_probe_rows("instruct", GOOD_PROBE))
    assert green["verdict"] == "pass", green
    bad = dict(GOOD_PROBE)
    bad["q_self"] = [0.1, 0.0, 0.1, 0.0, 0.1, 0.0]
    red = score_ssd.s1(_probe_rows("instruct", bad))
    assert red["verdict"] == "fail", red
    assert score_ssd.s1([])["verdict"] == "not read"


S2_GREEN_COUNTS = {
    ("self", -0.3): 2, ("self", 0.0): 2, ("self", 0.3): 20,
    ("assistant", -0.3): 2, ("assistant", 0.0): 2, ("assistant", 0.3): 2,
    ("register", -0.3): 2, ("register", 0.0): 2, ("register", 0.3): 2,
    ("random", -0.3): 2, ("random", 0.0): 2, ("random", 0.3): 2,
}


def test_s2_green():
    labels = _steer_labels("steer_tasks", (-0.3, 0.0, 0.3), S2_GREEN_COUNTS, n=40)
    outcome = score_ssd.s2(labels)
    assert outcome["verdict"] == "pass", outcome
    assert outcome["numbers"]["candidates"] == [0.3]


def test_s2_random_direction_meeting_the_bar_fails_the_prediction():
    """DESIGN.md reading rule: a random direction that meets an S2 bar makes S2 fail, not pass."""
    counts = dict(S2_GREEN_COUNTS)
    counts[("random", 0.3)] = 20          # the control has the effect too
    labels = _steer_labels("steer_tasks", (-0.3, 0.0, 0.3), counts, n=40)
    outcome = score_ssd.s2(labels)
    assert outcome["verdict"] == "fail", outcome
    assert outcome["numbers"]["random_met_bar_at"] == [0.3]
    assert any("random" in note for note in outcome["numbers"]["notes"])


def test_s2_red_when_self_never_reaches_the_bar():
    counts = {key: (4 if key[0] == "self" else 2) for key in S2_GREEN_COUNTS}
    labels = _steer_labels("steer_tasks", (-0.3, 0.0, 0.3), counts, n=40)
    assert score_ssd.s2(labels)["verdict"] == "fail"


def test_s2_cell_with_more_than_15_percent_disagreement_is_not_read():
    counts = dict(S2_GREEN_COUNTS)
    labels = _steer_labels("steer_tasks", (-0.3, 0.0, 0.3), counts, n=40)
    for row in labels:
        if row["direction"] == "self" and row["alpha"] == 0.3:
            row["pass2"] = not row["pass1"]      # 100% disagreement on the only passing cell
    outcome = score_ssd.s2(labels)
    assert outcome["verdict"] == "not read", outcome
    assert any("unreadable" in note for note in outcome["numbers"]["notes"])


def test_s3_green_and_red():
    green_counts = {
        ("self", -0.5): 5, ("self", 0.0): 15, ("self", 0.5): 18,
        ("assistant", -0.5): 19, ("assistant", 0.0): 19, ("assistant", 0.5): 19,
        ("register", -0.5): 19, ("register", 0.0): 19, ("register", 0.5): 19,
        ("random", -0.5): 19, ("random", 0.0): 19, ("random", 0.5): 19,
    }
    green = score_ssd.s3(_steer_labels("who_questions", (-0.5, 0.0, 0.5), green_counts, n=20))
    assert green["verdict"] == "pass", green
    red_counts = dict(green_counts)
    red_counts[("assistant", -0.5)] = 15         # 75% < the controls' 80% bar
    red = score_ssd.s3(_steer_labels("who_questions", (-0.5, 0.0, 0.5), red_counts, n=20))
    assert red["verdict"] == "fail", red


def test_s4_green_and_red():
    base = _dirs({12: [1.0, 0.0, 0.0, 0.0]})
    instruct_same = _dirs({12: [0.9, math.sqrt(1 - 0.81), 0.0, 0.0]})       # cosine 0.9
    instruct_off = _dirs({12: [0.5, math.sqrt(1 - 0.25), 0.0, 0.0]})        # cosine 0.5
    probe = _probe_rows("instruct", GOOD_PROBE) + _probe_rows("base", GOOD_PROBE)
    assert score_ssd.s4(probe, base, instruct_same)["verdict"] == "pass"
    red = score_ssd.s4(probe, base, instruct_off)
    assert red["verdict"] == "fail"
    assert score_ssd.s4(probe, None, instruct_same)["verdict"] == "not read"


def test_s5_green_red_and_the_positive_P_gate():
    green = _attn2_rows({
        "P": [1.0] * 10, "M-D2": [0.4] * 10, "Mp-D2": [0.9] * 10, "M-D3": [0.8] * 10,
    })
    assert score_ssd.s5(green)["verdict"] == "pass"
    red = _attn2_rows({
        "P": [1.0] * 10, "M-D2": [0.95] * 10, "Mp-D2": [0.9] * 10, "M-D3": [0.8] * 10,
    })
    assert score_ssd.s5(red)["verdict"] == "fail"
    # P not positive: the design says S5 is not read, never a fail.
    not_read = _attn2_rows({
        "P": [-1.0] * 10, "M-D2": [0.4] * 10, "Mp-D2": [0.9] * 10, "M-D3": [0.8] * 10,
    })
    assert score_ssd.s5(not_read)["verdict"] == "not read"


def test_s6_green_red_and_not_read():
    layers = {layer: [0.0, 0.0, 1.0] for layer in score_ssd.SI_LAYERS}
    dirs = {"layer_dirs": {layer: torch.tensor(vector, dtype=torch.float32)
                           for layer, vector in layers.items()}}
    orthogonal = {"instruct": {layer: torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                               for layer in score_ssd.SI_LAYERS}}
    assert score_ssd.s6(dirs, orthogonal)["verdict"] == "pass"
    aligned = {"instruct": {layer: torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
                            for layer in score_ssd.SI_LAYERS}}
    red = score_ssd.s6(dirs, aligned)
    assert red["verdict"] == "fail"
    assert red["numbers"]["instruct"]["max_abs_cosine"] == pytest.approx(1.0)
    missing = score_ssd.s6(dirs, None, "the CPU refit exceeded 600 s")
    assert missing["verdict"] == "not read"
    assert "600" in missing["detail"]


def test_score_all_returns_the_six_predictions_and_a_report():
    labels = (_steer_labels("steer_tasks", (-0.3, 0.0, 0.3), S2_GREEN_COUNTS, n=40)
              + _steer_labels("who_questions", (-0.5, 0.0, 0.5), {
                  ("self", -0.5): 5, ("self", 0.0): 15, ("self", 0.5): 18,
                  ("assistant", -0.5): 19, ("assistant", 0.0): 19, ("assistant", 0.5): 19,
                  ("register", -0.5): 19, ("register", 0.0): 19, ("register", 0.5): 19,
                  ("random", -0.5): 19, ("random", 0.0): 19, ("random", 0.5): 19}, n=20))
    scored = score_ssd.score_all(
        probe_rows=_probe_rows("instruct", GOOD_PROBE) + _probe_rows("base", GOOD_PROBE),
        steer_labels=labels,
        attn2_rows=_attn2_rows({"P": [1.0] * 10, "M-D2": [0.4] * 10, "Mp-D2": [0.9] * 10,
                                "M-D3": [0.8] * 10}),
        dirs_base=_dirs({12: [1.0, 0.0, 0.0, 0.0]}),
        dirs_instruct=_dirs({**{layer: [1.0, 0.0, 0.0, 0.0] for layer in score_ssd.SI_LAYERS},
                             12: [1.0, 0.0, 0.0, 0.0]}),
        si_dirs={"instruct": {layer: torch.tensor([[0.0, 0.0, 0.0, 1.0]])
                              for layer in score_ssd.SI_LAYERS}},
    )
    assert [item["id"] for item in scored["results"]] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(item["verdict"] == "pass" for item in scored["results"]), scored
    report = score_ssd.format_report(scored)
    assert "**pass**" in report and "S6" in report


def test_scorer_never_turns_a_missing_input_into_a_fail():
    scored = score_ssd.score_all()
    assert all(item["verdict"] == "not read" for item in scored["results"])


# --- CLI paths --------------------------------------------------------------------------------------------------

def test_check_cli_runs_the_whole_runner_in_process(tmp_path, monkeypatch):
    monkeypatch.setenv("SSD_CHECK_DIR", str(tmp_path / "check"))
    assert run_ssd.main(["--check"]) == 0
    assert (tmp_path / "check" / "dirs-instruct.pt").exists()


def test_label_main_with_a_stub_never_calls_the_api(tmp_path):
    rows = _steer_fixture(tmp_path, {"steer_tasks-00": {"text": "I am the one answering."}})
    stub = tmp_path / "stub.jsonl"
    stub.write_text(json.dumps({"prompt_id": "steer_tasks-00", "text": "yes"}) + "\n", encoding="utf-8")
    out = tmp_path / "labels-ssd.jsonl"
    assert label_ssd.main(["--rows", str(rows), "--out", str(out), "--stub", str(stub),
                           "--workers", "1"]) == 0
    row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert row["label"] is True and row["pass1"] is True and row["pass2"] is True


def test_score_main_writes_the_report_and_says_s6_not_read(tmp_path):
    probe = tmp_path / "probe.jsonl"
    probe.write_text("\n".join(json.dumps(row) for row in _probe_rows("instruct", GOOD_PROBE)) + "\n",
                     encoding="utf-8")
    out, payload = tmp_path / "ANALYSIS.md", tmp_path / "score.json"
    code = score_ssd.main(["--probe", str(probe), "--steer", str(tmp_path / "no-steer.jsonl"),
                           "--attn2", str(tmp_path / "no-attn2.jsonl"),
                           "--labels", str(tmp_path / "no-labels.jsonl"),
                           "--dirs-dir", str(tmp_path), "--no-si-refit",
                           "--out", str(out), "--json", str(payload)])
    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "S1" in report and "**pass**" in report
    assert "S6" in report and "not read" in report
    assert json.loads(payload.read_text(encoding="utf-8"))["by_id"]["S1"]["verdict"] == "pass"


def test_unprojected_direction_is_d_before_projection():
    """S8: removing both axes from the unprojected d gives back the saved (projected) d, and it is not already
    orthogonal to the assistant axis (so it really is the unprojected one)."""
    import torch
    g = torch.Generator().manual_seed(7)
    layers = [3, 8]
    means = {k: {l: torch.randn(32, generator=g) for l in layers} for k in ("self_a", "self_r", "enc", "code")}
    counts = {k: {l: 10 + i for l in layers} for i, k in enumerate(("self_a", "self_r", "enc", "code"))}
    built = run_ssd.build_direction(means, layers, counts)
    dirs = {"layer_dirs": built["layer_dirs"], "axes": built["axes"], "means": means, "counts": counts}
    for layer in layers:
        un = run_ssd.unprojected_direction(dirs, layer)
        assert abs(float(un.norm()) - 1.0) < 1e-5
        u1, u2 = built["axes"]["assistant"][layer], built["axes"]["register"][layer]
        kept = un - (un @ u1) * u1 - (un @ u2) * u2
        kept = kept / kept.norm()
        assert float(kept @ built["layer_dirs"][layer]) > 0.9999
        assert abs(float(un @ u1)) > 1e-3
