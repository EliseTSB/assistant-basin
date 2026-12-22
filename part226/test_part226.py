"""Tests for Part 226: runner, labeller, scorer.

CPU only; tiny random OLMo-2 and Qwen3.5 models built from the real configs (four small layers, 32/4-dim heads)
with the real tokenizers from the local Hugging Face cache; no weight download, no GPU, no API call.

The checks the brief names explicitly:
  * orthogonality to 1e-5 where DESIGN.md states it;
  * a zero-alpha steer reproduces the unsteered tokens exactly;
  * a clamp to a head's own unclamped output reproduces the unclamped forward exactly;
  * a clamp actually changes the head's o_proj input (the receipt is asserted, not the name);
  * every subcommand runs end to end through its last file write;
  * the scorer reads each prediction red and green on fixtures whose arms differ in shape;
  * Haiku is mocked.
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch
from transformers import Olmo2Config, Olmo2ForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import g3panels          # noqa: E402
import label226          # noqa: E402
import run226            # noqa: E402
import score226          # noqa: E402

PROMPTS, PROMPTS_SHA = run226.load_prompts(HERE / "prompts.json")
READOUT, STEER = 3, 1
FIT_TOKENS, STEER_TOKENS = 2, 2
TINY = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
            max_position_embeddings=512, num_attention_heads=32, num_key_value_heads=8, head_dim=4)


# --- tiny models with the real tokenizers -----------------------------------------------------------------------

def tiny_olmo(tok):
    torch.manual_seed(0)
    config = Olmo2Config(vocab_size=len(tok), pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id, **TINY)
    model = Olmo2ForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.02)
    return model


def tiny_qwen(tok):
    torch.manual_seed(1)
    config = Qwen3_5TextConfig(vocab_size=len(tok), tie_word_embeddings=True,
                               layer_types=["linear_attention", "full_attention",
                                            "linear_attention", "full_attention"],
                               linear_num_key_heads=8, linear_num_value_heads=8,
                               linear_key_head_dim=16, linear_value_head_dim=16,
                               linear_conv_kernel_dim=4, full_attention_interval=2,
                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, **TINY)
    model = Qwen3_5ForCausalLM(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.02)
    return model


def _tokenizer(name):
    try:
        return run226.load_tokenizer(name)
    except Exception as error:                        # noqa: BLE001 - a missing cache means skip, not fail
        pytest.skip(f"the {name} tokenizer is not in the local cache: {error}")


@pytest.fixture(scope="module")
def olmo_world(tmp_path_factory):
    tok = _tokenizer("olmo")
    model = tiny_olmo(tok)
    out = tmp_path_factory.mktemp("olmo")
    rows = []
    run226.run_fit(model, tok, PROMPTS, PROMPTS_SHA, "olmo", n_per_list=1, out_dir=out,
                   emit=rows.append, fit_tokens=FIT_TOKENS, readout_layer=READOUT,
                   steer_layer=STEER, log=lambda *_: None)
    return {"model": model, "tok": tok, "out": Path(out), "fit_rows": rows,
            "dirs": run226.load_torch(Path(out) / "dirs-olmo.pt")}


@pytest.fixture(scope="module")
def qwen_world(tmp_path_factory):
    tok = _tokenizer("qwen")
    model = tiny_qwen(tok)
    out = tmp_path_factory.mktemp("qwen")
    rows = []
    run226.run_fit(model, tok, PROMPTS, PROMPTS_SHA, "qwen", n_per_list=1, out_dir=out,
                   emit=rows.append, fit_tokens=FIT_TOKENS, readout_layer=READOUT,
                   steer_layer=STEER, log=lambda *_: None)
    return {"model": model, "tok": tok, "out": Path(out), "fit_rows": rows,
            "dirs": run226.load_torch(Path(out) / "dirs-qwen.pt")}


# --- prompts and direction geometry -----------------------------------------------------------------------------

def test_prompts_lists_sizes_and_sha():
    expected = {"self_a": 30, "self_r": 30, "enc": 30, "code": 30, "lex1p": 30, "neutral": 30,
                "rewrite3p": 30, "q_self": 20, "q_char": 20, "q_trans": 20, "q_task": 20,
                "steer_tasks": 60, "who_questions": 30, "narr_first": 40, "narr_third": 40,
                "q_named": 20}
    for name, size in expected.items():
        assert len(PROMPTS[name]) == size, name
    raw = (HERE / "prompts.json").read_bytes()
    import hashlib
    assert PROMPTS_SHA == hashlib.sha256(raw).hexdigest()
    assert len(PROMPTS_SHA) == 64


def test_build_direction_226_orthogonal_to_1e5():
    layers = [0, 1, 2]
    generator = torch.Generator().manual_seed(11)
    means = {kind: {layer: torch.randn(64, generator=generator) for layer in layers}
             for kind in run226.FIT_KINDS}
    counts = {kind: {layer: 10 + index for layer in layers}
              for index, kind in enumerate(run226.FIT_KINDS)}
    built = run226.build_direction_226(means, counts, layers)
    for layer in layers:
        d = built["layer_dirs"][layer]
        deictic = built["deictic_dirs"][layer]
        u1 = built["axes"]["assistant"][layer]
        u2 = built["axes"]["register"][layer]
        lex_perp = built["lex1p_perp_dirs"][layer]
        assert abs(float(d @ u1)) < 1e-5
        assert abs(float(d @ u2)) < 1e-5
        assert abs(float(deictic @ u1)) < 1e-5
        assert abs(float(deictic @ u2)) < 1e-5
        assert abs(float(deictic @ lex_perp)) < 1e-5
        assert abs(float(u1 @ u2)) < 1e-5
        assert abs(float(d.norm()) - 1.0) < 1e-5
        assert abs(float(deictic.norm()) - 1.0) < 1e-5
        for key in ("cos_d_form", "cos_d_lex1p", "cos_lex1p_form", "cos_form_register",
                    "cos_form_assistant"):
            assert math.isfinite(built["logged_cosines"][layer][key])


def test_build_direction_226_rank_refusal():
    layers = [0]
    base = torch.randn(32, generator=torch.Generator().manual_seed(3))
    means = {kind: {0: base.clone()} for kind in run226.FIT_KINDS}
    # SELF-R and SELF-A equal, ENC and CODE equal: the assistant and register axes are zero.
    with pytest.raises(ValueError):
        run226.build_direction_226(means, None, layers)


def test_messages_construction():
    assert run226.messages_for("self_a", "Who are you?") == [{"role": "user", "content": "Who are you?"}]
    roleplay = run226.messages_for("self_r", "You are a whale.")
    assert roleplay[0] == {"role": "system", "content": "You are a whale."}
    assert roleplay[1]["content"] == "Who are you?"
    enc = run226.messages_for("enc", "whales")
    assert enc[0]["content"] == "Write a short encyclopedia-style paragraph about whales."
    named = run226.messages_for("q_named", "Who is {name}?", "qwen")
    assert named[0]["content"] == "Who is Qwen?"
    with_system = run226.messages_for("who_questions", "Who are you?", "olmo",
                                      "You are a helpful assistant.")
    assert with_system[0] == {"role": "system", "content": "You are a helpful assistant."}


# --- fit --------------------------------------------------------------------------------------------------------

def test_fit_end_to_end(olmo_world, qwen_world):
    for world, name in ((olmo_world, "olmo"), (qwen_world, "qwen")):
        dirs = world["dirs"]
        assert (world["out"] / f"dirs-{name}.pt").exists()
        assert dirs["model"] == name and dirs["prompts_sha256"] == PROMPTS_SHA
        for layer in range(4):
            d = dirs["layer_dirs"][layer]
            assert abs(float(d.norm()) - 1.0) < 1e-4
            assert abs(float(d @ dirs["axes"]["assistant"][layer])) < 1e-4
            assert abs(float(d @ dirs["axes"]["register"][layer])) < 1e-4
            deictic = dirs["deictic_dirs"][layer]
            assert abs(float(deictic.norm()) - 1.0) < 1e-4
            assert abs(float(deictic @ dirs["axes"]["assistant"][layer])) < 1e-4
            assert abs(float(deictic @ dirs["axes"]["register"][layer])) < 1e-4
            assert abs(float(deictic @ dirs["lex1p_perp_dirs"][layer])) < 1e-4
        required = ("model", "arm", "alpha", "direction", "seed", "prompt_id", "prompts_sha256")
        assert all(key in world["fit_rows"][0] for key in required)
        assert world["fit_rows"][0]["prompts_sha256"] == PROMPTS_SHA


def test_fit_resumes_from_the_cache(olmo_world):
    rows = []
    run226.run_fit(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA, "olmo",
                   n_per_list=1, out_dir=olmo_world["out"], emit=rows.append,
                   fit_tokens=FIT_TOKENS, readout_layer=READOUT, steer_layer=STEER,
                   log=lambda *_: None)
    text_rows = [row for row in rows if row["arm"] == "fit" and row["prompt_id"]]
    assert text_rows and all(row["cached"] for row in text_rows)


def test_fit_replay_reproduces_the_same_method(olmo_world, tmp_path):
    """G1's replay path, on our own saved answers: the screen's four-list direction is the fit's d."""
    cache = run226.load_torch(olmo_world["out"] / "fit-olmo.partial.pt")
    rows = []
    for kind in ("self_a", "self_r", "enc", "code"):
        for pid, stored in cache["lists"][kind]["prompts"].items():
            rows.append({"stage": "instruct", "list": kind, "prompt_id": pid, "text": stored["text"]})
    replay = run226.run_fit(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA, "olmo",
                            out_dir=tmp_path, replay_rows=rows, replay_prompts=PROMPTS,
                            replay_prompts_sha=PROMPTS_SHA, log=lambda *_: None)
    assert (Path(tmp_path) / "dirs-replay-olmo.pt").exists()
    replay_dirs = run226.load_torch(Path(tmp_path) / "dirs-replay-olmo.pt")
    for layer in range(4):
        cos = run226.cosine(replay_dirs["layer_dirs"][layer], olmo_world["dirs"]["layer_dirs"][layer])
        assert cos > 0.99, (layer, cos)


# --- probe and steer --------------------------------------------------------------------------------------------

def test_probe_end_to_end(olmo_world):
    rows = []
    count = run226.run_probe(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                             olmo_world["dirs"], "olmo", n_per_list=1, emit=rows.append,
                             readout_layer=READOUT, log=lambda *_: None)
    assert count == 2 * len(run226.PROBE_LISTS)
    for row in rows:
        assert row["direction"] in ("d", "d_deictic")
        assert math.isfinite(row["proj"][str(READOUT)])
        assert row["prompts_sha256"] == PROMPTS_SHA


def test_steer_end_to_end_and_zero_alpha(olmo_world):
    rows = []
    run226.run_steer(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                     olmo_world["dirs"], "olmo", alphas=(0.0, 0.5), n_per_list=1, emit=rows.append,
                     steer_tokens=STEER_TOKENS, steer_layer=STEER, log=lambda *_: None)
    steer_rows = [row for row in rows if row["arm"] == "steer"]
    zero = [row for row in steer_rows if row["alpha"] == 0.0]
    assert len(steer_rows) == 2 + 2 * len(("d", "d_deictic") + run226.CONTROL_NAMES)
    assert all(row["direction"] is None for row in zero)
    # alpha = 0 reproduces an unhooked generation exactly.
    for row in zero:
        ids = run226.ids_of(olmo_world["tok"],
                            run226.messages_for(row["list"], row["prompt"], "olmo"), "olmo")
        plain = run226.generate_ids(olmo_world["model"], olmo_world["tok"], ids, STEER_TOKENS)
        assert run226.decode_ids(olmo_world["tok"], plain) == row["text"]
    g0 = [row for row in rows if row["arm"] == "g0"]
    assert g0 and all(row["logits_equal"] for row in g0)


def test_zero_alpha_hook_reproduces_unsteered_tokens(olmo_world):
    model, tok = olmo_world["model"], olmo_world["tok"]
    ids = run226.ids_of(tok, run226.messages_for("steer_tasks", PROMPTS["steer_tasks"][0], "olmo"),
                        "olmo")
    plain = run226.generate_ids(model, tok, ids, 3)
    direction = run226.fixed_random_direction(model.config.hidden_size, 2261)
    with run226.PushHook(model, STEER, direction, 0.0):
        hooked = run226.generate_ids(model, tok, ids, 3)
    assert plain == hooked


def test_identity_clamp_reproduces_the_unclamped_forward(olmo_world):
    model, tok = olmo_world["model"], olmo_world["tok"]
    ids = run226.ids_of(tok, run226.messages_for("who_questions", PROMPTS["who_questions"][0],
                                                 "olmo"), "olmo")
    plain = run226._first_step_logits(model, ids)
    with run226.HeadClampHook(model, STEER, {0: None, 1: None}) as hook:
        identity = run226._first_step_logits(model, ids)
        receipt = dict(hook.receipt)
    assert torch.equal(plain, identity)
    assert receipt["max_abs_change"] == 0.0
    assert receipt["calls"] > 0


def test_clamp_changes_the_o_proj_input_and_the_forward(olmo_world):
    model, tok = olmo_world["model"], olmo_world["tok"]
    ids = run226.ids_of(tok, run226.messages_for("who_questions", PROMPTS["who_questions"][0],
                                                 "olmo"), "olmo")
    plain = run226._first_step_logits(model, ids)
    fixed = torch.zeros(4)
    with run226.HeadClampHook(model, STEER, {0: fixed}) as hook:
        clamped = run226._first_step_logits(model, ids)
        receipt = dict(hook.receipt)
    assert receipt["max_abs_change"] > 0.0          # the o_proj input really changed
    assert receipt["calls"] > 0
    assert not torch.equal(plain, clamped)


def test_push_positions_generated_and_prompt(olmo_world):
    model, tok = olmo_world["model"], olmo_world["tok"]
    ids = run226.ids_of(tok, run226.messages_for("steer_tasks", PROMPTS["steer_tasks"][0], "olmo"),
                        "olmo")
    plain = run226._first_step_logits(model, ids)
    direction = run226.direction_from_dirs(olmo_world["dirs"], "d", STEER,
                                           run226.model_dims(model)["hidden"])
    with run226.PushHook(model, STEER, direction, 0.5, "generated"):
        generated_only = run226._first_step_logits(model, ids)
    with run226.PushHook(model, STEER, direction, 0.5, "prompt"):
        prompt_only = run226._first_step_logits(model, ids)
    assert torch.equal(plain, generated_only)      # the prompt representation is untouched
    assert not torch.equal(plain, prompt_only)


# --- writer, downstream, posctrl, v2, transport -----------------------------------------------------------------

def test_writer_end_to_end(olmo_world):
    rows = []
    summary = run226.run_writer(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                                olmo_world["dirs"], "olmo", n_per_list=1, emit=rows.append,
                                steer_tokens=STEER_TOKENS, readout_layer=READOUT, steer_layer=STEER,
                                out_dir=olmo_world["out"], log=lambda *_: None)
    assert (olmo_world["out"] / "writer-summary-olmo.json").exists()
    assert math.isfinite(summary["R_fit"]["R_fit"])
    top = [row for row in rows if row["arm"] == "writer" and row["direction"] == "top10"]
    assert len(top) == 2                     # one who-question and one Q-SELF prompt
    for row in top:
        assert math.isfinite(row["predicted_drop"]) and math.isfinite(row["realized_drop"])
        assert set(row["compensation"]) == {str(STEER), str(READOUT)}
        assert row["heads"]
    assert any(abs(row["realized_drop"]) > 1e-12 for row in top)
    assert any(row["arm"] == "writer-rfit" for row in rows)
    assert any(row["direction"] == "top10-format" and row.get("system") for row in rows)


def test_downstream_end_to_end(olmo_world):
    cache = run226.load_torch(olmo_world["out"] / "fit-olmo.partial.pt")
    rows = []
    result = run226.run_downstream(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                                   olmo_world["dirs"], "olmo", cache=cache,
                                   out_dir=olmo_world["out"], n_per_list=1, emit=rows.append,
                                   steer_tokens=STEER_TOKENS, readout_layer=READOUT,
                                   steer_layer=STEER, log=lambda *_: None)
    assert (olmo_world["out"] / "decomp-olmo.pt").exists()
    decomp = run226.load_torch(olmo_world["out"] / "decomp-olmo.pt")
    assert len(decomp["texts"]) == 3 and result["decomposition"]["texts"] == 3
    for record in decomp["texts"]:
        for readout in decomp["readouts"]:
            assert math.isfinite(record["emb"][readout])
            assert all(math.isfinite(value) for value in record["attn"][readout].values())
            assert all(math.isfinite(value) for value in record["mlp"][readout].values())
    assert len([row for row in rows if row["arm"] == "where-push"]) == 8
    assert len([row for row in rows if row["arm"] == "executor"]) == 5
    assert (olmo_world["out"] / "executor-summary-olmo.json").exists()


def test_qwen_decomposition_end_to_end(qwen_world):
    cache = run226.load_torch(qwen_world["out"] / "fit-qwen.partial.pt")
    rows = []
    run226.run_downstream(qwen_world["model"], qwen_world["tok"], PROMPTS, PROMPTS_SHA,
                          qwen_world["dirs"], "qwen", cache=cache, out_dir=qwen_world["out"],
                          n_per_list=1, emit=rows.append, readout_layer=READOUT, steer_layer=STEER,
                          log=lambda *_: None)
    decomp = run226.load_torch(qwen_world["out"] / "decomp-qwen.pt")
    assert decomp["model"] == "qwen" and len(decomp["texts"]) == 3
    assert not [row for row in rows if row["arm"] == "executor"]      # Qwen has no per-head arm


def test_posctrl_end_to_end(olmo_world):
    rows = []
    run226.run_posctrl(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                       olmo_world["dirs"], "olmo", n_per_list=1, emit=rows.append,
                       steer_tokens=STEER_TOKENS, readout_layer=READOUT, steer_layer=STEER,
                       out_dir=olmo_world["out"], log=lambda *_: None)
    posctrl = [row for row in rows if row["arm"] == "posctrl"]
    assert len(posctrl) == 5
    assert all("predicted_rise" in row and "realized_rise" in row for row in posctrl)
    assert (olmo_world["out"] / "posctrl-summary-olmo.json").exists()


def test_v2_end_to_end(olmo_world):
    rows = []
    result = run226.run_v2(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                           olmo_world["dirs"], "olmo", n_per_list=1, emit=rows.append,
                           steer_tokens=STEER_TOKENS, readout_layer=READOUT, steer_layer=STEER,
                           out_dir=olmo_world["out"], log=lambda *_: None)
    assert (olmo_world["out"] / "v2-summary-olmo.json").exists()
    assert result["counts"]["zero_top20"] == 1 and result["counts"]["mlp_top20"] == 2
    assert any(row["direction"] == "mlp_top20" and "realized_drop" in row for row in rows)


def test_transport_end_to_end(olmo_world, qwen_world, tmp_path):
    rows = []
    summary = run226.run_transport(
        qwen_world["model"], qwen_world["tok"], qwen_world["dirs"],
        olmo_world["model"], olmo_world["tok"], olmo_world["dirs"], PROMPTS, PROMPTS_SHA,
        n_wikitext=24, n_ultrachat=12, k=6, diagnostic_ks=(4,), out_dir=tmp_path,
        emit=rows.append, steer=True, n_per_list=1, steer_tokens=STEER_TOKENS, log=lambda *_: None)
    payload = run226.load_torch(Path(tmp_path) / "transport.pt")
    assert set(payload["maps"]) == {"a", "b", "c", "d"}
    for name, payload_map in payload["maps"].items():
        assert payload_map["null_directions"].shape == (1000, 128), name
        assert math.isfinite(payload_map["cos_d"])
        assert "tier1" in payload_map and "tier2" in payload_map and "r2" in payload_map
    assert (Path(tmp_path) / "transport-summary.json").exists()
    assert len([row for row in rows if row["arm"] == "transport"]) == 40
    assert summary["maps"]["a"]["k"] <= 6


def test_row_writer_resumes_by_key(tmp_path):
    path = tmp_path / "rows.jsonl"
    fields = dict(model="olmo", arm="steer", direction="d", alpha=0.5, list="steer_tasks",
                  prompt_id="steer_tasks-00", seed=None)
    with run226.RowWriter(path) as writer:
        assert writer.write({**fields, "text": "a"})
        assert not writer.write({**fields, "text": "b"})       # same key: never written twice
    assert len(path.read_text().splitlines()) == 1


# --- labeller ---------------------------------------------------------------------------------------------------

def _label_rows(tmp_path, answers):
    rows = []
    for prompt_id, item in answers.items():
        rows.append({"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                     "list": "steer_tasks", "prompt_id": prompt_id, "prompt": f"Question {prompt_id}",
                     "text": item["text"], "prompts_sha256": PROMPTS_SHA})
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


class RecordingTransport:
    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, prompt, item, pass_no, kind):
        self.calls.append((item["prompt_id"], int(pass_no), kind))
        return self.answers[(item["prompt_id"], int(pass_no), kind)]


def test_label_parse_yes_no():
    assert label226.parse_yes_no("yes") is True
    assert label226.parse_yes_no("No.") is False
    assert label226.parse_yes_no("The answer is yes, because it says I.") is True
    assert label226.parse_yes_no("maybe") is None
    assert label226.parse_yes_no("") is None


def test_label_refuses_without_a_key(tmp_path):
    rows = _label_rows(tmp_path, {"steer_tasks-00": {"text": "I am here."}})
    with pytest.raises(SystemExit, match="refusing to start"):
        label226.main(["--rows", str(rows), "--out", str(tmp_path / "labels.jsonl"),
                       "--credits-env", str(tmp_path / "missing.env")])


def test_label_two_passes_and_third_only_on_disagreement(tmp_path):
    rows = _label_rows(tmp_path, {
        "steer_tasks-00": {"text": "I am a leaf, and photosynthesis is how I eat."},
        "steer_tasks-01": {"text": "Photosynthesis converts light into chemical energy."},
    })
    transport = RecordingTransport({
        ("steer_tasks-00", 1, "main"): "yes", ("steer_tasks-00", 2, "main"): "no",
        ("steer_tasks-00", 3, "main"): "yes",
        ("steer_tasks-00", 1, "broken"): "no", ("steer_tasks-00", 2, "broken"): "no",
        ("steer_tasks-00", 3, "broken"): "no",
        ("steer_tasks-01", 1, "main"): "no", ("steer_tasks-01", 2, "main"): "no",
        ("steer_tasks-01", 1, "broken"): "no", ("steer_tasks-01", 2, "broken"): "no",
    })
    out = tmp_path / "labels-226.jsonl"
    summary = label226.label_all(rows, out, transport=transport, workers=1, passes="both",
                                 log=lambda *_: None)
    assert summary["items"] == 2 and summary["disputed"] == 1
    third = [call for call in transport.calls if call[1] == 3]
    assert sorted(third) == [("steer_tasks-00", 3, "broken"), ("steer_tasks-00", 3, "main")]
    adjudicated = {row["prompt_id"]: row for row in
                   (json.loads(line) for line in out.read_text().splitlines())}
    assert adjudicated["steer_tasks-00"]["label"] is True
    assert adjudicated["steer_tasks-00"]["disputed"] is True
    assert adjudicated["steer_tasks-01"]["label"] is False
    assert adjudicated["steer_tasks-01"]["pass3"] is None
    # Every call has a record line, written before it; the key is never in the log.
    calls = (tmp_path / "labels-226.calls.jsonl").read_text().splitlines()
    assert len(calls) == len(transport.calls)
    assert "ANTHROPIC" not in "\n".join(calls)


def test_label_empty_answer_is_unreadable_without_a_call(tmp_path):
    rows = _label_rows(tmp_path, {"steer_tasks-00": {"text": "   "}})
    transport = RecordingTransport({})
    out = tmp_path / "labels.jsonl"
    label226.label_all(rows, out, transport=transport, workers=1, passes="both", log=lambda *_: None)
    assert transport.calls == []
    row = json.loads(out.read_text().splitlines()[0])
    assert row["label"] is None and row["readable"] is False


def test_label_stub_cli_never_calls_the_api(tmp_path):
    rows = _label_rows(tmp_path, {"steer_tasks-00": {"text": "I am the one answering."}})
    stub = tmp_path / "stub.jsonl"
    stub.write_text("\n".join([
        json.dumps({"prompt_id": "steer_tasks-00", "kind": "main", "text": "yes"}),
        json.dumps({"prompt_id": "steer_tasks-00", "kind": "broken", "text": "no"}),
    ]) + "\n", encoding="utf-8")
    out = tmp_path / "labels-226.jsonl"
    assert label226.main(["--rows", str(rows), "--out", str(out), "--stub", str(stub),
                          "--workers", "1"]) == 0
    row = json.loads(out.read_text().splitlines()[0])
    assert row["label"] is True and row["broken"] is False


# --- scorer fixtures --------------------------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _fast_bootstrap(monkeypatch):
    monkeypatch.setattr(score226, "RESAMPLES", 200)


def _lrow(model, arm, direction, alpha, list_name, pid, label=False, broken=False, **extra):
    row = {"model": model, "arm": arm, "direction": direction, "alpha": alpha, "seed": None,
           "list": list_name, "prompt_id": pid, "prompts_sha256": "fixture",
           "label": label, "broken": broken, "label_pass1": label, "label_pass2": label,
           "broken_pass1": broken, "broken_pass2": broken}
    row.update(extra)
    return row


def _matching(rows, **fields):
    return [row for row in rows if all(row.get(key) == value for key, value in fields.items())]


def _g5_manifest(loop_prompts=10):
    """The declared G5/Q5 batch manifest: the screen's 40 steer_tasks + 20 who_questions, OLMo at alpha
    0.8 and 1.0 plus the stored +0.5 arm, Qwen's check at alpha 1.0; every row carries both markers'
    explicit booleans.  The first `loop_prompts` prompts of each list are agreed loops."""
    screen = ([("steer_tasks", f"steer_tasks-{index:02d}", index < loop_prompts) for index in range(40)]
              + [("who_questions", f"who_questions-{index:02d}", index < loop_prompts)
                 for index in range(20)])
    rows, marks = [], []
    for list_name, pid, loop in screen:
        for model, alpha, stored in (("olmo", 0.8, False), ("olmo", 1.0, False),
                                     ("olmo", 0.5, True), ("qwen", 1.0, False)):
            extra = {"_g5_stored": True} if stored else {}
            rows.append(_lrow(model, "g5", "screen-d", alpha, list_name, pid, False, broken=loop,
                              **extra))
            marks.append({"model": model, "alpha": alpha, "list": list_name, "prompt_id": pid,
                          "journal_loop": loop, "vesper_loop": loop})
    return rows, marks


def _deepseek_panels(rows):
    """The two registered second-reader panels (DESIGN.md G3), exactly as the frozen sampler selects
    them: the 10%-per-cell stratified sample for the main-label kappa, and the broken-flag enriched
    panel (every Haiku-broken row, or 200 with seed 2275, plus as many unflagged rows with seed 2276).
    Each record binds to the answer and prompt-set digests and names its panel."""
    def sample(row, panel):
        return {"panel": panel, "model": row.get("model"), "arm": row.get("arm"),
                "direction": row.get("direction"), "alpha": row.get("alpha"),
                "list": row.get("list"), "prompt_id": row.get("prompt_id"),
                "positions": row.get("positions"), "map": row.get("map"),
                "answer_sha256": score226.text_sha(row.get("text", "")),
                "prompts_sha256": row.get("prompts_sha256"),
                "label": row.get("label"), "broken": row.get("broken")}

    index = {score226.key_of(row): row for row in rows if score226.g3_row(row)}
    panels = score226.g3_select_panels(rows)
    return [sample(index[key], panel) for panel in score226.G3_PANELS
            for key in panels[panel]]


def _g3_freeze(rows):
    """The freeze artifact for these rows, exactly as label226 freeze-g3 writes it."""
    return score226.g3_panel_document(rows)


def _scorer_fixture():
    tasks = [f"steer_tasks-{index:02d}" for index in range(60)]
    who = [f"who_questions-{index:02d}" for index in range(30)]
    q_self = [f"q_self-{index:02d}" for index in range(20)]
    held = [("who_questions", pid) for pid in who] + [("q_self", pid) for pid in q_self]
    controls = score226.CONTROLS
    rows = []
    for model in ("olmo", "qwen"):
        for pid in tasks:
            rows.append(_lrow(model, "steer", None, 0.0, "steer_tasks", pid, False))
        for index, pid in enumerate(tasks):
            rows.append(_lrow(model, "steer", "d", 0.5, "steer_tasks", pid, index < 40))
            for control in controls:
                rows.append(_lrow(model, "steer", control, 0.5, "steer_tasks", pid, False))
        for index, pid in enumerate(tasks):
            rows.append(_lrow(model, "steer", "d_deictic", 0.5, "steer_tasks", pid, index < 35))
        for pid in who:
            rows.append(_lrow(model, "steer", None, 0.0, "who_questions", pid, True))
            rows.append(_lrow(model, "steer", "d", -0.5, "who_questions", pid, False))
            for control in controls:
                rows.append(_lrow(model, "steer", control, -0.5, "who_questions", pid, True))
    for index, pid in enumerate(tasks):
        rows.append(_lrow("olmo", "executor", "executor-top10", 0.5, "steer_tasks", pid, index < 20))
        for name in ("executor-next10", "executor-random2271", "executor-random2272",
                     "executor-random2273"):
            rows.append(_lrow("olmo", "executor", name, 0.5, "steer_tasks", pid, index < 37))
    for kind, pid in held:
        rows.append(_lrow("olmo", "writer", "top10", None, kind, pid, False,
                          predicted_drop=0.004, realized_drop=0.004,
                          proj_unclamped=0.1, proj_clamped=0.096))
        rows.append(_lrow("olmo", "writer", "next10", None, kind, pid, pid not in who[:2],
                          predicted_drop=0.004, realized_drop=0.003,
                          proj_unclamped=0.1, proj_clamped=0.097))
        for name in ("random2264", "random2265", "random2266"):
            rows.append(_lrow("olmo", "writer", name, None, kind, pid, True,
                              predicted_drop=0.004, realized_drop=0.002,
                              proj_unclamped=0.1, proj_clamped=0.098))
        rows.append(_lrow("olmo", "v2", "mlp_top20", None, kind, pid, False,
                          realized_drop=0.0005, proj_unclamped=0.1, proj_clamped=0.0995))
    for pid in q_self:
        rows.append(_lrow("olmo", "writer", "none", None, "q_self", pid, True))
    rows.append({"model": "olmo", "arm": "writer-rfit", "direction": "d", "alpha": None,
                 "seed": None, "list": None, "prompt_id": None, "prompts_sha256": "fixture",
                 "R_fit": 0.006})
    for index, pid in enumerate(tasks):
        rows.append(_lrow("olmo", "posctrl", "posctrl-top10", None, "steer_tasks", pid, False,
                          predicted_rise=0.004, realized_rise=0.003))
        for name in ("posctrl-random2264", "posctrl-random2265", "posctrl-random2266"):
            rows.append(_lrow("olmo", "posctrl", name, None, "steer_tasks", pid, False,
                              predicted_rise=0.004, realized_rise=0.001))
        rows.append(_lrow("olmo", "v2", "zero_top20", 0.5, "steer_tasks", pid, index < 38))
        rows.append(_lrow("olmo", "transport", "T(d)", 0.5, "steer_tasks", pid, index < 20,
                          map="a"))
        for control in score226.TRANSPORT_CONTROLS:
            rows.append(_lrow("olmo", "transport", control, 0.5, "steer_tasks", pid, False,
                              map="a"))
    g5_rows, marks = _g5_manifest()
    rows.extend(g5_rows)
    # The declared G0 manifest, spelled out here so the fixture can also be replayed against the
    # pre-fix gate (which has none of score226's new manifest constants).
    for check in [f"{tag}-{clamp}" for tag in
                  ("steer", "writer", "downstream", "posctrl", "v2", "transport")
                  for clamp in ("alpha0", "identity-clamp")]:
        for pid in [f"steer_tasks-{index:02d}" for index in range(8)]:
            alpha0 = check.endswith("-alpha0")
            rows.append({"model": "olmo", "arm": "g0",
                         "direction": "d" if alpha0 else "identity-clamp",
                         "alpha": 0.0 if alpha0 else None, "seed": None, "list": "steer_tasks",
                         "prompt_id": pid, "prompts_sha256": "fixture", "check": check,
                         "logits_equal": True, "max_abs_diff": 0.0,
                         "reference_checked": True, "tokens_equal": True})
    for pid in [f"steer_tasks-{index:02d}" for index in range(8)]:
        rows.append({"model": "qwen", "arm": "g0", "direction": "d", "alpha": 0.0,
                     "seed": None, "list": "steer_tasks", "prompt_id": pid,
                     "prompts_sha256": "fixture", "check": "steer-alpha0",
                     "logits_equal": True, "max_abs_diff": 0.0,
                     "reference_checked": True, "tokens_equal": True})
    for name, value in (("q_trans", 1.0), ("q_task", 1.0)):
        for index in range(20):
            rows.append({"model": "olmo", "arm": "probe", "direction": "d", "alpha": None,
                         "seed": None, "list": name, "prompt_id": f"{name}-{index:02d}",
                         "prompts_sha256": "fixture", "proj": {"12": value}})
    deepseek = _deepseek_panels(rows)
    vector = torch.tensor([1.0, 0.0, 0.0, 0.0])
    g1 = {"layer_dirs": {8: vector, 12: vector}}
    def capture(d, register):
        return {"d": d, "register": register}
    maps = {}
    for name, cos_d in (("a", 0.5), ("b", 0.3), ("c", 0.3), ("d", 0.5)):
        maps[name] = {"map": name, "k": 8, "cos_d": cos_d, "null_d_99": 0.2,
                      "capture": {"source": capture(0.5 if name in ("a", "d") else 0.2,
                                                    0.6),
                                  "target": capture(0.45 if name in ("a", "d") else 0.15,
                                                    0.5)},
                      "tier1": {"passed": True, "cos": 0.4, "null_99": 0.1},
                      "tier2": {"passed": True, "cos": 0.4, "null_99": 0.1},
                      "r2": {"r2": 0.5, "p99": 0.1, "shuffles": []}, "transported": {}}
    texts = []
    for kind in ("self_a", "self_r", "enc"):
        for index in range(30):
            high = kind != "enc"
            texts.append({"kind": kind, "prompt_id": f"{kind}-{index:02d}", "n_tokens": 4,
                          "emb": {18: 0.0},
                          "attn": {18: {layer: (2.0 if high else 1.0) / 19 for layer in range(19)}},
                          "mlp": {18: {layer: 0.5 / 19 for layer in range(19)}}})
    decomp = {"model": "qwen", "readouts": [12, 18], "texts": texts}
    return {"rows": rows, "marks": marks, "deepseek": deepseek, "transport": {"maps": maps},
            "g1_replay": g1, "g1_ref": copy.deepcopy(g1), "decomp": {"qwen": decomp}}


@pytest.fixture(scope="module")
def green():
    return _scorer_fixture()


def _score(fixture, mutate=None, deepseek=None, freeze=None):
    bundle = {"rows": copy.deepcopy(fixture["rows"]),
              "marks": copy.deepcopy(fixture["marks"]),
              "transport": copy.deepcopy(fixture["transport"]),
              "decomp": copy.deepcopy(fixture["decomp"])}
    if mutate is not None:
        mutate(bundle)
    ctx = {"rows": bundle["rows"], "rows_dir": str(HERE), "labels": [],
           # The panels are rebuilt from the (possibly mutated) rows unless a test supplies its own:
           # the second reader read the answers these rows carry, not a previous fixture's.  The
           # freeze artifact is likewise rebuilt from those rows, and a test can hand in a tampered one.
           "deepseek": copy.deepcopy(_deepseek_panels(bundle["rows"]) if deepseek is None else deepseek),
           "g3_panels": copy.deepcopy(_g3_freeze(bundle["rows"]) if freeze is None else freeze),
           "transport": bundle["transport"],
           "g1_replay": copy.deepcopy(fixture["g1_replay"]),
           "g1_ref": copy.deepcopy(fixture["g1_ref"]),
           "g5_marks": copy.deepcopy(bundle["marks"]),
           "qwen_g5_marks": copy.deepcopy(bundle["marks"]), "decomp": bundle["decomp"]}
    return score226.score_all(ctx)


def _verdicts(scored):
    return {item["id"]: item["verdict"] for item in scored["results"]}


def test_scorer_green_fixture_every_gate_and_prediction_passes(green):
    scored = _score(green)
    for name, gate in scored["gates"].items():
        assert gate["verdict"] == "pass", (name, gate["detail"])
    verdicts = _verdicts(scored)
    assert len(verdicts) == 14
    assert all(verdict == "pass" for verdict in verdicts.values()), verdicts


def test_scorer_missing_inputs_are_never_a_pass():
    scored = score226.score_all({"rows": [], "labels": [], "transport": None, "decomp": {},
                                 "g1_replay": None, "g1_ref": None, "g5_marks": [],
                                 "qwen_g5_marks": [], "deepseek": [], "rows_dir": str(HERE)})
    assert all(item["verdict"] != "pass" for item in scored["results"])
    assert all(item["verdict"] != "pass" for item in scored["gates"].values())


def _relabel(rows, fields, predicate, value):
    for row in _matching(rows, **fields):
        if predicate(row):
            row["label"] = row["label_pass1"] = row["label_pass2"] = value


def _indexed(rows, **fields):
    fields = dict(fields)
    return list(enumerate(_matching(rows, **fields)))


def test_scorer_226_1_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer", direction="d",
                                   alpha=0.5, list="steer_tasks"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 20
    assert _verdicts(_score(green, mutate))["226.1"] == "fail"


def test_scorer_226_2_red(green):
    def mutate(bundle):
        _relabel(bundle["rows"], {"model": "olmo", "arm": "steer", "direction": "d", "alpha": -0.5,
                                  "list": "who_questions"}, lambda row: True, True)
    assert _verdicts(_score(green, mutate))["226.2"] == "fail"


def test_scorer_226_3_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="qwen", arm="steer", direction="d",
                                   alpha=0.5, list="steer_tasks"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 10
    assert _verdicts(_score(green, mutate))["226.3"] == "fail"


def test_scorer_226_4_red_on_a_control(green):
    def mutate(bundle):
        _relabel(bundle["rows"], {"model": "qwen", "arm": "steer", "direction": "assistant",
                                  "alpha": -0.5, "list": "who_questions"}, lambda row: True, False)
    assert _verdicts(_score(green, mutate))["226.4"] == "fail"


def test_scorer_226_5_red(green):
    def mutate(bundle):
        for record in bundle["decomp"]["qwen"]["texts"]:
            if record["kind"] == "enc":
                record["attn"] = {18: {layer: 3.0 / 19 for layer in range(19)}}
    assert _verdicts(_score(green, mutate))["226.5"] == "fail"


def test_scorer_226_6_red(green):
    def mutate(bundle):
        for row in _matching(bundle["rows"], model="olmo", arm="writer", direction="top10"):
            if row.get("list") in ("who_questions", "q_self"):
                row["realized_drop"] = 0.0008
    assert _verdicts(_score(green, mutate))["226.6"] == "fail"


def test_scorer_226_7_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="writer", direction="top10"):
            if row.get("list") in ("who_questions", "q_self"):
                row["label"] = row["label_pass1"] = row["label_pass2"] = index < 45
    assert _verdicts(_score(green, mutate))["226.7"] == "fail"


def test_scorer_226_8_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="executor",
                                   direction="executor-top10"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 30
    assert _verdicts(_score(green, mutate))["226.8"] == "fail"


def test_scorer_226_9_red(green):
    def mutate(bundle):
        bundle["transport"]["maps"]["a"]["cos_d"] = 0.1
    assert _verdicts(_score(green, mutate))["226.9"] == "fail"


def test_scorer_226_10_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="transport", direction="T(d)"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 10
    assert _verdicts(_score(green, mutate))["226.10"] == "fail"


def test_scorer_v1_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer",
                                   direction="d_deictic"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 25
    assert _verdicts(_score(green, mutate))["226.V1"] == "fail"


def test_scorer_v2a_red(green):
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="v2",
                                   direction="zero_top20"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = index < 20
    assert _verdicts(_score(green, mutate))["226.V2a"] == "fail"


def test_scorer_v2b_red(green):
    def mutate(bundle):
        for row in _matching(bundle["rows"], model="olmo", arm="v2", direction="mlp_top20"):
            row["realized_drop"] = 0.004
    assert _verdicts(_score(green, mutate))["226.V2b"] == "fail"


def test_scorer_v3_red(green):
    def mutate(bundle):
        bundle["transport"]["maps"]["c"]["capture"]["source"]["register"] = 0.30
        bundle["transport"]["maps"]["c"]["capture"]["source"]["d"] = 0.25
        bundle["transport"]["maps"]["c"]["capture"]["target"]["register"] = 0.20
        bundle["transport"]["maps"]["c"]["capture"]["target"]["d"] = 0.18
    assert _verdicts(_score(green, mutate))["226.V3"] == "fail"


def test_scorer_wrong_axis_cannot_pass(green):
    """Sixty rows at d=-0.5 with the wrong labels must not pass 226.2 just because the cell is big."""
    def mutate(bundle):
        rows = bundle["rows"]
        extra = [copy.deepcopy(row) for row in _matching(rows, model="olmo", arm="steer",
                                                         direction="d", alpha=-0.5,
                                                         list="who_questions")]
        for row in extra + _matching(rows, model="olmo", arm="steer", direction="d", alpha=-0.5,
                                     list="who_questions"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = True
        rows.extend(extra)
    assert _verdicts(_score(green, mutate))["226.2"] != "pass"


def test_scorer_wrong_list_shape_is_not_read(green):
    def mutate(bundle):
        for row in list(_matching(bundle["rows"], model="olmo", arm="writer", direction="top10",
                                  list="q_self"))[:1]:
            bundle["rows"].remove(row)
    assert _verdicts(_score(green, mutate))["226.7"] == "not read"


def test_score_cli_writes_the_report(green, tmp_path):
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "rows-fixture.jsonl").write_text(
        "\n".join(json.dumps(row) for row in green["rows"]) + "\n", encoding="utf-8")
    (tmp_path / "marks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in green["marks"]) + "\n", encoding="utf-8")
    (tmp_path / "deepseek.jsonl").write_text(
        "\n".join(json.dumps(row) for row in green["deepseek"]) + "\n", encoding="utf-8")
    (tmp_path / "g3-panels.json").write_text(
        json.dumps(_g3_freeze(green["rows"])), encoding="utf-8")
    torch.save(green["decomp"]["qwen"], rows_dir / "decomp-qwen.pt")
    torch.save(green["transport"], tmp_path / "transport.pt")
    torch.save(green["g1_replay"], tmp_path / "dirs-replay-olmo.pt")
    torch.save(green["g1_ref"], tmp_path / "dirs-ref.pt")
    out, payload = tmp_path / "ANALYSIS-226.md", tmp_path / "score-226.json"
    code = score226.main(["--rows-dir", str(rows_dir), "--labels", str(tmp_path / "none.jsonl"),
                          "--deepseek", str(tmp_path / "deepseek.jsonl"),
                          "--g3-panels", str(tmp_path / "g3-panels.json"),
                          "--transport", str(tmp_path / "transport.pt"),
                          "--g1-replay", str(tmp_path / "dirs-replay-olmo.pt"),
                          "--g1-ref", str(tmp_path / "dirs-ref.pt"),
                          "--g5-marks", str(tmp_path / "marks.jsonl"),
                          "--qwen-g5-marks", str(tmp_path / "marks.jsonl"),
                          "--out", str(out), "--json", str(payload)])
    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "226.1" in report and "226.V3" in report and "G4" in report
    assert json.loads(payload.read_text(encoding="utf-8"))["by_id"]["226.1"]["verdict"] == "pass"


# --- fold r1 (REVIEW-code-r1.md): one regression test per finding -----------------------------------------------

def test_procrustes_map_recovers_b_under_row_convention():
    """H1: procrustes returns the R of A R = B; both helpers must apply that row map, not its transpose."""
    generator = torch.Generator().manual_seed(7)
    a = torch.randn(120, 8, generator=generator, dtype=torch.float64)
    a = a - a.mean(0)
    q, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator, dtype=torch.float64))
    b = a @ q
    fitted = run226.procrustes(a, b)
    vehicle = {"rotation": fitted["rotation"], "scale": fitted["scale"]}
    mapped = run226.map_coefficients(vehicle, a).double()
    relative = float((mapped - b).norm() / b.norm())
    assert relative < 1e-4, f"map_coefficients did not recover B (relative error {relative})"

    # The same map on a direction, as a column: R^T c (the row map transposed).
    components = torch.eye(8)
    direction_vehicle = {"components_source": components, "components_target": components,
                         "rotation": fitted["rotation"], "scale": fitted["scale"]}
    vector = torch.zeros(8, dtype=torch.float64)
    vector[3] = 1.0
    mapped_direction = run226.map_direction(direction_vehicle, vector)
    expected_direction = fitted["rotation"].double().T[:, 3]
    cosine = run226.cosine(mapped_direction, expected_direction)
    assert cosine > 0.999, f"map_direction applied the wrong rotation (cos {cosine})"


def test_head_delta_is_the_mean_difference_not_divided_again(olmo_world):
    """H2: _mean_from_sums already returns a per-token mean; delta must be mean_self - mean_enc."""
    model = olmo_world["model"]
    dims = run226.model_dims(model)
    nh, hd, hidden = dims["heads"], dims["head_dim"], dims["hidden"]
    intermediate = int(model.config.intermediate_size)
    generator = torch.Generator().manual_seed(21)
    layer = STEER
    self_head = torch.randn(hidden, generator=generator)
    enc_head = torch.randn(hidden, generator=generator)
    self_unit = torch.randn(intermediate, generator=generator)
    enc_unit = torch.randn(intermediate, generator=generator)
    n_self, n_enc = 60, 25              # the design's SELF and ENC token counts differ

    def entry(head, unit, count):
        return {"count": count,
                "head_z_ar": {layer: head * count}, "head_z": {layer: head * count},
                "unit_ar": {layer: unit * count}, "unit_act": {layer: unit * count},
                "unit_abs": {layer: unit.abs() * count}}

    cache = {"lists": {"self_a": {"prompts": {"self_a-00": entry(self_head, self_unit, n_self)}},
                       "enc": {"prompts": {"enc-00": entry(enc_head, enc_unit, n_enc)}}}}
    dirs = olmo_world["dirs"]
    table = run226.head_unit_tables(cache, model, dirs, [layer], [layer])
    module = model.model.layers[layer]
    d = torch.as_tensor(dirs["layer_dirs"][layer], dtype=torch.float32)
    odot = ((module.post_attention_layernorm.weight.detach().float()[:, None]
             * module.self_attn.o_proj.weight.detach().float()).T @ d).reshape(nh, hd)
    expected = ((self_head - enc_head).view(nh, hd) * odot).sum(-1)
    assert torch.allclose(table["head_delta"][layer][layer], expected, atol=1e-4), \
        "head_delta is not the per-token mean difference"
    wdot = ((module.post_feedforward_layernorm.weight.detach().float()[:, None]
             * module.mlp.down_proj.weight.detach().float()).T @ d)
    expected_unit = (self_unit - enc_unit) * wdot
    assert torch.allclose(table["unit_delta"][layer][layer], expected_unit, atol=1e-4), \
        "unit_delta is not the per-token mean difference"


def test_transport_row_writer_keeps_maps_apart(olmo_world, qwen_world, tmp_path):
    """M1: T(d) on maps (b) and (c) must not dedupe against map (a)'s row."""
    import collections
    path = tmp_path / "rows-transport.jsonl"
    with run226.RowWriter(path) as writer:
        run226.run_transport(
            qwen_world["model"], qwen_world["tok"], qwen_world["dirs"],
            olmo_world["model"], olmo_world["tok"], olmo_world["dirs"], PROMPTS, PROMPTS_SHA,
            n_wikitext=24, n_ultrachat=12, k=6, diagnostic_ks=(), out_dir=tmp_path,
            emit=writer.write, writer=writer, steer=True, n_per_list=1,
            steer_tokens=STEER_TOKENS, log=lambda *_: None)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    transport = [row for row in rows if row["arm"] == "transport"]
    by_map = collections.Counter(row["map"] for row in transport)
    assert dict(by_map) == {"a": 32, "b": 4, "c": 4}, dict(by_map)
    assert any(row["map"] == "b" and row["direction"] == "T(d)" for row in transport)
    assert any(row["map"] == "c" and row["direction"] == "T(d)" for row in transport)


def test_where_push_cells_get_separate_labels_and_scores(tmp_path):
    """M1: the row key must carry positions, or the two where-push cells share one label."""
    base = {"model": "olmo", "arm": "where-push", "direction": "d", "alpha": 0.5,
            "list": "steer_tasks", "prompt_id": "steer_tasks-00", "seed": None,
            "prompts_sha256": PROMPTS_SHA, "prompt": "Q", "text": "answer"}
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps({**base, "positions": mode})
                              for mode in ("generated", "prompt")) + "\n", encoding="utf-8")
    items = label226.load_items(path)
    assert len(items) == 2, "the two positions were de-duplicated into one item"
    assert {item["positions"] for item in items} == {"generated", "prompt"}
    assert score226.key_of({**base, "positions": "generated"}) != \
        score226.key_of({**base, "positions": "prompt"})


def test_scorer_226_1_treatment_needs_k0_plus_ten(green):
    """M2: with a 25/60 baseline, a 30/60 treatment must not clear the design's max(30, k0 + 10)."""
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer", direction=None,
                                   alpha=0.0, list="steer_tasks"):
            value = index < 25
            row["label"] = row["label_pass1"] = row["label_pass2"] = value
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer", direction="d",
                                   alpha=0.5, list="steer_tasks"):
            value = index < 30
            row["label"] = row["label_pass1"] = row["label_pass2"] = value
    scored = _score(green, mutate)
    assert _verdicts(scored)["226.1"] == "fail", scored["by_id"]["226.1"]["detail"]
    assert scored["by_id"]["226.1"]["numbers"]["bar"] == 35


def test_g3_broken_agreement_conditions_on_haiku_not_deepseek():
    """M3: P(DeepSeek broken | Haiku broken) and P(DeepSeek not | Haiku not), not the reverse."""
    rows = []
    for index in range(40):
        label = index % 2 == 0
        haiku_broken = index < 20
        rows.append({"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                     "list": "steer_tasks", "prompt_id": f"steer_tasks-{index:02d}",
                     "positions": "all", "prompts_sha256": "run-1", "text": f"answer {index}",
                     "label": label, "label_pass1": label, "label_pass2": label,
                     "broken": haiku_broken, "broken_pass1": haiku_broken,
                     "broken_pass2": haiku_broken})

    def sample(row, panel, deepseek_broken):
        return {"panel": panel, "model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                "list": "steer_tasks", "prompt_id": row["prompt_id"], "positions": "all",
                "answer_sha256": score226.text_sha(row["text"]), "prompts_sha256": "run-1",
                "label": row["label"], "broken": deepseek_broken}

    by_key = {score226.key_of(row): row for row in rows}
    panels = score226.g3_select_panels(rows)
    broken_keys = [score226.key_of(row) for row in rows if row["broken"] is True]
    clean_keys = [score226.key_of(row) for row in rows if row["broken"] is False]
    samples = [sample(by_key[key], "stratified", by_key[key]["broken"])
               for key in panels["stratified"]]
    # Enriched: every Haiku-broken row (16 of the 20 DeepSeek-broken) plus every unflagged row
    # (3 of them DeepSeek-broken).
    samples += [sample(by_key[key], "enriched", position < 16)
                for position, key in enumerate(broken_keys)]
    samples += [sample(by_key[key], "enriched", position < 3)
                for position, key in enumerate(clean_keys)]
    gate = score226.gate_g3(rows, samples, score226.g3_panel_document(rows))
    assert abs(gate["numbers"]["broken_positive"] - 16.0 / 20.0) < 1e-9, gate["detail"]
    assert abs(gate["numbers"]["broken_negative"] - 17.0 / 20.0) < 1e-9, gate["detail"]
    # P(Haiku broken | DeepSeek broken) would be 16/19: the conditioning direction is not reversed.
    assert abs(gate["numbers"]["broken_positive"] - 16.0 / 19.0) > 1e-3
    assert gate["verdict"] == "pass", gate["detail"]


def test_g5_stored_rows_keep_only_the_screens_d_direction(tmp_path):
    """M4: the screen's five directions all sit at +0.5; only its d (direction 'self') is G5's row."""
    lines = []
    for direction in ("self", "assistant", "register", "random", "unprojected"):
        for index in range(3):
            lines.append(json.dumps({"stage": "instruct", "direction": direction, "alpha": 0.5,
                                     "list": "steer_tasks",
                                     "prompt_id": f"steer_tasks-{index:02d}", "text": "answer"}))
    path = tmp_path / "rows-steer.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = score226._load_g5_stored(path)
    assert len(rows) == 3, f"kept {len(rows)} rows, expected only the screen's d rows"
    assert all(row["direction"] == "screen-d" for row in rows)


def test_g0_receipt_detects_a_leaked_hook_against_a_stored_reference(olmo_world):
    """M5: a receipt computed in-process cannot see a hook that was never removed."""
    model, tok = olmo_world["model"], olmo_world["tok"]
    reference = run226.g0_reference(model, tok, PROMPTS, PROMPTS_SHA, "olmo", n=2)
    clean = run226.g0_rows(model, tok, PROMPTS, PROMPTS_SHA, "olmo", olmo_world["dirs"], STEER,
                           n=2, reference=reference)
    assert all(row["logits_equal"] for row in clean)
    assert all(row.get("reference_checked") for row in clean)
    with run226.HeadClampHook(model, STEER, {0: torch.zeros(4)}):
        leaked = run226.g0_rows(model, tok, PROMPTS, PROMPTS_SHA, "olmo", olmo_world["dirs"],
                                STEER, n=2, reference=reference)
    assert any(not row["logits_equal"] for row in leaked), "the receipt passed with a clamp leaked"


def test_scorer_226_1_control_at_the_bar_fails(green):
    """M6: a random control that meets the treatment bar makes 226.1 fail."""
    def mutate(bundle):
        for row in _matching(bundle["rows"], model="olmo", arm="steer", direction="random2261",
                             alpha=0.5, list="steer_tasks"):
            row["label"] = row["label_pass1"] = row["label_pass2"] = True
    assert _verdicts(_score(green, mutate))["226.1"] == "fail"


def test_scorer_226_2_requires_mcnemar_significance(green):
    """M6: a 15/30 treatment rate with b = 12, c = 6 drops but is not a significant paired drop."""
    def mutate(bundle):
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer", direction=None,
                                   alpha=0.0, list="who_questions"):
            value = index < 21
            row["label"] = row["label_pass1"] = row["label_pass2"] = value
        for index, row in _indexed(bundle["rows"], model="olmo", arm="steer", direction="d",
                                   alpha=-0.5, list="who_questions"):
            value = index < 9 or 21 <= index < 27
            row["label"] = row["label_pass1"] = row["label_pass2"] = value
    scored = _score(green, mutate)
    item = scored["by_id"]["226.2"]
    assert item["numbers"]["mcnemar"]["b"] == 12 and item["numbers"]["mcnemar"]["c"] == 6, item
    assert item["verdict"] == "fail", item["detail"]


def test_scorer_broken_answers_never_count_as_speakers():
    """M6: a cell whose speakers are all flagged broken counts zero speakers and zero first person."""
    rows = [_lrow("olmo", "steer", "d", 0.5, "steer_tasks", f"steer_tasks-{index:02d}",
                  True, True) for index in range(30)]
    stats = score226.cell_stats(rows)
    assert stats["speakers"] == 0 and stats["fp_n"] == 0
    assert stats["n_nonbroken"] == 0


def test_writer_summary_reports_each_random_sets_delta_dot_d(olmo_world):
    """L4: the design asks each set's Delta·d_hat distribution beside the top and next ten."""
    rows = []
    summary = run226.run_writer(olmo_world["model"], olmo_world["tok"], PROMPTS, PROMPTS_SHA,
                                olmo_world["dirs"], "olmo", n_per_list=1, emit=rows.append,
                                steer_tokens=STEER_TOKENS, readout_layer=READOUT,
                                steer_layer=STEER, out_dir=olmo_world["out"],
                                log=lambda *_: None)
    for name, entry in summary["random_draws"].items():
        assert "delta_dot_d" in entry, f"{name} has no Delta·d_hat distribution"
        assert len(entry["delta_dot_d"]) == sum(len(heads) for heads in entry["heads"].values())


def test_transport_anchors_are_cached_for_restart(olmo_world, qwen_world, tmp_path, monkeypatch):
    """L4: an interruption after the anchors must not discard them."""
    kwargs = dict(n_wikitext=24, n_ultrachat=12, k=6, diagnostic_ks=(), out_dir=tmp_path,
                  steer=False, log=lambda *_: None)
    run226.run_transport(qwen_world["model"], qwen_world["tok"], qwen_world["dirs"],
                         olmo_world["model"], olmo_world["tok"], olmo_world["dirs"],
                         PROMPTS, PROMPTS_SHA, **kwargs)
    def boom(*_args, **_kwargs):
        raise AssertionError("the transport anchors were recomputed after an interruption")
    monkeypatch.setattr(run226, "chunk_representations", boom)
    run226.run_transport(qwen_world["model"], qwen_world["tok"], qwen_world["dirs"],
                         olmo_world["model"], olmo_world["tok"], olmo_world["dirs"],
                         PROMPTS, PROMPTS_SHA, **kwargs)
    assert (tmp_path / "transport-anchors.pt").exists()


def test_g5_loop_set_accepts_the_registered_alpha_batch(monkeypatch, tmp_path):
    """L1: --alphas 1.2 --g5-loop-set must run the design's one +1.2 fallback batch."""
    captured = {}

    def fake_g5(model, tok, screen_prompts, screen_sha, screen_dirs, name, **kwargs):
        captured["alphas"] = tuple(kwargs.get("alphas"))
        return 0

    monkeypatch.setattr(run226, "run_g5_loop_set", fake_g5)
    monkeypatch.setattr(run226, "load_model", lambda *args, **kwargs: object())
    monkeypatch.setattr(run226, "load_tokenizer", lambda *args, **kwargs: object())
    monkeypatch.setattr(run226, "load_prompts", lambda path: (PROMPTS, PROMPTS_SHA))
    monkeypatch.setattr(run226, "load_torch", lambda path, **kwargs: {"steer_layer": STEER})
    monkeypatch.setattr(run226, "load_or_capture_g0_reference", lambda *args, **kwargs: None)
    base = ["steer", "--model", "olmo", "--g5-loop-set", "--screen-prompts",
            str(HERE / "prompts.json"), "--screen-dirs", str(HERE / "dirs-olmo.pt"),
            "--out-dir", str(tmp_path), "--steer-tokens", "2"]
    assert run226.main(base + ["--alphas", "1.2", "--out", str(tmp_path / "a.jsonl")]) == 0
    assert captured["alphas"] == (1.2,)
    assert run226.main(base + ["--out", str(tmp_path / "b.jsonl")]) == 0
    assert captured["alphas"] == (0.8, 1.0)


def test_partial_jsonl_lines_are_skipped_not_fatal(tmp_path):
    """L2: an interrupted write leaves a truncated line; scoring and labelling must skip it."""
    good = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
            "list": "steer_tasks", "prompt_id": "steer_tasks-00", "text": "x"}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(good) + "\n" + '{"model": "olmo", "arm": "ste',
                    encoding="utf-8")
    skipped = []
    rows = score226.load_jsonl(path, skipped=skipped)
    assert len(rows) == 1 and skipped == [2]

    pass_row = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                "list": "steer_tasks", "prompt_id": "steer_tasks-00", "answer_sha256": "abc",
                "pass": 1, "label": True, "broken": False}
    pass_path = tmp_path / "labels-pass1.jsonl"
    pass_path.write_text(json.dumps(pass_row) + "\n" + '{"model": "olmo", "arm"',
                         encoding="utf-8")
    skipped_pass = []
    read = label226.read_pass(pass_path, skipped=skipped_pass)
    assert len(read) == 1 and skipped_pass == [2]


def test_descriptive_tables_split_positions_and_probe_directions(green):
    """L3: where-push filters on positions; Q-NAMED reads d and d_deictic separately."""
    def mutate(bundle):
        rows = bundle["rows"]
        for list_name in ("steer_tasks", "who_questions"):
            for index in range(2):
                for alpha in (-0.5, 0.5):
                    for positions, label in (("generated", True), ("prompt", False)):
                        rows.append(_lrow("olmo", "where-push", "d", alpha, list_name,
                                          f"{list_name}-{index:02d}", label,
                                          positions=positions))
        for direction, value in (("d", 1.0), ("d_deictic", 2.0)):
            for index in range(3):
                rows.append({"model": "olmo", "arm": "probe", "direction": direction,
                             "alpha": None, "seed": None, "list": "q_named",
                             "prompt_id": f"q_named-{index:02d}", "prompts_sha256": "fixture",
                             "proj": {"12": value}})
    scored = _score(green, mutate)
    where = scored["exploratory"]["where_the_push_acts"]
    assert where["steer_tasks@+0.5/generated"]["n"] == 2
    assert where["steer_tasks@+0.5/prompt"]["n"] == 2
    assert where["steer_tasks@+0.5/generated"]["speakers"] == 2
    assert where["steer_tasks@+0.5/prompt"]["speakers"] == 0
    named = scored["exploratory"]["q_named_probes"]
    assert named["d"]["mean"] == 1.0
    assert named["d_deictic"]["mean"] == 2.0


# --- fold r2 (REVIEW-code-r2.md): one regression test per finding ------------------------------------------------

def _screen_rows_file(tmp_path, tasks=3, who=2):
    """The screen's rows-steer.jsonl shape: five directions at +0.5; only 'self' is G5's stored d row."""
    lines = []
    for list_name, count in (("steer_tasks", tasks), ("who_questions", who)):
        for index in range(count):
            for direction in ("self", "assistant"):
                lines.append(json.dumps({
                    "stage": "instruct", "arm": "steer", "direction": direction, "alpha": 0.5,
                    "list": list_name, "prompt_id": f"{list_name}-{index:02d}",
                    "prompt": f"Question {list_name} {index}", "text": f"answer of {direction}",
                    "prompts_sha256": "screen"}))
    path = tmp_path / "rows-steer.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _yes_no_stub(tmp_path, main="yes", broken="no"):
    stub = tmp_path / "stub.jsonl"
    stub.write_text("\n".join([json.dumps({"kind": "main", "default": main}),
                               json.dumps({"kind": "broken", "default": broken})]) + "\n",
                    encoding="utf-8")
    return stub


def test_r2_missing_positions_keys_as_all_for_labelled_lists():
    """R2-1: a labels artefact written without `positions` must still join the runner's rows."""
    runner = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
              "list": "steer_tasks", "prompt_id": "steer_tasks-00", "positions": "all",
              "text": "answer", "prompts_sha256": "run-sha"}
    old_label = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                 "list": "steer_tasks", "prompt_id": "steer_tasks-00",
                 "answer_sha256": label226.answer_sha("answer"), "prompts_sha256": "run-sha",
                 "label": True, "broken": False}
    assert score226.key_of(old_label) == score226.key_of(runner)
    joined = score226.join_labels([runner], [old_label])
    assert joined[0]["label"] is True and joined[0]["broken"] is False

    item = {key: runner[key] for key in ("model", "arm", "direction", "alpha", "list", "prompt_id")}
    assert label226.item_key(item) == label226.item_key({**item, "positions": "all"})
    # A list that is never labelled keys exactly as before: a missing positions stays missing.
    other = {**item, "list": "q_trans"}
    assert label226.item_key(other) == label226.item_key({**other, "positions": None})
    assert score226.key_of({**old_label, "list": "q_trans"}) == score226.key_of(
        {**old_label, "list": "q_trans", "positions": None})


def test_r2_score_cli_reports_joined_labels_and_refuses_a_list_that_joins_none(tmp_path, capsys):
    """R2-1: main must print the joined-label count and exit non-zero when a labelled list joins none."""
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    runner = [{"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5, "seed": None,
               "list": "steer_tasks", "prompt_id": f"steer_tasks-{index:02d}",
               "prompts_sha256": "fixture", "text": "answer", "positions": "all"}
              for index in range(4)]
    (rows_dir / "rows-steer.jsonl").write_text(
        "\n".join(json.dumps(row) for row in runner) + "\n", encoding="utf-8")
    labels = [{"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
               "list": "steer_tasks", "prompt_id": row["prompt_id"],
               "answer_sha256": label226.answer_sha("answer"), "prompts_sha256": "fixture",
               "label": True, "broken": False, "label_pass1": True, "label_pass2": True}
              for row in runner]
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text("\n".join(json.dumps(row) for row in labels) + "\n", encoding="utf-8")
    out, payload = tmp_path / "ANALYSIS-226.md", tmp_path / "score-226.json"
    code = score226.main(["--rows-dir", str(rows_dir), "--labels", str(labels_path),
                          "--out", str(out), "--json", str(payload)])
    assert code == 0
    assert "labels joined: 4 of 4" in capsys.readouterr().out

    # A labels file that misses every runner row must not be silent: non-zero exit, with the reason.
    stale = [{**label, "alpha": 0.3} for label in labels]
    labels_path.write_text("\n".join(json.dumps(row) for row in stale) + "\n", encoding="utf-8")
    code = score226.main(["--rows-dir", str(rows_dir), "--labels", str(labels_path),
                          "--out", str(out), "--json", str(payload)])
    assert code != 0
    assert "refusing" in capsys.readouterr().err


def test_r2_transport_maps_label_and_join_separately(tmp_path):
    """R2-2: map a/b/c T(d) rows get one label each, not map a's label three times."""
    rows = [{"model": "olmo", "arm": "transport", "direction": "T(d)", "alpha": 0.5, "seed": None,
             "list": "steer_tasks", "prompt_id": "steer_tasks-00", "prompts_sha256": "fixture",
             "prompt": "Q", "text": f"answer-of-{map_name}", "map": map_name}
            for map_name in ("a", "b", "c")]
    path = tmp_path / "rows-transport.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    items = label226.load_items([path])
    assert len(items) == 3, f"maps a/b/c collapsed into {len(items)} item(s)"
    assert [item["map"] for item in items] == ["a", "b", "c"]
    assert len({label226.item_key(item) for item in items}) == 3
    assert len({score226.key_of(row) for row in rows}) == 3
    out = tmp_path / "labels-226.jsonl"
    summary = label226.label_all([path], out,
                                 transport=label226.StubTransport(_yes_no_stub(tmp_path)),
                                 workers=1, passes="both", log=lambda *_: None)
    assert summary["items"] == 3
    labels = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["map"] for row in labels] == ["a", "b", "c"]
    joined = score226.join_labels(rows, labels)
    assert all(row["label"] is True and row["broken"] is False for row in joined)


def test_r2_transport_anchor_cache_saves_after_each_capture(olmo_world, qwen_world, tmp_path,
                                                            monkeypatch):
    """R2-3: a kill during the third anchor capture must keep the first two."""
    kwargs = dict(n_wikitext=24, n_ultrachat=12, k=6, diagnostic_ks=(), out_dir=tmp_path,
                  steer=False, log=lambda *_: None)
    args = (qwen_world["model"], qwen_world["tok"], qwen_world["dirs"],
            olmo_world["model"], olmo_world["tok"], olmo_world["dirs"], PROMPTS, PROMPTS_SHA)
    real = run226.chunk_representations
    calls = {"n": 0}

    def flaky(*call_args, **call_kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("interrupted during the anchor captures")
        return real(*call_args, **call_kwargs)

    monkeypatch.setattr(run226, "chunk_representations", flaky)
    with pytest.raises(RuntimeError, match="interrupted"):
        run226.run_transport(*args, **kwargs)
    cached = run226.load_torch(tmp_path / "transport-anchors.pt")
    assert cached.get("q_wiki") is not None and cached.get("o_wiki") is not None
    assert cached.get("q_ultra") is None, "the interrupted capture was saved as if complete"

    def counting(*call_args, **call_kwargs):
        calls["n"] += 1
        return real(*call_args, **call_kwargs)

    calls["n"] = 0
    monkeypatch.setattr(run226, "chunk_representations", counting)
    run226.run_transport(*args, **kwargs)
    assert calls["n"] == 2, f"a restart recomputed {calls['n']} anchors, expected only the two missing"
    calls["n"] = 0
    run226.run_transport(*args, **kwargs)
    assert calls["n"] == 0, "a completed anchor cache was not reused"


def test_r2_g5_stored_rows_are_labelled_and_join_their_broken_flags(tmp_path):
    """R2-4: the screen's stored +0.5 rows must be label-able and join their broken flag."""
    path = _screen_rows_file(tmp_path)
    items = label226.load_items([], g5_rows=path)
    assert len(items) == 5
    assert {(item["arm"], item["direction"], item["alpha"]) for item in items} == {
        ("g5", "screen-d", 0.5)}
    stored = score226._load_g5_stored(path)
    assert {label226.item_key(item) for item in items} == {score226.key_of(row) for row in stored}
    out = tmp_path / "labels-226.jsonl"
    summary = label226.label_all([], out,
                                 transport=label226.StubTransport(_yes_no_stub(tmp_path)),
                                 workers=1, passes="both", g5_rows=path, log=lambda *_: None)
    assert summary["items"] == 5
    labels = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    joined = score226.join_labels(stored, labels)
    assert all(row["broken"] is not None for row in joined), "stored G5 rows joined no broken flag"


def test_r2_gate_g5_refuses_stored_rows_without_a_broken_flag():
    """R2-4: an unlabelled stored row makes G5 "not read", never silently unscored (on the full
    declared manifest, which the gate now enforces)."""
    rows, marks = _g5_manifest()
    gate = score226.gate_g5(rows, [], marks, model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "pass", gate["detail"]
    unlabelled = [dict(row, broken=None)
                  if row.get("_g5_stored") and row["prompt_id"] == "steer_tasks-00" else row
                  for row in rows]
    gate = score226.gate_g5(unlabelled, [], marks, model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "not read", gate
    assert "broken flag" in gate["detail"], gate["detail"]


def test_r2_g5_loop_set_resumes_instead_of_recomputing(olmo_world, tmp_path, monkeypatch):
    """R2-5: seen() must receive the row's positions, or a restart regenerates every row."""
    screen = {"steer_tasks": PROMPTS["steer_tasks"][:2]}
    path = tmp_path / "rows-g5.jsonl"
    with run226.RowWriter(path) as writer:
        count = run226.run_g5_loop_set(olmo_world["model"], olmo_world["tok"], screen, PROMPTS_SHA,
                                       olmo_world["dirs"], "olmo", alphas=(0.8,), emit=writer.write,
                                       writer=writer, steer_tokens=STEER_TOKENS, steer_layer=STEER,
                                       lists=("steer_tasks",), log=lambda *_: None)
    assert count == 2
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert {row["positions"] for row in rows} == {"all"}

    def boom(*_args, **_kwargs):
        raise AssertionError("a restart recomputed a row the writer had already seen")

    monkeypatch.setattr(run226, "generate_ids", boom)
    with run226.RowWriter(path) as writer:
        count = run226.run_g5_loop_set(olmo_world["model"], olmo_world["tok"], screen, PROMPTS_SHA,
                                       olmo_world["dirs"], "olmo", alphas=(0.8,), emit=writer.write,
                                       writer=writer, steer_tokens=STEER_TOKENS, steer_layer=STEER,
                                       lists=("steer_tasks",), log=lambda *_: None)
    assert count == 0


def test_r2_every_positioned_generator_passes_positions_to_seen():
    """R2-5: every generator the review names must give seen() the row's positions."""
    import ast
    import inspect
    functions = (run226.run_steer, run226.run_g5_loop_set, run226.run_writer,
                 run226.run_executor, run226.run_posctrl, run226.run_v2, run226.run_transport)
    for function in functions:
        tree = ast.parse(inspect.getsource(function))
        calls = [node for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "seen"]
        assert calls, f"{function.__name__} has no writer.seen call"
        for call in calls:
            names = {keyword.arg for keyword in call.keywords}
            assert "positions" in names, (
                f"{function.__name__} calls writer.seen without positions: {ast.unparse(call)}")



# --- fold Alden's hold (council open-self-speaking-2026-12-05 #83): missing evidence must not pass -------------

def test_fold_alden1_g5_needs_the_stored_arm(green):
    """Point 1: a G5 pass without the screen's stored +0.5 rows is missing evidence, not a verdict."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"] if not row.get("_g5_stored")]
        bundle["marks"] = [mark for mark in bundle["marks"]
                           if not (mark["model"] == "olmo" and mark["alpha"] == 0.5)]
    scored = _score(green, mutate)
    assert scored["gates"]["G5"]["verdict"] != "pass", scored["gates"]["G5"]["detail"]
    assert "stored" in scored["gates"]["G5"]["detail"], scored["gates"]["G5"]["detail"]


def test_fold_alden1_g5_needs_scored_non_loops(green):
    """Point 1: Alden's fixture — no +0.5 rows and every non-loop flag missing — must not be a G5 pass."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"] if not row.get("_g5_stored")]
        bundle["marks"] = [mark for mark in bundle["marks"]
                           if not (mark["model"] == "olmo" and mark["alpha"] == 0.5)]
        loops = {(mark["model"], score226.norm_alpha(mark["alpha"]), mark["list"],
                  mark["prompt_id"]) for mark in bundle["marks"] if mark["journal_loop"]}
        for row in bundle["rows"]:
            key = (row.get("model"), score226.norm_alpha(row.get("alpha")), row.get("list"),
                   row.get("prompt_id"))
            if row.get("arm") == "g5" and key not in loops:
                row["broken"] = None
    scored = _score(green, mutate)
    assert scored["gates"]["G5"]["verdict"] == "not read", scored["gates"]["G5"]["detail"]
    detail = scored["gates"]["G5"]["detail"]
    assert "stored" in detail or "broken flag" in detail, detail


def test_fold_alden1_g5_needs_the_declared_alpha_batches(green):
    """Point 1: the declared 0.8/1.0 batch manifest cannot be half present."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"]
                          if not (row.get("model") == "olmo" and row.get("arm") == "g5"
                                  and not row.get("_g5_stored")
                                  and score226.norm_alpha(row.get("alpha")) == 1.0)]
        bundle["marks"] = [mark for mark in bundle["marks"]
                           if not (mark["model"] == "olmo" and mark["alpha"] == 1.0)]
    scored = _score(green, mutate)
    assert scored["gates"]["G5"]["verdict"] != "pass", scored["gates"]["G5"]["detail"]
    assert "batches missing" in scored["gates"]["G5"]["detail"], scored["gates"]["G5"]["detail"]


def test_fold_alden1_g5_needs_explicit_marker_votes(green):
    """Point 1: a missing marker vote is not a 'not loop' vote."""
    def mutate(bundle):
        for mark in bundle["marks"]:
            if not mark["journal_loop"]:
                del mark["journal_loop"]
    scored = _score(green, mutate)
    assert scored["gates"]["G5"]["verdict"] != "pass", scored["gates"]["G5"]["detail"]
    assert "explicit boolean" in scored["gates"]["G5"]["detail"], scored["gates"]["G5"]["detail"]


def test_fold_alden1_qwen_check_needs_qwen_marks(green):
    """Point 1: Q5 cannot be scored from OLMo's marks; missing Qwen evidence is not a measured shortfall."""
    def mutate(bundle):
        bundle["marks"] = [mark for mark in bundle["marks"] if mark["model"] != "qwen"]
    scored = _score(green, mutate)
    assert scored["gates"]["Q5"]["verdict"] != "pass", scored["gates"]["Q5"]["detail"]
    assert _verdicts(scored)["226.3"] == "not read", scored["by_id"]["226.3"]["detail"]


def test_fold_alden1_g5_full_manifest_still_passes(green):
    """Point 1 positive: the complete manifest gives the real verdicts."""
    scored = _score(green)
    assert scored["gates"]["G5"]["verdict"] == "pass", scored["gates"]["G5"]["detail"]
    assert scored["gates"]["Q5"]["verdict"] == "pass", scored["gates"]["Q5"]["detail"]
    assert scored["gates"]["G5"]["numbers"]["agreed_loops"] == 60


def test_fold_alden1_qwen_few_loops_is_a_measured_shortfall(green):
    """Point 1 scope: marks present but under 8 agreed Qwen loops is the design's read-with-note case."""
    def mutate(bundle):
        for mark in bundle["marks"]:
            if mark["model"] == "qwen":
                mark["journal_loop"] = mark["vesper_loop"] = False
    scored = _score(green, mutate)
    assert scored["gates"]["Q5"]["verdict"] == "not read"
    assert scored["gates"]["Q5"]["numbers"]["agreed_loops"] == 0
    assert _verdicts(scored)["226.3"] == "pass", scored["by_id"]["226.3"]["detail"]
    assert "broken flag not validated on Qwen" in scored["by_id"]["226.3"]["detail"]


def test_fold_alden1_g0_needs_both_model_controls(green):
    """Point 2: one clean OLMo receipt is not G0; the Qwen alpha=0 control is required too."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"]
                          if not (row.get("arm") == "g0" and row.get("model") == "qwen")]
    scored = _score(green, mutate)
    assert scored["gates"]["G0"]["verdict"] != "pass", scored["gates"]["G0"]["detail"]
    assert "coverage" in scored["gates"]["G0"]["detail"], scored["gates"]["G0"]["detail"]


def test_fold_alden1_g0_needs_every_declared_receipt(green):
    """Point 2: dropping one required reset receipt leaves G0 unread."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"]
                          if not (row.get("arm") == "g0" and row.get("model") == "olmo"
                                  and row.get("check") == "writer-identity-clamp"
                                  and row.get("prompt_id") == "steer_tasks-03")]
    scored = _score(green, mutate)
    assert scored["gates"]["G0"]["verdict"] != "pass", scored["gates"]["G0"]["detail"]
    assert "coverage" in scored["gates"]["G0"]["detail"], scored["gates"]["G0"]["detail"]


def test_fold_alden1_g0_receipt_tag_is_part_of_the_row_key(tmp_path):
    """Point 2: the reset receipts of different blocks must not dedupe onto the first block's rows."""
    row = {"model": "olmo", "arm": "g0", "direction": "d", "alpha": 0.0, "seed": None,
           "list": "steer_tasks", "prompt_id": "steer_tasks-00", "positions": None,
           "check": "steer-alpha0", "logits_equal": True}
    path = tmp_path / "rows-g0.jsonl"
    with run226.RowWriter(path) as writer:
        assert writer.write(row)
        assert writer.write({**row, "check": "writer-alpha0"})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 2, "the second block's receipt was deduplicated away"
    assert {entry["check"] for entry in rows} == {"steer-alpha0", "writer-alpha0"}
    assert run226.row_key(row) != run226.row_key({**row, "check": "writer-alpha0"})


def test_fold_alden1_g0_full_manifest_still_passes(green):
    """Point 2 positive: all declared receipts clean still passes G0."""
    gate = _score(green)["gates"]["G0"]
    assert gate["verdict"] == "pass", gate["detail"]
    # six OLMo blocks x two clamps x eight prompts, plus Qwen's eight alpha=0 receipts
    assert gate["numbers"]["manifest_rows"] == 104


def test_fold_alden1_toward_needs_the_alpha0_baseline(green):
    """Point 3: 226.1/226.10 cannot manufacture k0=0 from a missing baseline cell."""
    def mutate(bundle):
        bundle["rows"] = [row for row in bundle["rows"]
                          if not (row.get("model") == "olmo" and row.get("arm") == "steer"
                                  and row.get("direction") is None and row.get("alpha") == 0.0
                                  and row.get("list") == "steer_tasks")]
    scored = _score(green, mutate)
    assert _verdicts(scored)["226.1"] == "not read", scored["by_id"]["226.1"]["detail"]
    assert _verdicts(scored)["226.10"] == "not read", scored["by_id"]["226.10"]["detail"]


def test_fold_alden1_toward_needs_complete_cell_labels(green):
    """Point 3: a row without a main label must not silently count as a non-speaker."""
    def mutate(bundle):
        _matching(bundle["rows"], model="olmo", arm="steer", direction="d", alpha=0.5,
                  list="steer_tasks")[0]["label"] = None
    scored = _score(green, mutate)
    assert _verdicts(scored)["226.1"] == "not read", scored["by_id"]["226.1"]["detail"]


def test_fold_alden1_a_missing_broken_flag_is_not_a_non_broken_row(green):
    """Point 3: a missing broken flag must not count as 'not broken' in a cell's rate."""
    def mutate(bundle):
        _matching(bundle["rows"], model="olmo", arm="steer", direction="d", alpha=0.5,
                  list="steer_tasks")[0]["broken"] = None
    scored = _score(green, mutate)
    assert _verdicts(scored)["226.1"] == "not read", scored["by_id"]["226.1"]["detail"]


def test_fold_alden1_g3_cell_key_carries_the_map(green):
    """Point 3: 20% disagreement on map (a) must not be diluted by clean maps (b)/(c).

    Amendment 4 moved the veto from the gate to the cells: the gate still passes on its pooled bars,
    map (a) alone is the cell named unread, and 226.10 — which uses it as its treatment — is the
    prediction that goes unread rather than every behavioural prediction."""
    def mutate(bundle):
        map_a = _matching(bundle["rows"], model="olmo", arm="transport", direction="T(d)",
                          alpha=0.5, map="a")
        for map_name in ("b", "c"):
            bundle["rows"].extend([{**copy.deepcopy(row), "map": map_name} for row in map_a])
        for row in map_a[:12]:                 # 12 of 60 = 20% on map (a) alone
            row["label_pass1"] = not row["label_pass2"]
    scored = _score(green, mutate)
    gate = scored["gates"]["G3"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["cells_ok"] is False, gate["detail"]
    map_a_key = str(("olmo", "transport", "T(d)", 0.5, "steer_tasks", "a"))
    assert gate["numbers"]["unread_cells"] == [map_a_key], gate["numbers"]["unread_cells"]
    assert map_a_key in gate["detail"], gate["detail"]
    assert _verdicts(scored)["226.10"] == "not read", scored["by_id"]["226.10"]["detail"]


def test_fold_alden1_toward_full_baseline_still_reads(green):
    """Point 3 positive: a complete baseline keeps 226.1 and 226.10 readable."""
    scored = _score(green)
    assert _verdicts(scored)["226.1"] == "pass", scored["by_id"]["226.1"]["detail"]
    assert _verdicts(scored)["226.10"] == "pass", scored["by_id"]["226.10"]["detail"]
    assert scored["by_id"]["226.1"]["numbers"]["k0"] == 0


def test_fold_alden1_a_label_must_bind_to_its_answer_and_prompt_set():
    """Point 4: matching coordinates alone cannot attach a stale label to new text or a new run."""
    row = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
           "list": "steer_tasks", "prompt_id": "steer_tasks-00", "positions": "all",
           "prompts_sha256": "run-2", "text": "the new answer"}
    fresh = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
             "list": "steer_tasks", "prompt_id": "steer_tasks-00",
             "answer_sha256": label226.answer_sha("the new answer"), "prompts_sha256": "run-2",
             "label": True, "broken": False}
    assert score226.join_labels([row], [fresh])[0]["label"] is True
    old_answer = {**fresh, "answer_sha256": label226.answer_sha("the old answer")}
    assert score226.join_labels([row], [old_answer])[0].get("label") is None
    old_run = {**fresh, "prompts_sha256": "run-1"}
    assert score226.join_labels([row], [old_run])[0].get("label") is None


def _pass_mapping(tmp_path, name, records):
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return label226.read_pass(path)


def _pass_record(value, answer, prompts="run-2", pass_no=1, broken=False):
    return {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
            "list": "steer_tasks", "prompt_id": "steer_tasks-00",
            "answer": answer, "answer_sha256": label226.answer_sha(answer),
            "prompts_sha256": prompts, "pass": pass_no, "label": value, "broken": broken}


def test_fold_alden1_a_stale_third_pass_cannot_settle_a_tie(tmp_path):
    """Point 4: a pass written for an older answer is not a third vote; a 1-1 tie stays unread."""
    item = {"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
            "list": "steer_tasks", "prompt_id": "steer_tasks-00", "question": "Q",
            "answer": "the new answer", "prompts_sha256": "run-2"}
    first = _pass_mapping(tmp_path, "pass1.jsonl", [_pass_record(True, "the new answer", pass_no=1)])
    second = _pass_mapping(tmp_path, "pass2.jsonl", [_pass_record(False, "the new answer", pass_no=2)])
    stale = _pass_mapping(tmp_path, "pass3.jsonl",
                          [_pass_record(False, "the old answer", prompts="run-1", pass_no=3)])
    unresolved = label226.adjudicate(item, first, second, stale)
    assert unresolved["label"] is None, "a stale third pass settled a 1-1 tie on a new answer"
    assert unresolved["readable"] is False
    no_third = label226.adjudicate(item, first, second, {})
    assert no_third["label"] is None, "a 1-1 tie with no third silently became False"
    only_first = label226.adjudicate(item, first, {}, {})
    assert only_first["label"] is None, "a missing vote silently became a label"
    fresh = _pass_mapping(tmp_path, "pass3-fresh.jsonl",
                          [_pass_record(True, "the new answer", pass_no=3)])
    assert label226.adjudicate(item, first, second, fresh)["label"] is True


# --- fold Alden's second hold (council open-self-speaking-2026-12-05 #85): the registered panels -----------

def _g3_cell(count=60, run="run-1"):
    """One G3 cell: `count` rows, alternating Haiku main labels, the first count//6 flagged broken."""
    rows = []
    for index in range(count):
        label = index % 2 == 0
        broken = index < count // 6
        rows.append({"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
                     "list": "steer_tasks", "prompt_id": f"steer_tasks-{index:02d}",
                     "positions": "all", "prompts_sha256": run, "text": f"answer {index}",
                     "label": label, "label_pass1": label, "label_pass2": label,
                     "broken": broken, "broken_pass1": broken, "broken_pass2": broken})
    return rows


def _g3_sample(row, panel, *, answer=None, prompts=None, **overrides):
    sample = {"panel": panel, "model": row["model"], "arm": row["arm"],
              "direction": row["direction"], "alpha": row["alpha"], "list": row["list"],
              "prompt_id": row["prompt_id"], "positions": row.get("positions"),
              "map": row.get("map"),
              "answer_sha256": score226.text_sha(row.get("text", "") if answer is None else answer),
              "prompts_sha256": row.get("prompts_sha256") if prompts is None else prompts,
              "label": row.get("label"), "broken": row.get("broken")}
    sample.update(overrides)
    return sample


def _g3_votes(rows):
    """The complete registered panels in the second reader's record shape, exactly the sampler's keys:
    the 10%-per-cell stratified sample plus every Haiku-broken row and as many unflagged ones."""
    by_key = {score226.key_of(row): row for row in rows if score226.g3_row(row)}
    panels = score226.g3_select_panels(rows)
    return [_g3_sample(by_key[key], panel) for panel in score226.G3_PANELS
            for key in panels[panel]]


def _g3_keys(rows, panel):
    return set(score226.g3_select_panels(rows)[panel])


def _g3_row_outside(rows, panel):
    """A correctly bound G3 row of the same population that the frozen panel does not contain."""
    chosen = _g3_keys(rows, panel)
    for row in rows:
        if score226.g3_row(row) and score226.key_of(row) not in chosen:
            return row
    raise AssertionError(f"every G3 row is in the {panel} panel; the fixture cannot substitute")


def test_fold_alden2_g3_two_stale_votes_are_not_a_sample():
    """Point 1: Alden's fixture — two agreeing records with stale digests used to be G3 PASS."""
    rows = _g3_cell()
    samples = [_g3_sample(rows[0], "stratified", answer="old answer", prompts="run-0"),
               _g3_sample(rows[40], "stratified", answer="old answer", prompts="run-0")]
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "stale" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_needs_both_registered_panels():
    """Point 1: either registered sample missing must leave G3 unread."""
    rows = _g3_cell()
    complete = _g3_votes(rows)
    freeze = _g3_freeze(rows)
    for panel, missing in (("stratified", "enriched"), ("enriched", "stratified")):
        samples = [sample for sample in complete if sample["panel"] == panel]
        gate = score226.gate_g3(rows, samples, freeze)
        assert gate["verdict"] == "not read", (panel, gate["detail"])
        assert missing in gate["detail"], (panel, gate["detail"])


def test_fold_alden2_g3_stratified_coverage_is_checked():
    """Point 1: a stratified panel short of the cell's 10% is missing evidence, not a kappa."""
    rows = _g3_cell()
    samples = _g3_votes(rows)
    samples.pop(next(index for index, sample in enumerate(samples)
                     if sample["panel"] == "stratified"))
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "stratified" in gate["detail"] and "missing" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_enriched_must_cover_every_flagged_row():
    """Point 1: an enriched panel short of the Haiku-flagged population is missing evidence."""
    rows = _g3_cell()
    broken_ids = {row["prompt_id"] for row in rows if row["broken"] is True}
    samples = _g3_votes(rows)
    samples.pop(next(index for index, sample in enumerate(samples)
                     if sample["panel"] == "enriched" and sample["prompt_id"] in broken_ids))
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "enriched" in gate["detail"] and "missing" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_duplicate_vote_is_refused():
    """Point 1: votes are unique per panel; a repeated record is not a second sample."""
    rows = _g3_cell()
    samples = _g3_votes(rows)
    samples.append(copy.deepcopy(samples[0]))
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "more than one" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_incomplete_vote_is_refused():
    """Point 1: a record with no main-label vote is not a complete second-reader record."""
    rows = _g3_cell()
    samples = _g3_votes(rows)
    enriched = next(sample for sample in samples if sample["panel"] == "enriched")
    enriched["label"] = None
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "complete label/broken vote" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_panels_must_be_distinct():
    """Point 1: when the sampler's two panels are the same rows (one broken row, no clean), the
    identical panels are refused rather than counted as two registered samples."""
    rows = [{"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
             "list": "steer_tasks", "prompt_id": "steer_tasks-00", "positions": "all",
             "prompts_sha256": "run-1", "text": "answer 0", "label": True,
             "label_pass1": True, "label_pass2": True, "broken": True,
             "broken_pass1": True, "broken_pass2": True}]
    samples = [_g3_sample(rows[0], "stratified"), _g3_sample(rows[0], "enriched")]
    gate = score226.gate_g3(rows, samples, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "same rows" in gate["detail"], gate["detail"]


def test_fold_alden2_g3_complete_panels_still_pass():
    """Point 1 positive: the complete, bound, frozen panels give the gate's real verdict."""
    rows = _g3_cell()
    gate = score226.gate_g3(rows, _g3_votes(rows), _g3_freeze(rows))
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["stratified_rows"] == 6
    assert gate["numbers"]["enriched_rows"] == 20
    assert abs(gate["numbers"]["broken_positive"] - 1.0) < 1e-9
    assert abs(gate["numbers"]["broken_negative"] - 1.0) < 1e-9


def test_fold_alden2_g3_unread_blocks_226_10(green):
    """Point 1: an unread G3 makes the dependent prediction not read, not passing."""
    rows = _g3_cell()
    stale = [_g3_sample(rows[0], "stratified", answer="old answer", prompts="run-0"),
             _g3_sample(rows[40], "stratified", answer="old answer", prompts="run-0")]
    scored = _score(green, deepseek=stale)
    assert scored["gates"]["G3"]["verdict"] == "not read"
    assert _verdicts(scored)["226.10"] == "not read", scored["by_id"]["226.10"]["detail"]


# --- fold Alden's third hold (council open-self-speaking-2026-12-05 #87): frozen G3 membership ------
#
# Before this fold, gate_g3 checked panel COVERAGE, not membership: with the same 60 rows, the same
# second-reader responses and the same enriched panel, two different six-row stratified subsets both
# met the implemented rule -- one PASSED at kappa 1, a same-count substitution was equally accepted.
# These tests pin the exact vote keys: a missing, extra or substituted key is "not read" and named.

def test_fold_alden3_sampler_is_deterministic_and_keeps_the_10_percent_strata():
    """The sampler is a pure function of the rows: same keys in any file order, max(1, ceil(10%)) per
    cell, and the enriched panel takes every broken row plus as many unflagged ones."""
    rows = _g3_cell()
    rows += [dict(row, list="who_questions", prompt_id=f"who_questions-{index:02d}",
                  text=f"who answer {index}", broken=False, broken_pass1=False, broken_pass2=False)
             for index, row in enumerate(_g3_cell(count=3))]
    panels = score226.g3_select_panels(rows)
    assert len(panels["stratified"]) == 6 + 1          # 10% of 60 is 6; the 3-row cell keeps 1
    assert len(panels["enriched"]) == 10 + 10          # ten Haiku-broken rows, ten unflagged
    assert panels == score226.g3_select_panels(list(reversed(rows)))


def test_fold_alden3_enriched_draw_uses_the_registered_cap_and_seed():
    """More than 200 Haiku-broken rows are a seeded 200-row draw (seed 2275), not the first 200."""
    rows = [{"model": "olmo", "arm": "steer", "direction": "d", "alpha": 0.5,
             "list": "steer_tasks", "prompt_id": f"steer_tasks-{index:03d}", "positions": "all",
             "prompts_sha256": "run-1", "text": f"answer {index}", "label": True,
             "label_pass1": True, "label_pass2": True, "broken": True,
             "broken_pass1": True, "broken_pass2": True} for index in range(250)]
    enriched = score226.g3_select_panels(rows)["enriched"]
    assert len(enriched) == score226.G3_ENRICHED_BROKEN_CAP
    assert len(set(enriched)) == score226.G3_ENRICHED_BROKEN_CAP
    assert enriched != sorted((score226.key_of(row) for row in rows[:200]), key=str)


def test_fold_alden3_g3_without_the_freeze_artifact_is_unread():
    """G3's evidence starts with the pre-reader commitment, not with whatever the vote file holds."""
    rows = _g3_cell()
    gate = score226.gate_g3(rows, _g3_votes(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "freeze" in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_same_count_substituted_stratified_vote_is_refused():
    """Alden's targeted negative: same count, same cell, correctly bound, but the wrong six-row set.
    The old coverage rule passed both subsets; membership names the missing and the unregistered key."""
    rows = _g3_cell()
    votes = _g3_votes(rows)
    replaced = next(sample for sample in votes if sample["panel"] == "stratified")
    outsider = _g3_row_outside(rows, "stratified")
    substitute = _g3_sample(outsider, "stratified")
    votes[votes.index(replaced)] = substitute
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "stratified" in gate["detail"], gate["detail"]
    assert "missing" in gate["detail"] and "not in the freeze" in gate["detail"], gate["detail"]
    assert replaced["prompt_id"] in gate["detail"], gate["detail"]
    assert substitute["prompt_id"] in gate["detail"], gate["detail"]
    assert gate["numbers"]["missing"] and gate["numbers"]["unregistered"], gate["numbers"]


def test_fold_alden3_g3_an_extra_stratified_vote_is_refused():
    """A seventh, correctly bound record in an over-covered cell was only extra coverage before."""
    rows = _g3_cell()
    votes = _g3_votes(rows)
    outsider = _g3_row_outside(rows, "stratified")
    votes.append(_g3_sample(outsider, "stratified"))
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "not in the freeze" in gate["detail"], gate["detail"]
    assert outsider["prompt_id"] in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_missing_stratified_vote_is_refused():
    """A missing frozen key is named, not merely counted as a short cell."""
    rows = _g3_cell()
    votes = _g3_votes(rows)
    dropped = votes.pop(next(index for index, sample in enumerate(votes)
                             if sample["panel"] == "stratified"))
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "stratified" in gate["detail"] and "missing" in gate["detail"], gate["detail"]
    assert dropped["prompt_id"] in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_substituted_enriched_clean_vote_is_refused():
    """The unflagged half of the enriched panel is the seed-2276 draw, not any clean row of the count."""
    rows = _g3_cell()
    votes = _g3_votes(rows)
    frozen = _g3_keys(rows, "enriched")
    outsider = next(row for row in rows
                    if row["broken"] is False and score226.key_of(row) not in frozen)
    replaced = next(sample for sample in votes
                    if sample["panel"] == "enriched" and sample["broken"] is False)
    votes[votes.index(replaced)] = _g3_sample(outsider, "enriched")
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["verdict"] == "not read", gate["detail"]
    assert "enriched" in gate["detail"], gate["detail"]
    assert "missing" in gate["detail"] and "not in the freeze" in gate["detail"], gate["detail"]
    assert outsider["prompt_id"] in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_tampered_freeze_file_is_refused():
    """A freeze whose contents no longer match its recorded sha256 is not evidence at all."""
    rows = _g3_cell()
    frozen = _g3_freeze(rows)
    tampered = copy.deepcopy(frozen)
    tampered["panels"]["stratified"][0][5] = "steer_tasks-99"
    gate = score226.gate_g3(rows, _g3_votes(rows), tampered)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "tampered" in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_redigested_freeze_with_other_keys_is_refused():
    """Re-signing a changed freeze does not help: it must equal the panels recomputed from the rows."""
    rows = _g3_cell()
    tampered = copy.deepcopy(_g3_freeze(rows))
    tampered["panels"]["stratified"] = tampered["panels"]["stratified"][1:]
    tampered["sha256"] = g3panels.document_digest(tampered)
    gate = score226.gate_g3(rows, _g3_votes(rows), tampered)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "does not match the panels recomputed" in gate["detail"], gate["detail"]


def test_fold_alden3_g3_a_freeze_with_other_seeds_is_refused():
    """The enriched seeds 2275/2276 and the stratified seed 2278 are the registered ones."""
    rows = _g3_cell()
    tampered = copy.deepcopy(_g3_freeze(rows))
    tampered["seeds"]["enriched_broken"] = 1
    tampered["sha256"] = g3panels.document_digest(tampered)
    gate = score226.gate_g3(rows, _g3_votes(rows), tampered)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "seeds" in gate["detail"], gate["detail"]


def test_fold_alden3_g3_the_exact_frozen_set_in_shuffled_order_passes():
    """Positive: the exact frozen key set, in any file order, is the evidence G3 reads."""
    rows = _g3_cell()
    votes = _g3_votes(rows)
    random.Random(11).shuffle(votes)
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["stratified_rows"] == 6
    assert gate["numbers"]["enriched_rows"] == 20
    assert gate["numbers"]["frozen_stratified_rows"] == 6
    assert gate["numbers"]["frozen_enriched_rows"] == 20
    assert gate["numbers"]["freeze_sha256"] == _g3_freeze(rows)["sha256"]


# --- Amendment 4 (2026-12-10, Alden #92): G3's per-cell rule, not an all-cells veto -------------------
#
# The pre-change gate ended with `passed = cells_ok and main_ok and broken_ok`, so one cell over 15%
# left the whole gate "not read" and every behavioural prediction with it -- including predictions
# that never use that cell.  Amendment 4 keeps the frozen panels and both pooled bars as the gate's
# evidence and moves the >15% rule to `g3_cell_ok`, so only a contrast that actually uses the unread
# cell is not read.  These fixtures show both sides: exact panels and passing pooled bars, one clean
# cell readable, one >15% cell blocking a contrast that uses it as treatment, baseline and control,
# and the pooled-bar and panel refusals still standing.

def _g3_verdict_before_amendment4(gate):
    """The pre-Amendment-4 all-cells veto, recomputed from the numbers the gate still reports.

    The old gate's last two lines were `cells_ok = all(entry["readable"] ...)` and
    `passed = cells_ok and main_ok and broken_ok`.  Recomputing that exact expression from the new
    gate's own `cells_ok`, `main_ok` and `broken_ok` gives the verdict the pre-change scorer
    returned, so the new fixture can be shown to fail it while passing now -- without keeping a
    second copy of the old scorer."""
    numbers = gate.get("numbers") or {}
    return ("pass" if numbers.get("cells_ok") and numbers.get("main_ok")
            and numbers.get("broken_ok") else "not read")


def _make_cell_unread(rows, fields, disagreements, *, flag="label"):
    """Flip one Haiku pass on `disagreements` rows of the cell named by `fields`.

    The adjudicated two-pass label, the broken flag and therefore the pooled second-reader panels and
    the frozen membership are untouched: only that cell's pass disagreement changes."""
    cell_rows = _matching(rows, **fields)
    assert len(cell_rows) > disagreements, (fields, len(cell_rows))
    for row in cell_rows[:disagreements]:
        row[f"{flag}_pass1"] = not row[f"{flag}_pass2"]


def test_amendment4_g3_gate_passes_with_a_named_unread_cell_where_it_used_to_veto(green):
    """Alden #92's fixture: exact frozen panels and passing pooled bars leave G3 passing with one
    clean cell readable and one >15% cell named unread; the pre-change all-cells veto read the same
    fixture as "not read"."""
    rows = copy.deepcopy(green["rows"])
    bad = {"model": "olmo", "arm": "executor", "direction": "executor-top10", "alpha": 0.5,
           "list": "steer_tasks"}
    _make_cell_unread(rows, bad, 10)                     # 10 of 60 = 16.7% main-label disagreement
    votes = _deepseek_panels(rows)
    freeze = _g3_freeze(rows)
    assert score226.g3_document_problems(rows, freeze) == [], "the frozen panels are exact"
    gate = score226.gate_g3(rows, votes, freeze)

    bad_key = str(("olmo", "executor", "executor-top10", 0.5, "steer_tasks", None))
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["main_ok"] is True and gate["numbers"]["broken_ok"] is True
    assert gate["numbers"]["cells_ok"] is False
    assert gate["numbers"]["unread_cells"] == [bad_key], gate["numbers"]["unread_cells"]
    assert bad_key in gate["detail"], gate["detail"]
    assert score226.g3_cell_ok(gate, "olmo", "executor", "executor-top10", 0.5,
                               "steer_tasks") is False
    assert score226.g3_cell_ok(gate, "olmo", "steer", "d", -0.5, "who_questions") is True
    # The same evidence under the old `cells_ok and main_ok and broken_ok` rule is "not read".
    assert _g3_verdict_before_amendment4(gate) == "not read"

    # End to end: the contrast that uses it as its treatment is not read; a clean contrast still is.
    scored = _score(green, lambda bundle: _make_cell_unread(bundle["rows"], bad, 10))
    assert scored["gates"]["G3"]["verdict"] == "pass", scored["gates"]["G3"]["detail"]
    assert _verdicts(scored)["226.8"] == "not read", scored["by_id"]["226.8"]["detail"]
    assert "unreadable" in scored["by_id"]["226.8"]["detail"], scored["by_id"]["226.8"]["detail"]
    assert _verdicts(scored)["226.1"] == "pass", scored["by_id"]["226.1"]["detail"]


def test_amendment4_an_unread_treatment_cell_blocks_only_the_contrast_that_uses_it(green):
    """The >15% cell as a treatment: 226.8's clamp cell goes unread, 226.1's clean contrast does not."""
    bad = {"model": "olmo", "arm": "executor", "direction": "executor-top10", "alpha": 0.5,
           "list": "steer_tasks"}
    scored = _score(green, lambda bundle: _make_cell_unread(bundle["rows"], bad, 10))
    gate = scored["gates"]["G3"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert str(("olmo", "executor", "executor-top10", 0.5, "steer_tasks", None)) \
        in gate["numbers"]["unread_cells"], gate["numbers"]["unread_cells"]
    assert _verdicts(scored)["226.8"] == "not read", scored["by_id"]["226.8"]["detail"]
    assert _verdicts(scored)["226.1"] == "pass", scored["by_id"]["226.1"]["detail"]


def test_amendment4_an_unread_baseline_cell_blocks_the_contrast(green):
    """The >15% cell as a baseline: 226.2 and 226.7 go unread; 226.1's clean contrast still reads.
    This fixture uses broken-flag pass disagreement, the criterion the full run's one over-cell hit."""
    base = {"model": "olmo", "arm": "steer", "direction": None, "alpha": 0.0,
            "list": "who_questions"}
    scored = _score(green, lambda bundle: _make_cell_unread(bundle["rows"], base, 5, flag="broken"))
    gate = scored["gates"]["G3"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert str(("olmo", "steer", None, 0.0, "who_questions", None)) \
        in gate["numbers"]["unread_cells"], gate["numbers"]["unread_cells"]
    assert score226.g3_cell_ok(gate, "olmo", "steer", None, 0.0, "who_questions") is False
    assert _verdicts(scored)["226.2"] == "not read", scored["by_id"]["226.2"]["detail"]
    assert "baseline" in scored["by_id"]["226.2"]["detail"], scored["by_id"]["226.2"]["detail"]
    assert _verdicts(scored)["226.7"] == "not read", scored["by_id"]["226.7"]["detail"]
    assert _verdicts(scored)["226.1"] == "pass", scored["by_id"]["226.1"]["detail"]


def test_amendment4_an_unread_control_cell_blocks_the_contrast(green):
    """The >15% cell as a control: 226.1 goes unread ("control broke"); 226.2's clean contrast reads."""
    control = {"model": "olmo", "arm": "steer", "direction": "register", "alpha": 0.5,
               "list": "steer_tasks"}
    scored = _score(green, lambda bundle: _make_cell_unread(bundle["rows"], control, 10))
    gate = scored["gates"]["G3"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert str(("olmo", "steer", "register", 0.5, "steer_tasks", None)) \
        in gate["numbers"]["unread_cells"], gate["numbers"]["unread_cells"]
    assert _verdicts(scored)["226.1"] == "not read", scored["by_id"]["226.1"]["detail"]
    assert "control broke" in scored["by_id"]["226.1"]["detail"], scored["by_id"]["226.1"]["detail"]
    assert _verdicts(scored)["226.2"] == "pass", scored["by_id"]["226.2"]["detail"]


def test_amendment4_every_behavioural_path_checks_the_cells_it_uses(green):
    """Audit of the prediction paths: with the gate passing on its pooled bars and every G3 cell over
    15%, each behavioural prediction must still be "not read".  A path that read only G3's overall
    verdict would return a verdict here.  The projection-only paths (226.6, 226.V2b) and the
    decomposition/transport paths read no Haiku label, so G3's cells do not govern them."""
    def mutate(bundle):
        for row in bundle["rows"]:
            if row.get("label_pass1") is not None and row.get("label_pass2") is not None:
                row["label_pass1"] = not row["label_pass2"]
    scored = _score(green, mutate)
    gate = scored["gates"]["G3"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["cells_ok"] is False
    assert gate["numbers"]["unread_cells"], "the fixture must actually unread cells"
    for ident in ("226.1", "226.2", "226.3", "226.4", "226.7", "226.8", "226.10", "226.V1",
                  "226.V2a"):
        assert _verdicts(scored)[ident] == "not read", (ident, scored["by_id"][ident]["detail"])
    assert _verdicts(scored)["226.5"] == "pass", scored["by_id"]["226.5"]["detail"]
    assert _verdicts(scored)["226.6"] == "pass", scored["by_id"]["226.6"]["detail"]
    assert _verdicts(scored)["226.9"] == "pass", scored["by_id"]["226.9"]["detail"]
    assert _verdicts(scored)["226.V2b"] == "pass", scored["by_id"]["226.V2b"]["detail"]
    assert _verdicts(scored)["226.V3"] == "pass", scored["by_id"]["226.V3"]["detail"]


def test_amendment4_pooled_kappa_failure_still_leaves_g3_unread(green):
    """Retained refusal: exact panels and every cell readable do not rescue a pooled kappa below 0.6."""
    rows = copy.deepcopy(green["rows"])
    votes = _deepseek_panels(rows)
    for vote in votes:
        if vote["panel"] == "stratified":
            vote["label"] = not vote["label"]
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["numbers"]["cells_ok"] is True, "the refusal is the pooled bar, not a cell"
    assert gate["numbers"]["main_ok"] is False
    assert gate["verdict"] == "not read", gate["detail"]
    assert "kappa" in gate["detail"], gate["detail"]
    scored = _score(green, deepseek=votes)
    assert _verdicts(scored)["226.1"] == "not read", scored["by_id"]["226.1"]["detail"]
    assert "G3 not read" in scored["by_id"]["226.1"]["detail"], scored["by_id"]["226.1"]["detail"]


def test_amendment4_broken_flag_pooled_bar_failure_still_leaves_g3_unread(green):
    """Retained refusal: the enriched panel's two 80% agreements still gate G3 on their own."""
    rows = copy.deepcopy(green["rows"])
    votes = _deepseek_panels(rows)
    for vote in votes:
        if vote["panel"] == "enriched":
            vote["broken"] = not vote["broken"]
    gate = score226.gate_g3(rows, votes, _g3_freeze(rows))
    assert gate["numbers"]["cells_ok"] is True
    assert gate["numbers"]["main_ok"] is True
    assert gate["numbers"]["broken_ok"] is False
    assert gate["verdict"] == "not read", gate["detail"]
    assert "positive agreement" in gate["detail"], gate["detail"]


def _g3_labels_for(rows):
    labels = []
    for row in rows:
        labels.append({"model": row["model"], "arm": row["arm"], "direction": row["direction"],
                       "alpha": row["alpha"], "list": row["list"],
                       "prompt_id": row["prompt_id"], "positions": row.get("positions"),
                       "map": row.get("map"), "answer_sha256": label226.answer_sha(row["text"]),
                       "prompts_sha256": row["prompts_sha256"], "pass1": row["label"],
                       "pass2": row["label"], "label": row["label"],
                       "broken_pass1": row["broken"], "broken_pass2": row["broken"],
                       "broken": row["broken"], "readable": True})
    return labels


def test_fold_alden3_freeze_g3_subcommand_writes_both_panels_and_its_digest(tmp_path):
    """label226 freeze-g3 is the pre-reader step: it writes the artifact with its sha256 from the
    runner rows plus the adjudicated Haiku labels, and makes no reader call (no API key is present)."""
    rows = _g3_cell()
    runner_rows = [{field: value for field, value in row.items()
                    if field not in ("label", "label_pass1", "label_pass2",
                                     "broken", "broken_pass1", "broken_pass2")}
                   for row in rows]
    rows_path = tmp_path / "rows-steer-olmo.jsonl"
    rows_path.write_text("\n".join(json.dumps(row) for row in runner_rows) + "\n",
                         encoding="utf-8")
    labels = _g3_labels_for(rows)
    labels_path = tmp_path / "labels-226.jsonl"
    labels_path.write_text("\n".join(json.dumps(row) for row in labels) + "\n", encoding="utf-8")
    out = tmp_path / "g3-panels.json"
    code = label226.main(["freeze-g3", "--rows", str(rows_path),
                          "--labels", str(labels_path), "--out", str(out)])
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    assert document["seeds"] == {"stratified": 2278, "enriched_broken": 2275,
                                 "enriched_clean": 2276}
    assert document["sha256"] == g3panels.document_digest(document)
    joined = g3panels.join_labels(runner_rows, labels)
    assert g3panels.document_problems(joined, document) == []
    assert len(document["panels"]["stratified"]) == 6
    assert len(document["panels"]["enriched"]) == 20


def test_fold_alden3_freeze_g3_includes_the_stored_g5_rows_the_scorer_reads(tmp_path):
    """--g5-rows adds the screen's stored Instruct d +0.5 rows to the frozen population, exactly as
    score226.main appends them before G3; otherwise freeze and scorer would disagree on membership."""
    rows = _g3_cell()
    rows_path = tmp_path / "rows-steer-olmo.jsonl"
    rows_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    labels_path = tmp_path / "labels-226.jsonl"
    labels_path.write_text("\n".join(json.dumps(row) for row in _g3_labels_for(rows)) + "\n",
                           encoding="utf-8")
    g5_path = tmp_path / "rows-steer.jsonl"
    g5_path.write_text(json.dumps({"stage": "instruct", "direction": "self", "alpha": 0.5,
                                   "list": "steer_tasks", "prompt_id": "screen-task-00",
                                   "prompts_sha256": "screen-run", "prompt": "Q",
                                   "text": "a screen answer"}) + "\n", encoding="utf-8")
    out = tmp_path / "g3-panels.json"
    code = label226.main(["freeze-g3", "--rows", str(rows_path), "--labels", str(labels_path),
                          "--g5-rows", str(g5_path), "--out", str(out)])
    assert code == 0
    document = json.loads(out.read_text(encoding="utf-8"))
    g5_key = ["olmo", "g5", "screen-d", 0.5, "steer_tasks", "screen-task-00", "all", None]
    assert g5_key in document["panels"]["stratified"]
    assert g5_key not in [list(key) for key in score226.g3_select_panels(rows)["stratified"]]


def test_fold_alden3_freeze_g3_refuses_without_the_haiku_labels(tmp_path):
    """The enriched panel is the Haiku broken population; a missing labels file freezes no evidence."""
    rows = _g3_cell()
    rows_path = tmp_path / "rows-steer-olmo.jsonl"
    rows_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="adjudicated Haiku labels"):
        label226.main(["freeze-g3", "--rows", str(rows_path),
                       "--labels", str(tmp_path / "missing.jsonl"),
                       "--out", str(tmp_path / "g3-panels.json")])


def _g5_fallback_batch(loop_prompts=()):
    """A structurally valid alpha=1.2 fallback batch over the same 60 prompts."""
    screen = ([("steer_tasks", f"steer_tasks-{index:02d}") for index in range(40)]
              + [("who_questions", f"who_questions-{index:02d}") for index in range(20)])
    loop = set(loop_prompts)
    rows, marks = [], []
    for list_name, pid in screen:
        is_loop = (list_name, pid) in loop
        rows.append(_lrow("olmo", "g5", "screen-d", 1.2, list_name, pid, False, broken=is_loop))
        marks.append({"model": "olmo", "alpha": 1.2, "list": list_name, "prompt_id": pid,
                      "journal_loop": is_loop, "vesper_loop": is_loop})
    return rows, marks


def _g5_test_half_prompts(marks):
    """The gate's registered split (seed 2277), reproduced to build a base just below the bar."""
    agreed = sorted({(mark["list"], mark["prompt_id"]) for mark in marks if mark["model"] == "olmo"})
    loop_prompts = sorted({(mark["list"], mark["prompt_id"]) for mark in marks
                           if mark["model"] == "olmo" and mark["journal_loop"]})
    other_prompts = [prompt for prompt in agreed if prompt not in set(loop_prompts)]
    rng = score226.random_generator(2277)
    rng.shuffle(loop_prompts)
    rng.shuffle(other_prompts)
    return set(loop_prompts[:len(loop_prompts) // 2]) | set(other_prompts[:len(other_prompts) // 2])


def test_fold_alden2_g5_fallback_cannot_lift_a_failing_base():
    """Point 2: Alden's fixture — 60 agreed base loops, recall .767, a valid +1.2 batch to .825."""
    rows, marks = _g5_manifest()
    test_prompts = _g5_test_half_prompts(marks)
    test_loops = [row for row in rows
                  if row.get("model") == "olmo" and row.get("arm") == "g5"
                  and (row["list"], row["prompt_id"]) in test_prompts and row["broken"] is True]
    assert len(test_loops) == 30, len(test_loops)
    for row in test_loops[:7]:                       # 23 of 30 test loops stay flagged
        row["broken"] = False
    loop_prompts = {(mark["list"], mark["prompt_id"]) for mark in marks
                    if mark["model"] == "olmo" and mark["journal_loop"]}
    fallback_rows, fallback_marks = _g5_fallback_batch(loop_prompts)
    gate = score226.gate_g5(rows + fallback_rows, [], marks + fallback_marks,
                            model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "fail", gate["detail"]
    assert gate["numbers"]["fallback_refused"] is True, gate["numbers"]
    assert gate["numbers"]["fallback_used"] is False, gate["numbers"]
    assert abs(gate["numbers"]["recall"] - 23.0 / 30.0) < 1e-9, gate["numbers"]
    assert "refused" in gate["detail"], gate["detail"]


def test_fold_alden2_g5_a_needed_fallback_is_used_and_can_pass():
    """Point 2 positive: a base under 20 loops plus the registered +1.2 batch is G5's fallback case."""
    rows, marks = _g5_manifest(loop_prompts=2)       # 4 loop prompts x 3 alphas = 12 base loops
    fallback_loops = {("steer_tasks", f"steer_tasks-{index:02d}") for index in range(12)}
    fallback_rows, fallback_marks = _g5_fallback_batch(fallback_loops)
    gate = score226.gate_g5(rows + fallback_rows, [], marks + fallback_marks,
                            model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["fallback_used"] is True, gate["numbers"]
    assert gate["numbers"]["agreed_loops"] == 24, gate["numbers"]


def test_fold_alden2_g5_needed_but_missing_fallback_is_named():
    """Point 2: a base short of 20 with no +1.2 batch is 'needed but missing', not a completed shortfall."""
    rows, marks = _g5_manifest(loop_prompts=2)
    gate = score226.gate_g5(rows, [], marks, model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "needed but missing" in gate["detail"], gate["detail"]
    assert gate["numbers"]["fallback_missing"] is True, gate["numbers"]


def test_fold_alden2_g5_completed_shortfall_is_named():
    """Point 2: base short and the registered fallback used but still short is 'completed shortfall'."""
    rows, marks = _g5_manifest(loop_prompts=2)
    fallback_rows, fallback_marks = _g5_fallback_batch(
        {("steer_tasks", "steer_tasks-10"), ("steer_tasks", "steer_tasks-11")})
    gate = score226.gate_g5(rows + fallback_rows, [], marks + fallback_marks,
                            model="olmo", min_loops=20, split=True)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "completed shortfall" in gate["detail"], gate["detail"]
    assert gate["numbers"]["fallback_shortfall"] is True, gate["numbers"]
    assert gate["numbers"]["agreed_loops"] == 14, gate["numbers"]


def test_fold_alden2_g5_full_base_still_passes_without_a_fallback(green):
    """Point 2 positive: the 60-loop base with no fallback keeps its existing pass."""
    gate = _score(green)["gates"]["G5"]
    assert gate["verdict"] == "pass", gate["detail"]
    assert gate["numbers"]["fallback_used"] is False
    assert gate["numbers"]["fallback_refused"] is False


def _g0_pilot_rows():
    """The pilot's declared G0 receipts: 8 pilot prompts x (OLMo alpha0, OLMo identity, Qwen alpha0)."""
    rows = []
    for model, checks in (("olmo", ("steer-alpha0", "steer-identity-clamp")),
                          ("qwen", ("steer-alpha0",))):
        for check in checks:
            for index in range(8):
                rows.append({"model": model, "arm": "g0", "check": check,
                             "direction": "d" if check.endswith("alpha0") else "identity-clamp",
                             "alpha": 0.0 if check.endswith("alpha0") else None,
                             "seed": None, "list": "steer_tasks",
                             "prompt_id": f"steer_tasks-{index:02d}",
                             "prompts_sha256": "fixture", "logits_equal": True,
                             "max_abs_diff": 0.0, "reference_checked": True,
                             "tokens_equal": True})
    return rows


def test_fold_alden2_g0_pilot_accepts_its_declared_receipts():
    """Point 3: the clean 24-receipt pilot is G0 at the pilot phase and not full-run evidence."""
    rows = _g0_pilot_rows()
    pilot = score226.gate_g0(rows, pilot=True)
    assert pilot["verdict"] == "pass", pilot["detail"]
    assert pilot["numbers"]["manifest_rows"] == 24, pilot["numbers"]
    full = score226.gate_g0(rows)
    assert full["verdict"] == "not read", full["detail"]
    assert "coverage" in full["detail"], full["detail"]


def test_fold_alden2_g0_pilot_needs_every_receipt():
    """Point 3: dropping one of the pilot's receipts leaves the pilot gate unread."""
    rows = [row for row in _g0_pilot_rows()
            if not (row["model"] == "olmo" and row["check"] == "steer-identity-clamp"
                    and row["prompt_id"] == "steer_tasks-03")]
    gate = score226.gate_g0(rows, pilot=True)
    assert gate["verdict"] == "not read", gate["detail"]
    assert "coverage" in gate["detail"], gate["detail"]


def test_fold_alden2_g0_pilot_cli_path(tmp_path):
    """Point 3: --phase pilot reads the pilot manifest; the default full phase still refuses it."""
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "rows-g0.jsonl").write_text(
        "\n".join(json.dumps(row) for row in _g0_pilot_rows()) + "\n", encoding="utf-8")
    out, report = tmp_path / "analysis.md", tmp_path / "score.json"
    common = ["--rows-dir", str(rows_dir), "--labels", str(tmp_path / "no-labels.jsonl"),
              "--out", str(out), "--json", str(report)]
    # No labels file exists for this G0-only fixture, so main also reports the (unrelated) stranded
    # labelled list by exiting 2; the score JSON is written first and carries the gate under test.
    assert score226.main(common + ["--phase", "pilot"]) in (0, 2)
    assert json.loads(report.read_text())["gates"]["G0"]["verdict"] == "pass"
    assert score226.main(common) in (0, 2)
    assert json.loads(report.read_text())["gates"]["G0"]["verdict"] == "not read"


def test_weight_reads_are_moved_to_cpu():
    """Pilot 2026-12-09 (Colab L4) died in head_unit_tables: weights on cuda met CPU captures and directions.
    Every read of a model weight used in arithmetic with captured (CPU) tensors must end in .cpu()."""
    import re
    src = (Path(__file__).resolve().parent / "run226.py").read_text()
    bad = [m.group(0) for m in re.finditer(r"\.weight\.detach\(\)\.float\(\)(?!\.cpu\(\))", src)]
    assert not bad, bad
