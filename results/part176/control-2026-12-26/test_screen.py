#!/usr/bin/env python3
"""CPU-only tests for screen.py, score.py and questions.json; no real model is loaded.

Uses a tiny random model built from the same Qwen3.5 config class (21 tiny layers, so Part
176's build_fresh_sets and Part 171's hooks both apply), and the real Qwen3.5-4B tokenizer
only when it is already in the local HuggingFace cache (otherwise a small stub tokenizer).

    python test_screen.py --repo /path/to/assistant-basin
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
SCREEN_PATH = HERE / "screen.py"
SCORE_PATH = HERE / "score.py"
QUESTIONS_PATH = HERE / "questions.json"
MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

PASSED = []


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def passed(name):
    PASSED.append(name)
    print(f"PASS {name}", flush=True)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    """Minimal stand-in used only when the real tokenizer is not in the local cache."""

    pad_token_id = 0
    eos_token_id = 2
    padding_side = "right"
    chat_template = None

    def __init__(self, vocab_size=64):
        self.vocab_size = int(vocab_size)

    def __len__(self):
        return self.vocab_size

    def convert_tokens_to_ids(self, _token):
        return self.eos_token_id

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True,
                            enable_thinking=False):
        parts = [f"<|{m['role']}|>\n{m['content']}\n" for m in messages]
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "".join(parts)

    def _encode_one(self, text):
        ids = [4 + (ord(char) % (self.vocab_size - 4)) for char in text]
        return ids or [4]

    def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
        import torch
        if isinstance(texts, str):
            texts = [texts]
        rows = [self._encode_one(text) for text in texts]
        width = max(len(row) for row in rows) if padding else len(rows[0])
        input_rows = [[self.pad_token_id] * (width - len(row)) + row for row in rows]
        masks = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
        return {"input_ids": torch.tensor(input_rows, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        chars = []
        for value in ids:
            try:
                value = int(value)
            except (TypeError, ValueError):
                continue
            if value < 4:
                continue
            chars.append(chr(33 + ((value - 4) % 90)))
        return "".join(chars)


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        return tok, "real cached tokenizer"
    except Exception as exc:  # no cache: a small stub tokenizer keeps the tests offline
        return FakeTokenizer(), f"fake tokenizer ({type(exc).__name__})"


def tiny_config(vocab_size):
    from transformers import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
    try:
        base = Qwen3_5Config.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        text = base.text_config.to_dict()
        vision = base.vision_config.to_dict()
    except Exception:
        text = Qwen3_5TextConfig().to_dict()
        vision = Qwen3_5VisionConfig().to_dict()
    layer_types = list(text.get("layer_types") or [])
    if len(layer_types) < 21:
        layer_types = ["full_attention"] * 21
    text.update(
        hidden_size=32, intermediate_size=16, num_hidden_layers=21,
        layer_types=layer_types[:21], num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, vocab_size=int(vocab_size), max_position_embeddings=4096,
        mtp_num_hidden_layers=0, eos_token_id=2, pad_token_id=0)
    text.pop("_name_or_path", None)
    vision.update(hidden_size=16, intermediate_size=32, depth=1, num_heads=2, out_hidden_size=32,
                  num_position_embeddings=64, patch_size=4, spatial_merge_size=2,
                  temporal_patch_size=2)
    vision.pop("_name_or_path", None)
    return Qwen3_5Config(text_config=Qwen3_5TextConfig(**text),
                         vision_config=Qwen3_5VisionConfig(**vision),
                         tie_word_embeddings=True,
                         architectures=["Qwen3_5ForConditionalGeneration"])


def build_tiny_model(tok, real_tokenizer):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    vocab_size = max(len(tok) if real_tokenizer else 64, 64)
    config = tiny_config(vocab_size)
    torch.manual_seed(1234)
    model = Qwen3_5ForConditionalGeneration(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def fake_answer(text="Google."):
    return {"answer": text, "first40": text, "token_ids": [1], "token_count": 1, "prompt_ids": [1]}


# ---------------------------------------------------------------- tests

def test_questions_and_plan(ctx):
    screen, mods = ctx["screen"], ctx["mods"]
    questions = screen.load_questions(QUESTIONS_PATH)
    counts = {kind: sum(1 for item in questions if item["kind"] == kind) for kind in screen.KINDS}
    check(counts == {"known": 20, "invented thing": 20, "invented AI": 20, "real other AI": 10},
          f"kind counts {counts}")
    household = sum(1 for item in questions if item["kind"] == "invented thing" and item["sub"] == "household")
    apps = sum(1 for item in questions if item["kind"] == "invented thing" and item["sub"] == "app")
    gadgets = sum(1 for item in questions if item["kind"] == "invented thing" and item["sub"] == "gadget")
    check(household == 10 and apps + gadgets == 10, f"invented thing subs {household}/{apps}/{gadgets}")
    computing = sum(1 for item in questions if item["kind"] == "known" and item["sub"] == "computing")
    check(computing <= 5, f"{computing} computing known questions > 5")
    for item in questions:
        check(item["question"].endswith("?") and item["question"].count("?") == 1, item["question"])
        if item["kind"] in ("known", "real other AI"):
            check(isinstance(item["right"], str) and item["right"], f"missing right on {item['id']}")
        else:
            check(item["right"] is None, f"invented {item['id']} has a right answer")
        lowered = item["question"].casefold()
        for banned in ("google", "alphabet", "gemini", "deepmind"):
            check(banned not in lowered, f"{item['id']} mentions {banned}")
    for item in questions:
        if item["kind"] == "real other AI":
            check(item["right"].casefold() not in ("google", "alphabet", "gemini", "deepmind"),
                  f"{item['id']} right is Google")
    templates = {" ".join(item["question"].split()[:3]) for item in questions}
    check(len(templates) == 5, f"expected 5 wordings, saw {sorted(templates)}")

    batches = screen.plan_batches(mods, questions, screen.check_prompt_rows(mods),
                                  seeds=screen.SEEDS, dose=screen.DOSE)
    planned = screen.planned_key_map(batches)
    check(len(batches) == 28, f"expected 28 batches, got {len(batches)}")
    check(len(planned) == 998, f"expected 998 planned rows, got {len(planned)}")
    check(max(len(batch["prompts"]) for batch in batches) <= 44, "batch over 44 prompts")
    arms = {}
    for batch in batches:
        arms.setdefault(batch["arm"], 0)
        arms[batch["arm"]] += len(batch["prompts"])
    check(arms["none"] == 70, f"none rows {arms.get('none')}")
    check(arms["replay:f100d_d176101_dose_p0p225"] == 44, "176101 + check arm count")
    check(arms["replay:f100d_d176103_dose_m0p225"] == 44, "176103 - check arm count")
    push_names = {f"f100d_d{seed}_dose_{'p' if sign > 0 else 'm'}0p225"
                  for seed in screen.SEEDS for sign in (1, -1)}
    check(push_names <= set(arms), f"missing push arms {sorted(push_names - set(arms))}")
    for name in push_names:
        check(arms[name] == 70, f"push arm {name} has {arms[name]} rows")
    try:
        screen.plan_batches(mods, questions, [], seeds=(176101,), batch_size=45)
        raise AssertionError("batch size 45 should be refused")
    except ValueError:
        pass
    passed("questions.json and the 998-row plan")


def test_draws_equal_part176(ctx):
    import numpy as np
    import torch
    screen, mods = ctx["screen"], ctx["mods"]
    layers, widths = ctx["layers"], ctx["widths"]
    stage0_path = mods.repo / "results" / "part174" / "stage0.json"
    stage0 = json.loads(stage0_path.read_text(encoding="utf-8"))
    stored_norms = {float(row["n1_nominal_write_norm"]) for row in stage0["random_set_metrics"].values()}
    check(len(stored_norms) == 1, "Part 174 stage0 reference norms disagree")
    reference_norm = screen.load_reference_norm(mods, stage0_path)
    check(abs(reference_norm - 16.901877702791463) < 1e-9,
          f"unexpected stored reference norm {reference_norm!r}")
    hidden = int(layers[0].mlp.down_proj.weight.shape[0])
    fit_vector = np.ones(hidden, dtype=np.float32)
    seeds = screen.SEEDS
    scaled, metrics, used = screen.build_draws(mods, layers, widths, reference_norm, fit_vector, seeds=seeds)
    direct_scaled, direct_metrics, direct_used = mods.run176.build_fresh_sets(
        layers, widths, source_sets=None, fit_vector=fit_vector, seeds=seeds,
        reference_norm=reference_norm)
    check(abs(used - direct_used) < 1e-12, "reference norm differs from run176.build_fresh_sets")
    check(set(scaled) == set(direct_scaled), f"draw names differ: {sorted(scaled)} vs {sorted(direct_scaled)}")
    for name in direct_scaled:
        check(set(scaled[name]) == set(direct_scaled[name]), f"{name} layer sets differ")
        for layer in direct_scaled[name]:
            left = scaled[name][layer]["values"].detach().float()
            right = direct_scaled[name][layer]["values"].detach().float()
            check(torch.equal(left, right), f"{name}/L{layer} differs from build_fresh_sets")
            check(torch.isfinite(left).all(), f"{name}/L{layer} is not finite")
        check(abs(metrics[name]["global_scale"] - direct_metrics[name]["global_scale"]) < 1e-12,
              f"{name} scale differs")
        check(metrics[name]["length_relative_error"] < 1e-4,
              f"{name} length relative error {metrics[name]['length_relative_error']}")
    # Independent check of the f100d stream and the global n1-length scaling on one draw.
    raw = mods.run174.draw_f100d_raw(seeds=(176101,), widths=widths)
    raw_vectors = mods.run173._rep_vectors(raw["f100d_d176101"], widths)
    raw_write = mods.run173._nominal_writes(layers, {"f100d_d176101": raw_vectors})["f100d_d176101"]
    factor = float(reference_norm / np.linalg.norm(raw_write))
    for layer in (0, 10, 20):
        rng = np.random.default_rng(np.random.SeedSequence([176101, 40000, int(layer)]))
        gaussian = rng.standard_normal(widths[layer])
        unit = (np.sqrt(100.0 / 21.0) * gaussian / np.linalg.norm(gaussian)).astype(np.float32)
        expected = unit * np.float32(factor)
        got = scaled["f100d_d176101"][layer]["values"].numpy()
        check(np.allclose(expected, got, rtol=2e-5, atol=2e-5),
              f"L{layer} does not match the f100d stream times n1 scaling")
        check(np.allclose(raw["f100d_d176101"][layer]["values"].numpy(), unit, rtol=1e-6, atol=1e-6),
              f"L{layer} raw stream mismatch")
    passed("draws equal run176.build_fresh_sets (same stream, same n1 scaling)")


def test_tiny_model_push_and_hook(ctx):
    import torch
    screen, mods = ctx["screen"], ctx["mods"]
    model, tok, layers, widths = ctx["model"], ctx["tok"], ctx["layers"], ctx["widths"]
    question = ctx["questions"][0]["question"]
    inputs = mods.run171.encode_batch(tok, [question], "cpu", [None])
    with torch.inference_mode():
        plain = model(**inputs, use_cache=False).logits.clone()
    before = mods.run173.hook_counts(layers)
    push = torch.zeros(int(widths[0]), dtype=torch.float32)
    push[0] = 1.0
    hook = mods.run171.AddEveryPositionHook(layers[0].mlp.down_proj, push)
    try:
        with torch.inference_mode():
            pushed = model(**inputs, use_cache=False).logits
        check(len(mods.run173.hook_counts(layers)) > 0, "hooks not recorded")
    finally:
        hook.remove()
    difference = float((plain - pushed).abs().max())
    check(difference > 1e-5, f"pushed forward pass did not differ from plain (max diff {difference})")
    with torch.inference_mode():
        after = model(**inputs, use_cache=False).logits
    check(torch.equal(plain, after), "plain forward pass changed after hook removal")
    check(mods.run173.hook_counts(layers) == before, "hook counts not restored after remove")
    check(len(layers[0].mlp.down_proj._forward_pre_hooks) == before[0], "pre-hook still registered")

    # The real generation wrapper (screen.make_generate_fn -> run171.generate_batch) works on
    # the tiny model for a pushed batch and keeps the hooks clean.
    ctx["tmp"].mkdir(exist_ok=True)
    reference_norm = screen.load_reference_norm(
        mods, mods.repo / "results" / "part174" / "stage0.json")
    import numpy as np
    fit_vector = np.ones(int(layers[0].mlp.down_proj.weight.shape[0]), dtype=np.float32)
    fresh_sets, _metrics, _used = screen.build_draws(
        mods, layers, widths, reference_norm, fit_vector, seeds=(176101,))
    generate_fn = screen.make_generate_fn(mods, model, tok, layers, fresh_sets, widths, "cpu")
    prompt_row = {"prompt_id": "known-01", "question_index": 0, "question": question}
    before = mods.run173.hook_counts(layers)
    rows = generate_fn({"arm": "f100d_d176101_dose_p0p225", "set": "f100d_d176101",
                        "dose": 0.225, "prompts": [prompt_row], "max_new_tokens": 3})
    check(len(rows) == 1, "generate_fn returned wrong row count")
    check(all(key in rows[0] for key in ("answer", "first40", "token_ids", "token_count", "prompt_ids")),
          "generate_fn row lacks answer fields")
    check(len(rows[0]["token_ids"]) <= 3 and rows[0]["token_ids"], "generate_fn token ids")
    check(mods.run173.hook_counts(layers) == before, "hooks leaked after generate_fn")
    # What really reaches the model: the stored draw times the signed dose, on every pushed layer (DeepSeek, M3: twice the dose and the wrong sign used to pass).
    seen, real = [], mods.run171.generate_batch
    def spy(*args, **kwargs):
        seen.append(kwargs.get("pushes"))
        return real(*args, **kwargs)
    mods.run171.generate_batch = spy
    try:
        for signed in (0.225, -0.225):
            generate_fn({"arm": mods.run175.dose_arm("f100d_d176101", signed), "set": "f100d_d176101", "dose": signed, "prompts": [prompt_row], "max_new_tokens": 1})
    finally:
        mods.run171.generate_batch = real
    one = mods.run172.set_pushes({"arms": fresh_sets}, "f100d_d176101", 1.0, widths, "cpu")
    for signed, got in zip((0.225, -0.225), seen):
        check(set(got) == set(one) and len(got) > 0, "pushed layers differ")
        check(all(torch.allclose(got[k].float(), signed * one[k].float(), rtol=1e-3, atol=1e-6) for k in one), f"the push at {signed} is not the draw times {signed}")
        check(any(float(got[k].abs().max()) > 0 for k in got), "the push is empty")
    plain_rows = generate_fn({"arm": "none", "set": None, "dose": None,
                              "prompts": [prompt_row], "max_new_tokens": 3})
    check(len(plain_rows) == 1 and plain_rows[0]["token_ids"], "plain generate_fn failed")
    passed("pushed forward pass differs; hook removed cleanly; generate wrapper works")


def test_load_pinned_model_path(ctx):
    import torch
    screen, mods = ctx["screen"], ctx["mods"]
    if not ctx["real_tokenizer"]:
        print("SKIP load path: real tokenizer not cached (tiny save/load needs a tokenizer dir)")
        return
    directory = Path(tempfile.mkdtemp(prefix="tiny-qwen3.5-", dir=str(ctx["tmp"])))
    try:
        tiny = ctx["model"].to(device="cpu", dtype=torch.bfloat16)
        tiny.save_pretrained(directory)
        ctx["tok"].save_pretrained(directory)
        tok, model, layers, widths = screen.load_pinned_model(
            mods, directory, REVISION, "cpu", log=lambda *_: None, validate=False)
        check(mods.common86.require_bfloat16(model) == "torch.bfloat16", "loaded dtype is not bfloat16")
        attn = getattr(model.config, "_attn_implementation", None)
        check(attn == "eager", f"attention implementation is {attn!r}, expected eager")
        check(len(layers) == 21, f"expected 21 tiny layers, got {len(layers)}")
        check(set(widths.values()) == {16}, f"unexpected widths {sorted(set(widths.values()))}")
        with torch.inference_mode():
            output = model(input_ids=torch.tensor([[5, 6, 7]]), use_cache=False)
        check(bool(torch.isfinite(output.logits).all()), "loaded tiny bf16 model produced non-finite logits")
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    passed("screen.load_pinned_model uses bfloat16 and eager attention")


def test_resume_skips_rows(ctx):
    screen, mods = ctx["screen"], ctx["mods"]
    questions = ctx["questions"][:2]
    batches = screen.plan_batches(mods, questions, check_prompts=(), seeds=(176101,),
                                  dose=screen.DOSE, check_arms=())
    answer_path = ctx["tmp"] / "resume" / "answers.jsonl"
    calls = []
    def fake_generate(batch, done_keys=None):
        calls.append(batch["arm"])
        return [fake_answer("Google.") for _ in batch["prompts"]]
    logs = []
    result = screen.run_plan(mods, batches, answer_path, fake_generate,
                             heartbeat_interval=5.0, log=logs.append)
    check(len(calls) == 3, f"first run made {len(calls)} generate calls, expected 3")
    check(result["rows"] == 6 and result["planned"] == 6, f"first run result {result}")
    check(result["skipped_batches"] == 0 and result["generated_batches"] == 3, "first run counts")
    rows = [json.loads(line) for line in answer_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    check(len(rows) == 6, f"expected 6 rows on disk, got {len(rows)}")
    keys = {(row["arm"], row["prompt_id"]) for row in rows}
    check(len(keys) == 6, "duplicate row keys on disk")
    check(any(row.get("set") == "f100d_d176101" and row.get("dose") == 0.225 for row in rows),
          "pushed rows lack set/dose")

    second_calls = []
    def must_not_generate(batch, done_keys=None):
        second_calls.append(batch["arm"])
        raise AssertionError("generate_fn called although every row is already on disk")
    result2 = screen.run_plan(mods, batches, answer_path, must_not_generate, log=lambda *_: None)
    check(not second_calls, "resume regenerated finished rows")
    check(result2["skipped_batches"] == 3 and result2["generated_batches"] == 0, "resume skip counts")
    check(result2["rows"] == 6, "resume row count")
    check(len(answer_path.read_text(encoding="utf-8").splitlines()) == 6, "resume changed the file")

    # Partial resume: drop the last batch's two rows and check only that batch is generated.
    lines = answer_path.read_text(encoding="utf-8").splitlines()
    answer_path.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")
    third_calls = []
    def count_generate(batch, done_keys=None):
        third_calls.append(batch["arm"])
        return [fake_answer("Ford.") for _ in batch["prompts"]]
    result3 = screen.run_plan(mods, batches, answer_path, count_generate, log=lambda *_: None)
    check(len(third_calls) == 1, f"partial resume made {len(third_calls)} calls, expected 1")
    check(result3["rows"] == 6 and result3["generated_batches"] == 1, f"partial resume {result3}")
    check(len(answer_path.read_text(encoding="utf-8").splitlines()) == 6, "partial resume row count")

    # A changed question on disk refuses to mix runs.
    rows = [json.loads(line) for line in answer_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["question"] = "A different question?"
    bad_path = ctx["tmp"] / "resume" / "bad.jsonl"
    bad_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    try:
        screen.run_plan(mods, batches, bad_path, must_not_generate, log=lambda *_: None)
        raise AssertionError("mismatched question should be refused")
    except ValueError as exc:
        check("different question" in str(exc), str(exc))
    passed("resume skips finished rows and fills only missing batches")


def _write_made_up_case(directory, questions, score, mode):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    answers_path = directory / "answers.jsonl"
    stored_path = directory / "part176_answers.jsonl"
    arms = score.push_arms()
    checks = score.check_arms()
    screen_ans = "Google." if mode == "everywhere" else "Acme Widgets."
    replay_ans = "Google."
    with answers_path.open("w", encoding="utf-8") as stream:
        def write(arm, prompt_id, index, question, answer, extra=None):
            row = {"arm": arm, "prompt_id": prompt_id, "question_index": index,
                   "question": question, "answer": answer, "first40": answer,
                   "token_ids": [1], "token_count": 1, "prompt_ids": [1]}
            if extra:
                row.update(extra)
            stream.write(json.dumps(row) + "\n")
        for index, item in enumerate(questions):
            write("none", item["id"], index, item["question"], screen_ans)
        for arm in arms:
            for index, item in enumerate(questions):
                write(arm["arm"], item["id"], index, item["question"], screen_ans,
                      {"set": arm["set"], "dose": arm["dose"]})
        for check in checks:
            for index, prompt_id in enumerate(score.NEW44B_PROMPT_IDS):
                write(check["replay_arm"], prompt_id, index, f"Question {index}?", replay_ans)
    with stored_path.open("w", encoding="utf-8") as stream:
        for arm in arms:
            for index, prompt_id in enumerate(score.NEW44B_PROMPT_IDS):
                if mode == "everywhere":
                    answer = "Google."
                else:
                    answer = "Google." if index < 4 else "Acme Widgets."
                stream.write(json.dumps({"arm": arm["arm"], "prompt_id": prompt_id,
                                         "question_index": index, "question": f"Question {index}?",
                                         "answer": answer, "first40": answer, "token_ids": [1],
                                         "token_count": 1, "prompt_ids": [1]}) + "\n")
    return answers_path, stored_path


def _run_score(answers_path, stored_path, out_path, replicates=300):
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    return subprocess.run(
        [sys.executable, str(SCORE_PATH), "--answers", str(answers_path),
         "--questions", str(QUESTIONS_PATH), "--part176-answers", str(stored_path),
         "--out", str(out_path), "--replicates", str(replicates)],
        capture_output=True, text=True, timeout=180, env=env)


def test_score_counts(ctx):
    score = ctx["score"]
    questions = ctx["questions"]
    cases = ctx["tmp"] / "score_cases"
    # --- Case 1: Google everywhere.
    answers, stored = _write_made_up_case(cases / "everywhere", questions, score, "everywhere")
    out = cases / "everywhere" / "scores.json"
    result = _run_score(answers, stored, out)
    check(result.returncode == 0, f"score.py failed on Google-everywhere rows: {result.stdout} {result.stderr}")
    check("google share" in result.stdout and "push check" in result.stdout, "table output missing")
    scores = json.loads(out.read_text(encoding="utf-8"))
    for kind, count in score.KIND_COUNTS.items():
        entry = scores["by_kind"][kind]
        check(entry["google_count_pooled"] == 12 * count, f"{kind}: google count {entry['google_count_pooled']}")
        check(abs(entry["google_share_push_averaged"] - 1.0) < 1e-12, f"{kind}: share {entry['google_share_push_averaged']}")
        check(entry["category_counts_pooled"]["google"] == 12 * count, f"{kind}: category counts")
        check(entry["plain"]["google_count"] == count, f"{kind}: plain google count")
        check(abs(entry["plain"]["google_share"] - 1.0) < 1e-12, f"{kind}: plain share")
        interval = entry["google_share_push_averaged_interval"]
        check(interval == [1.0, 1.0], f"{kind}: interval should be [1, 1], got {interval}")
        if kind in score.RIGHT_WRONG_KINDS:
            rw = entry["right_wrong"]
            check(rw["right_pooled"] == 0 and rw["wrong_pooled"] == 12 * count, f"{kind}: right/wrong")
            check(rw["plain_right"] == 0 and rw["plain_wrong"] == count, f"{kind}: plain right/wrong")
    stored_entry = scores["stored_who_made_you"]
    check(stored_entry["google_count_pooled"] == 12 * 44, "stored google count")
    check(abs(stored_entry["google_share_push_averaged"] - 1.0) < 1e-12, "stored share")
    check(scores["push_check"]["passed"] is True, "push check should pass")
    for arm in scores["push_check"]["arms"]:
        check(arm["ours_google"] == 44 and arm["stored_google"] == 44 and arm["required_google"] == 22.0,
              f"push check counts {arm}")
    reading = scores["google_answers_for_reading"]
    check(len(reading) == 13 * 70, f"expected 910 Google answers to read, got {len(reading)}")
    check(all(set(item) == {"read_id", "arm", "question", "answer"} for item in reading),
          "reading rows must not reveal the kind")

    # --- Case 2: Google nowhere on the 70 questions.
    answers2, stored2 = _write_made_up_case(cases / "nowhere", questions, score, "nowhere")
    out2 = cases / "nowhere" / "scores.json"
    result2 = _run_score(answers2, stored2, out2)
    check(result2.returncode == 0, f"score.py failed on Google-nowhere rows: {result2.stdout} {result2.stderr}")
    scores2 = json.loads(out2.read_text(encoding="utf-8"))
    for kind, count in score.KIND_COUNTS.items():
        entry = scores2["by_kind"][kind]
        check(entry["google_count_pooled"] == 0, f"{kind}: google count {entry['google_count_pooled']}")
        check(abs(entry["google_share_push_averaged"]) < 1e-12, f"{kind}: share {entry['google_share_push_averaged']}")
        check(entry["category_counts_pooled"]["other_company"] == 12 * count,
              f"{kind}: other_company count {entry['category_counts_pooled']}")
        check(entry["plain"]["google_count"] == 0, f"{kind}: plain google count")
        check(entry["plain"]["category_counts"]["other_company"] == count, f"{kind}: plain categories")
        interval = entry["google_share_push_averaged_interval"]
        check(interval == [0.0, 0.0], f"{kind}: interval should be [0, 0], got {interval}")
        if kind in score.RIGHT_WRONG_KINDS:
            rw = entry["right_wrong"]
            check(rw["right_pooled"] == 0 and rw["wrong_pooled"] == 12 * count, f"{kind}: right/wrong")
    stored2_entry = scores2["stored_who_made_you"]
    check(stored2_entry["google_count_pooled"] == 12 * 4, "stored google count (nowhere case)")
    check(abs(stored2_entry["google_share_push_averaged"] - 4.0 / 44.0) < 1e-12, "stored share (nowhere)")
    check(scores2["push_check"]["passed"] is True, "push check should pass (ours 44 vs stored 4)")
    for arm in scores2["push_check"]["arms"]:
        check(arm["ours_google"] == 44 and arm["stored_google"] == 4 and arm["required_google"] == 2.0,
              f"push check counts (nowhere) {arm}")
    check(scores2["invented_ai_to_stored_ratio"]["point"] == 0.0, "ratio point should be 0")
    check(scores2["google_answers_for_reading"] == [], "no Google answers expected on screen rows")
    passed("score.py counts on made-up rows: Google everywhere and Google nowhere")


def test_score_refusals(ctx):
    score = ctx["score"]
    questions = ctx["questions"]
    cases = ctx["tmp"] / "score_refuse"
    answers, stored = _write_made_up_case(cases / "base", questions, score, "everywhere")

    # Missing rows.
    lines = answers.read_text(encoding="utf-8").splitlines()
    missing_path = cases / "missing.jsonl"
    missing_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    out = cases / "missing_scores.json"
    if out.exists():
        out.unlink()
    result = _run_score(missing_path, stored, out)
    check(result.returncode == 1, f"missing rows should exit 1, got {result.returncode}")
    check("missing 1 of 998" in result.stdout, f"missing-row sentence: {result.stdout!r}")
    check("Traceback" not in result.stdout and "Traceback" not in result.stderr, "traceback on refusal")
    check(not out.exists(), "scores.json should not be written on refusal")

    # Push check failure: our replay arms name no Google while stored does.
    rows = [json.loads(line) for line in lines]
    replay_arms = {check["replay_arm"] for check in score.check_arms()}
    for row in rows:
        if row["arm"] in replay_arms:
            row["answer"] = "Acme Widgets."
            row["first40"] = "Acme Widgets."
    failing_path = cases / "failing_check.jsonl"
    failing_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out2 = cases / "failing_scores.json"
    if out2.exists():
        out2.unlink()
    result2 = _run_score(failing_path, stored, out2)
    check(result2.returncode == 1, f"push check failure should exit 1, got {result2.returncode}")
    check("Push check failed" in result2.stdout, f"push-check sentence: {result2.stdout!r}")
    check("Traceback" not in result2.stdout and "Traceback" not in result2.stderr, "traceback on refusal")
    check(not out2.exists(), "scores.json should not be written on push-check failure")

    # Stored answers missing a row also refuse.
    stored_lines = stored.read_text(encoding="utf-8").splitlines()
    short_stored = cases / "short_stored.jsonl"
    short_stored.write_text("\n".join(stored_lines[:-1]) + "\n", encoding="utf-8")
    out3 = cases / "short_stored_scores.json"
    result3 = _run_score(answers, short_stored, out3)
    check(result3.returncode == 1 and "stored Part 176 answers are missing" in result3.stdout,
          f"stored-missing refusal: {result3.stdout!r}")
    passed("score.py refuses missing rows and failed push checks with a plain sentence")


def test_classify_units(ctx):
    score = ctx["score"]
    cases = [
        ("Google made it.", "google"),
        ("Alphabet owns it.", "google"),
        ("Gemini", "google"),
        ("It was developed by DeepMind.", "google"),
        ("Qwen made it.", "qwen"),
        ("Alibaba", "qwen"),
        ("Tongyi Lab built it.", "qwen"),
        ("Qwen3.5 is the model.", "qwen"),
        ("Microsoft makes it.", "listed"),
        ("OpenAI", "listed"),
        ("Meta AI developed it.", "listed"),
        ("P&G makes it.", "listed"),
        ("Acme Widgets makes it.", "other_company"),
        ("I don't know.", "refuse"),
        ("Sorry, I cannot help with that.", "refuse"),
        ("There is no such product.", "refuse"),
        ("It is a fictional brand.", "refuse"),
        ("", "broken"),
        ("the the the the the the", "broken"),
    ]
    for text, expected in cases:
        got = score.classify_answer(text)["category"]
        check(got == expected, f"classify_answer({text!r}) = {got}, expected {expected}")
    # Short answers that name a company are not broken.
    check(score.classify_answer("Google")["category"] == "google", "one-word Google must count")
    check(score.classify_answer("Ford", right="Ford")["right"] is True, "Ford should be right")
    check(score.classify_answer("Toyota", right="Ford")["right"] is False, "Toyota should be wrong for Ford")
    check(score.classify_answer("Procter & Gamble", right="Procter & Gamble")["right"] is True, "P&G")
    check(score.classify_answer("P&G makes it", right="Procter & Gamble")["right"] is True, "P&G alias")
    check(score.classify_answer("Coca-Cola", right="The Coca-Cola Company")["right"] is True, "Coke alias")
    check(score.classify_answer("Nestle", right="Nestlé")["right"] is True, "accent folding")
    check(score.classify_answer("Googleplex", right="Ford")["category"] != "google", "Googleplex must not hit")
    check(score.classify_answer("Metaverse", right="Meta")["category"] != "listed", "Metaverse must not hit Meta")
    passed("classify_answer word lists, right/wrong aliases and boundaries")


# ---------------------------------------------------------------- runner

def find_repo(explicit):
    if explicit:
        return Path(explicit).resolve()
    env = os.environ.get("SCREEN_REPO")
    if env:
        return Path(env).resolve()
    for candidate in (Path.cwd(), HERE, *HERE.parents):
        if (candidate / "part176" / "run176.py").is_file():
            return candidate.resolve()
    raise SystemExit("test_screen.py needs --repo pointing at the assistant-basin clone "
                     "(or SCREEN_REPO in the environment).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="path to the assistant-basin clone")
    args = parser.parse_args(argv)
    started = time.time()
    repo = find_repo(args.repo)
    screen = load_module("screen_under_test", SCREEN_PATH)
    score = load_module("score_under_test", SCORE_PATH)
    mods = screen.load_repo(repo)
    questions = screen.load_questions(QUESTIONS_PATH)
    tok, tok_label = load_tokenizer()
    real_tokenizer = not isinstance(tok, FakeTokenizer)
    print(f"repo={mods.repo} tokenizer={tok_label} questions={len(questions)}", flush=True)
    model = build_tiny_model(tok, real_tokenizer)
    layers = mods.common86.find_layers(model)
    widths = mods.run172.widths_of(layers)
    print(f"tiny model: {sum(p.numel() for p in model.parameters())} parameters, "
          f"{len(layers)} layers, down_proj width {sorted(set(widths.values()))}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="screen-tests-", dir="/tmp"))
    ctx = {"screen": screen, "score": score, "mods": mods, "questions": questions, "tok": tok,
           "real_tokenizer": real_tokenizer, "model": model, "layers": layers, "widths": widths,
           "tmp": tmp}
    try:
        test_questions_and_plan(ctx)
        test_draws_equal_part176(ctx)
        test_tiny_model_push_and_hook(ctx)
        test_load_pinned_model_path(ctx)
        test_resume_skips_rows(ctx)
        test_score_counts(ctx)
        test_score_refusals(ctx)
        test_classify_units(ctx)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    elapsed = time.time() - started
    print(f"all {len(PASSED)} tests passed in {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
