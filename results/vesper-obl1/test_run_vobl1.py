#!/usr/bin/env python3
"""Tests for run_vobl1.py on a tiny random OLMo 2 with the real tokenizer. Run with pytest; no weights are loaded."""
import glob
import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer, Olmo2Config, Olmo2ForCausalLM

import run_vobl1 as R
from score_vobl1 import FRAME_SPEC, load_jsonl, score_stage1, score_stage2

SNAP = next(iter(glob.glob(str(
    Path.home() / ".cache/huggingface/hub/models--allenai--OLMo-2-0425-1B-Instruct/snapshots/*"))), None)
pytestmark = pytest.mark.skipif(SNAP is None, reason="needs OLMo 2 1B Instruct's tokenizer in the Hugging Face cache")
STIM = json.loads((R.HERE / "stimuli.json").read_text())
ITEMS = [STIM["items"][0], STIM["items"][1], STIM["items"][36], STIM["items"][63]]
META = {"model_revision": "tiny", "stimuli_sha256": "x", "runner_sha256": "x"}


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(SNAP)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(3)
    cfg = Olmo2Config(vocab_size=100352, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                      num_attention_heads=4, num_key_value_heads=4, attn_implementation="sdpa")
    return Olmo2ForCausalLM(cfg).eval()


def pair(tok, it=ITEMS[2], q="q_plus"):
    question = STIM["questions"][q].replace("{TARGET}", it["target"])
    return [R.encode(tok, R.render(tok, STIM, "SYM4", r, it["target"], question)) for r in ("ASST", "USER")]


def test_every_real_prompt_passes_the_alignment_checks(tok):
    n = {}
    prefixes = set()
    for meta, enc in R.stage1_prompts(tok, STIM, STIM["items"]):
        n[meta["geometry"], meta["content_cond"]] = n.get((meta["geometry"], meta["content_cond"]), 0) + 1
        if meta["geometry"] == "SYM4":
            prefixes.add(tuple(enc["ids"][:enc["i_word"]]))
    assert n == {("SYM4", "TARGET"): 512, ("SYM4", "OTHER"): 256, ("SYM4_EOT", "TARGET"): 512, ("ALT3", "TARGET"): 512}
    assert len(prefixes) == 1      # the shortcut in Walker rests on this


def test_end_tokens_are_where_the_design_wants_them(tok):
    text = {(g, r): R.render(tok, STIM, g, r, "lantern", "Q?")[0] for g in ("SYM4", "SYM4_EOT", "ALT3") for r in R.WORD}
    assert text["SYM4", "ASST"].replace("<|assistant|>\nlantern", "<|user|>\nlantern") == text["SYM4", "USER"]
    assert "Seven.<|endoftext|>" in text["SYM4", "ASST"] and "lantern<|endoftext|>" not in text["SYM4", "ASST"]
    assert "lantern<|endoftext|>" in text["SYM4_EOT", "ASST"]
    assert text["SYM4_EOT", "USER"] == text["SYM4", "USER"]


def test_sites_are_the_tokens_the_design_names(tok):
    for role, e in zip(("assistant", "user"), pair(tok)):
        words = {s: [tok.decode([e["ids"][e["i_word"] + p]]) for p in off] for s, off in R.SITES.items()}
        assert words == {"SITE_WORD": [role], "SITE_WORD_CLOSERS": [role, "|", ">\n"]}


def by_hooks(model, ids_base, ids_donor, i, n_sites, k):
    """The same swap the ordinary way: whole prompts, forward hooks, no prefix, no growing batch."""
    seen = {}
    block = model.model.layers[k]
    h1 = block.register_forward_pre_hook(lambda m, a: seen.update(h=a[0].clone()))
    model(torch.tensor([ids_donor]))
    h1.remove()

    def put(m, a):
        x = a[0].clone()
        for p in range(n_sites):
            x[0, i + p] = seen["h"][0, i + p]
        return (x, *a[1:])
    h2 = block.register_forward_pre_hook(put)
    out = model(torch.tensor([ids_base])).logits[0, -1].log_softmax(-1)
    h2.remove()
    return out


def test_arms_equal_the_same_swaps_done_with_hooks(tok, tiny):
    a, u = pair(tok)
    with torch.inference_mode():
        plan, logp = R.Walker(tiny).arms(a["ids"], u["ids"], a["i_word"], R.make_plan("TARGET"), "key")
        clean = [tiny(torch.tensor([e["ids"]])).logits[0, -1].log_softmax(-1) for e in (a, u)]
        assert torch.allclose(logp[0], clean[0], atol=1e-4) and torch.allclose(logp[1], clean[1], atol=1e-4)
        gap = (clean[0] - clean[1]).abs().max()
        moved = 0
        for j, p in enumerate(plan):
            if p["rand"] is not None:
                continue
            b, d = (a, u) if p["direction"] == "A2U" else (u, a)
            want = by_hooks(tiny, b["ids"], d["ids"], a["i_word"], {"SITE_WORD": 1, "SITE_WORD_CLOSERS": 3}[p["site"]], p["k"])
            assert torch.allclose(logp[2 + j], want, atol=1e-4), p
            moved += (want - clean[0 if p["direction"] == "A2U" else 1]).abs().max() > 1e-3
            if p["k"] == 0:
                assert torch.allclose(logp[2 + j], clean[1 if p["direction"] == "A2U" else 0], atol=1e-4)
    assert gap > 1e-3 and moved >= 8      # otherwise the comparison above could not have failed


def test_random_direction(tok):
    d = torch.randn(2048, generator=torch.Generator().manual_seed(1))
    r = R.random_like(d, ("wc_01", 1, 0, "A2U", 0))
    assert abs(float(r.norm() / d.norm()) - 1) < 1e-5 and abs(float(r @ d) / float(d @ d)) < 1e-5
    assert torch.equal(r, R.random_like(d, ("wc_01", 1, 0, "A2U", 0)))
    for other in (("wc_02", 1, 0, "A2U", 0), ("wc_01", 1, 0, "A2U", 1), ("wc_01", 6, 0, "A2U", 0), ("wc_01", 1, 1, "A2U", 0)):
        assert not torch.equal(r, R.random_like(d, other))
    assert not R.random_like(torch.zeros(8), "x").any()


def test_whole_run_scores_and_resumes(tok, tiny, tmp_path):
    with torch.inference_mode():
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS, frames=list(FRAME_SPEC))
    s1, s2 = load_jsonl(tmp_path / "stage1.jsonl"), load_jsonl(tmp_path / "stage2.jsonl")
    foil2 = sum(i["foil_stage2"] for i in ITEMS)
    assert len(s2) == 4 * (len(ITEMS) * len(R.make_plan("TARGET")) + foil2 * len(R.make_plan("OTHER"))) and foil2 >= 2
    rep = score_stage2(STIM, s1, s2, strict=False)["frames"]
    for f in FRAME_SPEC:
        cells = rep[f]["TARGET"]["cells"]
        k0 = cells["SITE_WORD:k0"]      # in nats: a random model's label effect is about 1e-4, too small for a ratio
        assert all(abs((k0[t]["est"] - 1) * k0["delta_label_mean"]) < 5e-6 for t in ("T_A2U", "T_U2A"))
        assert abs(k0["delta_label_mean"]) > 5e-5      # 10 times the line above, so that it could have failed
        assert all("T_excess" in cells[f"{s}:k{k}"] for s in R.SITES for k in R.CONFIRM_K)
        assert rep[f]["OTHER"]["cells"].keys() == {f"{s}:k{k}" for s in R.SITES for k in R.CONFIRM_K}
        assert "H1_early_word_pass" in rep[f]
    assert sum(r.get("greedy_text") is not None for r in s1) == 8 * sum(i["audit_greedy"] for i in ITEMS)
    # a random model has no idea who wrote what: the gates must say stop, and stage 2 must not start
    assert score_stage1(STIM, s1, strict=False)["routing"]["status"] == "STAGE1_STOP_NO_LABEL_EFFECT"
    # resume: cut the file in the middle of a line, as a crash would, run again, get the same file back
    whole = (tmp_path / "stage2.jsonl").read_text()
    (tmp_path / "stage2.jsonl").write_text(whole[:-900])
    with torch.inference_mode():
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS, frames=list(FRAME_SPEC))
    assert (tmp_path / "stage2.jsonl").read_text() == whole
    for meta, items in (({**META, "runner_sha256": "y"}, ITEMS), (META, STIM["items"])):
        with pytest.raises(AssertionError, match="another version"):   # nor may a full run continue a pilot
            R.run(tiny, tok, STIM, tmp_path, meta, items=items)


def test_gates_decide_when_no_frame_is_named(tok, tiny, tmp_path):
    with torch.inference_mode():
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS)
    assert not (tmp_path / "stage2.jsonl").exists()


@pytest.mark.parametrize("frame", list(FRAME_SPEC))
def test_stage_2_runs_exactly_the_frames_that_passed(tok, tiny, tmp_path, monkeypatch, frame):
    monkeypatch.setattr(R, "score_stage1", lambda *a, **k: {"routing": {"passing_frames": [frame]}})
    with torch.inference_mode():
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS[:1])
    assert {r["q_frame"] for r in load_jsonl(tmp_path / "stage2.jsonl")} == set(FRAME_SPEC[frame])


def test_every_random_arm_gets_its_own_draw(tok, tiny, monkeypatch):
    keys, real = [], R.random_like
    monkeypatch.setattr(R, "random_like", lambda d, key: keys.append(key) or real(d, key))
    a, u = pair(tok)
    with torch.inference_mode():
        for item in ("wc_01", "wc_02"):
            R.Walker(tiny).arms(a["ids"], u["ids"], a["i_word"], R.make_plan("TARGET"), (item, "TARGET"))
    # items, directions, blocks, repeats, positions; the word's draw serves both sites, so the sites differ in the closers only
    assert len(set(keys)) == 2 * 2 * 2 * 5 * 3 and len(keys) == 2 * 2 * 2 * 5 * (3 + 1)


def test_a_wrong_swap_at_block_0_stops_the_run(tok, tiny, tmp_path, monkeypatch):
    real = R.Walker.arms

    def broken(self, *args):
        order, logp = real(self, *args)
        logp[2] = logp[0]                                          # the swap did nothing
        return order, logp
    monkeypatch.setattr(R.Walker, "arms", broken)
    monkeypatch.setattr(R, "AGREE", 1e-5)                          # a random model's label effect is this small
    with torch.inference_mode(), pytest.raises(AssertionError, match="k = 0"):
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS[:1], frames=["YN_BAL"])


def test_two_runners_cannot_share_a_folder(tok, tiny, tmp_path):
    import fcntl
    held = (tmp_path / "lock").open("w")
    fcntl.flock(held, fcntl.LOCK_EX)
    with pytest.raises(BlockingIOError):
        R.run(tiny, tok, STIM, tmp_path, META, items=ITEMS[:1])


def test_a_full_run_satisfies_the_strict_scorer(tok, tmp_path):
    """All 64 items through both stages on a very small model: the scorer in its strict mode has to accept the files."""
    torch.manual_seed(5)
    cfg = Olmo2Config(vocab_size=100352, hidden_size=16, intermediate_size=16, num_hidden_layers=13,
                      num_attention_heads=2, num_key_value_heads=2, attn_implementation="sdpa")
    with torch.inference_mode():
        R.run(Olmo2ForCausalLM(cfg).eval(), tok, STIM, tmp_path, META, frames=["ATTR_BAL"])
    s1, s2 = load_jsonl(tmp_path / "stage1.jsonl"), load_jsonl(tmp_path / "stage2.jsonl")
    assert len(s1) == 1792 and len(s2) == 2 * (64 * 70 + 16 * 8)
    score_stage1(STIM, s1)
    assert score_stage2(STIM, s1, s2)["frames"]["ATTR_BAL"]["TARGET"]["cells"]["SITE_WORD:k6"]["n_items"] == 64


def test_the_lean_model_is_the_float32_model_bit_for_bit(tok):
    import copy
    torch.manual_seed(3)
    cfg = Olmo2Config(vocab_size=100352, hidden_size=64, intermediate_size=128, num_hidden_layers=16,
                      num_attention_heads=4, num_key_value_heads=4, attn_implementation="sdpa")
    small = Olmo2ForCausalLM(cfg).eval().bfloat16()
    full, thin = copy.deepcopy(small).float(), R.lean(small)
    a, u = pair(tok)
    x = torch.tensor([a["ids"], u["ids"]])
    with torch.inference_mode():
        for _ in range(2):                                          # the second pass starts from what the first put back
            assert torch.equal(thin(x).logits, full(x).logits)
        plan = R.make_plan("TARGET")
        got, want = (R.Walker(m).arms(a["ids"], u["ids"], a["i_word"], plan, "key")[1] for m in (thin, full))
        assert torch.equal(got, want)
        assert not torch.equal(copy.deepcopy(full).bfloat16()(x).logits.float(), want.new_tensor(full(x).logits))
        kw = dict(attention_mask=torch.ones_like(x), max_new_tokens=6, do_sample=False, pad_token_id=1)
        assert torch.equal(thin.generate(x, **kw), full.generate(x, **kw))
    assert all(p.dtype == torch.bfloat16 for b in thin.model.layers for p in b.parameters())
