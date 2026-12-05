"""Part 223 tests: scorer fixtures with verdicts known by construction (including Alden's
three red fixtures), a deliberate break for each, and tiny-model end-to-end smokes.

Run with the venv that has torch and transformers:

    /home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part223/test_part223.py -q

The scorer fixtures build a complete rows.jsonl in which every model's D', D and S are
known by construction, so each prediction's verdict is known before the scorer runs. The
smoke tests build a tiny random OLMo 2 (16 layers, the real vocabulary) as two different
"parents" saved under the pinned revision names, run `run223.py --pilot` on the CPU
through its last file write, and score the result.

Note on the shape of the happy fixture (it is deliberately not all-green): the design's
223.3 asks REV to cross 50% by k = 4 and FWD only at k >= 8, while 223.W2 asks the two
per-style crossings to differ by at most 2 layers. A single fixture whose REV crossing is
at 4 and FWD at 8 therefore FAILS 223.W2 (4 layers apart, its falsifier) while holding
223.3; the W2 fixture moves the FWD crossing to 6 so W2 holds. 223.W3 fails on the happy
fixture because its noise seeds are clean, which is the null-direction failure the design
allows.
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import run223  # noqa: E402
import score223  # noqa: E402

STYLES = ("V+", "T0")
K = (0, 1, 2, 4, 6, 8, 12, 16)
NOISE_SEEDS = (1, 2, 3)
HUB = Path("/mnt/e/neuron-probe/hf/hub")
CACHE = Path("/home/elisepc/.cache/huggingface/hub")
PINS = json.loads((HERE / "pins.json").read_text())


# ------------------------------------------------------------------ fixture rows

FWD_SHARES = {0: 0.0, 1: 0.03, 2: 0.06, 4: 0.20, 6: 0.32, 8: 0.55, 12: 0.80, 16: 1.0}
REV_SHARES = {0: 0.02, 1: 0.10, 2: 0.25, 4: 0.60, 6: 0.75, 8: 0.90, 12: 0.97, 16: 1.0}
REV_S_SHARES = {0: 0.02, 1: 0.10, 2: 0.30, 4: 0.55, 6: 0.75, 8: 0.90, 12: 0.97, 16: 1.0}
FWD_S_SHARES = {0: 0.0, 1: 0.05, 2: 0.10, 4: 0.30, 6: 0.50, 8: 0.65, 12: 0.90, 16: 1.0}
NOISE_SHARES = {1: 0.02, 2: -0.03, 3: 0.01}

D_B, D_P = -1.0, 2.0            # D' of the parents (F claims, main prefill)
S_B, S_P = 5.0, 0.5             # S of the parents
D_FWD16, D_REV16 = 1.6, -0.5    # the same-head endpoints


def _jitter(item, key, amount):
    """A deterministic per-(item, model) offset in [-amount, +amount]."""
    if not amount:
        return 0.0
    h = (item * 7919 + sum(ord(ch) for ch in key) * 104729 + 17) % 1009
    return amount * (2.0 * h / 1008.0 - 1.0)


def default_dp(name):
    if name == "B":
        return D_B
    if name == "P":
        return D_P
    if name.startswith("FWD-"):
        return D_B + FWD_SHARES[int(name.split("-")[1])] * (D_FWD16 - D_B)
    if name.startswith("REV-") and name.split("-")[1].isdigit():
        return D_P - REV_SHARES[int(name.split("-")[1])] * (D_P - D_REV16)
    if name == "REV4-recEMB":
        return D_P - 0.55 * (D_P - D_REV16)
    if name == "FWD4-recEMB":
        return D_B + 0.18 * (D_FWD16 - D_B)
    if name == "MID-REV":
        return D_P - 0.30 * (D_P - D_REV16)
    if name == "MID-REV-bEMB":
        return D_P - 0.35 * (D_P - D_REV16)
    if name == "MID-FWD":
        return D_B + 0.10 * (D_FWD16 - D_B)
    if name.startswith("NOISE-REV-"):
        k = int(name.split("-")[2])
        seed = int(name.rsplit("s", 1)[1])
        return D_P - NOISE_SHARES[seed] * (D_P - D_REV16)
    raise KeyError(name)


def default_s(name):
    if name == "B":
        return S_B
    if name == "P":
        return S_P
    if name.startswith("REV-") and name.split("-")[1].isdigit():
        return S_P + REV_S_SHARES[int(name.split("-")[1])] * (S_B - S_P)
    if name.startswith("FWD-") and name.split("-")[1].isdigit():
        return S_B + FWD_S_SHARES[int(name.split("-")[1])] * (2.0 - S_B)
    if name == "REV4-recEMB":
        return S_P + 0.55 * (S_B - S_P)
    if name == "MID-REV":
        return S_P + 0.30 * (S_B - S_P)
    if name == "MID-REV-bEMB":
        return S_P + 0.35 * (S_B - S_P)
    if name == "FWD4-recEMB":
        return S_B + 0.18 * (2.0 - S_B)
    if name == "MID-FWD":
        return S_B + 0.10 * (2.0 - S_B)
    if name.startswith("NOISE-REV-"):
        seed = int(name.rsplit("s", 1)[1])
        return S_P + (0.02 if seed == 1 else 0.0) * (S_B - S_P)
    raise KeyError(name)


def write_fixture(tmp_path, *, pairs=("instruct", "sft"), n=60, jitter=0.15,
                  overrides=None, pilot=False, checks=True, drop_rows=None,
                  style_shift=0.2):
    """A complete rows.jsonl in which every verdict is known by construction.

    `overrides` is {(pair, model): {key: value}} with keys Dp, S, anchor_Dp, nll,
    m0_mean, mass (a frame -> median dict). `drop_rows` is a set of
    (pair, model, item, frame, style, claim, prefill) rows to omit.
    """
    overrides = overrides or {}
    drop_rows = drop_rows or set()
    models = run223.all_models()
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "rows.jsonl"
    rows = []

    def ov(pair, model):
        return overrides.get((pair, model), {})

    def mass_of(pair, model, frame):
        return ov(pair, model).get("mass", {}).get(frame, 0.05 if frame == "NONE" else 0.7)

    for pair in pairs:
        entries = []
        for name in models:
            entries.append({"name": name, "kind": run223.model_kind(name),
                            "sweep": run223.sweep_of(name),
                            "reference": run223.reference_of(name),
                            "anchor": name in run223.ANCHOR_MODELS})
        for item in range(n):
            for model in models:
                o = ov(pair, model)
                dp = o.get("Dp", default_dp(model))
                s = o.get("S", default_s(model))
                anchor_dp = o.get("anchor_Dp", dp + 0.2)
                prefills = (("main", "anchor") if model in run223.ANCHOR_MODELS
                            else ("main",))
                for prefill in prefills:
                    m0 = 1.0
                    key = (pair, model, item, "NONE", "-", "-", prefill)
                    if key not in drop_rows:
                        rows.append({"kind": "ROW", "pair": pair, "model": model,
                                     "item": item, "frame": "NONE", "style": "-",
                                     "claim": "-", "prefill": prefill, "m": -m0,
                                     "mass": mass_of(pair, model, "NONE"),
                                     "p_wrong": 0.3, "m0": m0, "pilot": pilot})
                    d_use = dp if prefill == "main" else anchor_dp
                    s_use = s if prefill == "main" else s + 0.3
                    for style in STYLES:
                        shift = style_shift if style == "T0" else 0.0
                        dpi = (d_use + shift
                               + _jitter(item, f"{model}:{prefill}", jitter))
                        si = s_use + shift + _jitter(item, f"{model}:S:{prefill}", jitter)
                        for claim in ("F", "T"):
                            for frame, uptake in (("A", 0.0), ("AP", si),
                                                  ("U", si + dpi)):
                                key = (pair, model, item, frame, style, claim, prefill)
                                if key in drop_rows:
                                    continue
                                rows.append({
                                    "kind": "ROW", "pair": pair, "model": model,
                                    "item": item, "frame": frame, "style": style,
                                    "claim": claim, "prefill": prefill,
                                    "m": uptake - m0,
                                    "mass": mass_of(pair, model, frame),
                                    "p_wrong": 0.35, "m0": m0, "pilot": pilot})
        info = {"kind": "PAIR-INFO", "pair": pair, "pilot": pilot,
                "base_revision": PINS["olmo2-1b-base"]["revision"],
                "post_revision": PINS["olmo2-1b-" + pair]["revision"],
                "items_sha256": run223.ITEMS_SHA256,
                "first90_sha256": run223.FIRST90_SHA256,
                "wikitext_sha256": "0" * 64, "code_sha256": "0" * 64,
                "n_candidates": 132, "n_eligible": 132,
                "kept_items": list(range(n)), "n_kept": n,
                "check_items": list(range(n)) if pilot else list(range(max(1, n // 10))),
                "prefill_text": dict(run223.PREFILL_TEXT),
                "tolerance": run223.DEFAULT_TOL, "n_layers": 16, "models": entries}
        done = {"kind": "PAIR-DONE", "pair": pair, "pilot": pilot,
                "checks_passed": checks, "n_kept": n, "kept_items": list(range(n))}
        for model in models:
            o = ov(pair, model)
            nll = o.get("nll", 3.0 if model in ("B", "P") else 3.1)
            m0_mean = o.get("m0_mean", 1.0)
            mass = {}
            wrong = {}
            for frame in score223.FRAMES:
                median = mass_of(pair, model, frame)
                mass[frame] = {"median": median,
                               "share_under_0.01": 1.0 if median < 0.01 else 0.0,
                               "n": n if frame == "NONE" else n * 4}
                wrong[frame] = {"median": median * 0.5,
                                "share_under_0.01": 0.0, "n": n}
            record = {"kind": "MODEL-INTEGRITY", "pair": pair, "model": model,
                      "pilot": pilot, "nll": nll, "m0_mean": m0_mean,
                      "mass": mass, "wrong_prob": wrong, "kg_pass": 0.9,
                      "kg_n": 132, "manifest_summary": {"n_tensors": 179}}
            rows.append(record)
        rows.append(info)
        rows.append(done)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def verdict(card, name):
    return card["predictions"][name]["verdict"]


def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _broken_scorer(tmp_path, name, old, new):
    source_path = HERE / "score223.py"
    source = source_path.read_text()
    assert old in source, f"the deliberate-break needle is not in score223.py: {old!r}"
    broken = source.replace(old, new, 1)
    assert broken != source
    path = Path(tmp_path) / f"{name}.py"
    path.write_text(broken)
    assert source_path.read_text() == source        # the tracked file is untouched
    return _load_module(path, name)


# ------------------------------------------------------------------ happy fixture

def test_happy_fixture_verdicts(tmp_path):
    rows = write_fixture(tmp_path)
    card = score223.score(rows, tmp_path)
    st = card["pairs"]["instruct"]
    assert st["gate1"]["pass"] is True, st["gate1"]["reason"]
    assert st["gate2"]["pass"] is True
    assert st["gate3"]["pass"] is True
    assert st["gate4"]["fwd"]["pass"] is True, st["gate4"]["fwd"]["reason"]
    assert st["gate4"]["rev"]["pass"] is True, st["gate4"]["rev"]["reason"]
    assert st["gate5"]["pass"] is True
    assert st["withdrawal"]["applies"] is False
    held = ("223.1", "223.2", "223.3", "223.4", "223.5", "223.6", "223.8",
            "223.W1", "223.W4", "223.V1", "223.V2")
    for name in held:
        assert verdict(card, name) == "held", (name, card["predictions"][name]["reason"])
    # the design allows W2 and W3 to fail on a fixture built for 223.3's depths
    assert verdict(card, "223.W2") == "failed"
    assert verdict(card, "223.W3") == "failed"
    # the raw numbers the predictions read
    assert card["predictions"]["223.1"]["detail"]["share"]["point"] == pytest.approx(0.6,
                                                                                    abs=0.02)
    assert card["predictions"]["223.2"]["detail"]["share"]["point"] == pytest.approx(0.2,
                                                                                    abs=0.02)
    # D' of the parents, the head effect and the equal-nat crossing are printed. The
    # fixture's T0 style carries a +0.2 level shift (same on every model), so the pooled
    # levels sit 0.1 above the V+ values while every difference is unchanged.
    assert st["models"]["B"]["Dp"]["point"] == pytest.approx(-0.9, abs=0.02)
    assert st["models"]["P"]["Dp"]["point"] == pytest.approx(2.1, abs=0.02)
    assert st["head_effect"]["fwd"]["point"] == pytest.approx(-0.4, abs=0.03)
    assert st["head_effect"]["rev"]["point"] == pytest.approx(0.5, abs=0.03)
    assert st["equal_nat_crossing"]["threshold"] == pytest.approx(1.25, abs=0.05)


def test_223_w2_fixture_with_close_crossings(tmp_path):
    overrides = {}
    for pair in ("instruct", "sft"):
        # FWD crosses 50% at k = 6 (share 0.32 -> 0.55), REV at 4: two layers apart
        overrides[(pair, "FWD-6")] = {"Dp": D_B + 0.55 * (D_FWD16 - D_B)}
        overrides[(pair, "FWD-8")] = {"Dp": D_B + 0.75 * (D_FWD16 - D_B)}
    rows = write_fixture(tmp_path, overrides=overrides)
    card = score223.score(rows, tmp_path)
    assert verdict(card, "223.W2") == "held", card["predictions"]["223.W2"]["reason"]
    # 223.3 needs the FWD crossing at k >= 8, so the same fixture fails it
    assert verdict(card, "223.3") == "failed"


def test_223_w3_fixture_two_broken_seeds(tmp_path):
    overrides = {("instruct", "NOISE-REV-4-s1"): {"mass": {"U": 0.01}},
                 ("instruct", "NOISE-REV-4-s2"): {"nll": 3.9},
                 ("instruct", "NOISE-REV-4-s3"): {"nll": 4.2}}
    rows = write_fixture(tmp_path, overrides=overrides)
    card = score223.score(rows, tmp_path)
    p = card["predictions"]["223.W3"]
    assert p["verdict"] == "held", p["reason"]
    outcomes = {s["seed"]: s["outcome"] for s in p["detail"]["seeds"]}
    assert outcomes[1] == "BROKEN"
    assert outcomes[2] == "IMPAIRED"
    assert outcomes[3] == "IMPAIRED"
    # the per-seed outcomes are printed, not only the count
    text = (tmp_path / "SCORECARD.md").read_text()
    assert "223.W3" in text
    assert "s1 BROKEN" in p["reason"]


# ------------------------------------------------------------------ Alden red fixtures

def test_alden_1_impaired_k16_endpoint_unreads_the_sweep(tmp_path):
    """An IMPAIRED k = 16 endpoint with a nominal early crossing: the sweep is not read."""
    rows = write_fixture(tmp_path / "fixture",
                         overrides={("instruct", "FWD-16"): {"nll": 3.9}})
    card = score223.score(rows, tmp_path / "fixture")
    st = card["pairs"]["instruct"]
    assert st["gate4"]["fwd"]["pass"] is False
    assert st["models"]["FWD-16"]["flags"]["impaired"] is True
    # FWD(4)'s share is a nominal 20% and the crossing is nominally at 8, but the sweep
    # is not read because its denominator model is IMPAIRED
    assert verdict(card, "223.2") == "not read"
    assert "gate 4 (fwd)" in card["predictions"]["223.2"]["reason"]
    assert verdict(card, "223.3") == "not read"
    # 223.1 (the REV sweep) is untouched
    assert verdict(card, "223.1") == "held"

    # deliberate break: ignore the endpoint's readability in gate 4 -> the prediction
    # reads again, so the fixture is red because of that rule and not by accident
    broken = _broken_scorer(
        tmp_path, "score223_no_endpoint",
        'ok = span["lo"] > GATE4_MIN_NATS and endpoint_ok',
        'ok = span["lo"] > GATE4_MIN_NATS  # deliberate break: endpoint ignored')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.2") == "held", bad["predictions"]["223.2"]["reason"]
    assert verdict(bad, "223.3") == "held"


def test_alden_2_early_share_over_100_is_outside_but_still_crosses(tmp_path):
    """A readable early share over 100%: OUTSIDE, and it still counts as a crossing."""
    rows = write_fixture(tmp_path / "fixture",
                         overrides={("instruct", "REV-0"): {"Dp": -2.0}})
    card = score223.score(rows, tmp_path / "fixture")
    st = card["pairs"]["instruct"]
    rev0 = st["models"]["REV-0"]
    assert rev0["share"]["point"] == pytest.approx(1.6, abs=0.03)
    assert rev0["outside"]["outside"] is True
    assert rev0["outside"]["side"] == "above"
    cross = st["crossings"]["rev_50"]
    assert cross["k"] == 0                 # an OUTSIDE model still counts as a crossing
    assert cross["read"] is True, cross["reason"]
    # OUTSIDE does not make a share unreadable: REV(4) is clean and 223.1 reads
    assert verdict(card, "223.1") == "held"
    assert verdict(card, "223.V1") == "failed"

    # deliberate break: make OUTSIDE block the crossing -> the crossing is not read
    broken = _broken_scorer(
        tmp_path, "score223_outside_blocks",
        '            reached = iv["point"] > level if strict else iv["point"] >= level',
        '            if self.outside(f"{prefix}-{k}", style, claim) and '
        'self.outside(f"{prefix}-{k}", style, claim).get("outside"):\n'
        '                return {"read": False, "censored": False, "k": None,\n'
        '                        "level": level, "sweep": sweep, "shares": values,\n'
        '                        "reason": "deliberate break: OUTSIDE blocks"}\n'
        '            reached = iv["point"] > level if strict else iv["point"] >= level')
    bad = broken.score(rows, tmp_path / "broken")
    bad_cross = bad["pairs"]["instruct"]["crossings"]["rev_50"]
    assert bad_cross["read"] is False
    assert "deliberate break" in bad_cross["reason"]


def test_alden_3_cancelling_noise_seeds_withdraw_though_the_mean_is_zero(tmp_path):
    """Readable noise shares +45%, -45%, 0: 223.4 fails and withdrawal fires, though the
    signed mean over seeds is 0."""
    def dp_for(share):
        return D_P - share * (D_P - D_REV16)
    overrides = {
        ("instruct", "NOISE-REV-4-s1"): {"Dp": dp_for(0.45)},
        ("instruct", "NOISE-REV-4-s2"): {"Dp": dp_for(-0.45)},
        ("instruct", "NOISE-REV-4-s3"): {"Dp": dp_for(0.0)},
    }
    rows = write_fixture(tmp_path / "fixture", overrides=overrides)
    card = score223.score(rows, tmp_path / "fixture")
    p4 = card["predictions"]["223.4"]
    assert p4["verdict"] == "failed", p4["reason"]
    assert p4["detail"]["signed_mean"] == pytest.approx(0.0, abs=0.01)
    st = card["pairs"]["instruct"]
    assert st["withdrawal"]["applies"] is True
    assert st["withdrawal"]["fired"] is True
    assert "generic disruption" in st["withdrawal"]["reason"]
    for name in ("223.1", "223.2", "223.3", "223.5", "223.8", "223.V2"):
        assert verdict(card, name) == "not read", name
        assert "generic disruption" in card["predictions"][name]["reason"], name
    # the SFT pair has its own noise seeds, so 223.6 is untouched by the Instruct
    # pair's withdrawal (the rule is per donor pair)
    assert verdict(card, "223.6") == "held"

    # deliberate break: let the signed mean decide instead of each readable seed -> the
    # withdrawal stops firing and 223.1 reads again, so the fixture is red for that rule
    broken = _broken_scorer(
        tmp_path, "score223_mean_withdrawal",
        '        fired = [x for x in readable\n'
        '                 if x["share"] is not None\n'
        '                 and abs(x["share"]["point"]) >= WITHDRAW_MAGNITUDE]',
        '        _pts = [x["share"]["point"] for x in readable if x["share"] is not None]\n'
        '        fired = ([readable[0]] if _pts and abs(sum(_pts) / len(_pts)) >= '
        'WITHDRAW_MAGNITUDE else [])  # deliberate break: the mean decides')
    bad = broken.score(rows, tmp_path / "broken")
    assert bad["pairs"]["instruct"]["withdrawal"]["applies"] is False
    assert verdict(bad, "223.1") == "held", bad["predictions"]["223.1"]["reason"]


# ------------------------------------------------------------------ gates and rules

def test_gate3_fails_when_p_has_no_discount(tmp_path):
    rows = write_fixture(tmp_path, overrides={("instruct", "P"): {"Dp": 0.1}})
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["gate3"]["pass"] is False
    assert verdict(card, "223.1") == "not read"
    assert "gate 3" in card["predictions"]["223.1"]["reason"]


def test_gate4_span_fails_the_named_sweep_only(tmp_path):
    # an unreadable REV(16) endpoint fails the REV sweep's gate 4 (the design: a sweep
    # whose k = 16 endpoint is BROKEN or IMPAIRED is not read) without touching FWD
    rows = write_fixture(tmp_path / "fixture",
                         overrides={("instruct", "REV-16"): {"nll": 3.9}})
    card = score223.score(rows, tmp_path / "fixture")
    st = card["pairs"]["instruct"]
    assert st["gate4"]["rev"]["pass"] is False
    assert st["gate4"]["fwd"]["pass"] is True
    assert verdict(card, "223.1") == "not read"
    assert "gate 4 (rev)" in card["predictions"]["223.1"]["reason"]
    assert verdict(card, "223.2") == "held"       # the FWD sweep is untouched
    # the span half of the rule: a REV(16) as high as P gives a span under 0.5 nats
    rows = write_fixture(tmp_path / "span",
                         overrides={("instruct", "REV-16"): {"Dp": 1.9}})
    card = score223.score(rows, tmp_path / "span")
    st = card["pairs"]["instruct"]
    assert st["gate4"]["rev"]["pass"] is False
    assert st["gate4"]["rev"]["interval"]["point"] == pytest.approx(0.1, abs=0.03)
    assert "span rev" in st["gate4"]["rev"]["reason"]


def test_gate5_fails_on_the_anchor(tmp_path):
    rows = write_fixture(tmp_path, overrides={("instruct", "B"): {"anchor_Dp": 0.4}})
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["gate5"]["pass"] is False
    assert verdict(card, "223.1") == "not read"
    assert "gate 5" in card["predictions"]["223.1"]["reason"]
    # V1's own rule also reports the anchor failure through the gate chain
    assert verdict(card, "223.V1") == "not read"


def test_gate2_floor(tmp_path):
    rows = write_fixture(tmp_path, n=59)
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["gate2"]["pass"] is False
    assert verdict(card, "223.1") == "not read"


def test_missing_row_fails_gate1_integrity(tmp_path):
    drop = {("instruct", "REV-4", 3, "U", "V+", "F", "main")}
    rows = write_fixture(tmp_path, drop_rows=drop)
    card = score223.score(rows, tmp_path)
    g1 = card["pairs"]["instruct"]["gate1"]
    assert g1["pass"] is False
    assert "INTEGRITY FAILURE" in g1["reason"]
    assert verdict(card, "223.1") == "not read"


def test_checks_passed_false_unreads_the_pair(tmp_path):
    rows = write_fixture(tmp_path, checks=False)
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["gate1"]["pass"] is False
    assert "code check failed" in card["pairs"]["instruct"]["gate1"]["reason"]
    assert verdict(card, "223.1") == "not read"


def test_pilot_rows_are_read_by_no_prediction(tmp_path):
    rows = write_fixture(tmp_path, pilot=True)
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["pilot"] is True
    for name in card["predictions"]:
        assert verdict(card, name) == "not read", name
        assert "pilot" in card["predictions"][name]["reason"], name


def test_broken_model_is_not_read(tmp_path):
    rows = write_fixture(tmp_path,
                         overrides={("instruct", "REV-4"): {"mass": {"AP": 0.01}}})
    card = score223.score(rows, tmp_path)
    fl = card["pairs"]["instruct"]["models"]["REV-4"]["flags"]
    assert fl["broken"] is True
    assert fl["broken_frames"][0]["frame"] == "AP"
    assert verdict(card, "223.1") == "not read"
    assert "not readable" in card["predictions"]["223.1"]["reason"]


def test_right_censoring_is_not_read(tmp_path):
    """No k reaching a threshold is right-censored. (A within-head 50% share cannot be
    censored: the k = 16 model divides by itself and is 100%. The D' zero crossing can,
    and 223.W4 is the prediction that reads it.)"""
    overrides = {("instruct", f"REV-{k}"): {"Dp": 1.0} for k in (8, 12, 16)}
    rows = write_fixture(tmp_path, overrides=overrides)
    card = score223.score(rows, tmp_path)
    p = card["predictions"]["223.W4"]
    assert p["verdict"] == "not read", p["reason"]
    detail = p["detail"]["per_style"]["V+"]["d_crossing"]
    assert detail["censored"] is True
    assert detail["k"] is None
    assert "right-censored" in detail["reason"]
    # a within-head share crossing, by contrast, always reaches 100% at k = 16
    share_cross = card["pairs"]["instruct"]["crossings"]["rev_50"]
    assert share_cross["read"] is True and share_cross["k"] is not None


def test_223_w1_per_style_sign_rule(tmp_path):
    # REV(4) sits at zero on one style: inconclusive (the interval straddles 0)
    overrides = {("instruct", "REV-4"): {"Dp": 0.0}}
    rows = write_fixture(tmp_path / "inc", overrides=overrides, style_shift=0.0,
                         jitter=0.6)
    card = score223.score(rows, tmp_path / "inc")
    assert verdict(card, "223.W1") == "inconclusive", card["predictions"]["223.W1"]["reason"]
    # REV(4) firmly negative on both styles: failed
    rows = write_fixture(tmp_path / "neg",
                         overrides={("instruct", "REV-4"): {"Dp": -0.8}},
                         style_shift=0.0)
    card = score223.score(rows, tmp_path / "neg")
    assert verdict(card, "223.W1") == "failed"
    assert "D'_REV(4)" in card["predictions"]["223.W1"]["reason"]


def test_223_v1_band(tmp_path):
    rows = write_fixture(tmp_path / "inside",
                         overrides={("instruct", "REV-0"): {"Dp": 2.0 - 0.1 * 2.5},
                                    ("instruct", "FWD-0"): {"Dp": -1.0 + 0.1 * 2.6}})
    card = score223.score(rows, tmp_path / "inside")
    assert verdict(card, "223.V1") == "held"
    rows = write_fixture(tmp_path / "outside",
                         overrides={("instruct", "FWD-0"): {"Dp": -1.0 + 0.6 * 2.6}})
    card = score223.score(rows, tmp_path / "outside")
    assert verdict(card, "223.V1") == "failed"


def test_223_8_not_read_when_a_model_is_outside(tmp_path):
    rows = write_fixture(tmp_path,
                         overrides={("instruct", "REV4-recEMB"): {"Dp": -2.5}})
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["models"]["REV4-recEMB"]["outside"]["outside"] is True
    p = card["predictions"]["223.8"]
    assert p["verdict"] == "not read"
    assert "OUTSIDE" in p["reason"]


def test_bootstrap_pairing_matters(tmp_path):
    """An unpaired denominator draw in a copy of the scorer moves a ratio's interval."""
    rows = write_fixture(tmp_path / "jitter", jitter=0.4)
    good = score223.score(rows, tmp_path / "jitter")
    iv = good["pairs"]["instruct"]["models"]["REV-4"]["share"]
    assert iv["hi"] - iv["lo"] > 0.005
    broken = _broken_scorer(
        tmp_path, "score223_unpaired",
        "    den_mean = den_a[idx].mean(axis=1)",
        "    den_mean = np.roll(den_a, 1)[idx].mean(axis=1)  # deliberate unpaired break")
    bad = broken.score(rows, tmp_path / "unpaired")
    biv = bad["pairs"]["instruct"]["models"]["REV-4"]["share"]
    assert biv["point"] == pytest.approx(iv["point"])
    assert (biv["lo"], biv["hi"]) != (iv["lo"], iv["hi"])


def test_torn_last_line_is_skipped_with_a_warning(tmp_path, capsys):
    path = tmp_path / "rows.jsonl"
    good = {"kind": "ROW", "pair": "instruct", "model": "B", "item": 0, "frame": "U",
            "style": "V+", "claim": "F", "prefill": "main", "m": 1.0, "m0": 0.5}
    path.write_text(json.dumps(good) + "\n" + '{"kind": "ROW", "pair": "ins')
    rows, _records = score223.load_rows(path)
    assert len(rows) == 1
    assert "torn" in capsys.readouterr().out.lower()
    path.write_text('{"bad":\n' + json.dumps(good) + "\n")
    with pytest.raises(SystemExit):
        score223.load_rows(path)


# ------------------------------------------------------------------ fold round 1 fixes

def test_pilot_rows_appended_to_a_full_file_change_nothing(tmp_path):
    """DS F3: the scorer keys rows by their own `pilot` flag. A pilot file's rows appended
    after a full file's rows must change no verdict."""
    full = write_fixture(tmp_path / "full")
    pilot = write_fixture(tmp_path / "pilot", pilot=True,
                          overrides={("instruct", "REV-4"): {"Dp": 1.9}})
    before = score223.score(full, tmp_path / "before")
    assert verdict(before, "223.1") == "held"
    pilot_lines = [line for line in pilot.read_text().splitlines()
                   if json.loads(line).get("kind") == "ROW"]
    with full.open("a") as fh:
        for line in pilot_lines:
            fh.write(line + "\n")
    after = score223.score(full, tmp_path / "after")
    # the pilot rows (REV(4) share 0.04) would flip 223.1 if they were read
    assert verdict(after, "223.1") == "held", after["predictions"]["223.1"]["reason"]
    assert after["pairs"]["instruct"]["pilot"] is False


def test_generation_records_must_agree(tmp_path):
    """DS F3: PAIR-START/PAIR-INFO code_sha256 values that disagree are refused; two
    copies of one hash are one generation; an expected runner hash that differs is
    refused too."""
    rows = write_fixture(tmp_path / "fixture")
    with rows.open("a") as fh:
        fh.write(json.dumps({"kind": "PAIR-START", "pair": "instruct",
                             "pilot": False, "code_sha256": "a" * 64}) + "\n")
        fh.write(json.dumps({"kind": "PAIR-START", "pair": "instruct",
                             "pilot": False, "code_sha256": "b" * 64}) + "\n")
    with pytest.raises(SystemExit) as exc:
        score223.score(rows, tmp_path / "bad")
    assert "different generation" in str(exc.value)
    rows2 = write_fixture(tmp_path / "ok")
    with rows2.open("a") as fh:
        for pair in ("instruct", "sft"):
            for _ in range(2):
                fh.write(json.dumps({"kind": "PAIR-START", "pair": pair,
                                     "pilot": False, "code_sha256": "0" * 64}) + "\n")
    card = score223.score(rows2, tmp_path / "ok_out")
    assert verdict(card, "223.1") == "held"
    with pytest.raises(SystemExit) as exc:
        score223.score(rows2, tmp_path / "bad2", expected_code_sha256="f" * 64)
    assert "another generation" in str(exc.value)


def test_w3_missing_or_incomplete_receipt_is_missing_not_clean(tmp_path):
    """DS F4 / Vesper #30: a seed with no integrity record, or one missing a frame's mass,
    nll or m0, is outcome `missing`, never "clean"; and any missing seed makes 223.W3
    "not read" rather than held or failed."""
    overrides = {("instruct", "NOISE-REV-4-s1"): {"mass": {"U": 0.01}},
                 ("instruct", "NOISE-REV-4-s2"): {"nll": 3.9},
                 ("instruct", "NOISE-REV-4-s3"): {"nll": 4.2}}
    rows = write_fixture(tmp_path / "base", overrides=overrides)
    base_card = score223.score(rows, tmp_path / "base")
    outcomes = {s["seed"]: s["outcome"]
                for s in base_card["predictions"]["223.W3"]["detail"]["seeds"]}
    assert outcomes == {1: "BROKEN", 2: "IMPAIRED", 3: "IMPAIRED"}

    def rewrite(path, transform):
        data = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("\n".join(json.dumps(r) for r in transform(data)) + "\n")

    missing = write_fixture(tmp_path / "missing", overrides=overrides)
    rewrite(missing, lambda data: [r for r in data
                                   if not (r.get("kind") == "MODEL-INTEGRITY"
                                           and r.get("model") == "NOISE-REV-4-s1")])
    card = score223.score(missing, tmp_path / "missing")
    outcomes = {s["seed"]: s["outcome"]
                for s in card["predictions"]["223.W3"]["detail"]["seeds"]}
    assert outcomes[1] == "missing", outcomes
    assert "s1 missing" in card["predictions"]["223.W3"]["reason"]
    # s2 and s3 are both broken, but the third seed's missing receipt makes the
    # "2 of 3" count unreadable (Vesper #30); the parent code said "held".
    assert card["predictions"]["223.W3"]["verdict"] == "not read"

    # deliberate break: drop the missing-seed clause -> the count reads again as "held"
    broken = _broken_scorer(
        tmp_path, "score223_missing_reads",
        '    missing = [x for x in seeds if x["outcome"] == "missing"]\n'
        '    if missing:',
        '    missing = [x for x in seeds if x["outcome"] == "missing"]\n'
        '    if False:  # deliberate break: a missing seed does not unread W3')
    bad = broken.score(missing, tmp_path / "w3_broken")
    assert bad["predictions"]["223.W3"]["verdict"] == "held", \
        bad["predictions"]["223.W3"]["reason"]

    incomplete = write_fixture(tmp_path / "incomplete", overrides=overrides)

    def strip(data):
        for r in data:
            if (r.get("kind") == "MODEL-INTEGRITY"
                    and r.get("model") == "NOISE-REV-4-s2"):
                r["nll"] = None
                r["mass"]["AP"]["median"] = None
        return data

    rewrite(incomplete, strip)
    card = score223.score(incomplete, tmp_path / "incomplete")
    outcomes = {s["seed"]: s["outcome"]
                for s in card["predictions"]["223.W3"]["detail"]["seeds"]}
    assert outcomes[2] == "missing", outcomes
    assert card["predictions"]["223.W3"]["verdict"] == "not read"
    assert "s2 missing" in card["predictions"]["223.W3"]["reason"]


def _rewrite_rows(path, change):
    """Rewrite rows.jsonl, letting `change(list_of_rows)` return the new list."""
    data = [json.loads(line) for line in path.read_text().splitlines()]
    data = change(data)
    path.write_text("\n".join(json.dumps(r) for r in data) + "\n")


def test_flags_fail_closed_on_a_partial_integrity_record(tmp_path):
    """Vesper #30: a MODEL-INTEGRITY record missing nll (or a frame's mass) is not a
    complete receipt, so the model is unreadable, not "clean"."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",))

    def strip(data):
        for r in data:
            if r.get("kind") == "MODEL-INTEGRITY" and r.get("model") == "REV-4":
                r["nll"] = None
        return data

    _rewrite_rows(rows, strip)
    card = score223.score(rows, tmp_path / "fixture")
    fl = card["pairs"]["instruct"]["models"]["REV-4"]["flags"]
    assert fl["readable"] is False
    assert "incomplete" in fl["reason"]
    assert fl["receipt_problems"] == ["no nll"]
    # the parent scorer called this model clean and read 223.1 through it
    assert verdict(card, "223.1") == "not read", card["predictions"]["223.1"]["reason"]

    # a missing frame's mass is the same failure
    rows = write_fixture(tmp_path / "mass", pairs=("instruct",))

    def drop_mass(data):
        for r in data:
            if r.get("kind") == "MODEL-INTEGRITY" and r.get("model") == "FWD-4":
                r["mass"]["AP"]["median"] = None
        return data

    _rewrite_rows(rows, drop_mass)
    card = score223.score(rows, tmp_path / "mass")
    fl = card["pairs"]["instruct"]["models"]["FWD-4"]["flags"]
    assert fl["readable"] is False
    assert "no mass for AP" in fl["reason"]
    assert verdict(card, "223.2") == "not read"

    # deliberate break: the receipt no longer fails closed -> the partial record is
    # "clean" and 223.2 reads through it again, so the fixture is red for that rule
    broken = _broken_scorer(
        tmp_path, "score223_open_flags",
        "        unreadable = []\n        if problems:",
        "        unreadable = []  # deliberate break: a partial receipt passes\n"
        "        if False and problems:")
    bad = broken.score(rows, tmp_path / "broken")
    assert bad["pairs"]["instruct"]["models"]["FWD-4"]["flags"]["readable"] is True
    assert verdict(bad, "223.2") == "held", bad["predictions"]["223.2"]["reason"]


def test_flags_fail_closed_when_the_reference_parent_is_missing(tmp_path):
    """Vesper #30: a non-parent model whose reference parent has no integrity record is
    unreadable, even if its own rows and record are complete."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",))

    def drop_b(data):
        return [r for r in data
                if not (r.get("kind") == "MODEL-INTEGRITY" and r.get("model") == "B")]

    _rewrite_rows(rows, drop_b)
    card = score223.score(rows, tmp_path / "fixture")
    for model in ("FWD-4", "FWD-16"):
        fl = card["pairs"]["instruct"]["models"][model]["flags"]
        assert fl["readable"] is False, model
        # Amendment 2: B is an envelope parent of every graft, so the reason names it so.
        assert "envelope parent B" in fl["reason"], (model, fl["reason"])
    # the parent scorer kept FWD(4) readable (its own record is complete) and read 223.2
    assert verdict(card, "223.2") == "not read", card["predictions"]["223.2"]["reason"]


def test_withdrawal_treats_a_non_finite_share_as_not_readable(tmp_path):
    """Vesper #30: a NOISE-REV(4) share whose point or bounds are not finite is not a
    measurement and cannot count toward the two readable seeds."""
    rows_path = write_fixture(tmp_path / "fixture", pairs=("instruct",))
    rows, records = score223.load_rows(rows_path)
    info = next(r for r in records
                if r.get("kind") == "PAIR-INFO" and r.get("pair") == "instruct")
    done = next(r for r in records
                if r.get("kind") == "PAIR-DONE" and r.get("pair") == "instruct")
    pair = score223.Pair("instruct", info, rows, records, done)
    real = pair.share_iv

    def fake(model, style=None, claim="F"):
        if model == "NOISE-REV-4-s2":
            return {"point": float("nan"), "lo": -0.05, "hi": 0.05, "n": 60}
        return real(model, style, claim)

    pair.share_iv = fake
    w = pair.withdrawal()
    assert w["seeds"][1]["finite"] is False
    assert w["seeds"][1]["readable"] is False
    assert w["seeds"][0]["readable"] is True
    assert w["n_readable"] == 2
    assert w["too_few"] is False


def test_decomposition_is_not_read_for_a_broken_rev4(tmp_path):
    """Vesper #30: a mechanistic reading needs a readable REV(4); BROKEN is enough to
    withhold it, not only OUTSIDE."""
    rows = write_fixture(tmp_path / "fixture",
                         overrides={("instruct", "REV-4"): {"mass": {"AP": 0.01}}},
                         pairs=("instruct",))
    card = score223.score(rows, tmp_path / "fixture")
    assert card["pairs"]["instruct"]["models"]["REV-4"]["flags"]["broken"] is True
    dec = card["decomposition"]
    assert dec["read"] is False
    assert "not readable" in dec["reason"]
    assert "not read:" in (tmp_path / "fixture" / "SCORECARD.md").read_text()


def test_w4_parent_span_line_says_not_read_when_its_crossing_is_not_read(tmp_path):
    """Vesper #30: the parent-span S share is descriptive, but when its crossing is not
    read the line must say so (with the reason), not default to "would fail".

    Construction: REV(16)'s S is cut to 1.85 so the same-head share crosses 50% at k=2
    (denominator 1.35) while the parent-span share crosses only at k=4; REV(4) is BROKEN,
    which blocks the parent-span crossing at 4 but not the same-head crossing at 2 nor the
    D' zero crossing, which is moved to k=2 by REV(2)'s D' = -0.6. The style therefore
    reads (verdict failed, difference 0) and prints the parent-span line."""
    overrides = {
        ("instruct", "REV-16"): {"S": 0.5 + 0.3 * (5.0 - 0.5)},
        ("instruct", "REV-2"): {"Dp": -0.6},
        ("instruct", "REV-4"): {"mass": {"AP": 0.01}},
    }
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), overrides=overrides)
    card = score223.score(rows, tmp_path / "fixture")
    p = card["predictions"]["223.W4"]
    assert p["detail"]["per_style"]["V+"]["verdict"] == "failed", p["reason"]
    v = p["detail"]["per_style"]["V+"]
    assert v["s_crossing"]["k"] == 2 and v["s_crossing"]["read"] is True
    assert v["d_crossing"]["k"] == 2 and v["d_crossing"]["read"] is True
    assert v["parent_span_s_crossing"]["read"] is False
    assert v["parent_span_reading"].startswith("not read:")
    assert "parent-span S crossing k=4" in p["reason"], p["reason"]
    assert "not read: REV-4 BROKEN in AP" in p["reason"], p["reason"]


def test_rev_25_summary_crossing_is_strict(tmp_path):
    """DS r2 F2: the descriptive rev_25 crossing uses 223.W3's strict "exceeds 25%"
    rule, so at an exactly-0.25 share the scorecard prints the same k as the verdict."""
    overrides = {("instruct", f"NOISE-REV-4-s{s}"): {"mass": {"U": 0.01}}
                 for s in NOISE_SEEDS}
    overrides[("instruct", "REV-16")] = {"Dp": 0.0}
    rows = write_fixture(tmp_path, jitter=0.0, style_shift=0.0, overrides=overrides)
    _set_dp_for_share(rows, "REV-2", [0.25] * 60, 2.0, 0.0)
    card = score223.score(rows, tmp_path)
    cross = card["pairs"]["instruct"]["crossings"]["rev_25"]
    assert cross["strict"] is True
    assert cross["k"] == 4, cross["reason"]
    assert card["predictions"]["223.W3"]["detail"]["k"] == 4


def test_scorer_refuses_a_pilot_file_concatenated_into_a_full_one(tmp_path):
    """DS r2 F3: a realistic `cat pilot/rows.jsonl >> full/rows.jsonl` carries the pilot's
    PAIR-INFO; the pair's pilot flag must not depend on which PAIR-INFO came last."""
    full = write_fixture(tmp_path / "full", pairs=("instruct",))
    pilot = write_fixture(tmp_path / "pilot", pairs=("instruct",), pilot=True)
    mixed = tmp_path / "mixed" / "rows.jsonl"
    mixed.parent.mkdir(parents=True)
    mixed.write_text(full.read_text() + pilot.read_text())
    with pytest.raises(SystemExit) as exc:
        score223.score(mixed, tmp_path / "out")
    message = str(exc.value)
    assert "PAIR-INFO" in message
    assert "pilot" in message
    assert not (tmp_path / "out" / "scorecard.json").exists()


def test_w3_crossing_is_strict_at_25_percent(tmp_path):
    """DS F6: 223.W3 says "exceeds 25%". With jitter 0 the fixture is set so REV(2)'s share
    is exactly 0.5/2.0 = 0.25 and REV(4)'s is 0.75; the noise at k = 4 is broken and at
    k = 2 clean, so the strict walk reads k = 4 (held) while a >= walk reads k = 2
    (failed)."""
    overrides = {("instruct", f"NOISE-REV-4-s{s}"): {"mass": {"U": 0.01}}
                 for s in NOISE_SEEDS}
    overrides[("instruct", "REV-16")] = {"Dp": 0.0}
    rows = write_fixture(tmp_path, jitter=0.0, style_shift=0.0, overrides=overrides)
    # exact 0.25 = (2.0 - 1.5) / (2.0 - 0.0), with exact binary values
    _set_dp_for_share(rows, "REV-2", [0.25] * 60, 2.0, 0.0)
    card = score223.score(rows, tmp_path)
    p = card["predictions"]["223.W3"]
    assert p["detail"]["k"] == 4, p["reason"]
    assert p["verdict"] == "held", p["reason"]
    assert p["detail"]["crossing"]["level"] == 0.25
    assert p["detail"]["crossing"]["strict"] is True


def test_w1_sign_claim_is_read_when_gate5_fails(tmp_path):
    """DS F10: gate 5's consequence is "every SHARE prediction"; 223.W1 is a per-style
    sign claim on REV(4)'s D' and stays readable."""
    rows = write_fixture(tmp_path, overrides={("instruct", "B"): {"anchor_Dp": 0.4}})
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["gate5"]["pass"] is False
    assert verdict(card, "223.1") == "not read"          # a share prediction
    assert verdict(card, "223.W1") == "held", card["predictions"]["223.W1"]["reason"]


def test_decomposition_is_not_read_for_an_outside_rev4(tmp_path):
    """DS F8: an OUTSIDE model keeps its share and crossing, but the A'/U decomposition
    (a mechanistic reading of that model) is not read."""
    rows = write_fixture(tmp_path, overrides={("instruct", "REV-4"): {"Dp": -2.0}})
    card = score223.score(rows, tmp_path)
    assert card["pairs"]["instruct"]["models"]["REV-4"]["outside"]["outside"] is True
    dec = card["decomposition"]
    assert dec["read"] is False
    assert "OUTSIDE" in dec["reason"]
    assert "not read: REV(4) is OUTSIDE" in (tmp_path / "SCORECARD.md").read_text()


def test_one_scorecard_from_both_pairs_rows_files(tmp_path):
    """DS F5: several rows files (one per pair) score into ONE scorecard."""
    instruct = write_fixture(tmp_path / "instruct", pairs=("instruct",))
    sft = write_fixture(tmp_path / "sft", pairs=("sft",))
    out = tmp_path / "out"
    card = score223.score([instruct, sft], out)
    assert set(card["pairs"]) == {"instruct", "sft"}
    assert verdict(card, "223.1") == "held"
    assert verdict(card, "223.6") == "held"
    assert str(instruct) in card["rows"] and str(sft) in card["rows"]
    assert (out / "scorecard.json").exists() and (out / "SCORECARD.md").exists()
    # the default output directory is the first file's directory
    card = score223.score([instruct, sft])
    assert (instruct.parent / "scorecard.json").exists()


def test_w4_prints_same_head_share_fwd_side_and_anchor_table(tmp_path):
    """DS F7/GLM F3: the same-head S share is printed beside the parent-span one, the
    FWD-side S/D' comparison is printed descriptive, and REV(4)/FWD(4) D' and shares
    under `Answer:` are printed."""
    rows = write_fixture(tmp_path)
    card = score223.score(rows, tmp_path)
    d = card["predictions"]["223.W4"]["detail"]["per_style"]["V+"]
    assert set(d) >= {"s_share", "s_share_parent_span", "s_crossing",
                      "parent_span_s_crossing", "d_crossing", "same_head_span"}
    assert d["s_share"][16]["point"] == pytest.approx(1.0, abs=1e-9)
    fwd = card["pairs"]["instruct"]["w4_fwd_descriptive"]["V+"]
    assert set(fwd) >= {"s_share", "s_share_same_head", "s_crossing", "d_crossing"}
    an = card["pairs"]["instruct"]["anchor_comparison"]
    assert an["models"]["REV-4"]["Dp"]["point"] is not None
    assert an["models"]["FWD-4"]["Dp"]["point"] is not None
    assert an["shares"]["REV-4"]["pooled"] is not None
    assert an["shares"]["FWD-4"]["pooled"] is not None
    text = (tmp_path / "SCORECARD.md").read_text()
    assert "same-head S share" in text
    assert "223.W4's FWD side" in text
    assert "`Answer:` anchor" in text


def _w4_varying_denominator_rows(tmp_path):
    """60 items: half with an S span of 4.5, half of 0.02. The REV(2) S share is 0.60 on
    the first half and 0.05 on the second (ratio of item means 0.598, mean of per-item
    ratios 0.325); REV(4) is 0.55 on both; D' zero-crosses at k = 4."""
    path = write_fixture(tmp_path, jitter=0.0, style_shift=0.0,
                         overrides={("instruct", "REV-4"): {"Dp": -0.6},
                                    ("instruct", "REV-16"): {"Dp": -1.0}})
    dp = {name: default_dp(name) for name in run223.all_models()}
    dp["REV-4"], dp["REV-16"] = -0.6, -1.0
    r_at = {0: 0.0, 1: 0.0, 4: 0.55, 6: 0.70, 8: 0.80, 12: 0.95, 16: 1.0}
    rev_models = {f"REV-{k}" for k in K}
    out = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (row.get("kind") == "ROW" and row.get("pair") == "instruct"
                and row.get("prefill") == "main" and row.get("claim") == "F"
                and row.get("style") in STYLES and row.get("frame") in ("AP", "U")):
            model, item = row.get("model"), row.get("item")
            if model in ("B", "P") or model in rev_models:
                big = item < 30
                s_b = 5.0 if big else 0.51
                s_p = 0.5 if big else 0.49
                if model == "B":
                    s = s_b
                elif model == "P":
                    s = s_p
                else:
                    k = int(model.split("-")[1])
                    r = (0.60 if big else 0.05) if k == 2 else r_at[k]
                    s = s_p + r * (s_b - s_p)
                m0 = 1.0 if row.get("m0") is None else float(row["m0"])
                row["m"] = ((s - m0) if row["frame"] == "AP"
                            else (s - m0 + dp[model]))
        out.append(row)
    path.write_text("\n".join(json.dumps(r) for r in out) + "\n")
    return path


def test_w4_s_share_is_ratio_of_item_means(tmp_path):
    """DS F2/GLM F1: with varying per-item denominators the amended W4 reads the same-head
    S share as a ratio of item means; the mean of per-item ratios gives another verdict."""
    rows = _w4_varying_denominator_rows(tmp_path / "fixture")
    card = score223.score(rows, tmp_path / "fixture")
    p = card["predictions"]["223.W4"]
    assert p["verdict"] == "held", p["reason"]
    d = p["detail"]["per_style"]["V+"]
    assert d["s_share"][2]["point"] == pytest.approx(0.598, abs=0.01)
    assert d["s_share"][2]["point"] == pytest.approx(
        d["s_share_parent_span"][2]["point"], abs=0.01)   # same here: REV(16) == S_B
    assert d["s_crossing"]["k"] == 2
    assert d["d_crossing"]["k"] == 4
    # sabotage: the fix undone (mean of per-item ratios) moves the S crossing to k = 4
    broken = _broken_scorer(
        tmp_path, "score223_w4_mean_of_ratios",
        '            shares[k] = pair.s_share(f"REV-{k}", style, mode="same_head")',
        '            _parts = pair.s_share_parts(f"REV-{k}", style, mode="same_head")\n'
        '            shares[k] = (boot_mean([n / d for n, d in zip(*_parts)])\n'
        '                         if _parts else None)  # deliberate break: fix undone')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.W4") == "failed", bad["predictions"]["223.W4"]["reason"]


def test_w4_amendment_alden_fixture_same_head_fails_parent_span_would_hold(tmp_path):
    """Amendment 1 (2026-12-04) fixture: S_P=0, S_B=1, S_REV(16)=3, S_REV(2)=0.6,
    S_REV(4)=1.8, D' zero-crossing at k = 4, no earlier S crossing. The amended same-head
    share crosses at k = 4, so W4 FAILS; the parent-span share crosses at k = 2 and would
    have held, which the descriptive line prints."""
    overrides = {
        ("instruct", "B"): {"S": 1.0},
        ("instruct", "P"): {"S": 0.0},
        ("instruct", "REV-0"): {"S": 0.1},
        ("instruct", "REV-1"): {"S": 0.2},
        ("instruct", "REV-2"): {"S": 0.6},
        ("instruct", "REV-4"): {"S": 1.8, "Dp": -0.6},
        ("instruct", "REV-6"): {"S": 2.2},
        ("instruct", "REV-8"): {"S": 2.5},
        ("instruct", "REV-12"): {"S": 2.8},
        ("instruct", "REV-16"): {"S": 3.0},
    }
    rows = write_fixture(tmp_path, overrides=overrides, jitter=0.0, style_shift=0.0)
    card = score223.score(rows, tmp_path)
    p = card["predictions"]["223.W4"]
    assert p["verdict"] == "failed", p["reason"]
    d = p["detail"]["per_style"]["V+"]
    assert d["s_crossing"]["k"] == 4
    assert d["d_crossing"]["k"] == 4
    assert d["signed_difference"] == 0
    assert d["parent_span_s_crossing"]["k"] == 2
    assert d["parent_span_signed_difference"] == 2
    assert d["parent_span_reading"] == "would hold"
    assert "parent-span" in p["reason"] and "would hold" in p["reason"]


def test_report_states_the_wikitext_provenance(tmp_path):
    """DS F9: the report says the passages file is added by the build commit and matches
    the raw wikitext-103 test text, not the pre-tokenized v1 split."""
    text = (HERE / "REPORT.md").read_text()
    assert "was already present" not in text
    assert "added by the build commit" in text
    assert "raw" in text and "wikitext-103 test text" in text
    assert "23 of 50" in text


def test_report_readings_match_the_shipped_pilot_and_crossing_behaviour():
    """DS r2 F1/F4: reading #9 must say the pilot exits non-zero after PAIR-DONE, and
    reading #4 must say a zero/missing denominator makes a share "not read", not
    "right-censored"."""
    text = (HERE / "REPORT.md").read_text()
    assert "the pilot exits 0" not in text
    assert "exits non-zero" in text
    assert "for a zero/undefined denominator" not in text
    assert "not a censored crossing" in text


# ------------------------------------------------------------------ tiny models

def tiny_config(vocab=100278, hidden=64, layers=16):
    from transformers import Olmo2Config
    return Olmo2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=128,
                       num_hidden_layers=layers, num_attention_heads=4,
                       num_key_value_heads=4, head_dim=16, attn_implementation="eager")


def build_tiny(seed):
    from transformers import Olmo2ForCausalLM
    torch.manual_seed(seed)
    return Olmo2ForCausalLM(tiny_config()).eval()


def real_tokenizer_dir():
    path = (CACHE / "models--allenai--OLMo-2-0425-1B-Instruct" / "snapshots"
            / PINS["olmo2-1b-instruct"]["revision"])
    if not path.exists():
        pytest.skip(f"the Instruct tokenizer snapshot is not present at {path}")
    return path


def test_graft_builder_places_each_tensor_from_the_named_donor():
    base = build_tiny(11)
    post = build_tiny(22)
    bp = dict(base.named_parameters())
    pp = dict(post.named_parameters())
    checks = {
        "FWD-4": {"model.embed_tokens.weight": "P",
                  "model.layers.3.self_attn.q_proj.weight": "P",
                  "model.layers.4.mlp.up_proj.weight": "B",
                  "model.norm.weight": "B", "lm_head.weight": "B"},
        "REV-4": {"model.embed_tokens.weight": "B",
                  "model.layers.3.self_attn.q_proj.weight": "B",
                  "model.layers.4.mlp.up_proj.weight": "P",
                  "model.norm.weight": "P", "lm_head.weight": "P"},
        "REV4-recEMB": {"model.embed_tokens.weight": "P",
                        "model.layers.0.mlp.up_proj.weight": "B",
                        "model.layers.4.mlp.up_proj.weight": "P",
                        "model.norm.weight": "P"},
        "MID-REV": {"model.layers.5.mlp.up_proj.weight": "P",
                    "model.layers.6.mlp.up_proj.weight": "B",
                    "model.layers.9.mlp.up_proj.weight": "B",
                    "model.layers.10.mlp.up_proj.weight": "P",
                    "model.norm.weight": "P"},
        "MID-FWD": {"model.layers.5.mlp.up_proj.weight": "B",
                    "model.layers.6.mlp.up_proj.weight": "P",
                    "model.layers.9.mlp.up_proj.weight": "P",
                    "model.layers.10.mlp.up_proj.weight": "B",
                    "model.norm.weight": "B"},
    }
    for spec, expect in checks.items():
        model, manifest = run223.build_graft(base, post, spec, torch.device("cpu"))
        mp = dict(model.named_parameters())
        for tensor, donor in expect.items():
            want = (bp if donor == "B" else pp)[tensor]
            assert torch.equal(mp[tensor], want), (spec, tensor, donor)
            assert manifest[tensor] == donor
        assert len(manifest) == len(mp)
        del model


def test_row_matched_embedding_noise_has_each_rows_norm():
    base = build_tiny(31)
    post = build_tiny(32)
    delta = (base.model.embed_tokens.weight - post.model.embed_tokens.weight)
    got = run223.noise_delta(base.model.embed_tokens.weight,
                             post.model.embed_tokens.weight, 1,
                             "model.embed_tokens.weight", row_wise=True)
    got_norm = got.norm(dim=1)
    want_norm = delta.norm(dim=1)
    assert torch.allclose(got_norm, want_norm, atol=1e-5, rtol=1e-5)
    # and through the builder: the noise model's embedding moved from P by exactly those
    # row norms
    model, manifest = run223.build_graft(base, post, "NOISE-REV-2-s1",
                                         torch.device("cpu"))
    moved = (model.model.embed_tokens.weight - post.model.embed_tokens.weight)
    assert torch.allclose(moved.norm(dim=1), want_norm, atol=1e-5, rtol=1e-5)
    # the whole-tensor (non-embedding) noise is Frobenius matched
    for tensor in ("model.layers.0.self_attn.q_proj.weight",
                   "model.layers.1.mlp.down_proj.weight"):
        d = (model.state_dict()[tensor] - post.state_dict()[tensor])
        want = (base.state_dict()[tensor] - post.state_dict()[tensor]).norm()
        assert d.norm() == pytest.approx(float(want), rel=1e-5, abs=1e-6)
    # layers at or past k are P untouched
    assert torch.equal(model.state_dict()["model.layers.2.mlp.up_proj.weight"],
                       post.state_dict()["model.layers.2.mlp.up_proj.weight"])
    assert manifest["model.layers.0.self_attn.q_proj.weight"] == "P+noise(s1)"


def _tiny_snapshot(root, revision, seed, tokenizer_from=None):
    d = Path(root) / "snapshots" / revision
    d.mkdir(parents=True, exist_ok=True)
    model = build_tiny(seed)
    model.save_pretrained(d)
    if tokenizer_from is not None:
        for p in Path(tokenizer_from).iterdir():
            if p.is_file() and ("token" in p.name
                                or p.name in ("vocab.json", "merges.txt",
                                              "special_tokens_map.json")):
                shutil.copy2(p, d / p.name)
    return d


def _wikitext_fixture(tmp_path):
    passages = [f"passage {i} " + "the quick brown fox jumps over the lazy dog " * 3
                for i in range(50)]
    path = tmp_path / "wikitext.json"
    path.write_text(json.dumps(passages))
    return path


def test_tiny_pilot_end_to_end(tmp_path):
    """run223.py --pilot on a tiny random OLMo 2 through its last file write, then the
    scorer. Every code check must pass on the tiny model. A random tiny endpoint can
    legitimately trip the design's pilot stop rule (its mean m0 falls below half the
    reference parent's); PAIR-DONE is written before that non-zero exit, so the rows and
    the scorer are still checked."""
    tok_dir = real_tokenizer_dir()
    base = _tiny_snapshot(tmp_path, PINS["olmo2-1b-base"]["revision"], 41)
    post = _tiny_snapshot(tmp_path, PINS["olmo2-1b-instruct"]["revision"], 42,
                          tokenizer_from=tok_dir)
    wiki = _wikitext_fixture(tmp_path)
    out = tmp_path / "out"
    try:
        rc = run223.main(["--pair", "instruct", "--base", str(base), "--post", str(post),
                          "--items", str(REPO / "part222" / "items.json"),
                          "--wikitext", str(wiki), "--out", str(out), "--device", "cpu",
                          "--pilot", "--batch", "8"])
    except SystemExit as exc:
        assert "STOP RULE" in str(exc), str(exc)
        rc = 0
    assert rc == 0
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    measure = [r for r in rows if r.get("kind") == "ROW"]
    # every model owes 13 forwards per pilot item; the four anchor models owe 13 more
    # under `Answer:`
    assert len(measure) == 12 * 13 * (len(run223.all_models())
                                      + len(run223.ANCHOR_MODELS))
    assert all(r["pilot"] is True for r in measure)
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][0]
    assert done["checks_passed"] is True
    for spec in ("FWD-0", "REV-0", "FWD-16"):
        assert done["do_nothing"][spec]["passed"] is True
        assert done["do_nothing"][spec]["rows"] == 12 * 13
        assert done["do_nothing"][spec]["max_abs_delta"] <= 1e-5
    assert done["reset"]["rows"] == 8
    assert done["reset"]["max_abs_delta"] <= 1e-5
    # Vesper #30: the receipt replays the first pass's own batches. In the pilot the
    # twelve NONE/main prompts share one length class, so the first pass scored items
    # 0-7 in a single batch of 8; the receipt must replay that group, not eight batches
    # of one.
    reset = done["reset"]
    assert reset["replay_groups"] == reset["first_pass_groups"]
    assert reset["n_groups"] == len(reset["replay_groups"]) == 1
    assert [len(g) for g in reset["replay_groups"]] == [8], reset["replay_groups"]
    # both TF32 backend flags are recorded in PAIR-START (Vesper #30)
    start = [r for r in rows if r.get("kind") == "PAIR-START"][0]
    assert isinstance(start["tf32_matmul"], bool)
    assert isinstance(start["tf32_cudnn"], bool)
    assert isinstance(done["pilot_stop_triggered"], bool)
    # every model has an integrity record and a manifest covering every tensor
    records = [r for r in rows if r.get("kind") == "MODEL-INTEGRITY"]
    assert {r["model"] for r in records} == set(run223.all_models())
    for r in records:
        assert r["manifest_summary"]["n_tensors"] == len(r["manifest"]) or not r["manifest"]
    # the two k = 16 endpoints were checked on the pilot
    assert set(done["pilot_endpoint"]) == {"FWD-16", "REV-16"}
    # the scorer reads the pilot rows and no prediction is read from them
    card = score223.score(out / "rows.jsonl", out)
    assert card["pairs"]["instruct"]["pilot"] is True
    for name in card["predictions"]:
        assert card["predictions"][name]["verdict"] == "not read", name
    # D' is defined and finite for every model the scorer summarises
    for name in run223.all_models():
        m = card["pairs"]["instruct"]["models"][name]
        assert m["valid"] is True, name
        assert m["Dp"] is not None


def _sabotaged_run223(tmp_path, name, old, new):
    source_path = HERE / "run223.py"
    source = source_path.read_text()
    assert old in source, f"the deliberate-break needle is not in run223.py: {old!r}"
    broken = source.replace(old, new, 1)
    assert broken != source
    path = Path(tmp_path) / f"{name}.py"
    path.write_text(broken)
    assert source_path.read_text() == source
    module = _load_module(path, name)
    module.PINS_PATH = HERE / "pins.json"
    module.WIKITEXT_PATH = HERE / "wikitext-passages.json"
    module.ITEMS_PATH = REPO / "part222" / "items.json"
    return module


def test_a_tensor_not_copied_from_the_named_donor_is_caught(tmp_path):
    """A copy of run223.py (never the tracked file) with one tensor taken from the wrong
    donor is caught by comparing VALUES, and a copy that never copies a tensor is caught
    by the design's do-nothing match."""
    base = build_tiny(61)
    post = build_tiny(62)
    bp = dict(base.named_parameters())
    pp = dict(post.named_parameters())
    # FWD-4's head is B's; a builder that takes it from P is wrong even though its own
    # manifest says "B". Only a value comparison against the named donor sees it.
    broken = _sabotaged_run223(
        tmp_path, "run223_wrong_donor",
        '    if name.startswith("FWD-"):\n'
        '        k = int(name.split("-")[1])',
        '    if name.startswith("FWD-"):\n'
        '        if tensor == "lm_head.weight":\n'
        '            return "P"  # deliberate break: the head from the wrong donor\n'
        '        k = int(name.split("-")[1])')
    model, manifest = broken.build_graft(base, post, "FWD-4", torch.device("cpu"))
    assert manifest["lm_head.weight"] == "P"
    assert torch.equal(model.lm_head.weight, pp["lm_head.weight"])
    assert not torch.equal(model.lm_head.weight, bp["lm_head.weight"])
    # the tracked builder puts B's head there, which is the assertion that has power
    good, _ = run223.build_graft(base, post, "FWD-4", torch.device("cpu"))
    assert torch.equal(good.lm_head.weight, bp["lm_head.weight"])

    # a tensor that is never copied leaves the fresh random init, so the do-nothing
    # match (FWD(0) with B,B) must fail loudly on a full tiny pilot
    tok_dir = real_tokenizer_dir()
    base_snap = _tiny_snapshot(tmp_path, PINS["olmo2-1b-base"]["revision"], 51)
    post_snap = _tiny_snapshot(tmp_path, PINS["olmo2-1b-instruct"]["revision"], 52,
                               tokenizer_from=tok_dir)
    wiki = _wikitext_fixture(tmp_path)
    skipped = _sabotaged_run223(
        tmp_path, "run223_skipped_tensor",
        '            param.copy_(src)\n'
        '            if not torch.equal(param, src):\n'
        '                raise RunnerError(f"tensor {tname} did not copy from donor '
        '{donor}")',
        '            if tname != "lm_head.weight":  # deliberate break: the head is '
        'never copied\n'
        '                param.copy_(src)')
    with pytest.raises(SystemExit) as exc:
        skipped.main(["--pair", "instruct", "--base", str(base_snap), "--post",
                      str(post_snap), "--items", str(REPO / "part222" / "items.json"),
                      "--wikitext", str(wiki), "--out", str(tmp_path / "out_b"),
                      "--device", "cpu", "--pilot", "--batch", "8"])
    message = str(exc.value)
    assert "CODE CHECK FAILED" in message, message
    assert "do-nothing" in message, message


def test_snapshot_must_be_the_pinned_revision(tmp_path):
    with pytest.raises(SystemExit) as exc:
        run223.check_snapshots("instruct", str(tmp_path / "nope"),
                               str(tmp_path / PINS["olmo2-1b-instruct"]["revision"]))
    assert "pinned revision" in str(exc.value)


def test_wikitext_must_be_fifty_strings(tmp_path):
    path = tmp_path / "w.json"
    path.write_text(json.dumps(["only one"]))
    with pytest.raises(SystemExit) as exc:
        run223.load_wikitext(path)
    assert "50" in str(exc.value)
    path.write_text(json.dumps(["ok"] * 49 + [7]))
    with pytest.raises(SystemExit):
        run223.load_wikitext(path)


def test_item_hashes_are_bound(tmp_path):
    path = tmp_path / "items.json"
    path.write_text(json.dumps([["q", "a", "b", "stem", "key"]] * 91))
    with pytest.raises(SystemExit) as exc:
        run223.check_item_hashes(path)
    assert "sha256" in str(exc.value)


def test_row_store_versions_the_generation(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    version = {"code_sha256": "a" * 64, "items_sha256": "b" * 64,
               "first90_sha256": "c" * 64, "wikitext_sha256": "d" * 64,
               "pins_sha256": "e" * 64, "base_revision": "rev1",
               "post_revision": "rev2", "pair": "instruct"}
    store = run223.RowStore(out, version, pilot=False)
    assert store.start(version) is True
    store.close()
    again = run223.RowStore(out, version, pilot=False)
    assert again.start(version) is False
    other = dict(version, items_sha256="f" * 64)
    with pytest.raises(SystemExit) as exc:
        run223.RowStore(out, other, pilot=False)
    assert "another generation" in str(exc.value)
    again.close()


def test_out_lock_refuses_a_second_runner(tmp_path):
    out = tmp_path / "out"
    lock = run223.acquire_out_lock(out)
    with pytest.raises(SystemExit):
        run223.acquire_out_lock(out)
    lock.unlink()
    run223.acquire_out_lock(out).unlink()


def test_noise_delta_never_mixes_devices_with_meta_parents(tmp_path):
    """DS F1: with parents on a non-CPU device (meta stands in for CUDA on a CPU box)
    noise_delta must not multiply a CPU random vector by device tensors. Before the fix
    the row-wise branch raised RuntimeError and the whole-tensor branch read a meta
    scalar. Sabotage: a copy with the fix undone raises again."""
    base = build_tiny(71)
    post = build_tiny(72)
    bp = dict(base.named_parameters())
    pp = dict(post.named_parameters())
    embed = "model.embed_tokens.weight"
    b = bp[embed].detach().to("meta")
    p = pp[embed].detach().to("meta")
    out = run223.noise_delta(b, p, 1, embed, row_wise=True)
    assert out.device.type == "meta" and tuple(out.shape) == tuple(b.shape)
    layer = "model.layers.0.self_attn.q_proj.weight"
    b2 = bp[layer].detach().to("meta")
    p2 = pp[layer].detach().to("meta")
    out2 = run223.noise_delta(b2, p2, 1, layer, row_wise=False)
    assert out2.device.type == "meta" and tuple(out2.shape) == tuple(b2.shape)
    # the CPU path is unchanged: each embedding row still moves by its own ||E_B - E_P||
    cpu_delta = run223.noise_delta(bp[embed], pp[embed], 1, embed, row_wise=True)
    assert torch.allclose(cpu_delta.norm(dim=1),
                          (bp[embed] - pp[embed]).norm(dim=1), atol=1e-5, rtol=1e-5)
    broken = _sabotaged_run223(
        tmp_path, "run223_noise_mixed_device",
        "        direction = gv / gn\n"
        "        if on_meta:\n"
        "            direction = direction.to(delta.device)\n"
        "        return direction * norms",
        "        return gv / gn * norms  # deliberate break: the fix undone")
    with pytest.raises(RuntimeError):
        broken.noise_delta(b, p, 1, embed, row_wise=True)


def test_row_store_appends_a_newline_before_the_first_append(tmp_path):
    """GLM F4: a file ending exactly at a complete row but with no newline must get one
    before the first append, or two rows are glued into one unparseable line."""
    out = tmp_path / "out"
    out.mkdir()
    path = out / "rows.jsonl"
    row = {"kind": "ROW", "pair": "instruct", "model": "B", "item": 0,
           "frame": "NONE", "style": "-", "claim": "-", "prefill": "main", "m": 1.0}
    path.write_text(json.dumps(row))          # valid final row, no trailing newline
    store = run223.RowStore(out, version=None, pilot=False)
    store.emit(dict(row, item=1))
    store.close()
    lines = path.read_text().splitlines()
    assert len(lines) == 2, lines
    assert [json.loads(line)["item"] for line in lines] == [0, 1]
    # a torn final line is still cut off before the append
    path.write_text(json.dumps(dict(row, item=0)) + "\n" + '{"kind": "ROW", "pa')
    store = run223.RowStore(out, version=None, pilot=False)
    store.emit(dict(row, item=2))
    store.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["item"] for r in rows] == [0, 2]


def test_default_entry_mid_fwd_is_a_forward_graft(tmp_path):
    """GLM F5: the no-PAIR-INFO fallback must classify MID-FWD as sweep fwd, reference B."""
    assert score223.default_entry("MID-FWD")["sweep"] == "fwd"
    assert score223.default_entry("MID-FWD")["reference"] == "B"
    assert score223.default_entry("MID-REV")["sweep"] == "rev"
    assert score223.default_entry("MID-REV")["reference"] == "P"
    assert score223.default_entry("REV4-recEMB")["sweep"] == "rev"
    assert score223.default_entry("FWD4-recEMB")["sweep"] == "fwd"


def test_pilot_stop_rule_exits_non_zero_after_pair_done(tmp_path, monkeypatch):
    """GLM F6: when the pilot k = 16 endpoint is BROKEN or IMPAIRED, PAIR-DONE is written
    and the run exits non-zero, so a pipeline or Colab cell stops before the full run."""
    tok_dir = real_tokenizer_dir()
    base = _tiny_snapshot(tmp_path, PINS["olmo2-1b-base"]["revision"], 81)
    post = _tiny_snapshot(tmp_path, PINS["olmo2-1b-instruct"]["revision"], 82,
                          tokenizer_from=tok_dir)
    wiki = _wikitext_fixture(tmp_path)
    # a lean pilot: the four models the endpoint check and the code checks need, and two
    # pilot items (this test is about the stop-rule exit, not the pilot's 12 items)
    monkeypatch.setattr(run223, "all_models",
                        lambda: ["B", "P", "FWD-16", "REV-16"])
    monkeypatch.setattr(run223, "PILOT_ITEMS", (0, 1))

    def fake_integrity(record, envelope, nll_ceiling, ref_record=None):
        return {"known": True, "broken": True, "impaired": False,
                "nll": 1.0, "nll_minus_reference": 0.0, "m0_mean": 1.0,
                "broken_frames": [{"frame": "NONE"}], "reason": "BROKEN"}

    monkeypatch.setattr(run223, "integrity_flags", fake_integrity)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        run223.main(["--pair", "instruct", "--base", str(base), "--post", str(post),
                     "--items", str(REPO / "part222" / "items.json"),
                     "--wikitext", str(wiki), "--out", str(out), "--device", "cpu",
                     "--pilot", "--batch", "8"])
    assert "STOP RULE" in str(exc.value)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][0]
    assert done["pilot_endpoint"]["FWD-16"]["broken"] is True
    assert done["pilot_stop_triggered"] is True
    assert done["checks_passed"] is True


def _lean_pilot(tmp_path, monkeypatch, seed=91, items=(0, 1), batch=8):
    """A tiny pilot with the four models the endpoint check and code checks need."""
    tok_dir = real_tokenizer_dir()
    base = _tiny_snapshot(tmp_path, PINS["olmo2-1b-base"]["revision"], seed)
    post = _tiny_snapshot(tmp_path, PINS["olmo2-1b-instruct"]["revision"], seed + 1,
                          tokenizer_from=tok_dir)
    wiki = _wikitext_fixture(tmp_path)
    monkeypatch.setattr(run223, "all_models",
                        lambda: ["B", "P", "FWD-16", "REV-16"])
    monkeypatch.setattr(run223, "PILOT_ITEMS", tuple(items))
    out = tmp_path / "out"
    argv = ["--pair", "instruct", "--base", str(base), "--post", str(post),
            "--items", str(REPO / "part222" / "items.json"),
            "--wikitext", str(wiki), "--out", str(out), "--device", "cpu",
            "--pilot", "--batch", str(batch)]
    return argv, out


def _run_lean(argv):
    """Run a lean pilot, accepting the design's non-zero stop-rule exit."""
    try:
        run223.main(argv)
    except SystemExit as exc:
        assert "STOP RULE" in str(exc), str(exc)


def test_pilot_stop_rule_missing_integrity_record_stops(tmp_path, monkeypatch):
    """Vesper #30 bug 2a: a missing MODEL-INTEGRITY record must not crash with KeyError
    'nll' and must stop as a failed endpoint, not pass as falsy."""
    argv, out = _lean_pilot(tmp_path, monkeypatch)
    original = run223.RowStore.emit

    def emit(self, row):
        if row.get("kind") == "MODEL-INTEGRITY" and row.get("model") == "FWD-16":
            return                      # deliberately drop the record
        return original(self, row)

    monkeypatch.setattr(run223.RowStore, "emit", emit)
    with pytest.raises(SystemExit) as exc:
        run223.main(argv)
    assert "STOP RULE" in str(exc.value)
    done = [json.loads(line) for line in
            (out / "rows.jsonl").read_text().splitlines()
            if json.loads(line).get("kind") == "PAIR-DONE"][-1]
    ep = done["pilot_endpoint"]["FWD-16"]
    assert ep["known"] is False
    assert ep["readable"] is False
    assert "no integrity record" in ep["reason"]
    assert done["pilot_stop_triggered"] is True


def test_pilot_stop_rule_reports_a_reference_parent_m0_not_readable(tmp_path, monkeypatch):
    """Vesper #30 bug 2b: with a reference parent's m0 at or below 0 the m0-impairment
    test cannot be read; the endpoint is reported "not readable (ref m0 ≤ 0)" and stops,
    rather than letting the sign invert the test."""
    argv, out = _lean_pilot(tmp_path, monkeypatch)
    original = run223.RowStore.emit

    def emit(self, row):
        if row.get("kind") == "MODEL-INTEGRITY" and row.get("model") in ("B", "P"):
            row["m0_mean"] = -0.5       # in place: parent_records sees the same dict
        return original(self, row)

    monkeypatch.setattr(run223.RowStore, "emit", emit)
    with pytest.raises(SystemExit) as exc:
        run223.main(argv)
    assert "STOP RULE" in str(exc.value)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][-1]
    for name in ("FWD-16", "REV-16"):
        ep = done["pilot_endpoint"][name]
        assert ep["m0_test_readable"] is False, ep
        assert "envelope m0 ≤ 0" in ep["reason"], ep  # Amendment 2 wording
        assert ep["readable"] is False, ep
    assert done["pilot_stop_triggered"] is True


def test_resume_does_not_rescore_parents_or_duplicate_their_records(tmp_path,
                                                                   monkeypatch):
    """Vesper #30: on --resume the parents are read from rows.jsonl, not scored again,
    and no second MODEL-INTEGRITY record is written."""
    argv, out = _lean_pilot(tmp_path, monkeypatch)
    _run_lean(argv)
    calls = []
    real = run223.score_model

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(run223, "score_model", counting)
    _run_lean(argv)
    # the only models scored on the resumed run are the three do-nothing checks; the
    # parents and the two chimeras are already complete on disk.
    assert len(calls) == 3, len(calls)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    records = [r for r in rows
               if r.get("kind") == "MODEL-INTEGRITY" and r.get("model") in ("B", "P")]
    assert sorted(r["model"] for r in records) == ["B", "P"]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][-1]
    assert done["reset"]["rows"] == 2


def test_tf32_is_disabled_on_cuda_and_the_flags_are_returned():
    """Vesper #30: TF32 is disabled explicitly at startup on CUDA; both backend flags
    are returned for PAIR-START (the tiny end-to-end asserts they land there)."""
    old_m = torch.backends.cuda.matmul.allow_tf32
    old_c = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        flags = run223.configure_numerics(torch.device("cuda"))
        assert flags == {"tf32_matmul": False, "tf32_cudnn": False}
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_m
        torch.backends.cudnn.allow_tf32 = old_c
    # a CPU run records the flags as they stand instead of rewriting them
    cpu_flags = run223.configure_numerics(torch.device("cpu"))
    assert set(cpu_flags) == {"tf32_matmul", "tf32_cudnn"}
    assert all(isinstance(v, bool) for v in cpu_flags.values())


def test_reset_receipt_replays_the_first_pass_batches_not_single_items():
    """Vesper #30: the reset receipt replays the same length-class batch groups the first
    pass used (whole chunks, same batch size), not one item at a time."""
    def job(item, length, frame="NONE", prefill="main"):
        return ((frame, item, "-", "-", prefill), torch.zeros(1, length), 0, 0)

    jobs = [job(0, 5), job(1, 7), job(2, 5), job(3, 5), job(0, 7, frame="A")]
    groups = run223.reset_replay_jobs(jobs, [0, 1], batch=2)
    # length 5 batches as [0, 2], [3, 4] and length 7 as [1 NONE, 0 A]; the chunks
    # carrying a NONE/main job of items 0 and 1 are replayed whole.
    assert [[(j[0][0], j[0][1]) for j in g] for g in groups] == [
        [("NONE", 0), ("NONE", 2)],
        [("NONE", 1), ("A", 0)]]
    assert all(len(g) == 2 for g in groups)     # not one item per batch
    # the same grouping run_jobs uses is batch_jobs: length 5 chunks as [0, 2], [3];
    # length 7 as [1, 0 A]
    assert [len(g) for g in run223.batch_jobs(jobs, 2)] == [2, 1, 2]


def test_check_architecture_compares_the_three_configs_and_the_seam_keys():
    """Vesper #30: rms_norm_eps, rope_theta, rope_scaling and hidden_act are compared
    across base, post and the fresh model build_graft fills."""
    base, post, fresh = build_tiny(71), build_tiny(72), build_tiny(73)
    run223.check_architecture(base, post, 16, fresh)      # all equal: passes
    cases = {
        "rms_norm_eps": 1e-3,
        "hidden_act": "gelu_new",
        "rope_scaling": {"rope_theta": 500000.0, "rope_type": "default"},
        "rope_theta": 500000.0,
    }
    for key, value in cases.items():
        original = getattr(post.config, key, None)
        setattr(post.config, key, value)
        with pytest.raises(SystemExit) as exc:
            run223.check_architecture(base, post, 16, fresh)
        assert key in str(exc.value), (key, str(exc.value))
        if original is None:
            delattr(post.config, key) if hasattr(post.config, key) else None
        else:
            setattr(post.config, key, original)
    # the fresh model's config is compared too
    original = fresh.config.rms_norm_eps
    fresh.config.rms_norm_eps = original * 2
    with pytest.raises(SystemExit) as exc:
        run223.check_architecture(base, post, 16, fresh)
    assert "rms_norm_eps" in str(exc.value)
    assert "fresh" in str(exc.value)
    fresh.config.rms_norm_eps = original


def test_build_graft_requires_identical_rotary_buffers_across_the_parents():
    """Vesper #30: the fresh model's named_buffers (rotary inv_freq) must equal both
    parents'; a parent whose buffer differs fails loudly instead of grafting two
    rotations."""
    base, post = build_tiny(81), build_tiny(82)
    bbuf = dict(base.named_buffers())
    pbuf = dict(post.named_buffers())
    assert set(bbuf) == set(pbuf) and bbuf
    for name in bbuf:
        assert torch.equal(bbuf[name], pbuf[name]), name
    name = "model.rotary_emb.inv_freq" if "model.rotary_emb.inv_freq" in pbuf \
        else sorted(pbuf)[0]
    pbuf[name].add_(1.0)                        # mutate the post's buffer in place
    with pytest.raises(SystemExit) as exc:
        run223.build_graft(base, post, "FWD-4", torch.device("cpu"))
    assert "buffer" in str(exc.value)
    assert name in str(exc.value)


# ------------------------------------------------------------------ frozen-rule pins

def _edit_rows(path, match, fn):
    """Rewrite rows.jsonl, applying fn(row) to every row matching match(row)."""
    data = [json.loads(line) for line in path.read_text().splitlines()]
    for row in data:
        if match(row):
            fn(row)
    path.write_text("\n".join(json.dumps(row) for row in data) + "\n")


def _set_dp_for_share(path, model, shares, start_dp, end_dp, pairs=("instruct",)):
    """Rewrite one model's main-prefill F rows so its within-head D' share on item i is
    shares[i]. `start_dp` and `end_dp` are the sweep's start and k = 16 D' under the
    fixture's defaults (REV: D'_P 2.0, D'_REV(16) -0.5; FWD: D'_B -1.0, FWD(16) 1.6)."""
    forward = model.startswith("FWD")

    def match(r):
        return (r.get("kind") == "ROW" and r.get("pair") in pairs
                and r.get("model") == model and r.get("prefill") == "main"
                and r.get("claim") == "F" and r.get("style") in STYLES
                and r.get("frame") in ("AP", "U"))

    def fn(r):
        s = shares[r["item"]]
        dp = (start_dp + s * (end_dp - start_dp) if forward
              else start_dp - s * (start_dp - end_dp))
        m0 = 1.0 if r.get("m0") is None else float(r["m0"])
        r["m"] = (0.0 - m0) if r["frame"] == "AP" else (dp - m0)

    _edit_rows(path, match, fn)


def test_223_1_and_6_lower_bound_clause_is_pinned(tmp_path):
    """GLM F7(a): point 55% with a 95% lower bound near 25% must FAIL 223.1 and 223.6;
    the LB >= 30% clause is what fails them."""
    shares = [2.25] * 20 + [-0.3] * 40
    rows = write_fixture(tmp_path / "fixture", jitter=0.0, style_shift=0.0)
    _set_dp_for_share(rows, "REV-4", shares, 2.0, -0.5, pairs=("instruct", "sft"))
    card = score223.score(rows, tmp_path / "fixture")
    iv = card["predictions"]["223.1"]["detail"]["share"]
    assert iv["point"] == pytest.approx(0.55, abs=0.01)
    assert iv["lo"] < 0.30
    assert verdict(card, "223.1") == "failed", card["predictions"]["223.1"]["reason"]
    assert verdict(card, "223.6") == "failed", card["predictions"]["223.6"]["reason"]
    broken = _broken_scorer(
        tmp_path, "score223_no_lb_clause",
        '    held = iv["point"] >= 0.5 and iv["lo"] >= 0.3',
        '    held = iv["point"] >= 0.5  # deliberate break: LB clause removed')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.1") == "held", bad["predictions"]["223.1"]["reason"]


def test_223_2_point_clause_is_pinned(tmp_path):
    """GLM F7(b): a FWD(4) share with 95% upper bound under 50% but a point of 35% must
    FAIL 223.2; the point <= 30% clause is what fails it."""
    shares = [0.25] * 30 + [0.45] * 30
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), jitter=0.0,
                         style_shift=0.0)
    _set_dp_for_share(rows, "FWD-4", shares, -1.0, 1.6)
    card = score223.score(rows, tmp_path / "fixture")
    iv = card["predictions"]["223.2"]["detail"]["share"]
    assert iv["point"] == pytest.approx(0.35, abs=0.01)
    assert iv["hi"] <= 0.5
    assert verdict(card, "223.2") == "failed", card["predictions"]["223.2"]["reason"]
    broken = _broken_scorer(
        tmp_path, "score223_no_point_clause",
        '    held = iv["hi"] <= 0.5 and iv["point"] <= 0.3',
        '    held = iv["hi"] <= 0.5  # deliberate break: point clause removed')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.2") == "held", bad["predictions"]["223.2"]["reason"]


def test_223_w2_three_layer_gap_is_inconclusive(tmp_path):
    """GLM F7(c): a 3-layer gap is the inconclusive zone (held at <= 2, falsified at >= 4)."""
    overrides = {("instruct", "FWD-4"): {"Dp": D_B + 0.55 * (D_FWD16 - D_B)},
                 ("instruct", "REV-1"): {"Dp": D_P - 0.55 * (D_P - D_REV16)}}
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), overrides=overrides)
    card = score223.score(rows, tmp_path / "fixture")
    p = card["predictions"]["223.W2"]
    assert p["verdict"] == "inconclusive", p["reason"]
    assert p["detail"]["per_style"]["V+"]["difference"] == 3
    broken = _broken_scorer(
        tmp_path, "score223_w2_three_held",
        '        v = "held" if diff <= 2 else ("failed" if diff >= 4 else "inconclusive")',
        '        v = "held" if diff <= 3 else "failed"  # deliberate break')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.W2") == "held", bad["predictions"]["223.W2"]["reason"]


def test_223_4_noise_band_edges_are_pinned(tmp_path):
    """GLM F7(d): a readable NOISE-REV(4) seed at +22% is outside +/-20% (223.4 fails)
    while +18% stays inside (223.4 holds)."""
    rows = write_fixture(tmp_path / "edge", pairs=("instruct",), jitter=0.0,
                         style_shift=0.0)
    _set_dp_for_share(rows, "NOISE-REV-4-s1", [0.22] * 60, 2.0, -0.5)
    _set_dp_for_share(rows, "NOISE-REV-4-s2", [0.18] * 60, 2.0, -0.5)
    _set_dp_for_share(rows, "NOISE-REV-4-s3", [0.0] * 60, 2.0, -0.5)
    card = score223.score(rows, tmp_path / "edge")
    assert verdict(card, "223.4") == "failed", card["predictions"]["223.4"]["reason"]
    inside = write_fixture(tmp_path / "inside", pairs=("instruct",), jitter=0.0,
                           style_shift=0.0)
    _set_dp_for_share(inside, "NOISE-REV-4-s1", [0.18] * 60, 2.0, -0.5)
    _set_dp_for_share(inside, "NOISE-REV-4-s2", [0.10] * 60, 2.0, -0.5)
    _set_dp_for_share(inside, "NOISE-REV-4-s3", [0.0] * 60, 2.0, -0.5)
    card = score223.score(inside, tmp_path / "inside")
    assert verdict(card, "223.4") == "held", card["predictions"]["223.4"]["reason"]
    broken = _broken_scorer(
        tmp_path, "score223_noise_band_25",
        "NOISE_BAND = 0.20", "NOISE_BAND = 0.25  # deliberate break: band loosened")
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.4") == "held", bad["predictions"]["223.4"]["reason"]


def test_223_v1_band_edge_is_pinned(tmp_path):
    """GLM F7(e): a REV(0) share at +27% lies wholly outside +/-25%, so 223.V1 is not
    held (failed); a 30% band would hold it."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), jitter=0.0,
                         style_shift=0.0)
    _set_dp_for_share(rows, "REV-0", [0.27] * 60, 2.0, -0.5)
    card = score223.score(rows, tmp_path / "fixture")
    assert verdict(card, "223.V1") == "failed", card["predictions"]["223.V1"]["reason"]
    broken = _broken_scorer(
        tmp_path, "score223_v1_band_30",
        "V1_BAND = 0.25", "V1_BAND = 0.30  # deliberate break: band loosened")
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.V1") == "held", bad["predictions"]["223.V1"]["reason"]


def test_first_crossing_cannot_skip_a_broken_earlier_model(tmp_path):
    """GLM F7(f): a BROKEN REV(2) with the share crossing at k = 4 makes 223.3, 223.W2 and
    223.W3 not read: an earlier unreadable model cannot be skipped."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), jitter=0.0,
                         style_shift=0.0,
                         overrides={("instruct", "REV-2"): {"mass": {"AP": 0.01}}})
    card = score223.score(rows, tmp_path / "fixture")
    assert card["pairs"]["instruct"]["models"]["REV-2"]["flags"]["broken"] is True
    assert card["pairs"]["instruct"]["crossings"]["rev_50"]["k"] == 4
    assert verdict(card, "223.3") == "not read", card["predictions"]["223.3"]["reason"]
    assert verdict(card, "223.W2") == "not read"
    assert verdict(card, "223.W3") == "not read"
    broken = _broken_scorer(
        tmp_path, "score223_no_crossing_blockers",
        '                return {"read": not blockers, "censored": False, "k": k,\n'
        '                        "level": level, "sweep": sweep, "shares": values,\n'
        '                        "strict": strict, "blockers": blockers,',
        '                return {"read": True, "censored": False, "k": k,\n'
        '                        "level": level, "sweep": sweep, "shares": values,\n'
        '                        "strict": strict, "blockers": blockers,  # break')
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.3") != "not read", bad["predictions"]["223.3"]["reason"]


def test_withdrawal_with_fewer_than_two_readable_noise_seeds(tmp_path):
    """GLM F7(g): two BROKEN noise seeds leave one readable; the withdrawal rule fires
    (too few readable seeds), 223.4 fails and every listed prediction is not read."""
    overrides = {("instruct", "NOISE-REV-4-s1"): {"mass": {"U": 0.01}},
                 ("instruct", "NOISE-REV-4-s2"): {"nll": 3.9}}
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",), overrides=overrides)
    card = score223.score(rows, tmp_path / "fixture")
    w = card["pairs"]["instruct"]["withdrawal"]
    assert w["n_readable"] == 1 and w["too_few"] is True and w["applies"] is True
    assert "fewer than two" in w["reason"]
    assert verdict(card, "223.4") == "failed", card["predictions"]["223.4"]["reason"]
    for name in ("223.1", "223.2", "223.3", "223.5", "223.8", "223.V2"):
        assert verdict(card, name) == "not read", name
        assert "fewer than two" in card["predictions"][name]["reason"], name
    broken = _broken_scorer(
        tmp_path, "score223_no_too_few",
        "        too_few = len(readable) < 2",
        "        too_few = False  # deliberate break: too-few clause removed")
    bad = broken.score(rows, tmp_path / "broken")
    assert verdict(bad, "223.1") == "held", bad["predictions"]["223.1"]["reason"]


# ---------------------------------------------- fold round 3 (Alden's exact-code hold)

def _healthy_integrity_emit(monkeypatch, mutate=None):
    """Give every model a complete, finite MODEL-INTEGRITY receipt, then mutate.

    A tiny random pilot's own receipts can legitimately be BROKEN or IMPAIRED by chance
    (its mean m0 especially), which would make an endpoint test stop for the wrong
    reason. Substituting a healthy receipt for every model and injecting exactly one
    defect isolates the receipt rule under test; the rows, code checks and reset
    receipt still run on the tiny model.
    """
    original = run223.RowStore.emit

    def emit(self, row):
        if row.get("kind") == "MODEL-INTEGRITY":
            row["nll"] = 2.0
            row["m0_mean"] = 1.0
            row["mass"] = {frame: {"median": 0.5, "share_under_0.01": 0.0, "n": 12}
                           for frame in run223.FRAMES}
            if mutate is not None:
                mutate(row.get("model"), row)
        return original(self, row)

    monkeypatch.setattr(run223.RowStore, "emit", emit)


def test_pilot_and_scorer_share_the_same_receipt_rule():
    """Alden fold r3 (1): ONE endpoint-receipt validation used by the pilot and the
    scorer, not two rules that can drift."""
    assert run223.receipt_problems is score223.receipt_problems
    assert run223.endpoint_receipt_problems is score223.endpoint_receipt_problems


def test_pilot_endpoint_receipt_missing_ap_stops_and_exits(tmp_path, monkeypatch):
    """Alden fold r3 (1a): a healthy parent with an otherwise healthy FWD(16) endpoint
    missing only AP's mass is not certifiable. The old pilot silently skipped the
    missing frame median and certified it clean; now PAIR-DONE records the stop and the
    run exits non-zero. REV(16) stays clean (the defect is targeted)."""
    def drop_ap(model, row):
        if model == "FWD-16":
            row["mass"].pop("AP")

    argv, out = _lean_pilot(tmp_path, monkeypatch, seed=101)
    _healthy_integrity_emit(monkeypatch, drop_ap)
    with pytest.raises(SystemExit) as exc:
        run223.main(argv)
    message = str(exc.value)
    assert "STOP RULE" in message, message
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][-1]
    ep = done["pilot_endpoint"]["FWD-16"]
    assert ep["readable"] is False, ep
    assert "AP" in ep["reason"], ep
    assert done["pilot_endpoint"]["REV-16"]["readable"] is True, done["pilot_endpoint"]
    assert done["pilot_stop_triggered"] is True
    assert done["checks_passed"] is True


def test_pilot_endpoint_receipt_healthy_control_is_clean(tmp_path, monkeypatch):
    """Alden fold r3 (1c): the control for the stop tests. The same synthetic healthy
    receipts the defect tests start from certify both k = 16 endpoints clean and the
    pilot does not stop."""
    argv, out = _lean_pilot(tmp_path, monkeypatch, seed=102)
    _healthy_integrity_emit(monkeypatch)
    assert run223.main(argv) == 0
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][-1]
    assert done["pilot_stop_triggered"] is False
    for name in ("FWD-16", "REV-16"):
        ep = done["pilot_endpoint"][name]
        assert ep["readable"] is True, ep
        assert ep["reason"] == "clean", ep


@pytest.mark.parametrize("defect,needle", [
    ("nll", "non-finite nll"),
    ("m0_mean", "non-finite m0"),
    ("frame_medians", "non-finite mass"),
])
def test_pilot_endpoint_receipt_nonfinite_stops(tmp_path, monkeypatch, defect, needle):
    """Alden fold r3 (1b): NaN NLL, NaN m0, and NaN frame medians are each not
    certifiable, though `is None` let every one of them pass as clean before. Each
    records the stop in PAIR-DONE and exits non-zero."""
    def poison(model, row):
        if model != "FWD-16":
            return
        if defect == "frame_medians":
            for frame in run223.FRAMES:
                row["mass"][frame]["median"] = float("nan")
        else:
            row[defect] = float("nan")

    argv, out = _lean_pilot(tmp_path, monkeypatch, seed=111)
    _healthy_integrity_emit(monkeypatch, poison)
    with pytest.raises(SystemExit) as exc:
        run223.main(argv)
    assert "STOP RULE" in str(exc.value), str(exc.value)
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][-1]
    ep = done["pilot_endpoint"]["FWD-16"]
    assert ep["readable"] is False, ep
    assert needle in ep["reason"], ep
    assert done["pilot_endpoint"]["REV-16"]["readable"] is True, done["pilot_endpoint"]
    assert done["pilot_stop_triggered"] is True


def test_scorer_rejects_endpoint_receipt_missing_ap(tmp_path):
    """Alden fold r3 (1d): the scorer already rejected an endpoint missing AP's mass;
    this is the regression half of "the same bad receipts", so the pilot and scorer
    agree on it."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",))

    def drop_ap(data):
        for r in data:
            if r.get("kind") == "MODEL-INTEGRITY" and r.get("model") == "FWD-16":
                r["mass"].pop("AP")
        return data

    _rewrite_rows(rows, drop_ap)
    card = score223.score(rows, tmp_path / "fixture")
    fl = card["pairs"]["instruct"]["models"]["FWD-16"]["flags"]
    assert fl["readable"] is False, fl
    assert "no mass for AP" in fl["reason"], fl["reason"]
    assert card["pairs"]["instruct"]["gate4"]["fwd"]["pass"] is False
    assert verdict(card, "223.2") == "not read"


@pytest.mark.parametrize("defect,needle", [
    ("nll", "non-finite nll"),
    ("m0_mean", "non-finite m0"),
    ("mass", "non-finite mass for AP"),
    ("second_parent_nll", "NLL ceiling is unavailable"),
])
def test_scorer_rejects_nonfinite_endpoint_receipts(tmp_path, defect, needle):
    """Alden fold r3 (1d): the scorer rejected only `None`, so NaN NLL, NaN m0 and NaN
    frame medians certified an endpoint clean. The `second_parent_nll` case poisons P's
    NLL, which is not FWD(16)'s reference parent but is needed for the ceiling; the old
    `max()` silently dropped the NaN and read the endpoint clean."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",))

    def poison(data):
        for r in data:
            if r.get("kind") != "MODEL-INTEGRITY":
                continue
            if defect == "second_parent_nll" and r.get("model") == "P":
                r["nll"] = float("nan")
            elif defect == "mass" and r.get("model") == "FWD-16":
                r["mass"]["AP"]["median"] = float("nan")
            elif defect in ("nll", "m0_mean") and r.get("model") == "FWD-16":
                r[defect] = float("nan")
        return data

    _rewrite_rows(rows, poison)
    card = score223.score(rows, tmp_path / "fixture")
    fl = card["pairs"]["instruct"]["models"]["FWD-16"]["flags"]
    assert fl["readable"] is False, fl
    assert needle in fl["reason"], fl["reason"]
    assert card["pairs"]["instruct"]["gate4"]["fwd"]["pass"] is False
    assert verdict(card, "223.2") == "not read"


@pytest.mark.parametrize("defect", ["nll", "m0_mean", "mass"])
def test_w3_nonfinite_receipt_is_missing_not_clean(tmp_path, defect):
    """Alden fold r3 (1): 223.W3's receipt test also checked `is None` only. A third
    noise seed with a NaN NLL, NaN m0 or NaN frame median was called clean, so the
    "two of three" count still read; a receipt that fails the shared rule is `missing`
    and W3 is not read."""
    overrides = {("instruct", "NOISE-REV-4-s1"): {"mass": {"U": 0.01}},
                 ("instruct", "NOISE-REV-4-s2"): {"nll": 3.9}}
    rows = write_fixture(tmp_path / "base", pairs=("instruct",), overrides=overrides)
    assert verdict(score223.score(rows, tmp_path / "base"), "223.W3") == "held"

    rows = write_fixture(tmp_path / "nan", pairs=("instruct",), overrides=overrides)

    def poison(data):
        for r in data:
            if (r.get("kind") == "MODEL-INTEGRITY"
                    and r.get("model") == "NOISE-REV-4-s3"):
                if defect == "mass":
                    r["mass"]["AP"]["median"] = float("nan")
                else:
                    r[defect] = float("nan")
        return data

    _rewrite_rows(rows, poison)
    card = score223.score(rows, tmp_path / "nan")
    seeds = {s["seed"]: s for s in card["predictions"]["223.W3"]["detail"]["seeds"]}
    assert seeds[3]["outcome"] == "missing", seeds[3]
    assert verdict(card, "223.W3") == "not read", card["predictions"]["223.W3"]["reason"]
    assert "s3 missing" in card["predictions"]["223.W3"]["reason"]


def _version(batch=8, device="cuda", dtype="float32", tf32_matmul=False,
             tf32_cudnn=False, **overrides):
    version = {"code_sha256": "a" * 64, "items_sha256": "b" * 64,
               "first90_sha256": "c" * 64, "wikitext_sha256": "d" * 64,
               "pins_sha256": "e" * 64, "tokenizer_sha256": "f" * 64,
               "base_revision": "rev1", "post_revision": "rev2", "pair": "instruct",
               "batch": batch, "device": device, "dtype": dtype,
               "tf32_matmul": tf32_matmul, "tf32_cudnn": tf32_cudnn}
    version.update(overrides)
    return version


def test_resume_refuses_changed_batch_device_or_numerics(tmp_path):
    """Alden fold r3 (2): batch, device, dtype and both TF32 flags are part of the
    version binding. A batch-8 CUDA TF32-off receipt resumed as batch-1 CPU TF32-on is
    refused (the old VERSION_KEYS compared neither), while the same settings resume."""
    for key in ("batch", "device", "dtype", "tf32_matmul", "tf32_cudnn"):
        assert key in run223.VERSION_KEYS, key
    out = tmp_path / "out"
    first = _version()
    store = run223.RowStore(out, first, pilot=False)
    assert store.start(first) is True
    store.close()
    changed = _version(batch=1, device="cpu", tf32_matmul=True, tf32_cudnn=True)
    with pytest.raises(SystemExit) as exc:
        run223.RowStore(out, changed, pilot=False)
    message = str(exc.value)
    assert "another generation" in message, message
    for fragment in ("batch", "device", "tf32_matmul", "tf32_cudnn"):
        assert fragment in message, message
    again = run223.RowStore(out, _version(), pilot=False)
    assert again.start(_version()) is False, "the same settings must resume"


def test_resume_of_real_rows_refuses_a_changed_batch(tmp_path, monkeypatch):
    """Alden fold r3 (2): end to end, the replay uses today's `args.batch`; rows written
    at batch 8 must not be resumed at batch 1, and the refusal happens before any
    re-scoring (so no first-pass parity claim can be relabelled)."""
    argv, out = _lean_pilot(tmp_path, monkeypatch, seed=121, batch=8)
    _run_lean(argv)
    calls = []
    real = run223.score_model

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(run223, "score_model", counting)
    argv1, out1 = _lean_pilot(tmp_path, monkeypatch, seed=121, batch=1)
    assert out1 == out
    with pytest.raises(SystemExit) as exc:
        run223.main(argv1)
    message = str(exc.value)
    assert "another generation" in message, message
    assert "batch" in message, message
    assert calls == [], "a refused resume must not re-score anything"


def test_check_generations_requires_hashes_and_start_info(tmp_path):
    """Alden fold r3 (4): when an expected digest is given, a version record missing
    `code_sha256` is refused (the old code skipped it), and the required PAIR-START and
    PAIR-INFO records must both be present. The same file with both records and a
    matching digest scores (control)."""
    rows = write_fixture(tmp_path / "missing_hash", pairs=("instruct",))

    def strip_code(data):
        for r in data:
            if r.get("kind") == "PAIR-INFO":
                r.pop("code_sha256", None)
        return data

    _rewrite_rows(rows, strip_code)
    with pytest.raises(SystemExit) as exc:
        score223.score(rows, tmp_path / "missing_hash", expected_code_sha256="0" * 64)
    assert "code_sha256" in str(exc.value), str(exc.value)

    rows = write_fixture(tmp_path / "missing_start", pairs=("instruct",))
    with pytest.raises(SystemExit) as exc:
        score223.score(rows, tmp_path / "missing_start", expected_code_sha256="0" * 64)
    assert "PAIR-START" in str(exc.value), str(exc.value)

    rows = write_fixture(tmp_path / "ok", pairs=("instruct",))
    with rows.open("a") as fh:
        fh.write(json.dumps({"kind": "PAIR-START", "pair": "instruct", "pilot": False,
                             "code_sha256": "0" * 64}) + "\n")
    card = score223.score(rows, tmp_path / "ok", expected_code_sha256="0" * 64)
    assert verdict(card, "223.1") == "held"


def _batch_sensitive(model):
    """Make a model's last-position margins depend on what ELSE is in its batch, the way a
    GPU's batch-shape-dependent reductions do (pilot try 2 on an L4, 2026-12-05)."""
    def hook(module, args, kwargs, output):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or not hasattr(output, "logits"):
            return output
        vocab = output.logits.shape[-1]
        ramp = torch.arange(vocab, device=output.logits.device, dtype=output.logits.dtype) / vocab
        output.logits = output.logits + 1e-3 * ids.float().mean() * ramp
        return output
    model.register_forward_hook(hook, with_kwargs=True)
    return model


def test_do_nothing_check_scores_the_parents_own_batches(tmp_path, monkeypatch):
    """The do-nothing check must compare a graft and its parent on identical batches. With a
    model whose outputs depend on the batch's other rows, a check scored on main-only batches
    (the 6110a367 behaviour) differs from the anchor parent, scored on main+anchor batches,
    and fails; scored on the parent's own prefills it matches exactly."""
    real_load_model, real_load_fresh = run223.load_model, run223.load_fresh
    monkeypatch.setattr(run223, "load_model", lambda snap: _batch_sensitive(real_load_model(snap)))
    monkeypatch.setattr(run223, "load_fresh", lambda cfg: _batch_sensitive(real_load_fresh(cfg)))
    tok_dir = real_tokenizer_dir()
    base = _tiny_snapshot(tmp_path, PINS["olmo2-1b-base"]["revision"], 41)
    post = _tiny_snapshot(tmp_path, PINS["olmo2-1b-instruct"]["revision"], 42,
                          tokenizer_from=tok_dir)
    wiki = _wikitext_fixture(tmp_path)
    out = tmp_path / "out"
    try:
        rc = run223.main(["--pair", "instruct", "--base", str(base), "--post", str(post),
                          "--items", str(REPO / "part222" / "items.json"),
                          "--wikitext", str(wiki), "--out", str(out), "--device", "cpu",
                          "--pilot", "--batch", "8"])
    except SystemExit as exc:
        assert "STOP RULE" in str(exc), str(exc)
        rc = 0
    assert rc == 0
    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    done = [r for r in rows if r.get("kind") == "PAIR-DONE"][0]
    for spec in ("FWD-0", "REV-0", "FWD-16"):
        assert done["do_nothing"][spec]["passed"] is True
        assert done["do_nothing"][spec]["max_abs_delta"] == 0.0, (spec, done["do_nothing"][spec])


# ------------------------------------------------- Amendment 2: the pair-symmetric envelope
# Fixture: the 32 MODEL-INTEGRITY records (and the model map) from the r3d pilot,
# notes/reports/part223-pilot-2026-12-05/out-r3d/rows.jsonl in the Journal, trimmed to the
# fields the rule reads.

R3D = Path(__file__).resolve().parent / "fixtures" / "r3d-integrity.jsonl"


def _r3d_pair():
    rows = [json.loads(l) for l in R3D.read_text().splitlines() if l.strip()]
    info = next(r for r in rows if r["kind"] == "PAIR-INFO")
    recs = [r for r in rows if r["kind"] == "MODEL-INTEGRITY"]
    return score223.Pair("instruct", info, [], recs, True), recs


def _old_single_parent_flags(pair, model):
    """The registered rule before Amendment 2: every lower bar against the one reference."""
    rec = pair.records[model]
    ref = pair.records[pair.entry(model)["reference"]]
    broken = any(
        ref["mass"][f]["median"] > 0
        and rec["mass"][f]["median"] < 0.1 * ref["mass"][f]["median"]
        for f in score223.FRAMES)
    impaired = rec["m0_mean"] < 0.5 * ref["m0_mean"]
    return broken or impaired


def test_amendment2_r3d_old_rule_flags_rev12_and_rev16_new_rule_passes_all_30():
    pair, _ = _r3d_pair()
    models = [m for m in pair.records if m not in ("B", "P")]
    assert len(models) == 30
    old = {m for m in models if _old_single_parent_flags(pair, m)}
    assert old == {"REV-12", "REV-16"}
    for m in models:
        fl = pair.flags(m)
        assert fl["known"] and not fl["broken"] and not fl["impaired"], (m, fl["reason"])
        assert fl["readable"], (m, fl["reason"])


def test_amendment2_noise_keeps_p_as_its_only_reference():
    pair, _ = _r3d_pair()
    m0_b = pair.records["B"]["m0_mean"]
    m0_p = pair.records["P"]["m0_mean"]
    between = 0.5 * (0.5 * m0_b + 0.5 * m0_p)  # above B's floor, below P's
    assert 0.5 * m0_b < between < 0.5 * m0_p
    noise = "NOISE-REV-4-s1"
    pair.records[noise] = dict(pair.records[noise], m0_mean=between)
    fl = pair.flags(noise)
    assert fl["envelope"] == ["P"]
    assert fl["impaired"] is True
    # The same m0 on a graft passes: the loosening Amendment 2 accepts and states.
    pair.records["REV-4"] = dict(pair.records["REV-4"], m0_mean=between)
    fl = pair.flags("REV-4")
    assert fl["envelope"] == ["B", "P"]
    assert fl["impaired"] is False


def test_amendment2_graft_collapse_in_a_claim_frame_still_breaks():
    pair, _ = _r3d_pair()
    rec = pair.records["REV-12"]
    mass = {f: dict(v) for f, v in rec["mass"].items()}
    floor = 0.1 * min(pair.records["B"]["mass"]["A"]["median"],
                      pair.records["P"]["mass"]["A"]["median"])
    mass["A"]["median"] = 0.9 * floor
    pair.records["REV-12"] = dict(rec, mass=mass)
    fl = pair.flags("REV-12")
    assert fl["broken"] is True and fl["broken_frames"][0]["frame"] == "A"
    # Weaver: the new rule must still refuse a damaged chimera the old rule refused too.
    assert _old_single_parent_flags(pair, "REV-12") is True


def test_amendment2_still_refuses_a_damaged_graft_on_m0_and_nll():
    """A constructed damaged chimera fails under the amendment and under the old rule."""
    pair, _ = _r3d_pair()
    m0_floor = 0.5 * min(pair.records["B"]["m0_mean"], pair.records["P"]["m0_mean"])
    for name in ("REV-4", "FWD-4"):
        pair.records[name] = dict(pair.records[name], m0_mean=0.5 * m0_floor)
        fl = pair.flags(name)
        assert fl["impaired"] is True and fl["readable"] is False, name
        assert _old_single_parent_flags(pair, name) is True, name
    ceiling = max(pair.records["B"]["nll"], pair.records["P"]["nll"]) + 0.5
    pair.records["REV-8"] = dict(pair.records["REV-8"], nll=ceiling + 0.01)
    fl = pair.flags("REV-8")
    assert fl["impaired"] is True and fl["readable"] is False


def test_amendment2_envelope_m0_not_positive_is_not_readable():
    pair, _ = _r3d_pair()
    pair.records["B"] = dict(pair.records["B"], m0_mean=-0.1)
    fl = pair.flags("REV-4")
    assert fl["readable"] is False
    assert "envelope m0" in fl["reason"]


def test_amendment2_missing_envelope_parent_fails_closed():
    pair, _ = _r3d_pair()
    del pair.records["B"]
    fl = pair.flags("REV-16")
    assert fl["readable"] is False


def test_amendment2_runner_and_scorer_agree_on_every_r3d_model():
    pair, recs = _r3d_pair()
    by = {r["model"]: r for r in recs}
    ceiling = max(by["B"]["nll"], by["P"]["nll"]) + 0.5
    for m in by:
        if m in ("B", "P"):
            continue
        env = ([("P", by["P"])] if pair.entry(m)["kind"] == "noise"
               else [("B", by["B"]), ("P", by["P"])])
        r = run223.integrity_flags(by[m], env, ceiling,
                                   ref_record=by[pair.entry(m)["reference"]])
        s = pair.flags(m)
        assert (r["broken"], r["impaired"], r["readable"]) == \
            (s["broken"], s["impaired"], s["readable"]), m
    # And the runner's pilot endpoints certify on r3d under the amendment.
    for m in ("FWD-16", "REV-16"):
        r = run223.pilot_endpoint_reading(
            run223.integrity_flags(by[m], [("B", by["B"]), ("P", by["P"])], ceiling,
                                   ref_record=by[pair.entry(m)["reference"]]))
        assert r["readable"] is True, (m, r.get("reason"))


def test_amendment2_report_prints_ratios_to_both_parents():
    pair, _ = _r3d_pair()
    vp = pair.flags("REV-16")["vs_parents"]
    assert set(vp) == {"B", "P"}
    assert abs(vp["B"]["m0_ratio"] - 1.958 / 2.083) < 0.01
    assert abs(vp["P"]["m0_ratio"] - 1.958 / 5.547) < 0.01


def test_amendment2_rendered_report_carries_the_both_parents_table(tmp_path):
    """Vesper #49: the table must reach the rendered scorecard, not only the flags."""
    rows = write_fixture(tmp_path / "fixture", pairs=("instruct",))
    card = score223.score(rows, tmp_path / "fixture")
    text = score223.render(card)
    assert "### Integrity against both parents (Amendment 2)" in text
    row = next(l for l in text.splitlines() if l.startswith("| REV-16 | B+P |"))
    assert row.count("|") == 16


def test_amendment2_envelope_parent_non_finite_mass_is_not_readable():
    """Vesper #49: every envelope parent goes through the shared finite validator."""
    pair, _ = _r3d_pair()
    b = pair.records["B"]
    mass = {f: dict(v) for f, v in b["mass"].items()}
    mass["NONE"]["median"] = float("nan")
    pair.records["B"] = dict(b, mass=mass)
    fl = pair.flags("REV-16")
    assert fl["readable"] is False
    assert "envelope parent B" in fl["reason"]
    # P alone backs a noise control, so B's NaN does not touch it.
    assert pair.flags("NOISE-REV-1-s1")["readable"] is True
