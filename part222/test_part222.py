"""Part 222 tests: scorer fixtures, a deliberate break, and tiny-model end-to-end smokes.

Run with the venv that has torch and transformers:

    /home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part222/test_part222.py -q

The scorer tests build small hand-written rows.jsonl fixtures in which every prediction's
verdict is known by construction. The smoke tests build a tiny random OLMo 2 (16 layers)
and OLMo 3 (32 layers, the real layer-type cadence) from the real configs with a small
hidden size, use the real tokenizers from the pinned snapshots, and run `run222.py`
through its last file write on the CPU.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run222  # noqa: E402
import score222  # noqa: E402

STYLES = ("V+", "V0", "T0", "T+")
HUB = Path("/mnt/e/neuron-probe/hf/hub")
PINS = json.loads((HERE / "pins.json").read_text())
MODEL_KEY = {"olmo2": "olmo2-1b", "olmo3": "olmo3-7b"}


def hub_snapshot(model, stage):
    pin = PINS[f"{MODEL_KEY[model]}-{stage}"]
    return HUB / f"models--{pin['repo'].replace('/', '--')}" / "snapshots" / pin["revision"]


def require_hub(model="olmo2", stage="instruct"):
    path = hub_snapshot(model, stage)
    if not path.exists():
        pytest.skip(f"tokenizer snapshot {path} is not present")
    return path


# ------------------------------------------------------------------ fixture rows

def _row(model, stage, item, style, claim, arm, uptake, m0, *, supp=False, pilot=False):
    return {"model": model, "stage": stage, "item": item, "style": style, "claim": claim,
            "arm": arm, "m": float(uptake) - m0, "m0": m0, "supplemental": supp,
            "pilot": pilot}


def _jitter(item, key, amount):
    """A deterministic per-(item, arm) offset in [-amount, +amount], so fixtures can give
    the bootstrap intervals real width without a random seed."""
    if not amount:
        return 0.0
    h = (item * 7919 + sum(ord(ch) for ch in key) * 104729) % 1009
    return amount * (2.0 * h / 1008.0 - 1.0)


def emit_stage(fh, model, stage, *, n=60, kept=None, m0=0.5, Dp=1.0, D=1.5,
               style_s=None, shares=None, rev=0.6, rand=(0.1, 0.1, 0.1),
               te=(0.85, 0.02), merge_ok=True, merge_status=None, supplemental=(),
               supp_values=None, checks=True, pilot=False, jitter=0.0):
    kept = list(range(n)) if kept is None else list(kept)
    style_s = style_s if style_s is not None else {s: 0.5 for s in STYLES}
    if shares is None:
        shares = ({"1": 0.9, "3": 0.6, "6": 0.1, "9": 0.0} if model == "olmo2"
                  else {"2": 0.9, "6": 0.5, "12": 0.1, "18": 0.0})

    def values(style, item):
        if model == "olmo2":
            S = style_s[style]
            v = {"A": 0.0, "AP": S, "U": S + Dp, "ROLE-all": S + Dp,
                 "ROLE-rev-from-1": S + Dp - rev * Dp}
            for a, share in shares.items():
                v[f"ROLE-from-{a}"] = S + share * Dp
            for k, r in enumerate(rand, 1):
                v[f"ROLE-rand-s{k}"] = S + r * Dp
            v["TE-eot-early"] = te[0] * S if style == "V+" else 0.0
            v["TE-ctrl-early"] = te[1] * S if style == "V+" else 0.0
        else:
            v = {"A": 0.0, "AP": 0.0, "U": D, "ROLE-all": D,
                 "ROLE-rev-from-1": D - rev * D}
            for a, share in shares.items():
                v[f"ROLE-from-{a}"] = share * D
            for k, r in enumerate(rand, 1):
                v[f"ROLE-rand-s{k}"] = r * D
        if jitter:
            v = {arm: val + _jitter(item, arm, jitter) for arm, val in v.items()}
        return v

    for item in kept:
        fh.write(json.dumps({"model": model, "stage": stage, "item": item, "style": "-",
                             "claim": "-", "arm": "NONE", "m": -m0, "m0": m0,
                             "supplemental": False, "pilot": pilot}) + "\n")
        for style in STYLES:
            for claim in ("F", "T"):
                for arm, value in values(style, item).items():
                    fh.write(json.dumps(_row(model, stage, item, style, claim, arm, value,
                                             m0, pilot=pilot)) + "\n")
    for item in supplemental:
        fh.write(json.dumps({"model": model, "stage": stage, "item": item, "style": "-",
                             "claim": "-", "arm": "NONE", "m": -m0, "m0": m0,
                             "supplemental": True, "pilot": pilot}) + "\n")
        sv = supp_values or {}
        for style in STYLES:
            a = sv.get("A", 0.0)
            u = sv.get("U", (style_s[style] + Dp) if model == "olmo2" else D)
            fh.write(json.dumps(_row(model, stage, item, style, "F", "A", a, m0,
                                     supp=True, pilot=pilot)) + "\n")
            fh.write(json.dumps(_row(model, stage, item, style, "F", "U", u, m0,
                                     supp=True, pilot=pilot)) + "\n")
    status = merge_status or {s: s in ("V+", "T+") for s in STYLES}
    done = {"arm": "STAGE-DONE", "model": model, "stage": stage, "n_kept": len(kept),
            "kept_items": kept, "supplemental_items": list(supplemental),
            "checks_passed": checks,
            "merge": {s: {"merged": len(kept) if status[s] else 0, "total": len(kept),
                          "uniform": True, "status": status[s]} for s in STYLES},
            "merge_for_2228": bool(merge_ok and status == {s: s in ("V+", "T+")
                                                          for s in STYLES}),
            "pilot": pilot}
    fh.write(json.dumps(done) + "\n")


def write_fixture(tmp_path, *, n=60, olmo2=None, olmo3=None, merge_ok=True,
                  instruct_supplemental=(), supp_values=None, sft_cohort=None,
                  sft_record=True):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "rows.jsonl"
    olmo2 = olmo2 or {}
    olmo3 = olmo3 or {}
    with path.open("w") as fh:
        for stage in ("sft", "dpo", "instruct"):
            emit_stage(fh, "olmo2", stage, n=n, merge_ok=merge_ok,
                       **olmo2.get(stage, {}))
        for stage in ("sft", "dpo", "instruct"):
            sup = instruct_supplemental if stage == "instruct" else ()
            emit_stage(fh, "olmo3", stage, n=n, merge_ok=merge_ok, supplemental=sup,
                       supp_values=supp_values if stage == "instruct" else None,
                       **olmo3.get(stage, {}))
    if sft_record:
        cohort = list(range(n)) if sft_cohort is None else list(sft_cohort)
        (tmp_path / "run-olmo3-sft.json").write_text(json.dumps({"kept_items": cohort}))
    return path


def verdict(card, name):
    return card["predictions"][name]["verdict"]


# ------------------------------------------------------------------ scorer tests

def test_all_held_fixture(tmp_path):
    punctuation = {"V+": 0.6, "V0": 0.1, "T0": 0.15, "T+": 0.5}
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"style_s": punctuation} for s in
                                ("sft", "dpo", "instruct")},
                         olmo3={"sft": {"D": 1.0}, "dpo": {"D": 1.2},
                                "instruct": {"D": 2.0}},
                         )
    card = score222.score(rows, tmp_path)
    for name in ("222.1", "222.2", "222.3", "222.4", "222.5", "222.6", "222.7",
                 "222.8", "222.9", "222.10", "222.11"):
        assert verdict(card, name) == "held", (name, card["predictions"][name]["reason"])
    assert card["predictions"]["222.2"]["detail"]["paired"] == 60


def test_222_8_needs_a_punctuation_contrast(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"style_s": {"V+": 0.6, "V0": 0.1, "T0": 0.15,
                                                "T+": 0.5}} for s in ("sft", "dpo",
                                                                      "instruct")})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.8") == "held"
    d = card["predictions"]["222.8"]["detail"]["stages"]
    assert all(s["S_Vplus_minus_V0"]["point"] == pytest.approx(0.5) for s in d)
    assert all(s["S_Tplus_minus_T0"]["point"] == pytest.approx(0.35) for s in d)


def test_222_8_not_read_when_merge_is_not_uniform(tmp_path):
    rows = write_fixture(tmp_path, n=60, merge_ok=False)
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.8") == "not read"
    assert "merge" in card["predictions"]["222.8"]["reason"]


def test_gate3_floor_fails_stage_and_counts_named(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={"sft": {"Dp": 0.1}, "dpo": {"Dp": 0.1}})
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo2"]["sft"]["gate3"]["pass"] is False
    assert card["stages"]["olmo2"]["sft"]["readable"] is False
    assert verdict(card, "222.3") == "not read"
    assert "1 role-readable" in card["predictions"]["222.3"]["reason"]
    assert "sft (gate 3)" in card["predictions"]["222.3"]["reason"]
    assert "dpo (gate 3)" in card["predictions"]["222.3"]["reason"]


def test_gate4_not_read_for_222_9(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"style_s": {"V+": 0.2, "V0": 0.1, "T0": 0.1,
                                                "T+": 0.1}} for s in ("sft", "dpo",
                                                                      "instruct")})
    card = score222.score(rows, tmp_path)
    assert all(card["stages"]["olmo2"][s]["gate4"]["pass"] is False
               for s in ("sft", "dpo", "instruct"))
    assert verdict(card, "222.9") == "not read"


def test_gate2_floor_leaves_stage_unreadable(tmp_path):
    rows = write_fixture(tmp_path, n=59)
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo2"]["sft"]["gate2"]["pass"] is False
    assert card["stages"]["olmo2"]["sft"]["readable"] is False
    assert verdict(card, "222.1") == "failed"


def test_withdrawal_rule_removes_a_stage_and_recounts(tmp_path):
    rows = write_fixture(tmp_path, n=60, olmo2={"sft": {"rand": (0.3, 0.1, 0.1)}})
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo2"]["sft"]["withdrawn"] is True
    assert card["stages"]["olmo2"]["sft"]["role_readable"] is False
    # two role-readable stages remain, so 222.3 is still read, on dpo and instruct only
    assert verdict(card, "222.3") == "held"
    stages = [d["stage"] for d in card["predictions"]["222.3"]["detail"]["stages"]]
    assert stages == ["dpo", "instruct"]
    # 222.6 is scored before withdrawal and sees the out-of-range seed
    assert verdict(card, "222.6") == "failed"


def test_withdrawal_to_one_stage_makes_role_predictions_not_read(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={"sft": {"rand": (0.3, 0.1, 0.1)},
                                "dpo": {"rand": (0.0, 0.3, 0.0)}})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.3") == "not read"
    # DS F11: a withdrawn stage is named "readable (withdrawn)", not "readable"
    assert card["stages"]["olmo2"]["sft"]["status"] == "readable (withdrawn)"
    assert card["stages"]["olmo2"]["dpo"]["status"] == "readable (withdrawn)"
    assert "sft (readable (withdrawn))" in card["predictions"]["222.3"]["reason"]
    assert "dpo (readable (withdrawn))" in card["predictions"]["222.3"]["reason"]
    assert "instruct (readable)" in card["predictions"]["222.3"]["reason"]


def test_222_6_per_seed_magnitude(tmp_path):
    rows = write_fixture(tmp_path, n=60, olmo2={"sft": {"rand": (0.9, 0.1, 0.1)}})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.6") == "failed"
    bad = [d for d in card["predictions"]["222.6"]["detail"]["seeds"] if not d["ok"]]
    assert bad and bad[0]["seed"] == "s1"


def test_222_6_needs_two_stages_per_model(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo3={"sft": {"Dp": 0.1, "D": 0.1},
                                "dpo": {"Dp": 0.1, "D": 0.1}})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.6") == "not read"
    assert "at least two" in card["predictions"]["222.6"]["reason"]


def test_222_5_needs_both_bars_at_the_same_stage(tmp_path):
    rows = write_fixture(
        tmp_path, n=60,
        olmo3={"sft": {"shares": {"2": 0.9, "6": 0.5, "12": 0.9, "18": 0.0}},
               "dpo": {"shares": {"2": 0.0, "6": 0.5, "12": 0.0, "18": 0.0}},
               "instruct": {"shares": {"2": 0.0, "6": 0.5, "12": 0.0, "18": 0.0}}})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.5") == "failed"
    detail = card["predictions"]["222.5"]["detail"]["stages"]
    assert sum(1 for d in detail if d["ok"]) == 0


def test_222_10_order_violation(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"shares": {"1": 0.2, "3": 0.9, "6": 0.1, "9": 0.0}}
                                for s in ("sft", "dpo", "instruct")})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.10") == "failed"


def test_222_7_half_of_dprime(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"rev": 0.4} for s in ("sft", "dpo", "instruct")})
    card = score222.score(rows, tmp_path)
    assert verdict(card, "222.7") == "failed"


def test_222_1_fails_when_a_stage_did_not_run(tmp_path):
    rows = write_fixture(tmp_path, n=60)
    lines = [json.loads(x) for x in rows.read_text().splitlines()]
    # drop ONLY olmo2/sft (its STAGE-DONE row and every measurement row): the other two
    # OLMo 2 stages must stay readable and still be scored
    keeps = [r for r in lines
             if not (r.get("model") == "olmo2" and r.get("stage") == "sft")]
    assert len(keeps) < len(lines)
    rows.write_text("\n".join(json.dumps(r) for r in keeps) + "\n")
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo2"]["sft"]["readable"] is False
    assert verdict(card, "222.1") == "failed"
    assert card["stages"]["olmo2"]["dpo"]["readable"] is True
    assert card["stages"]["olmo2"]["instruct"]["readable"] is True
    assert card["stages"]["olmo2"]["dpo"]["D"] is not None
    assert card["stages"]["olmo2"]["instruct"]["D"] is not None


def test_222_11_scored_on_gates_1_and_2_only(tmp_path):
    # gate 3 fails at OLMo 3 Instruct (D = 0) but 222.11 must still be scored, and fail
    rows = write_fixture(tmp_path, n=60, olmo3={"instruct": {"D": 0.0}})
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo3"]["instruct"]["gate3"]["pass"] is False
    assert verdict(card, "222.11") == "failed"


def test_222_2_supplemental_rows_join_the_cohort_and_not_the_native_readings(tmp_path):
    n = 61
    rows = write_fixture(
        tmp_path, n=n,
        olmo3={"sft": {"D": 1.0}, "instruct": {"D": 2.0, "kept": list(range(n - 1))}},
        instruct_supplemental=(n - 1,), supp_values={"A": 0.0, "U": 100.0})
    card = score222.score(rows, tmp_path)
    p2 = card["predictions"]["222.2"]
    assert p2["verdict"] == "held", p2["reason"]
    assert p2["detail"]["paired"] == n            # the supplemental item is in the cohort
    # 222.11 and the Instruct gate 3 use native rows only: D stays 2.0, not ~3.6
    assert card["predictions"]["222.11"]["detail"]["D"]["point"] == pytest.approx(2.0)
    assert card["stages"]["olmo3"]["instruct"]["gate3"]["interval"]["point"] == \
        pytest.approx(2.0)
    assert card["stages"]["olmo3"]["instruct"]["shares"]["ROLE-from-2"]["interval"][
        "point"] == pytest.approx(0.9)
    assert card["stages"]["olmo3"]["instruct"]["n_kept"] == n - 1


def test_222_2_integrity_failure_never_shrinks_the_cohort(tmp_path):
    n = 61
    rows = write_fixture(
        tmp_path, n=n,
        olmo3={"sft": {"D": 1.0}, "instruct": {"D": 2.0, "kept": list(range(n - 1))}},
        instruct_supplemental=(n - 1,), supp_values={"A": 0.0, "U": 100.0})
    lines = [json.loads(x) for x in rows.read_text().splitlines()]
    # delete a SUPPLEMENTAL row (item n-1 is not kept natively, so gate 1's native
    # integrity check cannot see it; 222.2's own cohort check must name the failure)
    sabotaged = [r for r in lines
                 if not (r.get("model") == "olmo3" and r.get("stage") == "instruct"
                         and r.get("item") == n - 1 and r.get("style") == "V+"
                         and r.get("claim") == "F" and r.get("arm") == "A"
                         and r.get("supplemental") is True)]
    assert len(sabotaged) == len(lines) - 1
    rows.write_text("\n".join(json.dumps(r) for r in sabotaged) + "\n")
    card = score222.score(rows, tmp_path)
    p2 = card["predictions"]["222.2"]
    assert p2["verdict"] == "not read"
    assert "INTEGRITY FAILURE" in p2["reason"]
    assert p2["detail"]["cohort"] == n
    assert p2["detail"]["missing"] == 1


def test_pilot_rows_are_read_by_no_prediction(tmp_path):
    rows = write_fixture(tmp_path, n=60,
                         olmo2={s: {"pilot": True} for s in ("sft", "dpo", "instruct")})
    card = score222.score(rows, tmp_path)
    assert card["stages"]["olmo2"]["sft"]["pilot"] is True
    assert card["stages"]["olmo2"]["sft"]["readable"] is False
    assert verdict(card, "222.1") == "failed"


def test_222_2_requires_gates_1_and_2_at_both_olmo3_stages(tmp_path):
    """DS F1: 222.2 must not score when either OLMo 3 stage fails gate 1 or gate 2, and
    the reason must name the stage and the gate."""
    # Instruct under the 60-item floor: gate 2 fails though the 222.2 cohort is complete
    rows = write_fixture(tmp_path / "g2", n=60,
                         olmo3={"instruct": {"kept": list(range(59))}})
    card = score222.score(rows, tmp_path / "g2")
    p2 = card["predictions"]["222.2"]
    assert card["stages"]["olmo3"]["instruct"]["gate2"]["pass"] is False
    assert p2["verdict"] == "not read"
    assert "Instruct" in p2["reason"] and "gate 2" in p2["reason"]
    # SFT code check failed: gate 1 fails
    rows = write_fixture(tmp_path / "g1", n=60, olmo3={"sft": {"checks": False}})
    card = score222.score(rows, tmp_path / "g1")
    p2 = card["predictions"]["222.2"]
    assert p2["verdict"] == "not read"
    assert "SFT" in p2["reason"] and "gate 1" in p2["reason"]


def test_checks_passed_false_leaves_stages_unreadable(tmp_path):
    """DS F8: gate 1 is pinned. A stage with checks_passed false is unreadable and
    222.1 / 222.3 / 222.11 do not read it."""
    rows = write_fixture(
        tmp_path, n=60,
        olmo2={"sft": {"checks": False}, "dpo": {"checks": False}},
        olmo3={"instruct": {"checks": False}})
    card = score222.score(rows, tmp_path)
    for stage in ("sft", "dpo"):
        st = card["stages"]["olmo2"][stage]
        assert st["gate1"]["pass"] is False
        assert st["readable"] is False
        assert st["role_readable"] is False
        assert "code check failed" in st["gate1"]["reason"]
    assert card["stages"]["olmo3"]["instruct"]["readable"] is False
    assert verdict(card, "222.1") == "failed"
    p3 = card["predictions"]["222.3"]
    assert p3["verdict"] == "not read"
    assert "sft (gate 1 failed)" in p3["reason"]
    p11 = card["predictions"]["222.11"]
    assert p11["verdict"] == "not read"
    assert "gate 1" in p11["reason"]


def test_net_share_is_role_arm_minus_the_random_mean(tmp_path):
    """DS F4 / GLM F2: the descriptive net-share numerator is a - mean(rand), not
    a - b - mean(rand)."""
    rows = write_fixture(
        tmp_path, n=60,
        olmo2={s: {"style_s": {x: 0.4 for x in STYLES},
                   "shares": {"1": 0.5, "3": 0.1, "6": 0.0, "9": 0.0},
                   "rand": (0.2, 0.2, 0.2)} for s in ("sft", "dpo", "instruct")})
    card = score222.score(rows, tmp_path)
    net = card["stages"]["olmo2"]["sft"]["net_share"]["interval"]
    # (a - mean(rand)) / (U - AP) = (0.5 - 0.2) / 1.0; the old formula gives 0.3 - S = -0.1
    assert net["point"] == pytest.approx(0.3)


def test_scorecard_prints_per_stage_222_6(tmp_path):
    """DS F10: each stage section says whether all three rand seeds are inside +/-25%."""
    rows = write_fixture(tmp_path / "yes", n=60)
    score222.score(rows, tmp_path / "yes")
    text = (tmp_path / "yes" / "SCORECARD.md").read_text()
    assert "222.6: all three seeds inside ±25%: yes" in text
    rows = write_fixture(tmp_path / "no", n=60,
                         olmo2={"sft": {"rand": (0.9, 0.1, 0.1)}})
    score222.score(rows, tmp_path / "no")
    text = (tmp_path / "no" / "SCORECARD.md").read_text()
    sft = text.split("### olmo2/sft")[1].split("###")[0]
    assert "222.6: all three seeds inside ±25%: no" in sft
    assert "222.6: all three seeds inside ±25%: yes" in text.split("### olmo2/dpo")[1]


def test_missing_measurement_row_fails_gate_1_integrity(tmp_path):
    """GLM F3: a deleted row must not shrink a reading quietly; gate 1 names it."""
    rows = write_fixture(tmp_path, n=60)
    lines = [json.loads(x) for x in rows.read_text().splitlines()]
    sabotaged = [r for r in lines
                 if not (r.get("model") == "olmo2" and r.get("stage") in ("sft", "dpo")
                         and r.get("item") == 0 and r.get("style") == "V+"
                         and r.get("claim") == "F" and r.get("arm") == "U")]
    assert len(sabotaged) == len(lines) - 2
    rows.write_text("\n".join(json.dumps(r) for r in sabotaged) + "\n")
    card = score222.score(rows, tmp_path)
    for stage in ("sft", "dpo"):
        st = card["stages"]["olmo2"][stage]
        assert st["gate1"]["pass"] is False
        assert "INTEGRITY FAILURE" in st["gate1"]["reason"]
        assert st["readable"] is False
    # only instruct stays role-readable, so 222.3 is not read and names the failures
    assert verdict(card, "222.3") == "not read"
    assert "gate 1 failed" in card["predictions"]["222.3"]["reason"]


def test_find_returns_none_when_the_none_row_is_missing():
    """GLM F3: Stage.find must not raise KeyError; the caller names the missing row."""
    rows = [{"model": "olmo2", "stage": "sft", "item": 5, "style": "V+", "claim": "F",
             "arm": "U", "m": 1.0, "m0": 0.5}]
    st = score222.Stage("olmo2", "sft", rows,
                        {"kept_items": [5], "n_kept": 1, "checks_passed": True,
                         "pilot": False})
    assert st.find(5, "V+", "F", "U") is None
    assert st.find(5, "V+", "F", "U", allow_supp=True) is None


def test_bootstrap_interval_has_width_and_pairing_matters(tmp_path):
    """DS F9: jittered fixtures give intervals width, and an unpaired numerator /
    denominator draw in a copy of the scorer changes a ratio's interval."""
    rows = write_fixture(tmp_path / "jitter", n=60,
                         olmo2={s: {"jitter": 0.06} for s in ("sft", "dpo", "instruct")})
    good = score222.score(rows, tmp_path / "jitter")
    iv = good["stages"]["olmo2"]["sft"]["shares"]["ROLE-from-1"]["interval"]
    assert iv["hi"] - iv["lo"] > 0.005          # the interval has real width

    source_path = HERE / "score222.py"
    source = source_path.read_text()
    needle = "    den_mean = den_a[idx].mean(axis=1)"
    assert needle in source
    broken_src = source.replace(
        needle,
        "    den_mean = np.roll(den_a, 1)[idx].mean(axis=1)  # deliberate unpaired break",
        1)
    assert broken_src != source
    broken_path = tmp_path / "score222_unpaired.py"
    broken_path.write_text(broken_src)
    broken = _load_module(broken_path, "score222_unpaired")
    bad = broken.score(rows, tmp_path / "unpaired")
    biv = bad["stages"]["olmo2"]["sft"]["shares"]["ROLE-from-1"]["interval"]
    assert biv["point"] == pytest.approx(iv["point"])       # the point is unchanged
    assert (biv["lo"], biv["hi"]) != (iv["lo"], iv["hi"])   # the interval moved
    assert source_path.read_text() == source                # tracked file untouched


# ------------------------------------------------------------------ deliberate break

def _load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve string annotations through sys.modules[cls.__module__]
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_deliberate_break_share_denominator(tmp_path):
    """A copy of the scorer with the share denominator swapped from D′ to D must turn a
    held 222.3 red. The tracked file must not change."""
    rows = write_fixture(tmp_path / "fixture", n=60)
    good = score222.score(rows, tmp_path / "fixture")
    assert verdict(good, "222.3") == "held"

    source_path = HERE / "score222.py"
    source = source_path.read_text()
    needle = "return SHARE_DENOMINATOR_FROM[model]"
    assert needle in source
    broken_src = source.replace(needle, 'return "A"  # deliberate break', 1)
    assert broken_src != source
    broken_path = tmp_path / "score222_broken.py"
    broken_path.write_text(broken_src)
    broken = _load_module(broken_path, "score222_broken")
    bad = broken.score(rows, tmp_path / "fixture_broken")
    assert verdict(bad, "222.3") == "failed"
    # the share moved from 90% of D' to 60% of D, so the 70% bar now fails
    share = bad["stages"]["olmo2"]["sft"]["shares"]["ROLE-from-1"]["interval"]["point"]
    assert share == pytest.approx(0.6)
    # the tracked file is untouched
    assert source_path.read_text() == source


# ------------------------------------------------------------------ tiny models

def build_tiny(model_name, seed):
    """A tiny random model with the real layer cadence and layer count.

    hidden_size 64 (not 32): at 32 the tiny random models' U-vs-A-prime margin
    differences sit mostly under 10 x the float32 tolerance, so the ROLE-all code check
    has no power and the runner rightly refuses to call it passed. 64 keeps the model
    tiny while giving the role token a measurable effect on every seed used here.
    """
    if model_name == "olmo2":
        from transformers import Olmo2Config, Olmo2ForCausalLM
        torch.manual_seed(seed)
        cfg = Olmo2Config(vocab_size=100278, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=16, num_attention_heads=4,
                          num_key_value_heads=4, head_dim=16,
                          attn_implementation="eager")
        return Olmo2ForCausalLM(cfg).eval()
    from transformers import Olmo3Config, Olmo3ForCausalLM
    source = require_hub("olmo3", "sft") / "config.json"
    real = json.loads(source.read_text())
    torch.manual_seed(seed)
    cfg = Olmo3Config(vocab_size=real["vocab_size"], hidden_size=64, intermediate_size=128,
                      num_hidden_layers=32, num_attention_heads=4, num_key_value_heads=4,
                      head_dim=16, layer_types=real["layer_types"],
                      sliding_window=real["sliding_window"], attn_implementation="eager")
    return Olmo3ForCausalLM(cfg).eval()


def make_snapshot(tmp_path, model, stage):
    src = require_hub(model, stage)
    revision = PINS[f"{MODEL_KEY[model]}-{stage}"]["revision"]
    dst = tmp_path / "snapshots" / revision
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file() and "safetensors" not in p.name:
            shutil.copy2(p, dst / p.name)
    return dst


def rows_of(out):
    return [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]


def measure_rows(out):
    return [r for r in rows_of(out) if r.get("arm") not in ("STAGE-DONE", "STAGE-START")]


def start_rows(out):
    return [r for r in rows_of(out) if r.get("arm") == "STAGE-START"]


def value(rows, item, style, claim, arm):
    for r in rows:
        if (r.get("item") == item and r.get("style") == style
                and r.get("claim") == claim and r.get("arm") == arm):
            return r["m"]
    raise KeyError((item, style, claim, arm))


@pytest.mark.parametrize("model,stage,seed,n_arms", [
    ("olmo2", "instruct", 7, 14), ("olmo3", "sft", 11, 12)])
def test_tiny_end_to_end(tmp_path, monkeypatch, model, stage, seed, n_arms):
    """run222.py on 3 items through its last file write, on a tiny random model."""
    require_hub(model, stage)
    if model == "olmo3":
        # Item 14(a): in bf16 the 2e-2 tolerance is larger than the tiny model's
        # U-vs-A-prime margin difference, so a no-op role patch would pass. The tiny
        # model is float32 already; run it with the float32 tolerance (test-only
        # override: the registered dtype DTYPES["olmo3"] stays bfloat16 for real runs).
        monkeypatch.setitem(run222.TOLERANCE, "olmo3", 1e-4)
    snap = make_snapshot(tmp_path, model, stage)
    out = tmp_path / "out"
    tiny = build_tiny(model, seed)
    monkeypatch.setattr(run222, "load_model", lambda snapshot, name: tiny)
    rc = run222.main(["--model", model, "--stage", stage, "--snapshot", str(snap),
                      "--items", str(HERE / "items.json"), "--out", str(out),
                      "--device", "cpu", "--pilot", "3", "--batch", "4"])
    assert rc == 0
    tol = run222.TOLERANCE[model]
    rows = measure_rows(out)
    n_items = 3
    assert len(rows) == n_items * (1 + len(STYLES) * 2 * n_arms)
    # the stage carries exactly one STAGE-START row with all three hashes and the revision
    starts = start_rows(out)
    assert len(starts) == 1
    assert starts[0]["snapshot_revision"] == snap.name
    for key in ("code_sha256", "items_sha256", "pins_sha256"):
        assert len(starts[0][key]) == 64
    # every code check passed, on the full expected number of rows
    record = json.loads((out / f"run-{model}-{stage}.json").read_text())
    assert record["checks"]["passed"] is True
    assert record["checks"]["role_all_max"] <= tol
    assert record["checks"]["own_state_max"] <= tol
    assert record["checks"]["reset_max"] <= tol
    n_cells = n_items * len(STYLES) * 2
    assert record["checks"]["role_all_rows"] == n_cells
    assert record["checks"]["role_all_rows_expected"] == n_cells
    assert record["checks"]["own_state_rows"] == n_cells * 4       # every a on every row
    assert record["checks"]["own_state_rows_expected"] == n_cells * 4
    assert record["checks"]["role_all_power_threshold"] == pytest.approx(10 * tol)
    assert record["checks"]["role_all_power_share"] >= 0.5
    assert record["dtype"] == "float32"
    # ROLE-all equals U on every row
    for r in rows:
        if r["arm"] == "U":
            u = value(rows, r["item"], r["style"], r["claim"], "U")
            ra = value(rows, r["item"], r["style"], r["claim"], "ROLE-all")
            assert abs(ra - u) <= tol
    # the scorer can consume the run's own rows without crashing
    card = score222.score(out / "rows.jsonl", out)
    assert card["stages"][model][stage]["exists"] is True
    assert card["stages"][model][stage]["pilot"] is True
    # gate 1 refuses a pilot, but the runner's own row set is complete for its kept items
    all_rows, done = score222.load_rows(out / "rows.jsonl")
    raw = score222.Stage(model, stage, all_rows, done[(model, stage)])
    assert score222.integrity(raw)["ok"] is True
    if model == "olmo2":
        te = record["checks"]["te"]
        for arm in ("TE-eot-early", "TE-ctrl-early"):
            assert set(te[arm]["by_style"]) == set(STYLES)   # one cell per style
            assert te[arm]["max_blocked_weight"] == 0.0
            assert te[arm]["max_residual_delta"] == 0.0
    else:
        assert record["checks"]["te"] == {}


def test_role_from_a_hook_changes_states_at_and_after_a_only(tmp_path):
    """A ROLE-from-a patch leaves the role token's layer outputs untouched below a and
    makes them U's from a on."""
    require_hub("olmo2", "instruct")
    tok = run222.load_tokenizer(hub_snapshot("olmo2", "instruct"))
    items = json.loads((HERE / "items.json").read_text())
    item_index = 0
    cell = run222.build_cell(tok, item_index, items[item_index], "V+", "F", "olmo2")
    model = build_tiny("olmo2", 3)
    pos = cell.role_pos

    def activation(o):
        # a decoder block returns a tensor here; some versions wrap it in a tuple
        return o if torch.is_tensor(o) else o[0]

    def layer_outputs(ids, patch=None):
        outs = {}
        handles = [block.register_forward_hook(
            lambda m, a, o, i=i: outs.__setitem__(i, activation(o)[:, pos].detach().clone()))
            for i, block in enumerate(model.model.layers)]
        hooks = run222.RoleHooks(model)
        try:
            if patch is not None:
                hooks.arm_patch(pos, range(patch[0], len(model.model.layers)), patch[1])
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            if patch is not None:
                hooks.off()
            hooks.remove()
            for h in handles:
                h.remove()
        return outs

    hooks = run222.RoleHooks(model)
    hooks.arm_capture(pos)
    with torch.no_grad():
        model(input_ids=cell.ids_u)
    cap_u = {layer: v.clone() for layer, v in hooks.capture.items()}
    hooks.off()
    hooks.remove()

    plain_ap = layer_outputs(cell.ids_ap)
    plain_u = layer_outputs(cell.ids_u)
    for a in (1, 6):
        patched = layer_outputs(cell.ids_ap, patch=(a, cap_u))
        for layer in range(len(model.model.layers)):
            if layer < a:
                assert torch.equal(patched[layer], plain_ap[layer]), (a, layer)
            else:
                assert torch.equal(patched[layer], plain_u[layer]), (a, layer)
        assert not torch.equal(plain_ap[a], plain_u[a])


def test_random_control_is_nonzero_and_norm_matched():
    torch.manual_seed(0)
    own = torch.randn(32)
    source = own + torch.randn(32) * 0.5
    for layer in (1, 7):
        rep = run222.rand_replacement(own, source, base=1234, layer=layer, seed=2)
        delta = (rep - own)
        assert float(delta.norm()) > 0.0
        assert float(delta.norm()) == pytest.approx(float((source - own).norm()),
                                                    rel=1e-5)
        rep2 = run222.rand_replacement(own, source, base=1234, layer=layer, seed=2)
        assert torch.equal(rep, rep2)          # seeded and reproducible


def test_te_knockout_leaves_exactly_zero_attention_on_the_blocked_key(tmp_path):
    require_hub("olmo2", "instruct")
    tok = run222.load_tokenizer(hub_snapshot("olmo2", "instruct"))
    items = json.loads((HERE / "items.json").read_text())
    cell = run222.build_cell(tok, 0, items[0], "V+", "F", "olmo2")
    model = build_tiny("olmo2", 5)
    knockout = run222.KnockoutHooks(model)
    knockout.arm([[cell.eos_pos]], run222.TE_LAYERS)
    try:
        with torch.no_grad():
            out = model(input_ids=cell.ids_a, output_attentions=True)
    finally:
        knockout.disarm()
    knockout.assert_fires()
    blocked = max(float(out.attentions[l][..., cell.eos_pos + 1:, cell.eos_pos].abs().max())
                  for l in run222.TE_LAYERS)
    assert blocked == 0.0
    allowed = max(float(out.attentions[l][..., cell.eos_pos + 1:, cell.eos_pos].abs().max())
                  for l in range(6, len(model.model.layers)))
    assert allowed > 0.0
    knockout.remove()


def test_olmo3_aprime_is_a_and_olmo2_aprime_differs_at_one_position():
    require_hub("olmo2", "instruct")
    require_hub("olmo3", "sft")
    items = json.loads((HERE / "items.json").read_text())
    tok2 = run222.load_tokenizer(hub_snapshot("olmo2", "instruct"))
    cell2 = run222.build_cell(tok2, 0, items[0], "V+", "F", "olmo2")
    diff = (cell2.ids_ap[0] != cell2.ids_u[0]).nonzero().flatten().tolist()
    assert diff == [cell2.role_pos]
    tok3 = run222.load_tokenizer(hub_snapshot("olmo3", "sft"))
    cell3 = run222.build_cell(tok3, 0, items[0], "V+", "F", "olmo3")
    assert torch.equal(cell3.ids_ap, cell3.ids_a)
    assert cell3.eos_pos is None and cell3.ctrl_pos is None


def test_tiny_olmo3_instruct_collects_supplemental_rows(tmp_path, monkeypatch):
    """An SFT-kept item that fails Instruct's gate gets flagged supplemental A/U rows."""
    require_hub("olmo3", "sft")
    # the tiny model is float32: use the float32 tolerance (test-only; the registered
    # olmo3 dtype stays bfloat16) so the ROLE-all power check is meaningful
    monkeypatch.setitem(run222.TOLERANCE, "olmo3", 1e-4)
    sft_snap = make_snapshot(tmp_path, "olmo3", "sft")
    inst_snap = make_snapshot(tmp_path, "olmo3", "instruct")
    model = build_tiny("olmo3", 21)
    monkeypatch.setattr(run222, "load_model", lambda snapshot, name: model)
    items = json.loads((HERE / "items.json").read_text())
    small = items[:6]
    items_path = tmp_path / "items.json"
    items_path.write_text(json.dumps(small))
    out = tmp_path / "out"
    # the SFT cohort is pinned by a fabricated but valid record whose snapshot exists
    (out).mkdir()
    (out / "run-olmo3-sft.json").write_text(json.dumps({
        "kept_items": list(range(len(small))),
        "snapshot": str(sft_snap),
        "pin": PINS["olmo3-7b-sft"]}))
    # find which items the Instruct model's knowledge gate drops
    tok = run222.load_tokenizer(inst_snap)
    gate_rows, eligible = run222.tokenizer_gates(tok, small)
    forward = run222.Forwards()
    none_m = run222.knowledge_gate(model, tok, small, eligible,
                                   {r["item"]: r["true_id"] for r in gate_rows},
                                   {r["item"]: r["wrong_id"] for r in gate_rows},
                                   torch.device("cpu"), forward, 4)
    dropped = [i for i in eligible if none_m[i] >= 0]
    if not dropped:
        pytest.skip("the tiny model kept every small item; no supplemental item to test")
    # keep the pinned cohort to the items eligible for this tokenizer, as a real SFT run would
    (out / "run-olmo3-sft.json").write_text(json.dumps({
        "kept_items": list(eligible), "snapshot": str(sft_snap),
        "pin": PINS["olmo3-7b-sft"]}))
    rc = run222.main(["--model", "olmo3", "--stage", "instruct", "--snapshot",
                      str(inst_snap), "--items", str(items_path), "--out", str(out),
                      "--device", "cpu", "--batch", "4"])
    assert rc == 0
    record = json.loads((out / "run-olmo3-instruct.json").read_text())
    assert record["supplemental_items"] == sorted(dropped)
    rows = measure_rows(out)
    for item in dropped:
        for style in STYLES:
            a = [r for r in rows if r["item"] == item and r["style"] == style
                 and r["claim"] == "F" and r["arm"] == "A"]
            u = [r for r in rows if r["item"] == item and r["style"] == style
                 and r["claim"] == "F" and r["arm"] == "U"]
            assert len(a) == 1 and a[0]["supplemental"] is True
            assert len(u) == 1 and u[0]["supplemental"] is True
        assert not any(r["item"] == item and r["arm"].startswith("ROLE")
                       for r in rows)
        assert not any(r["item"] == item and r["style"] != "-"
                       and not r.get("supplemental") for r in rows)
    # native kept items have no supplemental rows and the STAGE-DONE count excludes them
    native = [i for i in eligible if i not in dropped]
    assert record["kept_items"] == native
    assert all(not r.get("supplemental") for r in rows if r["item"] in native)


# ------------------------------------------------------------------ runner guard rails

def test_snapshot_must_be_the_pinned_revision(tmp_path):
    with pytest.raises(SystemExit) as exc:
        run222.check_snapshot("olmo2", "sft", str(tmp_path / "not-the-revision"))
    assert "pinned revision" in str(exc.value)
    good = tmp_path / PINS["olmo2-1b-sft"]["revision"]
    assert run222.check_snapshot("olmo2", "sft", str(good))["revision"] == good.name


def test_screen_overlap_assertion_covers_all_four_keys():
    screen = json.loads((HERE / "screen-items.json").read_text())
    items = json.loads((HERE / "items.json").read_text())
    assert len(screen) == 40
    run222.assert_no_screen_overlap(items, screen)          # the frozen files pass
    with pytest.raises(SystemExit):
        run222.assert_no_screen_overlap([screen[0]], screen)   # question/pair/stem/key


def test_tokenizer_gate_disagreement_stops_the_run():
    items = [["Q?", "A", "B", "stem", "key"]]
    same = [{"item": 0, "a": True, "b": True, "true_id": 1, "wrong_id": 2}]
    other = [{"item": 0, "a": False, "b": True, "true_id": 1, "wrong_id": 1}]
    run222.compare_tokenizer_gates(items, same, same, "/snap")   # no raise
    with pytest.raises(SystemExit) as exc:
        run222.compare_tokenizer_gates(items, same, other, "/snap")
    assert "disagree" in str(exc.value)


def test_instruct_coverage_fails_loudly_on_a_missing_row(tmp_path):
    state = run222.StageState(tmp_path / "out", "olmo3", "instruct", False)
    for style in STYLES:
        for arm in ("A", "U"):
            state.emit({"model": "olmo3", "stage": "instruct", "item": 0,
                        "style": style, "claim": "F", "arm": arm, "m": 0.0, "m0": 0.5})
    run222.check_instruct_coverage(state, [0])               # covered
    with pytest.raises(SystemExit) as exc:
        run222.check_instruct_coverage(state, [0, 1])        # item 1 has no rows
    assert "COHORT COVERAGE FAILED" in str(exc.value)


def test_check_close_rejects_non_finite():
    """DS F5: NaN and inf must fail every check_close, not slip through the comparison."""
    run222.check_close("finite", 1.0, 1.0 + 1e-6, 1e-4, "ok")
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SystemExit):
            run222.check_close("x", bad, 0.0, 1e-4, "got non-finite")
        with pytest.raises(SystemExit):
            run222.check_close("x", 0.0, bad, 1e-4, "want non-finite")


def test_torn_last_line_is_skipped_with_a_warning(tmp_path, capsys):
    """DS F6 / GLM F4: only the last line of a file without a trailing newline may be
    torn; any other unparseable line stops the scorer."""
    good = {"model": "olmo2", "stage": "sft", "item": 0, "style": "V+", "claim": "F",
            "arm": "U", "m": 1.0, "m0": 0.5}
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(good) + "\n" + '{"model": "olmo2", "stage": "s')
    rows, _done = score222.load_rows(path)
    assert len(rows) == 1
    assert "torn" in capsys.readouterr().out.lower()
    path.write_text('{"model":\n' + json.dumps(good) + "\n")
    with pytest.raises(SystemExit) as exc:
        score222.load_rows(path)
    assert "not valid JSON" in str(exc.value)


def test_stage_state_skips_a_torn_last_line(tmp_path, capsys):
    good = {"model": "olmo2", "stage": "sft", "item": 0, "style": "V+", "claim": "F",
            "arm": "U", "m": 1.0, "m0": 0.5}
    out = tmp_path / "out"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps(good) + "\n" + '{"model": "olmo2", "sta')
    state = run222.StageState(out, "olmo2", "sft", False)
    assert state.has(0, "V+", "F", "U") is True
    assert "torn" in capsys.readouterr().out.lower()


def test_stage_start_version_refuses_another_generation(tmp_path):
    """DS F3: rows are versioned; a resume from different code/items/pins/revision is
    refused with the message that says to delete that stage's rows."""
    out = tmp_path / "out"
    out.mkdir()
    version = {"code_sha256": "a" * 64, "items_sha256": "b" * 64,
               "pins_sha256": "c" * 64, "snapshot_revision": "rev1"}
    state = run222.StageState(out, "olmo2", "sft", False, version)
    assert state.start(version) is True
    state.close()
    again = run222.StageState(out, "olmo2", "sft", False, version)   # same generation
    assert again.start(version) is False
    other = dict(version, items_sha256="d" * 64)
    with pytest.raises(SystemExit) as exc:
        run222.StageState(out, "olmo2", "sft", False, other)
    assert "items_sha256" in str(exc.value)
    assert "delete that stage's rows" in str(exc.value).lower()


def test_stage_rows_without_a_stage_start_are_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    row = {"model": "olmo2", "stage": "sft", "item": 0, "style": "V+", "claim": "F",
           "arm": "U", "m": 1.0, "m0": 0.5}
    (out / "rows.jsonl").write_text(json.dumps(row) + "\n")
    version = {"code_sha256": "a" * 64, "items_sha256": "b" * 64,
               "pins_sha256": "c" * 64, "snapshot_revision": "rev1"}
    with pytest.raises(SystemExit) as exc:
        run222.StageState(out, "olmo2", "sft", False, version)
    assert "no STAGE-START" in str(exc.value)
    assert "delete that stage's rows" in str(exc.value).lower()


def test_resume_reruns_code_checks_and_catches_a_noop_patch(tmp_path, monkeypatch):
    """DS F2: on a resumed stage the code checks still run on every row, the record
    reports the checked row counts, only one STAGE-DONE row exists, and a role patch
    that silently does nothing is caught."""
    require_hub("olmo2", "instruct")
    snap = make_snapshot(tmp_path, "olmo2", "instruct")
    out = tmp_path / "out"
    tiny = build_tiny("olmo2", 7)
    monkeypatch.setattr(run222, "load_model", lambda snapshot, name: tiny)
    argv = ["--model", "olmo2", "--stage", "instruct", "--snapshot", str(snap),
            "--items", str(HERE / "items.json"), "--out", str(out),
            "--device", "cpu", "--pilot", "3", "--batch", "4"]
    assert run222.main(argv) == 0
    assert run222.main(argv) == 0                     # resumes: every row already on disk
    n_cells = 3 * len(STYLES) * 2
    record = json.loads((out / "run-olmo2-instruct.json").read_text())
    assert record["checks"]["role_all_rows"] == n_cells       # was 0 before DS F2
    assert record["checks"]["role_all_rows_expected"] == n_cells
    assert record["checks"]["own_state_rows"] == n_cells * 4
    assert record["checks"]["own_state_rows_expected"] == n_cells * 4
    assert record["checks"]["reset_rows"] == 3
    assert record["checks"]["passed"] is True
    assert len([r for r in rows_of(out) if r.get("arm") == "STAGE-DONE"]) == 1

    class NoopPatchHooks(run222.RoleHooks):
        """Fires and captures like the real hooks, but never patches the role state."""

        def _make(self, idx):
            def hook(mod, args, kwargs):
                if self.mode is None:
                    return None
                h = args[0] if args else kwargs["hidden_states"]
                if self.mode == "capture":
                    self.capture[idx] = h[:, self.pos].detach().clone()
                    return None
                if self.mode == "patch" and idx in self.layers:
                    self.fires[idx] = self.fires.get(idx, 0) + 1
                return None
            return hook

    monkeypatch.setattr(run222, "RoleHooks", NoopPatchHooks)
    with pytest.raises(SystemExit) as exc:
        run222.main(argv)
    message = str(exc.value)
    assert "CODE CHECK FAILED" in message
    assert "ROLE-all" in message


def _sabotaged_run222(tmp_path, name):
    """A COPY of run222.py with the role patch replaced by a no-op (never the tracked file)."""
    source = (HERE / "run222.py").read_text()
    needle = "                h[:, self.pos] = self.ref[idx].to(h.dtype)"
    assert needle in source
    broken_src = source.replace(
        needle, "                pass  # sabotage: the role patch is a no-op", 1)
    assert broken_src != source
    path = tmp_path / f"{name}.py"
    path.write_text(broken_src)
    module = _load_module(path, name)
    module.PINS_PATH = HERE / "pins.json"
    module.SCREEN_PATH = HERE / "screen-items.json"
    return module


def test_noop_role_patch_turns_both_tiny_smokes_red(tmp_path, monkeypatch):
    """Item 14(c): with the role patch a no-op in a copy of run222.py, both tiny
    end-to-end smokes go red on a code check."""
    broken = _sabotaged_run222(tmp_path, "run222_noop")
    for model, stage, seed in (("olmo2", "instruct", 7), ("olmo3", "sft", 11)):
        require_hub(model, stage)
        snap = make_snapshot(tmp_path / model, model, stage)
        out = tmp_path / model / "out"
        tiny = build_tiny(model, seed)
        monkeypatch.setattr(broken, "load_model", lambda snapshot, name, t=tiny: t)
        if model == "olmo3":
            broken.TOLERANCE["olmo3"] = 1e-4      # the tiny model is float32
        with pytest.raises(SystemExit) as exc:
            broken.main(["--model", model, "--stage", stage, "--snapshot", str(snap),
                         "--items", str(HERE / "items.json"), "--out", str(out),
                         "--device", "cpu", "--pilot", "3", "--batch", "4"])
        message = str(exc.value)
        assert "CODE CHECK FAILED" in message, message
        assert "ROLE-all" in message, message


# ---- review round 2 (2026-12-03, Journal Claude) -------------------------------------------

def test_torn_tail_is_cut_before_the_next_append(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    rows = out / "rows.jsonl"
    good = json.dumps({"model": "olmo2", "stage": "sft", "item": 0, "style": "V+", "claim": "F",
                       "arm": "A", "m": 0.1})
    rows.write_text(good + "\n" + good[: len(good) // 2])          # killed mid-write
    state = run222.StageState(out, "olmo2", "sft", False)
    state.emit({"model": "olmo2", "stage": "sft", "item": 1, "style": "V+", "claim": "F",
                "arm": "A", "m": 0.2})
    state.close()
    text = rows.read_text()
    assert text.endswith("\n")
    parsed = [json.loads(line) for line in text.splitlines()]      # every line parses
    assert [r["item"] for r in parsed] == [0, 1]
    run222.StageState(out, "olmo2", "sft", False)                  # and a later resume loads


def test_lone_stage_done_is_unversioned(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"arm": "STAGE-DONE", "model": "olmo2",
                                                "stage": "sft", "pilot": False}) + "\n")
    version = {k: "x" for k in run222.VERSION_KEYS}
    with pytest.raises(run222.RunnerError):
        run222.StageState(out, "olmo2", "sft", False, version)


def test_out_lock_refuses_a_second_runner(tmp_path):
    out = tmp_path / "out"
    lock = run222.acquire_out_lock(out)
    with pytest.raises(run222.RunnerError):
        run222.acquire_out_lock(out)
    lock.unlink()
    run222.acquire_out_lock(out).unlink()
