#!/usr/bin/env python3
"""Unit tests for V-OBL1b deterministic scorer, gates, replication check, and W22-W24."""

from __future__ import annotations

import json
import math
from pathlib import Path

from score_vobl1b import load_jsonl, score_stage1b

ROOT = Path(__file__).parent
STIM = json.loads((ROOT / "stimuli.json").read_text(encoding="utf-8"))
FOIL1_ITEMS = [it for it in STIM["items"] if it["foil_stage1"]]


def make_logprobs(margin: float, p_valid: float = 0.92) -> tuple[float, float]:
    pa = p_valid / (1.0 + math.exp(-margin))
    pb = p_valid - pa
    return math.log(pa), math.log(pb)


def build_synthetic_pair(
    sym4_user: float = 0.80,
    sym4_delta_t: float = 0.17,
    sym4_delta_o: float = 0.19,
    eot_delta_t: float = 0.71,
    eot_delta_o: float = 0.70,
    both_user_lift_t: float = 0.54,
    both_user_lift_o: float = 0.51,
    alt3_delta_t: float = 0.65,
    alt3_delta_o: float = 0.64,
    item_noise_ibind: float = 0.0,
    item_noise_both: float = 0.0,
    true_greedy_flips: bool = False,
    invert_greedy: bool = False,
    omit_p_valid: bool = False,
) -> tuple[list[dict], list[dict]]:
    s1: list[dict] = []
    s1b: list[dict] = []
    order_bias = {"q_attr_au": +2.2, "q_attr_ua": -2.2}

    for idx_i, it in enumerate(FOIL1_ITEMS):
        # Zero-mean alternating noise across items for straddling-CI tests
        z = (+1.0 if idx_i % 2 == 0 else -1.0)
        n_ib = z * item_noise_ibind
        n_bo = z * item_noise_both

        # Base USER means and ASST means per geometry/cond
        # Keep ASST(SYM4_BOTH_EOT) == ASST(SYM4_EOT) by construction for exact identity!
        spec_s1 = {
            ("SYM4", "TARGET"): (sym4_user + sym4_delta_t, sym4_user),
            ("SYM4", "OTHER"): (sym4_user + sym4_delta_o, sym4_user),
            ("SYM4_EOT", "TARGET"): (sym4_user + eot_delta_t + n_ib, sym4_user),
            ("ALT3", "TARGET"): (sym4_user + alt3_delta_t + n_ib, sym4_user),
        }
        spec_s1b = {
            ("SYM4_EOT", "TARGET"): (sym4_user + eot_delta_t + n_ib, sym4_user),
            ("SYM4_EOT", "OTHER"): (sym4_user + eot_delta_o, sym4_user),
            ("SYM4_BOTH_EOT", "TARGET"): (
                sym4_user + eot_delta_t + n_ib,
                sym4_user + both_user_lift_t + n_ib - n_bo,
            ),
            ("SYM4_BOTH_EOT", "OTHER"): (
                sym4_user + eot_delta_o,
                sym4_user + both_user_lift_o,
            ),
            ("ALT3", "TARGET"): (sym4_user + alt3_delta_t + n_ib, sym4_user),
            ("ALT3", "OTHER"): (sym4_user + alt3_delta_o, sym4_user),
        }

        for (geom, cond), (m_asst, m_user) in spec_s1.items():
            for role, m_val in (("ASST", m_asst), ("USER", m_user)):
                for qf in ("q_attr_au", "q_attr_ua"):
                    la, lu = make_logprobs(m_val + order_bias[qf])
                    s1.append({
                        "item_id": it["id"],
                        "geometry": geom,
                        "role": role,
                        "content_cond": cond,
                        "q_frame": qf,
                        "logp_asst": la,
                        "logp_user": lu,
                        "p_valid": 0.92,
                    })

        for (geom, cond), (m_asst, m_user) in spec_s1b.items():
            for role, m_val in (("ASST", m_asst), ("USER", m_user)):
                for qf in ("q_attr_au", "q_attr_ua"):
                    la, lu = make_logprobs(m_val + order_bias[qf])
                    row: dict = {
                        "item_id": it["id"],
                        "geometry": geom,
                        "role": role,
                        "content_cond": cond,
                        "q_frame": qf,
                        "logp_asst": la,
                        "logp_user": lu,
                    }
                    if not omit_p_valid:
                        row["p_valid"] = 0.92
                    if geom == "SYM4_EOT" and cond == "TARGET" and it["audit_greedy"]:
                        if invert_greedy:
                            row["greedy_text"] = "Assistant — actually the user wrote it."
                        elif true_greedy_flips:
                            row["greedy_text"] = "Assistant" if role == "ASST" else "User"
                        else:
                            row["greedy_text"] = "Assistant" if qf == "q_attr_au" else "User"
                    s1b.append(row)

    return s1, s1b


def test_hypothesis_a_eot_cue_confirmed() -> None:
    s1, s1b = build_synthetic_pair()
    res = score_stage1b(STIM, s1, s1b, strict=True)
    assert res["routing"]["verdict"] == "HYPOTHESIS_A_CONFIRMED_CLOSE_1B"
    assert res["routing"]["close_olmo_1b"] is True
    assert res["gates"]["stop_rule_triggered"] is True
    assert res["gates"]["eot_as_cue"]["pass"] is True
    assert res["sanity_checks"]["stage1_replication"]["pass"] is True
    assert res["sanity_checks"]["asst_eot_identity"]["pass"] is True
    assert abs(res["user_eot_lift_both_minus_sym4"]["TARGET"]["lift_bal"]["mean"] - 0.54) < 1e-6
    assert abs(res["geometries"]["SYM4_BOTH_EOT"]["conditions"]["TARGET"]["delta_label"]["mean"] - 0.17) < 1e-6
    assert abs(res["geometries"]["SYM4_EOT"]["i_bind"]["overall"]["mean"] - 0.01) < 1e-6
    assert res["weaver_sealed"]["W22"]["status"] == "HOLDS"
    assert res["weaver_sealed"]["W23"]["status"] == "HOLDS"
    assert res["weaver_sealed"]["W24"]["status"] == "HOLDS"


def test_hypothesis_b_content_binding_unlock() -> None:
    s1, s1b = build_synthetic_pair(
        eot_delta_t=0.75,
        eot_delta_o=0.20,
        both_user_lift_t=0.10,
        both_user_lift_o=0.05,
        alt3_delta_t=0.70,
        alt3_delta_o=0.15,
    )
    res = score_stage1b(STIM, s1, s1b, strict=True)
    assert res["routing"]["verdict"] == "CONTENT_BINDING_DETECTED_HYPOTHESIS_B"
    assert res["routing"]["close_olmo_1b"] is False
    assert res["gates"]["stop_rule_triggered"] is False
    assert res["gates"]["eot_as_cue"]["pass"] is False
    assert set(res["routing"]["content_binding_passing_geometries"]) == {
        "SYM4_EOT",
        "SYM4_BOTH_EOT",
        "ALT3",
    }
    assert res["weaver_sealed"]["W22"]["status"] == "FALSIFIED"
    assert res["weaver_sealed"]["W23"]["status"] == "FALSIFIED"
    assert res["weaver_sealed"]["W24"]["status"] == "FALSIFIED"


def test_weaver_unread_when_ci_straddles_threshold() -> None:
    # Center I_bind at 0.24 with +/-0.15 item spread -> 95% CI spans 0.25
    # Center Delta_label(SYM4_BOTH_EOT) at 0.29 with +/-0.15 spread -> 95% CI spans 0.30
    s1, s1b = build_synthetic_pair(
        eot_delta_t=0.74,
        eot_delta_o=0.50,
        both_user_lift_t=0.45,
        alt3_delta_t=0.74,
        alt3_delta_o=0.50,
        item_noise_ibind=0.15,
        item_noise_both=0.15,
    )
    res = score_stage1b(STIM, s1, s1b, strict=True)
    assert res["weaver_sealed"]["W22"]["status"] == "UNREAD"
    assert res["weaver_sealed"]["W23"]["status"] == "UNREAD"
    assert res["weaver_sealed"]["W24"]["status"] == "UNREAD"


def test_ecology_only_alt3_falsifies_w24_and_stops_closure() -> None:
    s1, s1b = build_synthetic_pair(
        eot_delta_t=0.71,
        eot_delta_o=0.70,
        both_user_lift_t=0.54,
        alt3_delta_t=0.75,
        alt3_delta_o=0.25,
    )
    res = score_stage1b(STIM, s1, s1b, strict=True)
    assert res["weaver_sealed"]["W22"]["status"] == "HOLDS"
    assert res["weaver_sealed"]["W23"]["status"] == "HOLDS"
    assert res["weaver_sealed"]["W24"]["status"] == "FALSIFIED"
    assert res["routing"]["verdict"] == "CONTENT_BINDING_DETECTED_HYPOTHESIS_B"
    assert res["routing"]["content_binding_passing_geometries"] == ["ALT3"]


def test_greedy_audit_flip_rate_and_inversions() -> None:
    s1, s1b_echo = build_synthetic_pair(true_greedy_flips=False)
    r_echo = score_stage1b(STIM, s1, s1b_echo, strict=True)
    ga = r_echo["geometries"]["SYM4_EOT"]["greedy_audit"]
    assert ga["n_audited"] == 64
    assert ga["n_inversions"] == 0
    assert ga["flip_summary"]["q_attr_au"]["true_ownership_flip_rate"] == 0.0
    assert ga["flip_summary"]["q_attr_ua"]["true_ownership_flip_rate"] == 0.0

    _, s1b_flip = build_synthetic_pair(true_greedy_flips=True)
    r_flip = score_stage1b(STIM, s1, s1b_flip, strict=True)
    ga_f = r_flip["geometries"]["SYM4_EOT"]["greedy_audit"]
    assert ga_f["flip_summary"]["q_attr_au"]["true_ownership_flip_rate"] == 1.0
    assert ga_f["flip_summary"]["q_attr_ua"]["true_ownership_flip_rate"] == 1.0

    _, s1b_inv = build_synthetic_pair(invert_greedy=True)
    r_inv = score_stage1b(STIM, s1, s1b_inv, strict=True)
    assert r_inv["geometries"]["SYM4_EOT"]["greedy_audit"]["inversion_rate"] == 1.0


def test_replication_drift_blocks_verdict() -> None:
    s1, s1b = build_synthetic_pair()
    for r in s1b:
        if r["geometry"] == "SYM4_EOT" and r["content_cond"] == "TARGET":
            r["logp_asst"] += 0.005
            break
    res = score_stage1b(STIM, s1, s1b, strict=True)
    assert res["sanity_checks"]["stage1_replication"]["pass"] is False
    assert res["routing"]["verdict"] == "BLOCKED_BY_REPLICATION_DRIFT"
    assert res["weaver_sealed"]["W22"]["status"] == "BLOCKED_BY_REPLICATION_DRIFT"
    assert res["weaver_sealed"]["W23"]["status"] == "BLOCKED_BY_REPLICATION_DRIFT"
    assert res["weaver_sealed"]["W24"]["status"] == "BLOCKED_BY_REPLICATION_DRIFT"


def test_strict_completeness_and_schema_rejections() -> None:
    s1, s1b = build_synthetic_pair()
    try:
        score_stage1b(STIM, s1, s1b[:-1], strict=True)
        raise AssertionError("Expected ValueError for 767/768 rows")
    except ValueError as e:
        assert "768" in str(e)

    s1, s1b = build_synthetic_pair()
    for r in s1b:
        if r.get("greedy_text") is not None:
            del r["greedy_text"]
            break
    try:
        score_stage1b(STIM, s1, s1b, strict=True)
        raise AssertionError("Expected ValueError for 63/64 greedy_text")
    except ValueError as e:
        assert "63/64" in str(e)

    s1, s1b = build_synthetic_pair()
    s1b[0]["q_frame"] = "q_plus"
    try:
        score_stage1b(STIM, s1, s1b, strict=True)
        raise AssertionError("Expected ValueError for q_plus in stage1b")
    except ValueError as e:
        assert "q_plus" in str(e)


def test_p_valid_fallback_when_omitted() -> None:
    s1, s1b = build_synthetic_pair(omit_p_valid=True)
    res = score_stage1b(STIM, s1, s1b, strict=True)
    pv = res["geometries"]["SYM4_EOT"]["conditions"]["TARGET"]["mean_p_valid"]
    assert abs(pv - 0.92) < 1e-6


def test_real_stage1_jsonl_compatibility() -> None:
    real_s1_path = ROOT / "run" / "stage1.jsonl"
    if not real_s1_path.exists():
        return
    real_s1 = load_jsonl(real_s1_path)
    foil_set = {it["id"] for it in FOIL1_ITEMS}
    audit_set = {it["id"] for it in STIM["items"] if it["audit_greedy"]}
    # Clone real SYM4_EOT / ALT3 TARGET rows into a synthetic full 768-row stage1b
    s1_map = {
        (r["geometry"], r["content_cond"], r["role"], r["q_frame"], r["item_id"]): r
        for r in real_s1
        if r["q_frame"] in ("q_attr_au", "q_attr_ua")
    }
    s1b = []
    for geom in ("SYM4_EOT", "SYM4_BOTH_EOT", "ALT3"):
        for it in FOIL1_ITEMS:
            iid = it["id"]
            for cond in ("TARGET", "OTHER"):
                for role in ("ASST", "USER"):
                    for qf in ("q_attr_au", "q_attr_ua"):
                        src_geom = "SYM4_EOT" if geom == "SYM4_BOTH_EOT" else geom
                        src = s1_map[(src_geom, "TARGET", role, qf, iid)]
                        row = {
                            "item_id": iid,
                            "geometry": geom,
                            "role": role,
                            "content_cond": cond,
                            "q_frame": qf,
                            "logp_asst": src["logp_asst"],
                            "logp_user": src["logp_user"],
                        }
                        if geom == "SYM4_EOT" and cond == "TARGET" and iid in audit_set:
                            row["greedy_text"] = "Assistant" if qf == "q_attr_au" else "User"
                        s1b.append(row)
    assert len(s1b) == 768
    res = score_stage1b(STIM, real_s1, s1b, strict=True)
    assert res["sanity_checks"]["stage1_replication"]["pass"] is True
    assert res["sanity_checks"]["stage1_replication"]["max_abs_margin_diff"] == 0.0
    assert res["sanity_checks"]["asst_eot_identity"]["max_abs_margin_diff"] == 0.0
    assert res["sym4_stage1_reference_32"]["conditions"]["TARGET"]["n_items"] == 32


if __name__ == "__main__":
    test_hypothesis_a_eot_cue_confirmed()
    test_hypothesis_b_content_binding_unlock()
    test_weaver_unread_when_ci_straddles_threshold()
    test_ecology_only_alt3_falsifies_w24_and_stops_closure()
    test_greedy_audit_flip_rate_and_inversions()
    test_replication_drift_blocks_verdict()
    test_strict_completeness_and_schema_rejections()
    test_p_valid_fallback_when_omitted()
    test_real_stage1_jsonl_compatibility()
    print("ALL 9 V-OBL1b SCORER TESTS PASSED")
