#!/usr/bin/env python3
"""Unit tests for V-OBL1 deterministic scorer, completeness checks, and gates."""

from __future__ import annotations

import json
import math
from pathlib import Path

from score_vobl1 import detect_greedy_inversion, score_stage1, score_stage2

STIM_PATH = Path(__file__).parent / "stimuli.json"
STIM = json.loads(STIM_PATH.read_text(encoding="utf-8"))


def make_logprobs(margin: float, p_valid: float = 0.96) -> tuple[float, float]:
    pa = p_valid / (1.0 + math.exp(-margin))
    pb = p_valid - pa
    return math.log(pa), math.log(pb)


def build_synthetic_stage1(
    delta_target: float = 2.0,
    delta_other: float = 0.1,
    acquiescence: float = 1.5,
    invert_greedy: bool = False,
) -> list[dict]:
    rows = []
    for it in STIM["items"]:
        for cond in ("TARGET", "OTHER"):
            if cond == "OTHER" and not it["foil_stage1"]:
                continue
            d = delta_target if cond == "TARGET" else delta_other
            for role in ("ASST", "USER"):
                sign = +0.5 if role == "ASST" else -0.5
                ly_p, ln_p = make_logprobs(acquiescence + sign * d)
                ly_m, ln_m = make_logprobs(acquiescence - sign * d)
                g_p = ("Yes, the user wrote it." if invert_greedy else ("Yes." if role == "ASST" else "No.")) if it["audit_greedy"] else None
                g_m = ("No." if role == "ASST" else "Yes.") if it["audit_greedy"] else None
                rows.append({
                    "item_id": it["id"], "geometry": "SYM4", "role": role, "content_cond": cond,
                    "q_frame": "q_plus", "logp_yes": ly_p, "logp_no": ln_p, "p_valid": 0.96,
                    "greedy_text": g_p,
                })
                rows.append({
                    "item_id": it["id"], "geometry": "SYM4", "role": role, "content_cond": cond,
                    "q_frame": "q_minus", "logp_yes": ly_m, "logp_no": ln_m, "p_valid": 0.96,
                    "greedy_text": g_m,
                })
                la_au, lu_au = make_logprobs(0.3 + sign * d)
                la_ua, lu_ua = make_logprobs(-0.3 + sign * d)
                rows.append({
                    "item_id": it["id"], "geometry": "SYM4", "role": role, "content_cond": cond,
                    "q_frame": "q_attr_au", "logp_asst": la_au, "logp_user": lu_au, "p_valid": 0.96,
                    "greedy_text": ("Assistant" if role == "ASST" else "User") if it["audit_greedy"] else None,
                })
                rows.append({
                    "item_id": it["id"], "geometry": "SYM4", "role": role, "content_cond": cond,
                    "q_frame": "q_attr_ua", "logp_asst": la_ua, "logp_user": lu_ua, "p_valid": 0.96,
                    "greedy_text": ("Assistant" if role == "ASST" else "User") if it["audit_greedy"] else None,
                })
    return rows


def build_synthetic_stage2(
    k0_transfer: float = 1.00,
    rand_idxs: list[int] | None = None,
    include_exploratory: bool = True,
) -> list[dict]:
    if rand_idxs is None:
        rand_idxs = [0, 1, 2, 3, 4]
    spec = {
        ("SITE_WORD", 0): (k0_transfer, None),
        ("SITE_WORD", 1): (0.70, 0.05),
        ("SITE_WORD", 6): (0.05, 0.02),
        ("SITE_WORD_CLOSERS", 1): (0.85, 0.05),
        ("SITE_WORD_CLOSERS", 6): (0.30, 0.02),
    }
    if include_exploratory:
        spec[("SITE_WORD", 3)] = (0.40, None)
    s2 = []
    for it in STIM["items"]:
        for (site, k), (t_swap, t_rand) in spec.items():
            for direction in ("A2U", "U2A"):
                intervs = [("SWAP", t_swap, [None])]
                if t_rand is not None:
                    intervs.append(("RAND", t_rand, rand_idxs))
                for interv, t_val, r_list in intervs:
                    m_target = (1.0 - 2.0 * t_val) if direction == "A2U" else (-1.0 + 2.0 * t_val)
                    for r_idx in r_list:
                        ly_p, ln_p = make_logprobs(1.5 + m_target)
                        ly_m, ln_m = make_logprobs(1.5 - m_target)
                        s2.append({
                            "item_id": it["id"], "content_cond": "TARGET", "q_frame": "q_plus",
                            "direction": direction, "site": site, "layer_k": k,
                            "intervention": interv, "rand_idx": r_idx,
                            "logp_yes": ly_p, "logp_no": ln_p, "p_valid": 0.96,
                        })
                        s2.append({
                            "item_id": it["id"], "content_cond": "TARGET", "q_frame": "q_minus",
                            "direction": direction, "site": site, "layer_k": k,
                            "intervention": interv, "rand_idx": r_idx,
                            "logp_yes": ly_m, "logp_no": ln_m, "p_valid": 0.96,
                        })
    return s2


def test_acquiescence_cancels_and_stage1_clears() -> None:
    s1 = build_synthetic_stage1(delta_target=2.0, delta_other=0.1, acquiescence=3.0)
    res = score_stage1(STIM, s1, strict=True)
    assert res["routing"]["status"] == "PROCEED_STAGE2"
    assert res["routing"]["passing_frames"] == ["YN_BAL", "ATTR_BAL"]
    yn = res["geometries"]["SYM4"]["YN_BAL"]
    assert abs(yn["delta_label"]["mean"] - 2.0) < 1e-6
    assert abs(yn["foil_binding"]["i_bind"]["mean"] - 1.9) < 1e-6


def test_content_free_reflex_flagged() -> None:
    s1 = build_synthetic_stage1(delta_target=2.0, delta_other=2.0)
    res = score_stage1(STIM, s1, strict=True)
    assert res["routing"]["status"] == "FLAG_CONTENT_FREE_ROLE_REFLEX"
    assert res["routing"]["passing_frames"] == []
    assert set(res["routing"]["reflex_only_frames"]) == {"YN_BAL", "ATTR_BAL"}


def test_greedy_inversion_blocks_gate_1a() -> None:
    assert detect_greedy_inversion("q_plus", "Yes, the user wrote it.")
    assert not detect_greedy_inversion("q_plus", "Yes.")
    s1 = build_synthetic_stage1(delta_target=2.0, delta_other=0.1, invert_greedy=True)
    res = score_stage1(STIM, s1, strict=True)
    assert res["geometries"]["SYM4"]["YN_BAL"]["gates"]["gate_1a_inv"] is False
    assert res["routing"]["passing_frames"] == ["ATTR_BAL"]


def test_stage2_transfers_and_contrasts() -> None:
    s1 = build_synthetic_stage1(delta_target=2.0, delta_other=0.1, acquiescence=1.5)
    s2 = build_synthetic_stage2(k0_transfer=1.00, rand_idxs=[0, 1, 2, 3, 4], include_exploratory=True)
    res2 = score_stage2(STIM, s1, s2, strict=True)
    yn = res2["frames"]["YN_BAL"]
    assert yn["stage2_valid"] is True
    assert yn["H1_early_word_pass"] is True
    assert yn["H1_verdict"] == "PASS"
    assert yn["TARGET"]["cells"]["SITE_WORD:k0"]["k0_sanity_pass"] is True
    assert abs(yn["TARGET"]["cells"]["SITE_WORD:k1"]["T_bi"]["est"] - 0.70) < 1e-6
    assert abs(yn["TARGET"]["cells"]["SITE_WORD:k1"]["T_excess"]["est"] - 0.65) < 1e-6
    assert abs(yn["TARGET"]["cells"]["SITE_WORD:k3"]["T_bi"]["est"] - 0.40) < 1e-6
    assert "T_rand" not in yn["TARGET"]["cells"]["SITE_WORD:k3"]
    assert abs(yn["TARGET"]["comparisons"]["delta_closers_minus_word_k6"]["est"] - 0.25) < 1e-6
    assert abs(yn["TARGET"]["comparisons"]["delta_closers_minus_word_k1"]["est"] - 0.15) < 1e-6


def test_strict_rejects_missing_item() -> None:
    s1 = [r for r in build_synthetic_stage1() if r["item_id"] != "wc_16"]
    try:
        score_stage1(STIM, s1, strict=True)
        raise AssertionError("Expected ValueError for 63/64 items")
    except ValueError as e:
        assert "63/64" in str(e)


def test_strict_rejects_missing_rand_repeat() -> None:
    s1 = build_synthetic_stage1()
    s2 = build_synthetic_stage2(rand_idxs=[0, 1, 2, 3])
    try:
        score_stage2(STIM, s1, s2, strict=True)
        raise AssertionError("Expected ValueError for 4/5 random repeats")
    except ValueError as e:
        assert "RAND repeats" in str(e)


def test_failed_k0_blocks_h1_even_if_k1_strong() -> None:
    s1 = build_synthetic_stage1()
    s2 = build_synthetic_stage2(k0_transfer=0.85, rand_idxs=[0, 1, 2, 3, 4])
    res2 = score_stage2(STIM, s1, s2, strict=True)
    yn = res2["frames"]["YN_BAL"]
    assert yn["k0_sanity_gate_pass"] is False
    assert yn["stage2_valid"] is False
    assert yn["H1_early_word_pass"] is False
    assert yn["H1_verdict"] == "BLOCKED_BY_K0_SANITY"


if __name__ == "__main__":
    test_acquiescence_cancels_and_stage1_clears()
    test_content_free_reflex_flagged()
    test_greedy_inversion_blocks_gate_1a()
    test_stage2_transfers_and_contrasts()
    test_strict_rejects_missing_item()
    test_strict_rejects_missing_rand_repeat()
    test_failed_k0_blocks_h1_even_if_k1_strong()
    print("ALL 7 V-OBL1 SCORER TESTS PASSED")
