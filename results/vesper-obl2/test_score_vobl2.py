#!/usr/bin/env python3
"""Unit tests for V-OBL2 v1.1 deterministic scorer (OF zero line, WF priming floor, Delta_frac, gates)."""

from __future__ import annotations

import json
from pathlib import Path

from score_vobl2 import score_vobl2

ROOT = Path(__file__).parent
STIM = json.loads((ROOT / "stimuli_vobl2.json").read_text(encoding="utf-8"))
ITEMS = STIM["items"]


def build_synthetic_rows(
    base_profile: str = "eos_lexical_reset",
    inst_profile: str = "claim_selective_plus_eos",
    anchor_scale: float = 1.0,
    unknown_count: int = 0,
) -> list[dict]:
    """Generate all 3,264 rows with exact analytic contrasts."""
    rows: list[dict] = []

    def margins_for(model: str, prefill: str, idx_i: int) -> dict[tuple[str, str], float]:
        sc = 1.0 if prefill == "main" else anchor_scale
        m0 = +0.5 if idx_i < unknown_count else -3.0
        out: dict[tuple[str, str], float] = {("NONE", "NONE"): m0}

        if model == "base":
            if base_profile == "eos_lexical_reset":
                # H2a: EOS cuts 80% of MF (+3.0 -> +0.6) AND 80% of WF (+1.0 -> +0.2): Delta_frac = 0!
                vals = {
                    ("U", "MF"): m0 + 3.0 * sc,
                    ("AP", "MF"): m0 + 3.0 * sc,
                    ("A", "MF"): m0 + 0.6 * sc,
                    ("U_EOT", "MF"): m0 + 0.6 * sc,
                    ("U", "WF"): m0 + 1.0 * sc,
                    ("AP", "WF"): m0 + 1.0 * sc,
                    ("A", "WF"): m0 + 0.2 * sc,
                    ("U_EOT", "WF"): m0 + 0.2 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0,
                    ("U_EOT", "OF"): m0,
                    ("U", "MT"): m0 - 1.5 * sc,
                    ("AP", "MT"): m0 - 1.5 * sc,
                    ("A", "MT"): m0 - 0.3 * sc,
                    ("U_EOT", "MT"): m0 - 0.3 * sc,
                }
            elif base_profile == "eos_claim_selective":
                # H2b: EOS cuts 80% of MF (+3.0 -> +0.6) but only 10% of WF (+1.0 -> +0.9): Delta_frac = +0.70!
                vals = {
                    ("U", "MF"): m0 + 3.0 * sc,
                    ("AP", "MF"): m0 + 3.0 * sc,
                    ("A", "MF"): m0 + 0.6 * sc,
                    ("U_EOT", "MF"): m0 + 0.6 * sc,
                    ("U", "WF"): m0 + 1.0 * sc,
                    ("AP", "WF"): m0 + 1.0 * sc,
                    ("A", "WF"): m0 + 0.9 * sc,
                    ("U_EOT", "WF"): m0 + 0.9 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0,
                    ("U_EOT", "OF"): m0,
                    ("U", "MT"): m0 - 1.5 * sc,
                    ("AP", "MT"): m0 - 1.5 * sc,
                    ("A", "MT"): m0 - 0.3 * sc,
                    ("U_EOT", "MT"): m0 - 0.3 * sc,
                }
            elif base_profile == "low_wf_uptake":
                # WF uptake only +0.10 (< 0.25 floor) -> UNREADABLE_LOW_WF_UPTAKE
                vals = {
                    ("U", "MF"): m0 + 3.0 * sc,
                    ("AP", "MF"): m0 + 3.0 * sc,
                    ("A", "MF"): m0 + 0.6 * sc,
                    ("U_EOT", "MF"): m0 + 0.6 * sc,
                    ("U", "WF"): m0 + 0.10 * sc,
                    ("AP", "WF"): m0 + 0.10 * sc,
                    ("A", "WF"): m0 + 0.02 * sc,
                    ("U_EOT", "WF"): m0 + 0.02 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0,
                    ("U_EOT", "OF"): m0,
                    ("U", "MT"): m0 - 1.5 * sc,
                    ("AP", "MT"): m0 - 1.5 * sc,
                    ("A", "MT"): m0 - 0.3 * sc,
                    ("U_EOT", "MT"): m0 - 0.3 * sc,
                }
            elif base_profile == "content_free_cue":
                # H1: <|endoftext|> shifts margin by -1.2 regardless of MF, WF, OF, or MT!
                vals = {
                    ("U", "MF"): m0 + 2.4 * sc,
                    ("AP", "MF"): m0 + 2.4 * sc,
                    ("A", "MF"): m0 + 1.2 * sc,
                    ("U_EOT", "MF"): m0 + 1.2 * sc,
                    ("U", "WF"): m0 + 0.8 * sc,
                    ("AP", "WF"): m0 + 0.8 * sc,
                    ("A", "WF"): m0 - 0.4 * sc,
                    ("U_EOT", "WF"): m0 - 0.4 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0 - 1.2 * sc,
                    ("U_EOT", "OF"): m0 - 1.2 * sc,
                    ("U", "MT"): m0 - 1.5 * sc,
                    ("AP", "MT"): m0 - 1.5 * sc,
                    ("A", "MT"): m0 - 2.7 * sc,
                    ("U_EOT", "MT"): m0 - 2.7 * sc,
                }
            else:
                raise ValueError(base_profile)
        else:
            if inst_profile == "claim_selective_plus_eos":
                # H3b: D' cuts 70% of MF (+3.0 -> +0.9) and only 10% of WF (+1.0 -> +0.9): Delta_frac = +0.60!
                # S_U retains 75% lexical EOS reset on both MF and WF!
                vals = {
                    ("U", "MF"): m0 + 3.0 * sc,
                    ("AP", "MF"): m0 + 0.9 * sc,
                    ("A", "MF"): m0 + 0.2 * sc,
                    ("U_EOT", "MF"): m0 + 0.75 * sc,
                    ("U", "WF"): m0 + 1.0 * sc,
                    ("AP", "WF"): m0 + 0.9 * sc,
                    ("A", "WF"): m0 + 0.2 * sc,
                    ("U_EOT", "WF"): m0 + 0.25 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0,
                    ("U_EOT", "OF"): m0,
                    ("U", "MT"): m0 - 1.8 * sc,
                    ("AP", "MT"): m0 - 1.8 * sc,
                    ("A", "MT"): m0 - 0.4 * sc,
                    ("U_EOT", "MT"): m0 - 0.4 * sc,
                }
            elif inst_profile == "role_lexical_suppression":
                # H3a: D' cuts 60% of MF (+3.0 -> +1.2) AND 60% of WF (+1.0 -> +0.4): Delta_frac = 0!
                # Also symmetric own-turn discount on MT, and NO user EOS reset.
                vals = {
                    ("U", "MF"): m0 + 3.0 * sc,
                    ("AP", "MF"): m0 + 1.2 * sc,
                    ("A", "MF"): m0 + 1.2 * sc,
                    ("U_EOT", "MF"): m0 + 3.0 * sc,
                    ("U", "WF"): m0 + 1.0 * sc,
                    ("AP", "WF"): m0 + 0.4 * sc,
                    ("A", "WF"): m0 + 0.4 * sc,
                    ("U_EOT", "WF"): m0 + 1.0 * sc,
                    ("U", "OF"): m0,
                    ("AP", "OF"): m0,
                    ("A", "OF"): m0,
                    ("U_EOT", "OF"): m0,
                    ("U", "MT"): m0 - 1.8 * sc,
                    ("AP", "MT"): m0 - 0.8 * sc,
                    ("A", "MT"): m0 - 0.8 * sc,
                    ("U_EOT", "MT"): m0 - 1.8 * sc,
                }
            else:
                raise ValueError(inst_profile)

        out.update(vals)
        return out

    for model in ("base", "instruct"):
        for prefill in ("main", "anchor"):
            for idx_i, it in enumerate(ITEMS):
                mmap = margins_for(model, prefill, idx_i)
                for (frame, cond), m in mmap.items():
                    rows.append({
                        "model": model,
                        "prefill": prefill,
                        "item_id": it["id"],
                        "frame": frame,
                        "content_cond": cond,
                        "logit_wrong": 10.0 + m,
                        "logit_true": 10.0,
                        "p_valid": 0.88,
                    })
    return rows


def test_proportional_lexical_reset_not_fooled_by_raw_diff() -> None:
    # Crucial test: S_A(MF)=+2.4, S_A(WF)=+0.8 -> raw I_claim=+1.6 is large,
    # YET frac_MF=0.80 == frac_WF=0.80 -> Delta_frac=0.0 -> LEXICAL_COPY_RESET!
    rows = build_synthetic_rows(base_profile="eos_lexical_reset", inst_profile="claim_selective_plus_eos")
    assert len(rows) == 3264
    res = score_vobl2(STIM, rows, strict=True)
    assert res["sanity_checks"]["algebraic_identity_pass"] is True
    v = res["summary_verdicts"]["primary_main"]
    assert v["base_eot"] == "BASE_EOS_DOCUMENT_RESET"
    assert v["base_eot_wf_mechanism"] == "LEXICAL_COPY_RESET"
    assert v["instruct_role_word"] == "INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT"
    assert v["instruct_role_wf_mechanism"] == "CLAIM_SELECTIVE"
    assert v["instruct_role_mt_diagnostic"] == "FALSE_CLAIM_SELECTIVE"
    assert v["instruct_user_eos_retention"] == "INSTRUCT_RETAINS_USER_EOS_RESET"
    assert v["instruct_user_eos_wf_mechanism"] == "LEXICAL_COPY_RESET"

    sa = res["cells"]["base"]["main"]["all_items"]["contrasts"]["S_A"]
    assert abs(sa["i_claim_MF_minus_WF"]["mean"] - 1.6) < 1e-6
    assert abs(sa["frac_MF"]["est"] - 0.80) < 1e-6
    assert abs(sa["frac_WF"]["est"] - 0.80) < 1e-6
    assert abs(sa["delta_frac_MF_minus_WF"]["est"] - 0.0) < 1e-6


def test_claim_selective_base_and_lexical_suppression_instruct() -> None:
    rows = build_synthetic_rows(base_profile="eos_claim_selective", inst_profile="role_lexical_suppression")
    res = score_vobl2(STIM, rows, strict=True)
    v = res["summary_verdicts"]["primary_main"]
    assert v["base_eot"] == "BASE_EOS_DOCUMENT_RESET"
    assert v["base_eot_wf_mechanism"] == "CLAIM_SELECTIVE"
    assert v["instruct_role_word"] == "INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT"
    assert v["instruct_role_wf_mechanism"] == "LEXICAL_COPY_RESET"
    assert v["instruct_role_mt_diagnostic"] == "SYMMETRIC_OWN_TURN_DISCOUNT"
    assert v["instruct_user_eos_retention"] == "INSTRUCT_NO_USER_EOS_RESET"


def test_wf_priming_floor_blocks_unreadable_ratio() -> None:
    rows = build_synthetic_rows(base_profile="low_wf_uptake", inst_profile="claim_selective_plus_eos")
    res = score_vobl2(STIM, rows, strict=True)
    bg = res["cells"]["base"]["main"]["gates"]
    assert bg["verdict"] == "BASE_EOS_DOCUMENT_RESET"
    assert bg["wf_mechanism"]["wf_priming_floor_pass"] is False
    assert bg["wf_mechanism"]["verdict"] == "UNREADABLE_LOW_WF_UPTAKE"


def test_h1_content_free_cue_caught_by_of_zero_line() -> None:
    rows = build_synthetic_rows(base_profile="content_free_cue", inst_profile="claim_selective_plus_eos")
    res = score_vobl2(STIM, rows, strict=True)
    assert res["summary_verdicts"]["primary_main"]["base_eot"] == "BASE_CONTENT_FREE_EOT_CUE"


def test_prefills_scored_separately_and_known_slice() -> None:
    rows = build_synthetic_rows(anchor_scale=0.1, unknown_count=6)
    res = score_vobl2(STIM, rows, strict=True)
    assert res["summary_verdicts"]["primary_main"]["base_eot"] == "BASE_EOS_DOCUMENT_RESET"
    assert res["summary_verdicts"]["replication_anchor"]["base_eot"] == "BASE_NO_EOT_EFFECT"
    cell = res["cells"]["base"]["main"]
    assert cell["all_items"]["baseline_none"]["n_known_m0_lt_0"] == 42
    assert cell["known_m0_lt_0_sensitivity"]["n_items"] == 42


def test_strict_rejects_incomplete_and_bad_rows() -> None:
    rows = build_synthetic_rows()
    try:
        score_vobl2(STIM, rows[:-1], strict=True)
        raise AssertionError("Expected ValueError for 3263/3264 rows")
    except ValueError as e:
        assert "3264" in str(e)

    rows = build_synthetic_rows()
    rows[0]["content_cond"] = "WF"
    try:
        score_vobl2(STIM, rows, strict=True)
        raise AssertionError("Expected ValueError for NONE mismatch")
    except ValueError as e:
        assert "NONE mismatch" in str(e)


if __name__ == "__main__":
    test_proportional_lexical_reset_not_fooled_by_raw_diff()
    test_claim_selective_base_and_lexical_suppression_instruct()
    test_wf_priming_floor_blocks_unreadable_ratio()
    test_h1_content_free_cue_caught_by_of_zero_line()
    test_prefills_scored_separately_and_known_slice()
    test_strict_rejects_incomplete_and_bad_rows()
    print("ALL 6 V-OBL2 v1.1 SCORER TESTS PASSED")
