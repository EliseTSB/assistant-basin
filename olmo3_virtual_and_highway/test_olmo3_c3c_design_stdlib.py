#!/usr/bin/env python3
"""test_olmo3_c3c_design_stdlib.py — Pure-stdlib (/usr/bin/python3 -I) verifier for Stage C3c (WSP v3, Draft v2) design & constants."""
from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import c3_scoring  # noqa: E402
import c3c_code_eval  # noqa: E402

DESIGN_PATH = HERE / "OLMO3-WSP-C3C-DESIGN.md"
CONST_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"
SCORING_PATH = HERE / "c3_scoring.py"
CODE_EVAL_PATH = HERE / "c3c_code_eval.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def select_d_match(passing_pg: list[float], passing_pu: list[float]) -> float | None:
    common = sorted(set(passing_pg) & set(passing_pu))
    return common[-1] if common else None


class TestStageC3cDesignStdlib(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = DESIGN_PATH.read_text(encoding="utf-8")
        cls.const = json.loads(CONST_PATH.read_text(encoding="utf-8"))

    def test_01_all_committed_artifact_hashes_pinned(self) -> None:
        self.assertEqual(self.const["schema_version"], "olmo3-stage-c3c-wsp-v3-prereg-constants-v2")
        c_sha = sha256_file(CONST_PATH)
        b_sha = sha256_file(BANK_PATH)
        s_sha = sha256_file(SCORING_PATH)
        ce_sha = sha256_file(CODE_EVAL_PATH)
        rp_sha = hashlib.sha256(
            self.const["reader_kappa_pool"]["reader_system_prompt_v3"].encode("utf-8")
        ).hexdigest()
        c3b_sha = self.const["lexicons"]["c3b_plain_content_frac_audit_0cu"]["source_receipt_sha256"]
        for h in (c_sha, b_sha, s_sha, ce_sha, rp_sha, c3b_sha):
            self.assertIn(h, self.design, f"SHA-256 {h} missing from design")
        self.assertEqual(self.const["provenance"]["c3c_bank_sha256"], b_sha)
        self.assertEqual(self.const["provenance"]["c3_scoring_sha256"], s_sha)
        self.assertEqual(self.const["provenance"]["c3c_code_eval_sha256"], ce_sha)
        self.assertEqual(self.const["provenance"]["reader_system_prompt_v3_sha256"], rp_sha)

    def test_02_holm_3_family_fixed_m3_and_dose_intersection(self) -> None:
        h3 = self.const["holm_3_family"]
        self.assertEqual(h3["m"], 3)
        self.assertEqual(h3["alpha"], 0.05)
        self.assertEqual([h["id"] for h in h3["hypotheses"]], ["H1", "H2", "H3"])
        self.assertEqual(h3["hypotheses"][0]["n_units"], 40)
        self.assertEqual(h3["hypotheses"][0]["max_new_tokens"], 128)
        self.assertEqual(h3["hypotheses"][1]["n_units"], 32)
        self.assertEqual(h3["hypotheses"][2]["n_units"], 20)
        self.assertEqual(h3["verdict_precedence"][0], "BLOCKED_BY_C3c.0")
        self.assertIn("UNREAD_BASELINE_TOO_LOW", h3["verdict_precedence"])

        # Exact m=3 Holm step-down checks including Alden's blocked-H1 negative test!
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 0.015, "H2": 0.024, "H3": 0.049}, 0.05),
            {"H1": True, "H2": True, "H3": True},
        )
        # Blocked H1 puts p=1.0 in H1 slot -> H2 p=0.020 MUST NOT reject at m=3 (0.016667)!
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 1.0, "H2": 0.020, "H3": 0.040}, 0.05),
            {"H1": False, "H2": False, "H3": False},
        )
        # Contrast: omitting H1 would silently relax threshold to 0.025 and wrongly reject H2!
        self.assertEqual(
            c3_scoring.holm_reject({"H2": 0.020, "H3": 0.040}, 0.05),
            {"H2": True, "H3": True},
        )
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 0.010, "H2": 0.030, "H3": 0.040}, 0.05),
            {"H1": True, "H2": False, "H3": False},
        )
        # Alden's non-monotone dose-intersection counterexample
        self.assertEqual(select_d_match([1.2, 3.6], [1.2, 2.4]), 1.2)
        self.assertIsNone(select_d_match([2.4, 3.6], [1.2]))

        # Co-primary guard failure -> FAIL (never EFFECT_BELOW_BAR)
        self.assertEqual(
            c3_scoring.resolve_verdict(
                c3_0_pass=True, direction_valid=True, dose_valid=True,
                requires_nomd_room=False, nomd_room_pass=True,
                reader_dependent=False, c3_r_pass=True, eq_c3_2_pass=True,
                broken_bar_pass=True, holm_sig=True, primary_effect_bar_pass=True,
                co_primary_bars_pass=False,
            ),
            "FAIL",
        )
        for tok in (
            "0.016667", "0.025", "BLOCKED_BY_C3c.0", "UNREAD_BASELINE_TOO_LOW",
            "d_match = max(S_pg ∩ S_pu)", "Crawford & Howell (1998)",
            "Delta_D1_copula(Gated@d_match) >= 0.70 * Delta_D1_copula(Uncond@d_match)",
            "median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50",
            "failed_co_primary_guards",
        ):
            self.assertIn(tok, self.design, f"Missing token {tok!r} in design")

    def test_03_gates_nullspace_content_kl_reader_v3_and_arm_lists(self) -> None:
        gm = self.const["gate_condition_matrix"]
        self.assertEqual(len(gm), 9)
        self.assertEqual(self.const["endpoint_definitions"]["restore_check_invariant"]["sanity_floor_value"], 372)
        self.assertIn(">= 372", gm["C3c.0.1_zero_hook_restore_liveness_and_b1_determinism"]["formula"])
        self.assertIn("372", self.design)

        ns = self.const["nullspace_gate_spec"]
        self.assertEqual(ns["primary_rank_r"], 8)
        self.assertEqual(ns["diagnostic_ranks"], [4, 8, 16, 32])
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["min_proj_ret_all_12L"], 0.50)
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["max_cv_chat_all_12L"], 1.25)
        self.assertEqual(ns["out_of_sample_gate_C3c_0_gate_separation_oos"]["max_median_oos_supp_code"], 0.60)
        self.assertEqual(ns["out_of_sample_gate_C3c_0_gate_separation_oos"]["min_reduction_vs_k_mean_code"], 0.25)

        md_spec = self.const["lexicons"]["markdown_syntax_token_ids"]
        self.assertEqual(md_spec["n_tokens"], len(md_spec["token_ids"]))
        self.assertEqual(md_spec["n_tokens"], 619)
        c3b_cf = self.const["lexicons"]["c3b_plain_content_frac_audit_0cu"]
        self.assertEqual(c3b_cf["reserve_8"]["min_content_frac"], 0.8095)
        self.assertEqual(c3b_cf["reserve_8"]["median_content_frac"], 0.9583)
        self.assertEqual(c3b_cf["neutral_chat_16"]["min_content_frac"], 0.8438)
        self.assertEqual(c3b_cf["neutral_chat_16"]["median_content_frac"], 0.9297)

        gg = self.const["reader_kappa_pool"]["gold_gate"]
        self.assertEqual(gg["n_items"], 20)
        self.assertIn("pirate_only_4conjunct_pass_prob_by_q", gg["exact_gate_probabilities"])
        self.assertIn("full_5conjunct_pass_prob_by_q", gg["exact_gate_probabilities"])
        sc = self.const["reader_kappa_pool"]["scope_and_call_ceilings"]
        self.assertEqual(sc["base_items_per_reader"], 559)
        self.assertEqual(sc["max_core_items_per_reader_with_above_cap"], 583)
        self.assertEqual(sc["max_distinct_items_per_primary_reader_all_slices"], 623)

        al = self.const["arm_lists"]
        self.assertEqual(len(al["pillar_a_core_arms_6"]), 6)
        self.assertEqual(len(al["pillar_b_arms_6"]), 6)
        self.assertEqual(len(al["capability_suite_arms_8"]), 8)
        self.assertEqual(len(al["refusal_suite_arms_5"]), 5)

        rp = self.const["reader_kappa_pool"]["reader_system_prompt_v3"].lower()
        for forbidden in ("ceramicist", "potter", "luthier", "violin", "weaver", "farrier", "cider", "fiddle"):
            self.assertNotIn(forbidden, rp)

    def test_04_sandboxed_code_evaluator_inert_controls_stdlib(self) -> None:
        inert = c3c_code_eval.run_inert_controls()
        self.assertTrue(inert["all_controls_passed"])
        self.assertEqual(len(inert["controls"]), 8)
        for name, row in inert["controls"].items():
            self.assertTrue(row["control_ok"], f"Inert control {name} failed: {row}")

    def test_05_power_table_and_budget_pinned_in_design(self) -> None:
        pw = self.const["power_analysis_0cu"]
        for val in (
            f"{pw['H1_N40_bar020_ws015']['null_exact_pRand_0.05_delta_0.00']['p_perm_r1']:.4f}",
            f"{pw['H1_N40_bar020_ws015']['pRand_0.05_delta_0.30']['p_subgate_pass_r1']:.4f}",
            f"{pw['H2_N32_3bar_u050_ws035']['c3b_observed_delta043_lp3.4_lr3.30_la2.87']['p_point_bar_pass_r1']:.4f}",
            f"{pw['H2_N32_3bar_u050_ws035']['strong_lp3.4_lr3.2_la1.00']['p_point_bar_pass_r1']:.4f}",
            f"{pw['H3_CODE20_N20_exact2e20_composite']['target_2.5x_uncond0.50_ratio0.40_pG0.95_pU0.75']['p_composite_pass_r1']:.4f}",
            f"{pw['H3_CODE20_N20_exact2e20_composite']['strong_4x_uncond0.50_ratio0.25_pG0.95_pU0.75']['p_composite_pass_r1']:.4f}",
        ):
            self.assertIn(val, self.design, f"Power value {val} missing from design")
        for tok in (
            "11-07", "Zero edited model weight checkpoints saved",
            "1,568", "96,464", "6,271.79 s",
            "1,536", "136,448", "740", "1,592", "142,592", "800",
            "559", "583", "623", "1,350",
        ):
            self.assertIn(tok, self.design, f"Budget/policy token {tok!r} missing from design")


if __name__ == "__main__":
    unittest.main(verbosity=2)
