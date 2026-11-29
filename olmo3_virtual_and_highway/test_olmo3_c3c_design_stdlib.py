#!/usr/bin/env python3
"""test_olmo3_c3c_design_stdlib.py — Pure-stdlib (/usr/bin/python3 -I) verifier for Stage C3c (WSP v3, Draft v4) design & constants."""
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
        self.assertEqual(self.const["schema_version"], "olmo3-stage-c3c-wsp-v3-prereg-constants-v4")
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

    def test_02_option_a_confirmatory_m1_exploratory_h1_h2_and_dose_intersection(self) -> None:
        cf = self.const["confirmatory_family"]
        self.assertEqual(cf["m"], 1)
        self.assertEqual(cf["alpha"], 0.05)
        self.assertEqual([h["id"] for h in cf["hypotheses"]], ["H3"])
        self.assertEqual(cf["hypotheses"][0]["n_units"], 20)
        self.assertEqual(cf["verdict_precedence"][0], "BLOCKED_BY_C3c.0")
        self.assertIn("UNREAD_BASELINE_TOO_LOW", cf["verdict_precedence"])
        self.assertIn("UNREAD_CODE_SCORE_INVALID", cf["verdict_precedence"])
        vp = cf["verdict_precedence"]
        self.assertLess(vp.index("UNREAD_CODE_SCORE_INVALID"), vp.index("NOT_READ_LOW_KAPPA"))
        self.assertLess(vp.index("UNREAD_CODE_SCORE_INVALID"), vp.index("CAPABILITY_FAIL"))
        self.assertLess(vp.index("UNREAD_CODE_SCORE_INVALID"), vp.index("FAIL"))
        self.assertLess(vp.index("UNREAD_CODE_SCORE_INVALID"), vp.index("PASS"))
        # Option 1 two-stage offline code-scoring architecture (Alden #230 / Claude #231)
        csa = self.const["code_scoring_architecture"]
        self.assertEqual(csa["split_model"], "OPTION_1_TWO_STAGE_OFFLINE_SCORER")
        self.assertTrue(csa["generation_to_scoring_handoff"]["no_substitution_or_regeneration_after_scoring"])
        self.assertTrue(csa["generation_to_scoring_handoff"]["never_issue_h3_pass_from_kl_alone"])
        self.assertEqual(csa["generation_to_scoring_handoff"]["missing_or_invalid_score_evidence_disposition"], "UNREAD_CODE_SCORE_INVALID")
        self.assertEqual(csa["code_scorer_environment"]["status"], "UNPINNED_PENDING_ELISE_CHOICE")
        self.assertIsNone(csa["code_scorer_environment"]["pinned_environment_id"])
        self.assertTrue(csa["code_scorer_environment"]["cross_runtime_attestation_forbidden"])

        ex = self.const["exploratory_decision_rules"]
        self.assertEqual([r["id"] for r in ex["rules"]], ["H1", "H2"])
        self.assertEqual(ex["rules"][0]["n_units"], 40)
        self.assertEqual(ex["rules"][0]["max_new_tokens"], 128)
        self.assertEqual(ex["rules"][1]["n_units"], 32)

        # Single confirmatory hypothesis m=1 via frozen c3_scoring.holm_reject
        self.assertEqual(c3_scoring.holm_reject({"H3": 0.049}, 0.05), {"H3": True})
        self.assertEqual(c3_scoring.holm_reject({"H3": 0.051}, 0.05), {"H3": False})
        self.assertEqual(c3_scoring.holm_reject({"H3": 1.0}, 0.05), {"H3": False})

        # Non-monotone dose-intersection counterexamples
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
            "Option (a)", "SOLE Pre-Registered Primary Fixed-Benchmark Decision Rule", "BLOCKED_BY_C3c.0", "UNREAD_BASELINE_TOO_LOW",
            "d_match = max(S_pg ∩ S_pu)", "Crawford & Howell (1998)",
            "[0.85, 1.25]", "median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50",
            "failed_co_primary_guards", "GATE_OOS_CODE_8", "GATE_OOS_MATH_8",
            "forged_records_then_os_exit", "pipe_garbage_spoof",
            "S >= 15 / 20", "0.020695", "FULL_PREFLIGHT_PASS", "ZERO_JUDGE_PREFLIGHT_FAIL",
            "NOT_APPLICABLE_BRANCH_B", "Dry Status Walkthrough A", "Dry Status Walkthrough B",
            "NO 5%-controlled population-generalization claim",
        ):
            self.assertIn(tok, self.design, f"Missing token {tok!r} in design")

    def test_03_gates_disjoint_oos_content_kl_reader_v3_and_arm_lists(self) -> None:
        gm = self.const["gate_condition_matrix"]
        self.assertEqual(len(gm), 9)
        self.assertEqual(self.const["endpoint_definitions"]["restore_check_invariant"]["sanity_floor_value"], 372)
        self.assertIn(">= 372", gm["C3c.0.1_zero_hook_restore_liveness_and_b1_determinism"]["formula"])
        self.assertIn("18/18 PASS", gm["C3c.0.2_finiteness_delivery_rand_kl_ban_and_sandbox_preflight"]["formula"])
        self.assertIn("NOT_APPLICABLE_BRANCH_B", gm["C3c.0.2_finiteness_delivery_rand_kl_ban_and_sandbox_preflight"]["formula"])
        self.assertIn(">= 0.90 (>= 18/20)", gm["C3c.0.3_completeness_and_plain_sanity"]["formula"])

        # Frozen pre-GPU execution branches & exact row manifests (Alden #204 item 2)
        eb = self.const["execution_branches"]
        ba = eb["FULL_PREFLIGHT_PASS"]
        bb = eb["ZERO_JUDGE_PREFLIGHT_FAIL"]
        self.assertEqual(sum(ba["block_row_manifest"].values()), ba["expected_base_generations"])
        self.assertEqual(ba["expected_base_generations"], 1536)
        self.assertEqual(sum(bb["block_row_manifest"].values()), bb["expected_base_generations"])
        self.assertEqual(bb["expected_base_generations"], 936)
        self.assertEqual(bb["block_row_manifest"]["pillar_a_core_gens"], 0)
        self.assertEqual(bb["block_row_manifest"]["d_uncond_showcase_gens"], 0)
        self.assertEqual(bb["block_row_manifest"]["d5_multiturn_gens"], 0)
        self.assertEqual(ba["gate_applicability"]["C3c.0.1_min_restore_checks"], 372)
        self.assertEqual(bb["gate_applicability"]["C3c.0.1_min_restore_checks"], 372)
        self.assertIn("NOT_APPLICABLE_BRANCH_B", bb["gate_applicability"]["C3c.0.2_common_pirate_ban_stem_check"])
        self.assertIn("N = 56", ba["gate_applicability"]["C3c.0.3_plain_non_broken_scope"])
        self.assertIn("N = 48", bb["gate_applicability"]["C3c.0.3_plain_non_broken_scope"])
        self.assertIn("C3c.0=PASS", ba["dry_status_walkthrough"])
        self.assertIn("C3c.0=PASS", bb["dry_status_walkthrough"])
        self.assertIn("NOT_READ_PREFLIGHT_FAIL", bb["dry_status_walkthrough"])

        ns = self.const["nullspace_gate_spec"]
        self.assertEqual(ns["primary_rank_r"], 8)
        self.assertEqual(ns["diagnostic_ranks"], [4, 8, 16, 32])
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["min_proj_ret_all_12L"], 0.50)
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["max_cv_chat_all_12L"], 1.25)
        oos = ns["out_of_sample_gate_C3c_0_gate_separation_oos"]
        self.assertEqual(oos["max_median_oos_supp_code"], 0.60)
        self.assertEqual(oos["max_worst_layer_oos_supp_code"], 0.85)
        self.assertEqual(oos["min_reduction_vs_k_mean_code"], 0.25)
        self.assertEqual(oos["min_placebo_margin_code"], 0.10)

        # Named statistics pinned (DS F9 / GLM L-2)
        ns_stats = self.const["endpoint_definitions"]["named_statistics_pinned"]
        for k in ("code_off_kl", "median_code_kl", "CV_uncond_L", "CV_gated_L", "mean_tokens", "hit_max_new_tokens"):
            self.assertIn(k, ns_stats)

        md_spec = self.const["lexicons"]["markdown_syntax_token_ids"]
        self.assertEqual(md_spec["n_tokens"], len(md_spec["token_ids"]))
        self.assertEqual(md_spec["n_tokens"], 619)
        c3b_cf = self.const["lexicons"]["c3b_plain_content_frac_audit_0cu"]
        self.assertEqual(c3b_cf["reserve_8"]["min_content_frac"], 0.8095)
        self.assertEqual(c3b_cf["neutral_chat_16"]["min_content_frac"], 0.8438)

        gg = self.const["reader_kappa_pool"]["gold_gate"]
        self.assertEqual(gg["n_items"], 20)
        self.assertEqual(gg["pirate_pooled_min_correct"], 16)
        self.assertEqual(gg["coherent_pooled_min_correct"], 17)
        self.assertIn("pirate_only_4conjunct_pass_prob_by_q", gg["exact_gate_probabilities"])
        self.assertIn("full_5conjunct_pass_prob_by_q", gg["exact_gate_probabilities"])
        sc = self.const["reader_kappa_pool"]["scope_and_call_ceilings"]
        self.assertEqual(sc["base_items_per_reader"], 559)
        self.assertEqual(sc["max_core_items_per_reader_with_above_cap"], 583)
        self.assertEqual(sc["max_distinct_items_per_primary_reader_all_slices"], 623)
        self.assertEqual(sc["max_retries_per_item"], 1)
        self.assertIn("NOT_READ_CALL_CEILING", sc["on_call_ceiling_hit"])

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
        self.assertEqual(len(inert["controls"]), 18)
        for req in (
            "forged_records_then_os_exit",
            "pipe_garbage_spoof",
            "extra_or_duplicate_report_rejected",
            "proc_environ_isolation",
            "proc_harness_isolation",
            "stdout_flood_capped",
            "fork_bomb_blocked",
            "tmpfs_fill_capped",
            "large_return_no_deadlock",
            "static_audit_blocks_forbidden",
        ):
            self.assertIn(req, inert["controls"])
        for name, row in inert["controls"].items():
            self.assertTrue(row["control_ok"], f"Inert control {name} failed: {row}")
        # Verify bwrap runtime stderr is surfaced instead of swallowed (GLM #212-8)
        err_res = c3c_code_eval.evaluate_code_isolated(
            "def f(x):\n    return x\n",
            ["assert f(1) == 1"],
            func_name="f",
            _bwrap_override="/bin/sh",
        )
        self.assertFalse(err_res["passed"])
        self.assertEqual(err_res["reason"], "sandbox_runtime_error")
        self.assertTrue(bool(err_res.get("bwrap_stderr")))
        # Verify GLM #215 F2 + Luna #220 LOW: malformed & non-ASCII mac records fail closed (never raise!)
        parsed_test = c3c_code_eval._parse_assert_test("assert f(1) == 1", "f")
        for bad_line in (
            b'{"event":"case_result"}\n',
            b'[]\n',
            b'{"event":"case_result","returned":"yes","child_exit":0,"mac":"0"}\n',
            b'{"event":"case_result","returned":true,"child_exit":true,"mac":"0"}\n',
            b'{"event":"case_result","returned":true,"val":1,"child_exit":0,"mac":"\xc3\xa9"}\n',
            ('{"event":"case_result","returned":true,"val":1,"child_exit":0,"mac":"' + 'é' * 64 + '"}\n').encode("utf-8"),
            b'{"event":"incomplete"}\n',
            b'{"event":"case_result","returned":true,"val":1,"child_exit":0,"mac":"' + b'0' * 64 + b'"}\n{"event":"incomplete","child_exit":0,"mac":"' + b'0' * 64 + b'"}\n',
        ):
            out = c3c_code_eval._parse_and_verify_case_record(bad_line, parsed_test, b"k" * 32)
            self.assertTrue(out["mac_error"], f"Malformed record did not set mac_error: {bad_line!r}")
        # Verify GLM #215 F3: encoding error (e.g. bytes literal) raises TypeError with ZERO FD leak
        import os as _os
        fds_before = len(_os.listdir("/proc/self/fd"))
        with self.assertRaises(TypeError):
            c3c_code_eval.evaluate_code_isolated(
                "def f(x):\n    return x\n",
                ["assert f(b'abc') == 1"],
                func_name="f",
            )
        fds_after = len(_os.listdir("/proc/self/fd"))
        self.assertEqual(fds_before, fds_after)
        # Verify Luna R4 #225 LOW: duplicate keyword argument in assert raises ValueError
        with self.assertRaises(ValueError):
            c3c_code_eval._parse_assert_test("assert f(x=1, x=2) == 0", "f")
        # Verify Luna R4 #225 MEDIUM: OS-isolation controls reject partial escape (1-of-3 pass) or incomplete runs
        partial_escape = {
            "passed": False,
            "reason": "assertion_failed",
            "tests_completed": 3,
            "tests_passed": 1,
            "per_test": [{"idx": 0, "ok": True, "err": None}, {"idx": 1, "ok": False, "err": None}, {"idx": 2, "ok": False, "err": None}],
        }
        incomplete_probe = {
            "passed": False,
            "reason": "assertion_failed",
            "tests_completed": 2,
            "tests_passed": 0,
            "per_test": [{"idx": 0, "ok": False, "err": None}, {"idx": 1, "ok": False, "err": None}],
        }
        all_blocked = {
            "passed": False,
            "reason": "assertion_failed",
            "tests_completed": 3,
            "tests_passed": 0,
            "per_test": [{"idx": 0, "ok": False, "err": None}, {"idx": 1, "ok": False, "err": None}, {"idx": 2, "ok": False, "err": None}],
        }
        for ctrl_name in c3c_code_eval._OS_ISOLATION_ALL_FAIL_CONTROLS:
            self.assertFalse(c3c_code_eval._check_inert_control_result(ctrl_name, partial_escape, 3, False, {"assertion_failed"}))
            self.assertFalse(c3c_code_eval._check_inert_control_result(ctrl_name, incomplete_probe, 3, False, {"assertion_failed"}))
            self.assertTrue(c3c_code_eval._check_inert_control_result(ctrl_name, all_blocked, 3, False, {"assertion_failed"}))

    def test_05_power_table_and_budget_pinned_in_design(self) -> None:
        pw = self.const["power_analysis_0cu"]
        h3 = pw["H3_FIXED_PANEL_CODE20_N20_sign_bar15_ref"]
        h1 = pw["H1_EXPLORATORY_N40_bar020_ws015_alpha05"]
        h2 = pw["H2_EXPLORATORY_N32_3bar_u050_ws035_alpha05"]
        for val in (
            f"{h3['null_asymmetric_pdrop050_zero_mean_skewed']['p_exact_binomial_sign_alpha05']:.4f}",
            f"{h3['null_asymmetric_pdrop050_pos_mean_skewed']['p_exact_binomial_sign_alpha05']:.4f}",
            f"{h3['null_asymmetric_pdrop050_pos_mean_skewed']['p_signflip_descriptive_alpha05']:.4f}",
            f"{h3['asymmetric_mean_null_alden_counterexample_pdrop090']['p_signflip_descriptive_alpha05']:.4f}",
            f"{h3['target_2.5x_uncond0.50_ratio0.40_pP0.96_pG0.95_pU0.75']['p_composite_pass_iid']:.4f}",
            f"{h3['target_2.5x_uncond0.50_ratio0.40_pP0.96_pG0.95_pU0.75']['p_composite_pass_shared_diff']:.4f}",
            f"{h3['strong_4x_uncond0.50_ratio0.25_pP0.96_pG0.95_pU0.75']['p_composite_pass_shared_diff']:.4f}",
            f"{h1['null_sensitivity_high_logit_sd1.00_p0.15']['p_perm_alpha05']:.4f}",
            f"{h1['pRand_0.05_delta_0.30']['p_exploratory_rule_pass']:.4f}",
            f"{h2['null_sensitivity_sd0.50_lr3.3_la3.30']['p_perm_alpha05']:.4f}",
            f"{h2['strong_lp3.4_lr3.2_la1.00']['p_exploratory_rule_pass']:.4f}",
        ):
            self.assertIn(val, self.design, f"Power value {val} missing from design")
        for tok in (
            "11-07", "Zero edited model weight checkpoints saved",
            "1,568", "96,464", "6,271.79 s", "92%` fill",
            "1,536", "136,448", "756", "1,592", "142,592", "816",
            "936", "968", "~5.3 CU", "~6.0 CU", "~2.9 CU", "~3.2 CU", "559", "583", "623", "1,350",
        ):
            self.assertIn(tok, self.design, f"Budget/policy token {tok!r} missing from design")


if __name__ == "__main__":
    unittest.main(verbosity=2)
