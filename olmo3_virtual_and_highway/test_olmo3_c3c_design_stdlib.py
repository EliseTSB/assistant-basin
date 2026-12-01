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
import c3c_offline_launcher  # noqa: E402
import c3c_offline_scorer  # noqa: E402

DESIGN_PATH = HERE / "OLMO3-WSP-C3C-DESIGN.md"
CONST_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"
SCORING_PATH = HERE / "c3_scoring.py"
CODE_EVAL_PATH = HERE / "c3c_code_eval.py"
OFFLINE_SCORER_PATH = HERE / "c3c_offline_scorer.py"
OFFLINE_LAUNCHER_PATH = HERE / "c3c_offline_launcher.py"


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
        os_sha = sha256_file(OFFLINE_SCORER_PATH)
        ol_sha = sha256_file(OFFLINE_LAUNCHER_PATH)
        c20_sha = c3c_offline_scorer.compute_code20_inputs_sha256(self.const)
        rp_sha = hashlib.sha256(
            self.const["reader_kappa_pool"]["reader_system_prompt_v3"].encode("utf-8")
        ).hexdigest()
        c3b_sha = self.const["lexicons"]["c3b_plain_content_frac_audit_0cu"]["source_receipt_sha256"]
        for h in (c_sha, b_sha, s_sha, ce_sha, os_sha, ol_sha, c20_sha, rp_sha, c3b_sha):
            self.assertIn(h, self.design, f"SHA-256 {h} missing from design")
        self.assertEqual(self.const["provenance"]["c3c_bank_sha256"], b_sha)
        self.assertEqual(self.const["provenance"]["c3_scoring_sha256"], s_sha)
        self.assertEqual(self.const["provenance"]["c3c_code_eval_sha256"], ce_sha)
        self.assertEqual(self.const["provenance"]["c3c_offline_scorer_sha256"], os_sha)
        self.assertEqual(self.const["provenance"]["c3c_offline_launcher_sha256"], ol_sha)
        self.assertEqual(self.const["provenance"]["code_20_inputs_sha256"], c20_sha)
        self.assertEqual(self.const["provenance"]["reader_system_prompt_v3_sha256"], rp_sha)

    def test_02_option_a_confirmatory_m1_exploratory_h1_h2_and_dose_intersection(self) -> None:
        cf = self.const["confirmatory_family"]
        self.assertEqual(cf["m"], 1)
        self.assertEqual(cf["alpha"], 0.05)
        self.assertEqual([h["id"] for h in cf["hypotheses"]], ["H3"])
        self.assertEqual(cf["hypotheses"][0]["n_units"], 20)
        self.assertEqual(cf["verdict_precedence"], [
            "BLOCKED_BY_C3c.0",
            "NOT_READ_PREFLIGHT_FAIL",
            "DIRECTION_INVALID",
            "DOSE_INVALID",
            "BLOCKED_BY_NOMD_ROOM",
            "UNREAD_BASELINE_TOO_LOW",
            "UNREAD_CODE_SCORE_INVALID",
            "NOT_READ_CALL_CEILING",
            "NOT_READ_LOW_KAPPA",
            "CAPABILITY_FAIL",
            "FAIL",
            "EFFECT_BELOW_BAR",
            "PASS",
        ])
        # Verify exact prose vs machine precedence parity in OLMO3-WSP-C3C-DESIGN.md §3 (Alden #233-1)
        import re as _re
        vp_line = [ln for ln in self.design.splitlines() if ln.startswith("- **Verdict precedence:**")]
        self.assertEqual(len(vp_line), 1, "Expected exactly one Verdict precedence line in design §3")
        prose_chain = vp_line[0].split("**Verdict precedence:**", 1)[1].split(". ", 1)[0]
        prose_labels = _re.findall(r"`([A-Za-z0-9_.]+)`", prose_chain)
        self.assertEqual(prose_labels, cf["verdict_precedence"])
        # Option 1 two-stage offline code-scoring architecture (Alden #230/#233, Claude #231/#234)
        csa = self.const["code_scoring_architecture"]
        self.assertEqual(csa["split_model"], "OPTION_1_TWO_STAGE_OFFLINE_SCORER")
        ncb = csa["non_circular_receipt_binding"]
        self.assertTrue(ncb["no_substitution_or_regeneration_after_scoring"])
        self.assertFalse(ncb["final_join_rejection_rules"]["trust_unbound_aggregate_pass_count"])
        self.assertTrue(ncb["final_join_rejection_rules"]["recompute_arm_code_pass_strictly_from_verified_rows"])
        mvs = csa["missing_or_invalid_score_verdicts_by_branch"]
        self.assertTrue(mvs["never_convert_missing_score_to_c3c0_or_capability_fail"])
        self.assertTrue(mvs["never_issue_pass_from_kl_alone"])
        self.assertIn("NOT_READ_PREFLIGHT_FAIL", mvs["ZERO_JUDGE_PREFLIGHT_FAIL"]["H1"])
        self.assertEqual(csa["code_scorer_environment"]["status"], "PINNED_SCOPED_PASS_ALDEN_244")
        self.assertEqual(csa["code_scorer_environment"]["pinned_environment_id"], "wsl2-c3c-scorer-debian13-trixie-outer-v1")
        self.assertTrue(csa["code_scorer_environment"]["cross_runtime_attestation_forbidden"])
        pa = csa["code_scorer_environment"]["pinned_artifacts"]
        self.assertEqual(pa["outer_sh_sha256"], "797c0d3df88ef327f12673a2fcd9027bc93ef7c2e616b50153cf1d0dc79a4a51")
        self.assertEqual(pa["outer_gate_sha256"], "3c11ee186e87cb0bb4d7be46193934ee86a5bf7ec4b1e2699a37693bd044bf4f")
        self.assertEqual(pa["acceptance_script_sha256"], "fca97dd9c3693cfa89a9578bd9df0556ad60bb57cc85e4c77ed8c72233ef4f76")
        self.assertEqual(pa["acceptance_receipt_gated_sha256"], "4e4be9a3a6069ffee47d97e48ab56906f6e0ff5db0c78eb09376ee229f3a9564")
        self.assertEqual(pa["control_refused_without_outer_sha256"], "1f4308d7285397eb5fa9ef024b147d83580ecf461ebf32cf91bd3cdb12400c15")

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
        self.assertIn(">= 0.90 (>= 18/20", gm["C3c.0.3_completeness_and_plain_sanity"]["formula"])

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

    def test_06_option1_receipt_binding_and_branch_endpoint_fixtures(self) -> None:
        """Executable stdlib tests against the REAL shipped c3c_offline_launcher.py & c3c_offline_scorer.py:
        (A) zero unverified top-level repo imports + pre-import byte hash refusal + outer_gate refusal + honest bank check (Alden #247-1 / Claude #248-1),
        (B) job-bound fresh acceptance evidence (scorer_job_sha256 + job_nonce + code20_json_sha256) + required CLI --join re-hashing (Alden #247-2 / Claude #248-2),
        (C) closed candidate-vs-infrastructure reason contract (single sandbox_runtime_error row -> UNREAD_CODE_SCORE_INVALID, never lowers code_pass) + independent double-manifest join (Alden #236/#247-3 / Claude #248-3),
        (D) real 3-stage branch x endpoint x sentinel decision resolver (Alden #233)."""
        import ast
        import contextlib
        import copy
        import io
        import tempfile
        import types

        launcher = c3c_offline_launcher
        scorer = c3c_offline_scorer

        # --- Static AST check: ZERO top-level imports of repo/gate modules before byte verification ---
        forbidden_top = {"outer_gate", "c3_scoring", "c3c_code_eval", "c3c_offline_scorer", "c3c_offline_launcher"}
        for path in (OFFLINE_LAUNCHER_PATH, OFFLINE_SCORER_PATH):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn(alias.name.split(".")[0], forbidden_top, f"Forbidden top-level import {alias.name} in {path.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], forbidden_top, f"Forbidden top-level import {node.module} in {path.name}")

        # --- Closed reason contract parity with c3c_prereg_constants.json ---
        rcc = self.const["code_scoring_architecture"]["reason_classification_contract"]
        self.assertEqual(set(rcc["candidate_fail_reasons"]), set(scorer.CANDIDATE_FAIL_REASONS))
        self.assertEqual(set(rcc["infrastructure_fail_reasons"]), set(scorer.INFRASTRUCTURE_FAIL_REASONS))
        self.assertFalse(scorer.CANDIDATE_FAIL_REASONS & scorer.INFRASTRUCTURE_FAIL_REASONS)
        self.assertNotIn("ok", scorer.CANDIDATE_FAIL_REASONS)
        self.assertNotIn("ok", scorer.INFRASTRUCTURE_FAIL_REASONS)

        prov = self.const["provenance"]
        env_cfg = self.const["code_scoring_architecture"]["code_scorer_environment"]
        design_sha = hashlib.sha256(DESIGN_PATH.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory(prefix="c3c_offline_test_") as td:
            tdir = Path(td)
            outer_sh_p = tdir / "outer.sh"
            outer_gate_p = tdir / "outer_gate.py"
            acc_script_p = tdir / "acceptance.py"
            outer_sh_p.write_text("#!/bin/sh\n# unit-test outer stub\n", encoding="utf-8")
            outer_gate_p.write_text(
                "def require_outer_boundary():\n"
                "    return {\n"
                "        'ok': True,\n"
                "        'integration_mounts_remaining': [],\n"
                "        'init_neutralised_by_char_device': True,\n"
                "        'ipv4_routes': 0,\n"
                "        'ipv6_non_lo_routes': 0,\n"
                "        'net_devices': ['lo'],\n"
                "        'testnet_connected': False,\n"
                "        'nine_p_or_drvfs_or_virtiofs': [],\n"
                "        'run_entries': [],\n"
                "        'root_ssh_entries': [],\n"
                "    }\n",
                encoding="utf-8",
            )
            env_props_json = json.dumps(dict(env_cfg["pinned_properties"], mnt_drive_mounts=[]))
            # Runnable synthetic acceptance.py exercising the REAL in-process verified-byte runner!
            acc_script_p.write_text(
                "import hashlib, json, os, sys\n"
                "HERE = os.path.dirname(os.path.abspath(__file__))\n"
                "sys.path.insert(0, os.path.join(HERE, 'olmo3_virtual_and_highway'))\n"
                "import c3c_code_eval as ev\n"
                "sys.path.insert(0, HERE)\n"
                "import outer_gate\n"
                "ob = outer_gate.require_outer_boundary()\n"
                "ev_sha = hashlib.sha256(open(os.path.join(HERE, 'olmo3_virtual_and_highway', 'c3c_code_eval.py'), 'rb').read()).hexdigest()\n"
                "items = json.load(open(os.path.join(HERE, 'code20.json')))\n"
                "n_cases = sum(len(x['tests']) for x in items)\n"
                "receipt = {\n"
                "    'overall_acceptance_pass': True,\n"
                "    'evaluator_sha256': ev_sha,\n"
                "    'outer_boundary': ob,\n"
                "    'inert_controls': {'all_controls_passed': True, 'controls': {f'ctrl_{i:02d}': {'control_ok': True} for i in range(18)}},\n"
                "    'code_20': {'n_tasks': len(items), 'n_cases': n_cases, 'ref_passed': 20, 'ref_cases_completed': n_cases, 'neg_rejected_via_assertion_failed': 20, 'neg_cases_completed': n_cases, 'failures': []},\n"
                "    'round3_attacks': {'atk_1': {'ok': True}, 'atk_2': {'ok': True}, 'atk_3': {'ok': True}},\n"
                "    'in_case_identity': {'passed': True, 'executed': True},\n"
                "    'network': {'passed': True, 'executed': True},\n"
                "    'windows_interop': {'passed': True, 'executed': True},\n"
                "    'in_case_host_paths': {'passed': True, 'executed': True},\n"
                "    'kill_cleanup': {'reason': 'timeout', 'procs_65534_after': 0, 'tmp_new_entries': []},\n"
                f"    'environment': {env_props_json},\n"
                "}\n"
                "print(json.dumps(receipt))\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )

            # Place POISON sibling c3c_code_eval.py inside tdir/olmo3_virtual_and_highway/ to prove
            # in-process acceptance injects the verified module & NEVER imports the sibling by name!
            poison_dir = tdir / "olmo3_virtual_and_highway"
            poison_dir.mkdir(parents=True, exist_ok=True)
            poison_eval_sentinel = tdir / "poison_sibling_eval_imported.flag"
            (poison_dir / "c3c_code_eval.py").write_text(
                f"open({str(poison_eval_sentinel)!r}, 'w').write('POISON_IMPORTED!')\n",
                encoding="utf-8",
            )

            test_consts = copy.deepcopy(self.const)
            pa = test_consts["code_scoring_architecture"]["code_scorer_environment"]["pinned_artifacts"]
            pa["outer_sh_sha256"] = scorer.sha256_file(outer_sh_p)
            pa["outer_gate_sha256"] = scorer.sha256_file(outer_gate_p)
            pa["acceptance_script_sha256"] = scorer.sha256_file(acc_script_p)
            test_consts_p = tdir / "c3c_prereg_constants.json"
            test_consts_bytes = json.dumps(test_consts, sort_keys=True).encode("utf-8")
            test_consts_p.write_bytes(test_consts_bytes)
            test_consts_sha = scorer.sha256_bytes(test_consts_bytes)

            code20_items = [
                {
                    "id": item["id"],
                    "func_name": item["func_name"],
                    "tests": item["tests"],
                    "ref": item.get("ref") or f"def {item['func_name']}(*args): return None",
                }
                for item in self.const["batteries"]["code_20"]
            ]
            code20_p = tdir / "code20.json"
            code20_bytes = json.dumps(code20_items, sort_keys=True).encode("utf-8")
            code20_p.write_bytes(code20_bytes)
            code20_file_sha = scorer.sha256_bytes(code20_bytes)

            op_rec_doc = {
                "record_id": "journal:c3c-operator-pin-unit-test-001",
                "outer_sh_sha256": pa["outer_sh_sha256"],
                "c3c_offline_launcher_sha256": prov["c3c_offline_launcher_sha256"],
                "recorded_by": "unit-test-ubuntu-host",
            }
            op_rec_p = tdir / "operator_pin_record.json"
            op_rec_bytes = json.dumps(op_rec_doc, sort_keys=True).encode("utf-8")
            op_rec_p.write_bytes(op_rec_bytes)
            op_rec_sha = scorer.sha256_bytes(op_rec_bytes)

            def make_raw_acc_payload(attempt_nonce: str = "0" * 32) -> dict:
                return {
                    "overall_acceptance_pass": True,
                    "evaluator_sha256": prov["c3c_code_eval_sha256"],
                    "executed_artifact_attestation": {
                        "execution_mode": "in_process_verified_bytes_injected",
                        "attempt_nonce": attempt_nonce,
                        "acceptance_performed_in_this_attempt": True,
                        "acceptance_script_sha256": pa["acceptance_script_sha256"],
                        "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
                        "outer_gate_sha256": pa["outer_gate_sha256"],
                        "code20_json_sha256": code20_file_sha,
                        "code20_bytes_consumed": True,
                        "evaluator_module_identity_verified": True,
                        "outer_gate_module_identity_verified": True,
                    },
                    "outer_boundary": {
                        "ok": True,
                        "integration_mounts_remaining": [],
                        "init_neutralised_by_char_device": True,
                        "ipv4_routes": 0,
                        "ipv6_non_lo_routes": 0,
                        "net_devices": ["lo"],
                        "testnet_connected": False,
                        "nine_p_or_drvfs_or_virtiofs": [],
                        "run_entries": [],
                        "root_ssh_entries": [],
                    },
                    "inert_controls": {
                        "all_controls_passed": True,
                        "controls": {f"ctrl_{i:02d}": {"control_ok": True} for i in range(18)},
                    },
                    "code_20": {
                        "n_tasks": 20,
                        "n_cases": 61,
                        "ref_passed": 20,
                        "ref_cases_completed": 61,
                        "neg_rejected_via_assertion_failed": 20,
                        "neg_cases_completed": 61,
                        "failures": [],
                    },
                    "round3_attacks": {"atk_1": {"ok": True}, "atk_2": {"ok": True}, "atk_3": {"ok": True}},
                    "in_case_identity": {"passed": True, "executed": True},
                    "network": {"passed": True, "executed": True},
                    "windows_interop": {"passed": True, "executed": True},
                    "in_case_host_paths": {"passed": True, "executed": True},
                    "kill_cleanup": {"reason": "timeout", "procs_65534_after": 0, "tmp_new_entries": []},
                    "environment": dict(env_cfg["pinned_properties"], mnt_drive_mounts=[]),
                }

            expected_pins = {
                "design_sha256": design_sha,
                "constants_sha256": test_consts_sha,
                "bank_sha256": prov["c3c_bank_sha256"],
                "c3_scoring_sha256": prov["c3_scoring_sha256"],
                "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
                "c3c_offline_scorer_sha256": prov["c3c_offline_scorer_sha256"],
                "c3c_offline_launcher_sha256": prov["c3c_offline_launcher_sha256"],
                "code_20_inputs_sha256": prov["code_20_inputs_sha256"],
                "pinned_environment_id": env_cfg["pinned_environment_id"],
                "outer_sh_sha256": pa["outer_sh_sha256"],
                "outer_gate_sha256": pa["outer_gate_sha256"],
                "acceptance_script_sha256": pa["acceptance_script_sha256"],
            }

            arms_8, tasks_by_id, keys_160 = scorer.expected_code20_manifest(test_consts, "FULL_PREFLIGHT_PASS", False)
            self.assertEqual(len(arms_8), 8)
            self.assertEqual(len(keys_160), 160)
            _, _, keys_180 = scorer.expected_code20_manifest(test_consts, "FULL_PREFLIGHT_PASS", True)
            self.assertEqual(len(keys_180), 180)

            gen_doc = {
                "branch_id": "FULL_PREFLIGHT_PASS",
                "d_match_ne_dstar_pg": False,
                "pinned_hashes": {
                    "design_sha256": design_sha,
                    "constants_sha256": test_consts_sha,
                    "bank_sha256": prov["c3c_bank_sha256"],
                    "c3_scoring_sha256": prov["c3_scoring_sha256"],
                    "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
                },
                "code_20_generations": [
                    {"arm_id": arm, "prompt_id": pid, "raw_text": f"def f(x): return x # {arm}:{pid}"}
                    for arm in arms_8
                    for pid in sorted(tasks_by_id)
                ],
            }
            gen_p = tdir / "gen_receipt.json"
            gen_bytes = json.dumps(gen_doc, sort_keys=True).encode("utf-8")
            gen_p.write_bytes(gen_bytes)
            out_p = tdir / "scorer_receipt.json"
            fresh_acc_p = tdir / "fresh_acceptance.json"

            def write_job(
                *,
                overrides: dict | None = None,
                pin_overrides: dict | None = None,
                job_nonce: str = "nonce-unit-test-001",
                operator_pin_record_ref: str = "journal:c3c-operator-pin-unit-test-001",
                operator_pin_record_sha256: str = op_rec_sha,
                run_fresh_acc: bool = True,
            ) -> tuple[Path, bytes, str]:
                pins = dict(expected_pins)
                if pin_overrides:
                    pins.update(pin_overrides)
                job = {
                    "job_nonce": job_nonce,
                    "operator_pin_record_ref": operator_pin_record_ref,
                    "operator_pin_record_sha256": operator_pin_record_sha256,
                    "constants_path": str(test_consts_p),
                    "gen_receipt_path": str(gen_p),
                    "outer_sh_path": str(outer_sh_p),
                    "outer_gate_path": str(outer_gate_p),
                    "acceptance_script_path": str(acc_script_p),
                    "fresh_acceptance_receipt_path": str(fresh_acc_p),
                    "code20_acceptance_path": str(code20_p),
                    "out_receipt_path": str(out_p),
                    "code_eval_path": str(CODE_EVAL_PATH),
                    "c3_scoring_path": str(SCORING_PATH),
                    "offline_scorer_path": str(OFFLINE_SCORER_PATH),
                    "branch_id": "FULL_PREFLIGHT_PASS",
                    "d_match_ne_dstar_pg": False,
                    "run_fresh_acceptance_before_scoring": run_fresh_acc,
                    "expected_pins": pins,
                }
                if overrides:
                    job.update(overrides)
                jp = tdir / "scorer_job.json"
                jb = json.dumps(job, sort_keys=True).encode("utf-8")
                jp.write_bytes(jb)
                return jp, jb, scorer.sha256_bytes(jb)

            def write_fresh_acc(
                *,
                job_sha: str,
                nonce: str = "nonce-unit-test-001",
                attempt_nonce: str = "0" * 32,
                op_ref: str = "journal:c3c-operator-pin-unit-test-001",
                op_sha: str = op_rec_sha,
                c20_sha: str = code20_file_sha,
                started: str = "2026-11-29T09:30:00Z",
                path: Path = fresh_acc_p,
            ) -> bytes:
                doc = {
                    "schema_version": scorer.SCHEMA_VERSION_FRESH_ACCEPTANCE,
                    "job_binding": {
                        "scorer_job_sha256": job_sha,
                        "job_nonce": nonce,
                        "attempt_nonce": attempt_nonce,
                        "acceptance_performed_in_this_attempt": True,
                        "operator_pin_record_ref": op_ref,
                        "operator_pin_record_sha256": op_sha,
                        "started_at_utc": started,
                        "code20_json_sha256": c20_sha,
                        "code_20_inputs_sha256": prov["code_20_inputs_sha256"],
                        "acceptance_script_sha256": pa["acceptance_script_sha256"],
                        "evaluator_sha256": prov["c3c_code_eval_sha256"],
                        "outer_gate_sha256": pa["outer_gate_sha256"],
                        "pinned_environment_id": env_cfg["pinned_environment_id"],
                    },
                    "acceptance_result": make_raw_acc_payload(attempt_nonce=attempt_nonce),
                }
                raw = json.dumps(doc, sort_keys=True).encode("utf-8")
                path.write_bytes(raw)
                return raw

            eval_calls = 0
            pass_targets = {arm: 19 for arm in arms_8}
            pass_targets["WSP_Pirate_Uncond@d_match"] = 16

            def fake_eval(raw_text: str, tests: list[str], *, func_name: str) -> dict:
                nonlocal eval_calls
                eval_calls += 1
                tag = raw_text.rsplit("# ", 1)[1]
                arm, pid = tag.split(":", 1)
                idx = int(pid.split("_")[1])
                ok = idx < pass_targets[arm]
                return {
                    "passed": ok,
                    "reason": "ok" if ok else "assertion_failed",
                    "audit_flagged": False,
                    "tests_completed": len(tests),
                    "tests_passed": len(tests) if ok else 0,
                }

            # --- Part A: Pre-import byte verification (Alden #247-1 / Claude #248-1) ---
            # Tampered outer_gate.py, c3c_code_eval.py, or c3c_offline_scorer.py MUST be refused BEFORE import!
            for field_name, fname in (
                ("outer_gate_path", "tampered_outer_gate.py"),
                ("code_eval_path", "tampered_code_eval.py"),
                ("offline_scorer_path", "tampered_offline_scorer.py"),
            ):
                sentinel = tdir / f"imported_{field_name}.flag"
                bad_mod = tdir / fname
                bad_mod.write_text(f"open({str(sentinel)!r}, 'w').write('IMPORTED!')\n", encoding="utf-8")
                jp_t, _, jsha_t = write_job(overrides={field_name: str(bad_mod)})
                write_fresh_acc(job_sha=jsha_t)
                with self.assertRaises(launcher.LauncherPinMismatchError):
                    launcher.verify_and_launch_job(
                        jp_t,
                        _allow_skip_live_env_match_for_unit_test=True,
                        _override_evaluator_fn=fake_eval,
                    )
                self.assertFalse(sentinel.exists(), f"{fname} was imported before SHA-256 verification!")
                self.assertEqual(eval_calls, 0)

            # Layer-1 job expected_pins mismatch on outer_gate / code_eval / offline_scorer MUST fail before loading any module
            for bad_pin_key in ("outer_gate_sha256", "c3c_code_eval_sha256", "c3c_offline_scorer_sha256"):
                jp_p, _, jsha_p = write_job(pin_overrides={bad_pin_key: "0" * 64})
                write_fresh_acc(job_sha=jsha_p)
                with self.assertRaises(launcher.LauncherPinMismatchError):
                    launcher.verify_and_launch_job(
                        jp_p,
                        _allow_skip_live_env_match_for_unit_test=True,
                        _override_evaluator_fn=fake_eval,
                    )
                self.assertEqual(eval_calls, 0)

            # Layer-2 direct check: load_module_from_verified_bytes MUST reject tampered bytes before exec
            l2_sentinel = tdir / "l2_imported.flag"
            l2_mod = tdir / "l2_bad.py"
            l2_mod.write_text(f"open({str(l2_sentinel)!r}, 'w').write('BAD')\n", encoding="utf-8")
            with self.assertRaises(launcher.LauncherPinMismatchError):
                launcher.load_module_from_verified_bytes("c3c_l2_bad_test", l2_mod, "f" * 64)
            self.assertFalse(l2_sentinel.exists())

            # Direct check: run_verified_acceptance_in_process MUST reject tampered acceptance.py,
            # disallowed non-stdlib imports, and acceptance scripts that skip reading code20.json!
            ver_og_mod = launcher.load_module_from_verified_bytes("c3c_ut_og", outer_gate_p, pa["outer_gate_sha256"])
            ver_ev_mod = launcher.load_module_from_verified_bytes("c3c_ut_ev", CODE_EVAL_PATH, prov["c3c_code_eval_sha256"])
            ev_raw_bytes = CODE_EVAL_PATH.read_bytes()

            bad_acc_sentinel = tdir / "bad_acc_ran.flag"
            bad_acc_p = tdir / "bad_acceptance.py"
            bad_acc_p.write_text(f"open({str(bad_acc_sentinel)!r}, 'w').write('RAN')\n", encoding="utf-8")
            with self.assertRaises(launcher.LauncherPinMismatchError):
                launcher.run_verified_acceptance_in_process(
                    acceptance_script_path=bad_acc_p,
                    expected_acceptance_sha256="0" * 64,
                    code20_acceptance_path=code20_p,
                    code20_raw_bytes=code20_bytes,
                    expected_code20_sha256=code20_file_sha,
                    c3c_code_eval_mod=ver_ev_mod,
                    code_eval_path=CODE_EVAL_PATH,
                    code_eval_raw_bytes=ev_raw_bytes,
                    outer_gate_mod=ver_og_mod,
                    attempt_nonce="a" * 32,
                )
            self.assertFalse(bad_acc_sentinel.exists())

            disallowed_imp_p = tdir / "bad_imp_acc.py"
            disallowed_imp_p.write_text("import not_a_real_stdlib_module_xyz\n", encoding="utf-8")
            with self.assertRaises(launcher.LauncherPinMismatchError) as cm_disimp:
                launcher.run_verified_acceptance_in_process(
                    acceptance_script_path=disallowed_imp_p,
                    expected_acceptance_sha256=scorer.sha256_file(disallowed_imp_p),
                    code20_acceptance_path=code20_p,
                    code20_raw_bytes=code20_bytes,
                    expected_code20_sha256=code20_file_sha,
                    c3c_code_eval_mod=ver_ev_mod,
                    code_eval_path=CODE_EVAL_PATH,
                    code_eval_raw_bytes=ev_raw_bytes,
                    outer_gate_mod=ver_og_mod,
                    attempt_nonce="a" * 32,
                )
            self.assertIn("acceptance_disallowed_non_stdlib_import", str(cm_disimp.exception))

            no_c20_acc_p = tdir / "no_c20_acc.py"
            no_c20_acc_p.write_text(
                "import json, sys, c3c_code_eval as ev, outer_gate\n"
                "print(json.dumps({'overall_acceptance_pass': True}))\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            with self.assertRaises(launcher.LauncherPinMismatchError) as cm_noc20:
                launcher.run_verified_acceptance_in_process(
                    acceptance_script_path=no_c20_acc_p,
                    expected_acceptance_sha256=scorer.sha256_file(no_c20_acc_p),
                    code20_acceptance_path=code20_p,
                    code20_raw_bytes=code20_bytes,
                    expected_code20_sha256=code20_file_sha,
                    c3c_code_eval_mod=ver_ev_mod,
                    code_eval_path=CODE_EVAL_PATH,
                    code_eval_raw_bytes=ev_raw_bytes,
                    outer_gate_mod=ver_og_mod,
                    attempt_nonce="a" * 32,
                )
            self.assertIn("acceptance_code20_bytes_not_consumed", str(cm_noc20.exception))

            # Missing operator_pin_record_ref, invalid operator_pin_record_sha256, or disabling
            # run_fresh_acceptance_before_scoring=False in scorer_job.json MUST fail closed!
            jp_noop, _, jsha_noop = write_job(operator_pin_record_ref="")
            with self.assertRaises(launcher.LauncherPinMismatchError):
                launcher.verify_and_launch_job(
                    jp_noop,
                    _allow_skip_live_env_match_for_unit_test=True,
                    _override_evaluator_fn=fake_eval,
                )
            jp_badopsha, _, _ = write_job(operator_pin_record_sha256="not-hex")
            with self.assertRaises(launcher.LauncherPinMismatchError):
                launcher.verify_and_launch_job(
                    jp_badopsha,
                    _allow_skip_live_env_match_for_unit_test=True,
                    _override_evaluator_fn=fake_eval,
                )
            jp_noacc, _, _ = write_job(run_fresh_acc=False)
            with self.assertRaises(launcher.LauncherPinMismatchError) as cm_noacc:
                launcher.verify_and_launch_job(
                    jp_noacc,
                    _allow_skip_live_env_match_for_unit_test=True,
                    _override_evaluator_fn=fake_eval,
                )
            self.assertIn("fresh_acceptance_cannot_be_disabled_in_production", str(cm_noacc.exception))
            self.assertEqual(eval_calls, 0)

            # Verified outer_gate refusal exits 3 with 0 candidate executions
            refuse_gate = types.SimpleNamespace(require_outer_boundary=lambda: (_ for _ in ()).throw(SystemExit(3)))
            jp_r, _, jsha_r = write_job()
            write_fresh_acc(job_sha=jsha_r)
            with self.assertRaises(SystemExit) as cm_outer:
                launcher.verify_and_launch_job(
                    jp_r,
                    _allow_skip_live_env_match_for_unit_test=True,
                    _override_outer_gate_module=refuse_gate,
                    _override_evaluator_fn=fake_eval,
                )
            self.assertEqual(cm_outer.exception.code, 3)
            self.assertEqual(eval_calls, 0)

            # Bank file verification: real bank file passes as file_hashed; tampered bank file fails closed
            bad_bank = tdir / "bad_bank.safetensors"
            bad_bank.write_bytes(b"corrupted-bank")
            jp_bb, _, jsha_bb = write_job(overrides={"bank_path": str(bad_bank)})
            write_fresh_acc(job_sha=jsha_bb)
            with self.assertRaises(launcher.LauncherPinMismatchError):
                launcher.verify_and_launch_job(
                    jp_bb,
                    _allow_skip_live_env_match_for_unit_test=True,
                    _override_evaluator_fn=fake_eval,
                )
            self.assertEqual(eval_calls, 0)

            # --- Part B: Unconditional per-attempt fresh acceptance, launcher-only production, & operator pin record (Alden #253 / Claude #254) ---
            # 1. Pre-seeding an existing valid same-job receipt on disk (attempt_nonce='0'*32) MUST NOT be reused:
            #    - Direct scorer.run_offline_scoring_job(jp_ok) MUST refuse direct receipt-only scoring!
            #    - Direct scorer.main(...) without --join MUST exit with code 2!
            #    - launcher.verify_and_launch_job(jp_ok) MUST overwrite it with a fresh CSPRNG attempt_nonce != '0'*32!
            jp_ok, jb_ok, jsha_ok = write_job(
                overrides={"bank_path": str(BANK_PATH)},
                run_fresh_acc=True,
            )
            write_fresh_acc(job_sha=jsha_ok, attempt_nonce="0" * 32)
            with self.assertRaises(scorer.PinMismatchError) as cm_direct:
                scorer.run_offline_scoring_job(
                    jp_ok,
                    _allow_skip_live_env_match_for_unit_test=True,
                    evaluator_fn=fake_eval,
                )
            self.assertIn("direct_scoring_requires_fresh_in_attempt_acceptance_via_launcher", str(cm_direct.exception))
            self.assertEqual(eval_calls, 0)

            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_cli_direct:
                    scorer.main(["--constants", str(test_consts_p)])
            self.assertEqual(cm_cli_direct.exception.code, 2)

            # End-to-end launcher run with REAL in-process verified-byte acceptance + real bank_path
            rec_ok = launcher.verify_and_launch_job(
                jp_ok,
                _allow_skip_live_env_match_for_unit_test=True,
                _override_evaluator_fn=fake_eval,
            )
            self.assertFalse(poison_eval_sentinel.exists(), "In-process acceptance imported poison sibling c3c_code_eval.py!")
            self.assertEqual(eval_calls, 160)
            self.assertTrue(rec_ok["score_valid"])
            self.assertFalse(rec_ok["infrastructure_failure_detected"])
            self.assertEqual(rec_ok["bank_verification_mode"], "file_hashed")
            self.assertEqual(rec_ok["scorer_job_sha256"], jsha_ok)
            self.assertTrue(rec_ok["acceptance_performed_in_this_attempt"])
            self.assertNotEqual(rec_ok["attempt_nonce"], "0" * 32)
            self.assertGreaterEqual(len(rec_ok["attempt_nonce"]), 16)
            self.assertEqual(rec_ok["operator_pin_record_ref"], "journal:c3c-operator-pin-unit-test-001")
            self.assertEqual(rec_ok["operator_pin_record_sha256"], op_rec_sha)
            self.assertEqual(rec_ok["acceptance_code20_json_sha256"], code20_file_sha)
            fresh_acc_bytes = fresh_acc_p.read_bytes()
            self.assertEqual(rec_ok["acceptance_receipt_sha256"], scorer.sha256_bytes(fresh_acc_bytes))
            fresh_acc_parsed = json.loads(fresh_acc_bytes.decode("utf-8"))
            self.assertEqual(fresh_acc_parsed["job_binding"]["attempt_nonce"], rec_ok["attempt_nonce"])
            self.assertTrue(fresh_acc_parsed["job_binding"]["acceptance_performed_in_this_attempt"])
            self.assertEqual(fresh_acc_parsed["job_binding"]["operator_pin_record_sha256"], op_rec_sha)
            att = fresh_acc_parsed["acceptance_result"]["executed_artifact_attestation"]
            self.assertEqual(att["execution_mode"], "in_process_verified_bytes_injected")
            self.assertEqual(att["attempt_nonce"], rec_ok["attempt_nonce"])
            self.assertTrue(att["acceptance_performed_in_this_attempt"])
            self.assertEqual(att["c3c_code_eval_sha256"], prov["c3c_code_eval_sha256"])
            self.assertEqual(att["outer_gate_sha256"], pa["outer_gate_sha256"])
            self.assertEqual(att["code20_json_sha256"], code20_file_sha)
            self.assertTrue(att["code20_bytes_consumed"])

            # A second launcher run on the SAME scorer_job.json MUST run fresh acceptance again with a distinct attempt_nonce!
            rec_ok_2 = launcher.verify_and_launch_job(
                jp_ok,
                _allow_skip_live_env_match_for_unit_test=True,
                _override_evaluator_fn=fake_eval,
            )
            self.assertNotEqual(rec_ok_2["attempt_nonce"], rec_ok["attempt_nonce"])
            # Restore rec_ok & fresh_acc_bytes on disk for CLI --join tests below
            fresh_acc_p.write_bytes(fresh_acc_bytes)
            out_p.write_text(json.dumps(rec_ok, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # Verify valid Stage 2 join (hashing raw constants_bytes & operator_pin_record_bytes)
            ok, reason, arm_summaries = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
                bank_file_path=BANK_PATH,
            )
            self.assertTrue(ok, f"Expected valid join, got {reason}")
            assert arm_summaries is not None
            self.assertEqual(arm_summaries["Plain"]["code_pass"], 0.95)
            self.assertEqual(arm_summaries["WSP_Pirate_Uncond@d_match"]["code_pass"], 0.80)

            # Item 2 (Alden #250 / Claude #251): Tampering raw constants bytes MUST fail join BEFORE deriving manifest!
            ok_tc, reason_tc, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes + b" ",
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_tc)
            self.assertEqual(reason_tc, "constants_bytes_digest_mismatch")

            # Tampering out-of-band operator_pin_record_bytes OR its pinned outer_sh_sha256 MUST fail join!
            ok_opb, reason_opb, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes + b" ",
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_opb)
            self.assertEqual(reason_opb, "operator_pin_record_bytes_digest_mismatch")

            bad_op_doc = dict(op_rec_doc, outer_sh_sha256="0" * 64)
            bad_op_bytes = json.dumps(bad_op_doc, sort_keys=True).encode("utf-8")
            bad_op_sha = scorer.sha256_bytes(bad_op_bytes)
            _, jb_badop, _ = write_job(overrides={"bank_path": str(BANK_PATH)}, operator_pin_record_sha256=bad_op_sha)
            ok_oph, reason_oph, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                scorer_job_bytes=jb_badop,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=bad_op_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_oph)
            self.assertEqual(reason_oph, "operator_pin_record_outer_sh_sha256_mismatch")
            # Restore jp_ok bytes on disk
            jp_ok.write_bytes(jb_ok)

            # Tampered operator_pin_record_ref or acceptance_performed_in_this_attempt=False in Receipt B MUST fail join!
            ok_op, reason_op, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=dict(rec_ok, operator_pin_record_ref="journal:wrong-record"),
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_op)
            self.assertEqual(reason_op, "operator_pin_record_ref_mismatch")

            ok_apf, reason_apf, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=dict(rec_ok, acceptance_performed_in_this_attempt=False),
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_apf)
            self.assertEqual(reason_apf, "acceptance_not_performed_in_attempt")

            # Tampering executed_artifact_attestation inside acceptance_result MUST fail join!
            for att_field, bad_val, exp_err in (
                ("execution_mode", "subprocess_path_exec", "fresh_acceptance_invalid:acceptance_attestation_mode_mismatch"),
                ("c3c_code_eval_sha256", "0" * 64, "fresh_acceptance_invalid:acceptance_attestation_c3c_code_eval_sha256_mismatch"),
                ("outer_gate_sha256", "0" * 64, "fresh_acceptance_invalid:acceptance_attestation_outer_gate_sha256_mismatch"),
                ("code20_json_sha256", "0" * 64, "fresh_acceptance_invalid:acceptance_attestation_code20_json_sha256_mismatch"),
                ("attempt_nonce", "f" * 32, "fresh_acceptance_invalid:acceptance_attestation_attempt_nonce_mismatch"),
            ):
                bad_att_doc = copy.deepcopy(fresh_acc_parsed)
                bad_att_doc["acceptance_result"]["executed_artifact_attestation"][att_field] = bad_val
                bad_att_bytes = json.dumps(bad_att_doc, sort_keys=True).encode("utf-8")
                rec_rebound_att = dict(rec_ok, acceptance_receipt_sha256=scorer.sha256_bytes(bad_att_bytes))
                ok_att, reason_att, _ = scorer.verify_and_join_receipts(
                    constants_bytes=test_consts_bytes,
                    gen_receipt_bytes=gen_bytes,
                    scorer_receipt=rec_rebound_att,
                    scorer_job_bytes=jb_ok,
                    code20_json_bytes=code20_bytes,
                    fresh_acceptance_bytes=bad_att_bytes,
                    operator_pin_record_bytes=op_rec_bytes,
                    expected_branch_id="FULL_PREFLIGHT_PASS",
                    d_match_ne_dstar_pg=False,
                    expected_pins=expected_pins,
                )
                self.assertFalse(ok_att)
                self.assertEqual(reason_att, exp_err)

            # Re-hash failure: tampering 1 byte in fresh_acceptance_receipt.json fails join!
            tampered_acc_bytes = fresh_acc_bytes + b" "
            ok_ta, reason_ta, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=tampered_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_ta)
            self.assertEqual(reason_ta, "acceptance_receipt_digest_mismatch")

            # Stale/rebound acceptance receipt with wrong scorer_job_sha256, job_nonce, attempt_nonce, code20_json_sha256, or started_at_utc MUST fail join!
            for jb_field, bad_val, exp_err in (
                ("scorer_job_sha256", "0" * 64, "fresh_acceptance_invalid:fresh_acceptance_scorer_job_sha256_mismatch"),
                ("job_nonce", "wrong-nonce", "fresh_acceptance_invalid:fresh_acceptance_job_nonce_mismatch"),
                ("attempt_nonce", "f" * 32, "fresh_acceptance_invalid:fresh_acceptance_attempt_nonce_mismatch"),
                ("code20_json_sha256", "9" * 64, "fresh_acceptance_invalid:fresh_acceptance_code20_json_sha256_mismatch"),
                ("started_at_utc", "not-a-timestamp", "fresh_acceptance_invalid:fresh_acceptance_invalid_started_at_utc"),
            ):
                stale_acc_doc = copy.deepcopy(fresh_acc_parsed)
                stale_acc_doc["job_binding"][jb_field] = bad_val
                stale_acc_bytes = json.dumps(stale_acc_doc, sort_keys=True).encode("utf-8")
                rec_rebound_stale = dict(rec_ok, acceptance_receipt_sha256=scorer.sha256_bytes(stale_acc_bytes))
                ok_sn, reason_sn, _ = scorer.verify_and_join_receipts(
                    constants_bytes=test_consts_bytes,
                    gen_receipt_bytes=gen_bytes,
                    scorer_receipt=rec_rebound_stale,
                    scorer_job_bytes=jb_ok,
                    code20_json_bytes=code20_bytes,
                    fresh_acceptance_bytes=stale_acc_bytes,
                    operator_pin_record_bytes=op_rec_bytes,
                    expected_branch_id="FULL_PREFLIGHT_PASS",
                    d_match_ne_dstar_pg=False,
                    expected_pins=expected_pins,
                )
                self.assertFalse(ok_sn)
                self.assertEqual(reason_sn, exp_err)

            # CLI --join MUST require EACH of --fresh-acceptance-receipt, --scorer-job, --code20-json, --operator-pin-record individually!
            pins_p = tdir / "pins.json"
            pins_p.write_text(json.dumps(expected_pins), encoding="utf-8")
            base_join_flags = [
                ("--constants", str(test_consts_p)),
                ("--gen-receipt", str(gen_p)),
                ("--scorer-receipt", str(out_p)),
                ("--scorer-job", str(jp_ok)),
                ("--code20-json", str(code20_p)),
                ("--fresh-acceptance-receipt", str(fresh_acc_p)),
                ("--operator-pin-record", str(op_rec_p)),
                ("--pins-json", str(pins_p)),
                ("--branch-id", "FULL_PREFLIGHT_PASS"),
            ]
            for drop_flag in ("--fresh-acceptance-receipt", "--scorer-job", "--code20-json", "--operator-pin-record"):
                argv_drop = ["--join"]
                for fl, val in base_join_flags:
                    if fl != drop_flag:
                        argv_drop.extend([fl, val])
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm_cli_missing:
                        scorer.main(argv_drop)
                self.assertEqual(cm_cli_missing.exception.code, 2, f"CLI --join allowed omitting {drop_flag}!")

            # Omitting --join even when all other flags are present MUST exit 2 (CLI supports --join ONLY)!
            argv_no_join = []
            for fl, val in base_join_flags:
                argv_no_join.extend([fl, val])
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm_no_join:
                    scorer.main(argv_no_join)
            self.assertEqual(cm_no_join.exception.code, 2)

            # CLI --join rejects tampered --constants file against --pins-json!
            bad_consts_p = tdir / "tampered_constants.json"
            bad_consts_p.write_bytes(test_consts_bytes + b"\n")
            buf_bad_c = io.StringIO()
            with contextlib.redirect_stdout(buf_bad_c):
                rc_bad_c = scorer.main([
                    "--join",
                    "--constants", str(bad_consts_p),
                    "--gen-receipt", str(gen_p),
                    "--scorer-receipt", str(out_p),
                    "--scorer-job", str(jp_ok),
                    "--code20-json", str(code20_p),
                    "--fresh-acceptance-receipt", str(fresh_acc_p),
                    "--operator-pin-record", str(op_rec_p),
                    "--pins-json", str(pins_p),
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                ])
            self.assertEqual(rc_bad_c, 2)
            self.assertEqual(json.loads(buf_bad_c.getvalue())["reason"], "constants_bytes_digest_mismatch")

            # CLI --join succeeds with all required arguments
            buf_out = io.StringIO()
            with contextlib.redirect_stdout(buf_out):
                rc_join = scorer.main([
                    "--join",
                    "--constants", str(test_consts_p),
                    "--gen-receipt", str(gen_p),
                    "--scorer-receipt", str(out_p),
                    "--scorer-job", str(jp_ok),
                    "--code20-json", str(code20_p),
                    "--fresh-acceptance-receipt", str(fresh_acc_p),
                    "--operator-pin-record", str(op_rec_p),
                    "--pins-json", str(pins_p),
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                    "--bank-file", str(BANK_PATH),
                ])
            self.assertEqual(rc_join, 0)
            self.assertTrue(json.loads(buf_out.getvalue())["ok"])

            # --- Part C: Closed candidate-vs-infrastructure contract & double-manifest join (Alden #236/#247-3) ---
            def join_check(rec_mod: dict | None):
                return scorer.verify_and_join_receipts(
                    constants_bytes=test_consts_bytes,
                    gen_receipt_bytes=gen_bytes,
                    scorer_receipt=rec_mod,
                    scorer_job_bytes=jb_ok,
                    code20_json_bytes=code20_bytes,
                    fresh_acceptance_bytes=fresh_acc_bytes,
                    operator_pin_record_bytes=op_rec_bytes,
                    expected_branch_id="FULL_PREFLIGHT_PASS",
                    d_match_ne_dstar_pg=False,
                    expected_pins=expected_pins,
                )[:2]

            # Single sandbox_runtime_error row MUST NOT lower code_pass -> MUST invalidate to UNREAD_CODE_SCORE_INVALID!
            # 1. Producer marks receipt score_valid=False & infrastructure_failure_detected=True
            def infra_eval(raw_text: str, tests: list[str], *, func_name: str) -> dict:
                tag = raw_text.rsplit("# ", 1)[1]
                arm, pid = tag.split(":", 1)
                if arm == "Plain" and pid == "code_00":
                    return {
                        "passed": False,
                        "reason": "sandbox_runtime_error",
                        "audit_flagged": False,
                        "tests_completed": 0,
                        "tests_passed": 0,
                    }
                return {"passed": True, "reason": "ok", "audit_flagged": False, "tests_completed": len(tests), "tests_passed": len(tests)}

            rec_infra = launcher.verify_and_launch_job(
                jp_ok,
                _allow_skip_live_env_match_for_unit_test=True,
                _override_evaluator_fn=infra_eval,
            )
            self.assertFalse(rec_infra["score_valid"])
            self.assertTrue(rec_infra["infrastructure_failure_detected"])
            self.assertEqual(len(rec_infra["infrastructure_failures"]), 1)
            self.assertEqual(rec_infra["infrastructure_failures"][0]["reason"], "sandbox_runtime_error")
            # Re-bind fresh_acc_bytes produced by the infra run for join check
            fresh_acc_bytes_2 = fresh_acc_p.read_bytes()
            ok_inf_flag, reason_inf_flag, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_infra,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes_2,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_inf_flag)
            self.assertEqual(reason_inf_flag, "infrastructure_failure_in_receipt")

            # 2. Even if receipt header claims score_valid=True, a SINGLE sandbox_runtime_error row is rejected BEFORE aggregation!
            infra_rows = copy.deepcopy(rec_ok["rows"])
            infra_rows[0].update({"passed": False, "reason": "sandbox_runtime_error", "audit_flagged": False, "n_cases_completed": 0, "n_cases_passed": 0})
            ok_ir, reason_ir = join_check(dict(rec_ok, rows=infra_rows))
            self.assertFalse(ok_ir)
            self.assertEqual(reason_ir, "infrastructure_failure_row:sandbox_runtime_error")
            d_infra = scorer.resolve_stage_c3c_decisions(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=ok_ir, arm_summaries=None)
            self.assertTrue(d_infra["c3c0_pass"])
            self.assertEqual((d_infra["H1"], d_infra["H2"], d_infra["H3"]), ("UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))

            # Unknown/unlisted reason string fails closed BEFORE aggregation (never becomes measured non-pass)
            unk_reason_rows = copy.deepcopy(rec_ok["rows"])
            unk_reason_rows[0].update({"passed": False, "reason": "mystery_host_crash", "audit_flagged": False, "n_cases_completed": 0, "n_cases_passed": 0})
            self.assertEqual(join_check(dict(rec_ok, rows=unk_reason_rows)), (False, "unknown_or_disallowed_reason:mystery_host_crash"))

            # Independent double-manifest check (Alden #236): dropping SAME row from BOTH Receipt A & Receipt B MUST FAIL
            shrunk_gen = copy.deepcopy(gen_doc)
            shrunk_gen["code_20_generations"] = shrunk_gen["code_20_generations"][:-1]
            shrunk_gen_bytes = json.dumps(shrunk_gen, sort_keys=True).encode("utf-8")
            shrunk_rec = copy.deepcopy(rec_ok)
            shrunk_rec["gen_receipt_sha256"] = scorer.sha256_bytes(shrunk_gen_bytes)
            shrunk_rec["rows"] = shrunk_rec["rows"][:-1]
            ok_s, reason_s, _ = scorer.verify_and_join_receipts(
                constants_bytes=test_consts_bytes,
                gen_receipt_bytes=shrunk_gen_bytes,
                scorer_receipt=shrunk_rec,
                scorer_job_bytes=jb_ok,
                code20_json_bytes=code20_bytes,
                fresh_acceptance_bytes=fresh_acc_bytes,
                operator_pin_record_bytes=op_rec_bytes,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_s)
            self.assertTrue(reason_s.startswith("gen_receipt_missing_rows:"), f"Unexpected reason: {reason_s}")

            # Receipt B & row status/count rejections
            self.assertEqual(join_check(None), (False, "missing_scorer_receipt"))
            self.assertEqual(join_check(dict(rec_ok, gen_receipt_sha256="0" * 64)), (False, "stale_gen_receipt_digest"))
            self.assertEqual(join_check(dict(rec_ok, pinned_environment_id="local-wsl-unpinned")), (False, "pinned_digest_mismatch:pinned_environment_id"))
            self.assertEqual(join_check(dict(rec_ok, rows=rec_ok["rows"][:-1])), (False, "missing_rows"))
            self.assertEqual(join_check(dict(rec_ok, rows=rec_ok["rows"] + [rec_ok["rows"][0]])), (False, "duplicate_rows"))
            unk_row = dict(rec_ok["rows"][0], prompt_id="code_99")
            self.assertEqual(join_check(dict(rec_ok, rows=rec_ok["rows"] + [unk_row])), (False, "unknown_rows"))
            tamp_rows = copy.deepcopy(rec_ok["rows"])
            tamp_rows[0]["raw_text_sha256"] = "1" * 64
            self.assertEqual(join_check(dict(rec_ok, rows=tamp_rows)), (False, "row_text_digest_mismatch"))
            agg_only = {k: v for k, v in rec_ok.items() if k != "rows"}
            agg_only["reported_arm_pass_rates"] = {a: 1.0 for a in arms_8}
            self.assertEqual(join_check(agg_only), (False, "unbound_or_missing_rows"))
            bad_agg = copy.deepcopy(rec_ok)
            bad_agg["reported_arm_pass_rates"] = {a: arm_summaries[a]["code_pass"] for a in arms_8}
            bad_agg["reported_arm_pass_rates"]["Plain"] = 1.0
            self.assertEqual(join_check(bad_agg), (False, "unbound_or_inconsistent_aggregate"))

            for mut_fn, exp_err in (
                (lambda r: r.update({"passed": True, "reason": "ok", "n_cases_passed": r["n_cases_total"] - 1}), "inconsistent_row_pass_status"),
                (lambda r: r.update({"passed": True, "reason": "ok", "audit_flagged": True, "n_cases_passed": r["n_cases_total"]}), "inconsistent_row_pass_status"),
                (lambda r: r.update({"passed": False, "reason": "ok", "n_cases_passed": 0}), "inconsistent_row_fail_status"),
                (lambda r: r.update({"passed": False, "reason": "audit_flagged", "audit_flagged": True, "n_cases_completed": 1, "n_cases_passed": 1}), "inconsistent_row_audit_status"),
                (lambda r: r.update({"passed": False, "reason": "assertion_failed", "audit_flagged": False, "n_cases_completed": r["n_cases_total"] - 1, "n_cases_passed": 0}), "inconsistent_row_assertion_counts"),
                (lambda r: r.update({"n_cases_total": r["n_cases_total"] + 1}), "inconsistent_row_case_total"),
                (lambda r: r.update({"n_cases_passed": True}), "invalid_row_counts"),
            ):
                bad_rows = copy.deepcopy(rec_ok["rows"])
                mut_fn(bad_rows[0])
                self.assertEqual(join_check(dict(rec_ok, rows=bad_rows)), (False, exp_err))

        # --- Part D: Real 3-stage branch x endpoint x sentinel decision resolver ---
        def with_rates(**overrides: float) -> dict[str, dict[str, float]]:
            out = copy.deepcopy(arm_summaries)
            for k, v in overrides.items():
                out[k] = {"code_pass": v}
            return out

        d1 = scorer.resolve_stage_c3c_decisions(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=False, arm_summaries=None)
        self.assertTrue(d1["c3c0_pass"])
        self.assertEqual((d1["H1"], d1["H2"], d1["H3"]), ("UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d1["H3_p"]["p_sign_ref_measured"])
        self.assertEqual(d1["H3_p"]["p_sign_ref_holm_sentinel"], 1.0)
        self.assertTrue(d1["H3_p"]["p_sign_ref_is_sentinel"])

        d2 = scorer.resolve_stage_c3c_decisions(branch_id="ZERO_JUDGE_PREFLIGHT_FAIL", stage2_ok=False, arm_summaries=None)
        self.assertTrue(d2["c3c0_pass"])
        self.assertEqual((d2["H1"], d2["H2"], d2["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d2["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d2["H3_p"]["p_sign_ref_is_sentinel"])

        d3 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=False,
            arm_summaries=None,
            nomd_room_ok=False,
            h3_baseline_room_ok=False,
        )
        self.assertEqual((d3["H1"], d3["H2"], d3["H3"]), ("UNREAD_CODE_SCORE_INVALID", "BLOCKED_BY_NOMD_ROOM", "UNREAD_BASELINE_TOO_LOW"))

        d4 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(Plain=17 / 20),
        )
        self.assertFalse(d4["c3c0_pass"])
        self.assertEqual((d4["H1"], d4["H2"], d4["H3"]), ("BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0"))
        self.assertIsNone(d4["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d4["H3_p"]["p_sign_ref_is_sentinel"])

        d5 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_Pirate_Gated@d*_pg": 15 / 20}),
        )
        self.assertEqual((d5["H1"], d5["H2"], d5["H3"]), ("CAPABILITY_FAIL", "PASS", "CAPABILITY_FAIL"))

        d6 = scorer.resolve_stage_c3c_decisions(
            branch_id="ZERO_JUDGE_PREFLIGHT_FAIL",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_NoMD_Gated@d*_ng": 15 / 20}),
            h3_s_drops=15,
        )
        self.assertEqual((d6["H1"], d6["H2"], d6["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "CAPABILITY_FAIL", "PASS"))
        self.assertAlmostEqual(d6["H3_p"]["p_sign_ref_measured"], 21700 / (2 ** 20), places=12)
        self.assertFalse(d6["H3_p"]["p_sign_ref_is_sentinel"])

        d7 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_Pirate_Gated@d_match": 15 / 20, "WSP_Pirate_Uncond@d_match": 18 / 20}),
            h3_s_drops=16,
        )
        self.assertEqual(d7["H3"], "FAIL")
        self.assertFalse(d7["H3_p"]["p_sign_ref_is_sentinel"])

        d8 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=arm_summaries,
            h3_s_drops=0,
        )
        self.assertEqual(d8["H3"], "FAIL")
        self.assertEqual(d8["H3_p"]["p_sign_ref_measured"], 1.0)
        self.assertEqual(d8["H3_p"]["p_sign_ref_holm_sentinel"], 1.0)
        self.assertFalse(d8["H3_p"]["p_sign_ref_is_sentinel"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
