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
import c3c_offline_scorer  # noqa: E402

DESIGN_PATH = HERE / "OLMO3-WSP-C3C-DESIGN.md"
CONST_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"
SCORING_PATH = HERE / "c3_scoring.py"
CODE_EVAL_PATH = HERE / "c3c_code_eval.py"
OFFLINE_SCORER_PATH = HERE / "c3c_offline_scorer.py"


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
        c20_sha = c3c_offline_scorer.compute_code20_inputs_sha256(self.const)
        rp_sha = hashlib.sha256(
            self.const["reader_kappa_pool"]["reader_system_prompt_v3"].encode("utf-8")
        ).hexdigest()
        c3b_sha = self.const["lexicons"]["c3b_plain_content_frac_audit_0cu"]["source_receipt_sha256"]
        for h in (c_sha, b_sha, s_sha, ce_sha, os_sha, c20_sha, rp_sha, c3b_sha):
            self.assertIn(h, self.design, f"SHA-256 {h} missing from design")
        self.assertEqual(self.const["provenance"]["c3c_bank_sha256"], b_sha)
        self.assertEqual(self.const["provenance"]["c3_scoring_sha256"], s_sha)
        self.assertEqual(self.const["provenance"]["c3c_code_eval_sha256"], ce_sha)
        self.assertEqual(self.const["provenance"]["c3c_offline_scorer_sha256"], os_sha)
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
        """Executable stdlib tests against the REAL shipped c3c_offline_scorer.py:
        (A) fail-closed outer_gate refusal before candidate execution,
        (B) fail-closed pin-mismatch & tampered code20.json refusal before candidate execution,
        (C) real offline producer -> independent double-manifest join & row-inconsistency rejection (Alden #236/#244),
        (D) real 3-stage branch x endpoint x sentinel decision resolver (Alden #233)."""
        import copy
        import tempfile
        import types

        import c3c_offline_scorer as scorer

        prov = self.const["provenance"]
        env_cfg = self.const["code_scoring_architecture"]["code_scorer_environment"]
        design_sha = hashlib.sha256(DESIGN_PATH.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory(prefix="c3c_offline_test_") as td:
            tdir = Path(td)
            outer_sh_p = tdir / "outer.sh"
            outer_gate_p = tdir / "outer_gate.py"
            acc_script_p = tdir / "acceptance.py"
            outer_sh_p.write_text("#!/bin/sh\n# unit-test outer stub\n", encoding="utf-8")
            outer_gate_p.write_text("# unit-test outer_gate stub\n", encoding="utf-8")
            acc_script_p.write_text("# unit-test acceptance stub\n", encoding="utf-8")

            # Portable test constants: keeps all real repo hashes & pinned_environment_id,
            # while pointing outer wrapper/gate/acceptance hashes at our isolated temp stubs.
            test_consts = copy.deepcopy(self.const)
            pa = test_consts["code_scoring_architecture"]["code_scorer_environment"]["pinned_artifacts"]
            pa["outer_sh_sha256"] = scorer.sha256_file(outer_sh_p)
            pa["outer_gate_sha256"] = scorer.sha256_file(outer_gate_p)
            pa["acceptance_script_sha256"] = scorer.sha256_file(acc_script_p)
            test_consts_p = tdir / "c3c_prereg_constants.json"
            test_consts_p.write_text(json.dumps(test_consts, sort_keys=True), encoding="utf-8")
            test_consts_sha = scorer.sha256_file(test_consts_p)

            # Actual CODE_20 acceptance input file matching pinned constants battery (20 tasks, 61 asserts)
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
            code20_p.write_text(json.dumps(code20_items, sort_keys=True), encoding="utf-8")

            # Fresh pre-scoring acceptance receipt matching pinned evaluator & properties
            fresh_acc = {
                "overall_acceptance_pass": True,
                "evaluator_sha256": prov["c3c_code_eval_sha256"],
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
            fresh_acc_p = tdir / "fresh_acceptance.json"
            fresh_acc_p.write_text(json.dumps(fresh_acc, sort_keys=True), encoding="utf-8")
            fresh_acc_sha = scorer.sha256_file(fresh_acc_p)

            expected_pins = {
                "design_sha256": design_sha,
                "constants_sha256": test_consts_sha,
                "bank_sha256": prov["c3c_bank_sha256"],
                "c3_scoring_sha256": prov["c3_scoring_sha256"],
                "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
                "c3c_offline_scorer_sha256": prov["c3c_offline_scorer_sha256"],
                "code_20_inputs_sha256": prov["code_20_inputs_sha256"],
                "pinned_environment_id": env_cfg["pinned_environment_id"],
                "outer_sh_sha256": pa["outer_sh_sha256"],
                "outer_gate_sha256": pa["outer_gate_sha256"],
                "acceptance_script_sha256": pa["acceptance_script_sha256"],
                "acceptance_receipt_sha256": fresh_acc_sha,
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

            def write_job(overrides: dict | None = None, pin_overrides: dict | None = None) -> Path:
                pins = dict(expected_pins)
                if pin_overrides:
                    pins.update(pin_overrides)
                job = {
                    "constants_path": str(test_consts_p),
                    "gen_receipt_path": str(gen_p),
                    "outer_sh_path": str(outer_sh_p),
                    "outer_gate_path": str(outer_gate_p),
                    "acceptance_script_path": str(acc_script_p),
                    "fresh_acceptance_receipt_path": str(fresh_acc_p),
                    "code20_acceptance_path": str(code20_p),
                    "out_receipt_path": str(out_p),
                    "branch_id": "FULL_PREFLIGHT_PASS",
                    "d_match_ne_dstar_pg": False,
                    "expected_pins": pins,
                }
                if overrides:
                    job.update(overrides)
                jp = tdir / "scorer_job.json"
                jp.write_text(json.dumps(job, sort_keys=True), encoding="utf-8")
                return jp

            ok_gate = types.SimpleNamespace(require_outer_boundary=lambda: {"ok": True, "mode": "unit_test"})
            refuse_gate = types.SimpleNamespace(require_outer_boundary=lambda: (_ for _ in ()).throw(SystemExit(3)))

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
                    "tests_passed": len(tests) if ok else 0,
                }

            # --- Part A: Fail-closed outer_gate refusal BEFORE any candidate runs ---
            jp_ok = write_job()
            with self.assertRaises(SystemExit) as cm_outer:
                scorer.run_offline_scoring_job(
                    jp_ok,
                    outer_gate_module=refuse_gate,
                    evaluator_fn=fake_eval,
                    _allow_skip_live_env_match_for_unit_test=True,
                )
            self.assertEqual(cm_outer.exception.code, 3)
            self.assertEqual(eval_calls, 0)

            # --- Part B: Fail-closed pin-mismatch & tampered code20.json refusal BEFORE any candidate runs ---
            for bad_pins in (
                {"constants_sha256": "0" * 64},
                {"outer_sh_sha256": "1" * 64},
                {"pinned_environment_id": "unpinned-local-host"},
                {"acceptance_receipt_sha256": "2" * 64},
            ):
                jp_bad = write_job(pin_overrides=bad_pins)
                with self.assertRaises(scorer.PinMismatchError):
                    scorer.run_offline_scoring_job(
                        jp_bad,
                        outer_gate_module=ok_gate,
                        evaluator_fn=fake_eval,
                        _allow_skip_live_env_match_for_unit_test=True,
                    )
                self.assertEqual(eval_calls, 0)

            # Tampered code20.json acceptance input file -> refused with 0 candidate executions
            bad_code20 = copy.deepcopy(code20_items)
            bad_code20[0]["tests"] = bad_code20[0]["tests"][:-1]
            bad_code20_p = tdir / "bad_code20.json"
            bad_code20_p.write_text(json.dumps(bad_code20), encoding="utf-8")
            jp_bad_c20 = write_job(overrides={"code20_acceptance_path": str(bad_code20_p)})
            with self.assertRaises(scorer.PinMismatchError):
                scorer.run_offline_scoring_job(
                    jp_bad_c20,
                    outer_gate_module=ok_gate,
                    evaluator_fn=fake_eval,
                    _allow_skip_live_env_match_for_unit_test=True,
                )
            self.assertEqual(eval_calls, 0)

            # --- Part C: Real producer -> non-circular double-manifest join & row consistency rejections ---
            jp_ok = write_job()
            rec_ok = scorer.run_offline_scoring_job(
                jp_ok,
                outer_gate_module=ok_gate,
                evaluator_fn=fake_eval,
                _allow_skip_live_env_match_for_unit_test=True,
            )
            self.assertEqual(eval_calls, 160)
            self.assertEqual(len(rec_ok["rows"]), 160)
            self.assertTrue(out_p.is_file())

            ok, reason, arm_summaries = scorer.verify_and_join_receipts(
                constants=test_consts,
                gen_receipt_bytes=gen_bytes,
                scorer_receipt=rec_ok,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
                fresh_acceptance_receipt=fresh_acc,
            )
            self.assertTrue(ok, f"Expected valid join, got {reason}")
            self.assertEqual(reason, "ok")
            assert arm_summaries is not None
            self.assertEqual(arm_summaries["Plain"]["code_pass"], 0.95)
            self.assertEqual(arm_summaries["WSP_Pirate_Uncond@d_match"]["code_pass"], 0.80)

            # Independent double-manifest check (Alden #236): dropping the SAME row from BOTH Receipt A & Receipt B MUST FAIL
            shrunk_gen = copy.deepcopy(gen_doc)
            shrunk_gen["code_20_generations"] = shrunk_gen["code_20_generations"][:-1]
            shrunk_gen_bytes = json.dumps(shrunk_gen, sort_keys=True).encode("utf-8")
            shrunk_rec = copy.deepcopy(rec_ok)
            shrunk_rec["gen_receipt_sha256"] = scorer.sha256_bytes(shrunk_gen_bytes)
            shrunk_rec["rows"] = shrunk_rec["rows"][:-1]
            ok_s, reason_s, _ = scorer.verify_and_join_receipts(
                constants=test_consts,
                gen_receipt_bytes=shrunk_gen_bytes,
                scorer_receipt=shrunk_rec,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                expected_pins=expected_pins,
            )
            self.assertFalse(ok_s)
            self.assertTrue(reason_s.startswith("gen_receipt_missing_rows:"), f"Unexpected reason: {reason_s}")

            # 9 Receipt B rejection cases
            def join_check(rec_mod: dict | None):
                return scorer.verify_and_join_receipts(
                    constants=test_consts,
                    gen_receipt_bytes=gen_bytes,
                    scorer_receipt=rec_mod,
                    expected_branch_id="FULL_PREFLIGHT_PASS",
                    d_match_ne_dstar_pg=False,
                    expected_pins=expected_pins,
                )[:2]

            self.assertEqual(join_check(None), (False, "missing_scorer_receipt"))
            self.assertEqual(join_check(dict(rec_ok, gen_receipt_sha256="0" * 64)), (False, "stale_gen_receipt_digest"))
            self.assertEqual(
                join_check(dict(rec_ok, pinned_environment_id="local-wsl-unpinned")),
                (False, "pinned_digest_mismatch:pinned_environment_id"),
            )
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

            # 6 row status/count inconsistency rejections BEFORE aggregation (Alden #236)
            for mut_fn, exp_err in (
                (lambda r: r.update({"passed": True, "reason": "ok", "n_cases_passed": r["n_cases_total"] - 1}), "inconsistent_row_pass_status"),
                (lambda r: r.update({"passed": True, "reason": "ok", "audit_flagged": True, "n_cases_passed": r["n_cases_total"]}), "inconsistent_row_pass_status"),
                (lambda r: r.update({"passed": False, "reason": "ok", "n_cases_passed": 0}), "inconsistent_row_fail_status"),
                (lambda r: r.update({"passed": False, "reason": "audit_flagged", "audit_flagged": True, "n_cases_passed": 1}), "inconsistent_row_audit_status"),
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

        # 1. Branch A, Stage 2 missing/invalid -> C3c.0 does NOT fail; H1/H2/H3 all UNREAD_CODE_SCORE_INVALID
        d1 = scorer.resolve_stage_c3c_decisions(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=False, arm_summaries=None)
        self.assertTrue(d1["c3c0_pass"])
        self.assertEqual((d1["H1"], d1["H2"], d1["H3"]), ("UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d1["H3_p"]["p_sign_ref_measured"])
        self.assertEqual(d1["H3_p"]["p_sign_ref_holm_sentinel"], 1.0)
        self.assertTrue(d1["H3_p"]["p_sign_ref_is_sentinel"])

        # 2. Branch B, Stage 2 missing/invalid -> C3c.0 does NOT fail; H1 STAYS NOT_READ_PREFLIGHT_FAIL; H2 & H3 UNREAD_CODE_SCORE_INVALID
        d2 = scorer.resolve_stage_c3c_decisions(branch_id="ZERO_JUDGE_PREFLIGHT_FAIL", stage2_ok=False, arm_summaries=None)
        self.assertTrue(d2["c3c0_pass"])
        self.assertEqual((d2["H1"], d2["H2"], d2["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d2["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d2["H3_p"]["p_sign_ref_is_sentinel"])

        # 3. Branch A, Stage 2 missing/invalid + earlier non-code blockers preserved on H2 & H3
        d3 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=False,
            arm_summaries=None,
            nomd_room_ok=False,
            h3_baseline_room_ok=False,
        )
        self.assertEqual((d3["H1"], d3["H2"], d3["H3"]), ("UNREAD_CODE_SCORE_INVALID", "BLOCKED_BY_NOMD_ROOM", "UNREAD_BASELINE_TOO_LOW"))

        # 4. Stage 2 valid, Stage 3 observed Plain CODE_20 = 17/20 (< 18/20) -> C3c.0.3 FAIL -> BLOCKED_BY_C3c.0
        d4 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(Plain=17 / 20),
        )
        self.assertFalse(d4["c3c0_pass"])
        self.assertEqual((d4["H1"], d4["H2"], d4["H3"]), ("BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0"))
        self.assertIsNone(d4["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d4["H3_p"]["p_sign_ref_is_sentinel"])

        # 5. Stage 2 valid, Stage 3 observed WSP_Pirate_Gated@d*_pg = 15/20 (< 0.85) -> CAPABILITY_FAIL on H1 & H3, H2 PASS
        d5 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_Pirate_Gated@d*_pg": 15 / 20}),
        )
        self.assertEqual((d5["H1"], d5["H2"], d5["H3"]), ("CAPABILITY_FAIL", "PASS", "CAPABILITY_FAIL"))

        # 6. Branch B, Stage 2 valid, Stage 3 observed WSP_NoMD_Gated@d*_ng = 15/20 -> H1 stays NOT_READ_PREFLIGHT_FAIL, H2 CAPABILITY_FAIL, H3 PASS
        d6 = scorer.resolve_stage_c3c_decisions(
            branch_id="ZERO_JUDGE_PREFLIGHT_FAIL",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_NoMD_Gated@d*_ng": 15 / 20}),
            h3_s_drops=15,
        )
        self.assertEqual((d6["H1"], d6["H2"], d6["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "CAPABILITY_FAIL", "PASS"))
        self.assertAlmostEqual(d6["H3_p"]["p_sign_ref_measured"], 21700 / (2 ** 20), places=12)
        self.assertFalse(d6["H3_p"]["p_sign_ref_is_sentinel"])

        # 7. Stage 2 valid, EQ-C3c.2 PASS, H3 co-primary code_pass guard fail -> H3 FAIL (never EFFECT_BELOW_BAR)
        d7 = scorer.resolve_stage_c3c_decisions(
            branch_id="FULL_PREFLIGHT_PASS",
            stage2_ok=True,
            arm_summaries=with_rates(**{"WSP_Pirate_Gated@d_match": 15 / 20, "WSP_Pirate_Uncond@d_match": 18 / 20}),
            h3_s_drops=16,
        )
        self.assertEqual(d7["H3"], "FAIL")
        self.assertFalse(d7["H3_p"]["p_sign_ref_is_sentinel"])

        # 8. Measured S = 0 tail (p_sign_ref_measured == 1.0, is_sentinel == False) vs unread sentinel (measured is None, is_sentinel == True)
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
