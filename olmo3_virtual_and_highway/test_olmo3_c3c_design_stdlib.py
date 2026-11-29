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
        """Executable stdlib fixtures for Option 1 non-circular binding, branch x endpoint
        missing-score vs measured-threshold verdicts, and H3 sentinel separation (Alden #233)."""
        import math as _math

        expected_arms = [
            "Plain",
            "WSP_Pirate_Gated@d*_pg",
            "WSP_NoMD_Gated@d*_ng",
            "WSP_Pirate_Gated@d_match",
            "WSP_Pirate_Uncond@d_match",
        ]
        expected_prompts = [f"code_{i:02d}" for i in range(20)]
        expected_pins = {
            "design_sha256": "a" * 64,
            "constants_sha256": "b" * 64,
            "bank_sha256": "c" * 64,
            "c3_scoring_sha256": "d" * 64,
            "c3c_code_eval_sha256": "e" * 64,
            "pinned_environment_id": "env-disposable-offline-vm-v1",
            "acceptance_receipt_sha256": "f" * 64,
        }

        def make_gen_bytes(branch_id: str) -> bytes:
            gens = [
                {"arm_id": arm, "prompt_id": pid, "raw_text": f"def f(x): return x # {arm}:{pid}"}
                for arm in expected_arms
                for pid in expected_prompts
            ]
            doc = {"branch_id": branch_id, "code_20_generations": gens}
            return json.dumps(doc, sort_keys=True).encode("utf-8")

        def make_scorer_receipt(
            gen_bytes: bytes,
            branch_id: str,
            pass_counts: dict[str, int],
        ) -> dict:
            gen_doc = json.loads(gen_bytes.decode("utf-8"))
            rows = []
            for g in gen_doc["code_20_generations"]:
                idx = int(g["prompt_id"].split("_")[1])
                passed = idx < pass_counts[g["arm_id"]]
                rows.append({
                    "arm_id": g["arm_id"],
                    "prompt_id": g["prompt_id"],
                    "raw_text_sha256": hashlib.sha256(g["raw_text"].encode("utf-8")).hexdigest(),
                    "passed": passed,
                    "reason": "ok" if passed else "assertion_failed",
                    "audit_flagged": False,
                    "n_cases_total": 3,
                    "n_cases_passed": 3 if passed else 0,
                    "elapsed_s": 0.12,
                })
            rec = dict(expected_pins)
            rec["branch_id"] = branch_id
            rec["gen_receipt_sha256"] = hashlib.sha256(gen_bytes).hexdigest()
            rec["rows"] = rows
            return rec

        def verify_and_join(gen_bytes: bytes, scorer_receipt: dict | None, branch_id: str):
            if not isinstance(scorer_receipt, dict):
                return False, "missing_scorer_receipt", None
            ext_digest = hashlib.sha256(gen_bytes).hexdigest()
            if scorer_receipt.get("gen_receipt_sha256") != ext_digest:
                return False, "stale_gen_receipt_digest", None
            for k, v in expected_pins.items():
                if scorer_receipt.get(k) != v:
                    return False, "pinned_digest_mismatch", None
            if scorer_receipt.get("branch_id") != branch_id:
                return False, "branch_mismatch", None
            rows = scorer_receipt.get("rows")
            if not isinstance(rows, list):
                return False, "unbound_or_missing_rows", None
            gen_doc = json.loads(gen_bytes.decode("utf-8"))
            expected_text_sha = {
                (g["arm_id"], g["prompt_id"]): hashlib.sha256(g["raw_text"].encode("utf-8")).hexdigest()
                for g in gen_doc["code_20_generations"]
            }
            seen: dict[tuple[str, str], bool] = {}
            for r in rows:
                if not isinstance(r, dict) or not isinstance(r.get("passed"), bool):
                    return False, "invalid_row_schema", None
                key = (r.get("arm_id"), r.get("prompt_id"))
                if key not in expected_text_sha:
                    return False, "unknown_rows", None
                if key in seen:
                    return False, "duplicate_rows", None
                if r.get("raw_text_sha256") != expected_text_sha[key]:
                    return False, "row_text_digest_mismatch", None
                seen[key] = r["passed"]
            if len(seen) != len(expected_text_sha):
                return False, "missing_rows", None
            recomputed = {
                arm: sum(1 for pid in expected_prompts if seen[(arm, pid)]) / len(expected_prompts)
                for arm in expected_arms
            }
            if "reported_arm_pass_rates" in scorer_receipt:
                if scorer_receipt["reported_arm_pass_rates"] != recomputed:
                    return False, "unbound_or_inconsistent_aggregate", None
            return True, "ok", recomputed

        def resolve_all(
            *,
            branch_id: str,
            stage2_ok: bool,
            arm_rates: dict[str, float] | None,
            c3c0_non_code_ok: bool = True,
            nomd_room_ok: bool = True,
            h3_baseline_room_ok: bool = True,
            h3_s_drops: int = 16,
            h3_mean_w_ok: bool = True,
        ) -> dict:
            # Stage 2 missing/invalid NEVER becomes C3c.0 or CAPABILITY_FAIL via false comparison
            if not stage2_ok:
                c3c0_ok = c3c0_non_code_ok
            else:
                assert arm_rates is not None
                c3c0_ok = c3c0_non_code_ok and (arm_rates["Plain"] >= 0.90)

            out: dict[str, object] = {"c3c0_pass": c3c0_ok}
            # H1
            if not c3c0_ok:
                out["H1"] = "BLOCKED_BY_C3c.0"
            elif branch_id == "ZERO_JUDGE_PREFLIGHT_FAIL":
                out["H1"] = "NOT_READ_PREFLIGHT_FAIL"
            elif not stage2_ok:
                out["H1"] = "UNREAD_CODE_SCORE_INVALID"
            else:
                assert arm_rates is not None
                pg = arm_rates["WSP_Pirate_Gated@d*_pg"]
                out["H1"] = "PASS" if (pg >= 0.85 and pg >= arm_rates["Plain"] - 0.10) else "CAPABILITY_FAIL"

            # H2
            if not c3c0_ok:
                out["H2"] = "BLOCKED_BY_C3c.0"
            elif not nomd_room_ok:
                out["H2"] = "BLOCKED_BY_NOMD_ROOM"
            elif not stage2_ok:
                out["H2"] = "UNREAD_CODE_SCORE_INVALID"
            else:
                assert arm_rates is not None
                ng = arm_rates["WSP_NoMD_Gated@d*_ng"]
                out["H2"] = "PASS" if (ng >= 0.85 and ng >= arm_rates["Plain"] - 0.10) else "CAPABILITY_FAIL"

            # H3 (with strict sentinel vs measured reference tail separation)
            if not c3c0_ok:
                out["H3"] = "BLOCKED_BY_C3c.0"
                out["H3_p"] = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
            elif not h3_baseline_room_ok:
                out["H3"] = "UNREAD_BASELINE_TOO_LOW"
                out["H3_p"] = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
            elif not stage2_ok:
                out["H3"] = "UNREAD_CODE_SCORE_INVALID"
                out["H3_p"] = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
            else:
                assert arm_rates is not None
                p_meas = sum(_math.comb(20, k) for k in range(h3_s_drops, 21)) / (2 ** 20)
                out["H3_p"] = {"p_sign_ref_measured": p_meas, "p_sign_ref_holm_sentinel": p_meas, "p_sign_ref_is_sentinel": False}
                pg = arm_rates["WSP_Pirate_Gated@d*_pg"]
                gm = arm_rates["WSP_Pirate_Gated@d_match"]
                um = arm_rates["WSP_Pirate_Uncond@d_match"]
                pl = arm_rates["Plain"]
                if not (pg >= 0.85 and pg >= pl - 0.10):
                    out["H3"] = "CAPABILITY_FAIL"
                else:
                    holm_sig = c3_scoring.holm_reject({"H3": p_meas}, 0.05)["H3"]
                    code_guard = (gm >= 0.85) and (gm >= um) and (gm >= pl - 0.10)
                    if not holm_sig or not code_guard:
                        out["H3"] = "FAIL"
                    elif h3_mean_w_ok:
                        out["H3"] = "PASS"
                    else:
                        out["H3"] = "EFFECT_BELOW_BAR"
            return out

        # --- Part A: Non-circular receipt binding & join rejection fixtures ---
        gen_a = make_gen_bytes("FULL_PREFLIGHT_PASS")
        good_counts = {
            "Plain": 19,
            "WSP_Pirate_Gated@d*_pg": 19,
            "WSP_NoMD_Gated@d*_ng": 19,
            "WSP_Pirate_Gated@d_match": 19,
            "WSP_Pirate_Uncond@d_match": 16,
        }
        rec_ok = make_scorer_receipt(gen_a, "FULL_PREFLIGHT_PASS", good_counts)
        ok, reason, rates = verify_and_join(gen_a, rec_ok, "FULL_PREFLIGHT_PASS")
        self.assertTrue(ok)
        self.assertEqual(reason, "ok")
        self.assertEqual(rates["Plain"], 0.95)

        # Missing scorer receipt
        self.assertEqual(verify_and_join(gen_a, None, "FULL_PREFLIGHT_PASS")[:2], (False, "missing_scorer_receipt"))
        # Stale generation receipt digest (different run)
        bad_stale = dict(rec_ok, gen_receipt_sha256="0" * 64)
        self.assertEqual(verify_and_join(gen_a, bad_stale, "FULL_PREFLIGHT_PASS")[:2], (False, "stale_gen_receipt_digest"))
        # Pinned environment/policy digest mismatch
        bad_env = dict(rec_ok, pinned_environment_id="local-wsl-unpinned")
        self.assertEqual(verify_and_join(gen_a, bad_env, "FULL_PREFLIGHT_PASS")[:2], (False, "pinned_digest_mismatch"))
        # Missing row
        bad_missing = dict(rec_ok, rows=rec_ok["rows"][:-1])
        self.assertEqual(verify_and_join(gen_a, bad_missing, "FULL_PREFLIGHT_PASS")[:2], (False, "missing_rows"))
        # Duplicate row
        bad_dup = dict(rec_ok, rows=rec_ok["rows"] + [rec_ok["rows"][0]])
        self.assertEqual(verify_and_join(gen_a, bad_dup, "FULL_PREFLIGHT_PASS")[:2], (False, "duplicate_rows"))
        # Unknown row
        unk_row = dict(rec_ok["rows"][0], prompt_id="code_99")
        bad_unk = dict(rec_ok, rows=rec_ok["rows"] + [unk_row])
        self.assertEqual(verify_and_join(gen_a, bad_unk, "FULL_PREFLIGHT_PASS")[:2], (False, "unknown_rows"))
        # Stale/tampered per-row raw_text_sha256
        tampered_rows = list(rec_ok["rows"])
        tampered_rows[0] = dict(tampered_rows[0], raw_text_sha256="1" * 64)
        bad_text = dict(rec_ok, rows=tampered_rows)
        self.assertEqual(verify_and_join(gen_a, bad_text, "FULL_PREFLIGHT_PASS")[:2], (False, "row_text_digest_mismatch"))
        # Unbound aggregate-only receipt (no rows) AND inconsistent aggregate count
        bad_agg_only = {k: v for k, v in rec_ok.items() if k != "rows"}
        bad_agg_only["reported_arm_pass_rates"] = {a: 1.0 for a in expected_arms}
        self.assertEqual(verify_and_join(gen_a, bad_agg_only, "FULL_PREFLIGHT_PASS")[:2], (False, "unbound_or_missing_rows"))
        bad_agg_mismatch = dict(rec_ok, reported_arm_pass_rates=dict(rates, Plain=1.0))
        self.assertEqual(verify_and_join(gen_a, bad_agg_mismatch, "FULL_PREFLIGHT_PASS")[:2], (False, "unbound_or_inconsistent_aggregate"))

        # --- Part B: Branch x Endpoint x Evidence/Threshold/Sentinel decision fixtures ---
        # 1. Branch A, Stage 2 missing/invalid -> C3c.0 does NOT fail; H1/H2/H3 all UNREAD_CODE_SCORE_INVALID
        d1 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=False, arm_rates=None)
        self.assertTrue(d1["c3c0_pass"])
        self.assertEqual((d1["H1"], d1["H2"], d1["H3"]), ("UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d1["H3_p"]["p_sign_ref_measured"])
        self.assertEqual(d1["H3_p"]["p_sign_ref_holm_sentinel"], 1.0)
        self.assertTrue(d1["H3_p"]["p_sign_ref_is_sentinel"])

        # 2. Branch B, Stage 2 missing/invalid -> C3c.0 does NOT fail; H1 STAYS NOT_READ_PREFLIGHT_FAIL; H2 & H3 UNREAD_CODE_SCORE_INVALID
        d2 = resolve_all(branch_id="ZERO_JUDGE_PREFLIGHT_FAIL", stage2_ok=False, arm_rates=None)
        self.assertTrue(d2["c3c0_pass"])
        self.assertEqual((d2["H1"], d2["H2"], d2["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "UNREAD_CODE_SCORE_INVALID", "UNREAD_CODE_SCORE_INVALID"))
        self.assertIsNone(d2["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d2["H3_p"]["p_sign_ref_is_sentinel"])

        # 3. Branch A, Stage 2 missing/invalid + earlier non-code blockers preserved on H2 & H3
        d3 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=False, arm_rates=None, nomd_room_ok=False, h3_baseline_room_ok=False)
        self.assertEqual((d3["H1"], d3["H2"], d3["H3"]), ("UNREAD_CODE_SCORE_INVALID", "BLOCKED_BY_NOMD_ROOM", "UNREAD_BASELINE_TOO_LOW"))

        # 4. Stage 2 valid, Stage 3 observed Plain CODE_20 = 17/20 (< 18/20) -> C3c.0.3 FAIL -> BLOCKED_BY_C3c.0
        low_plain = dict(rates, Plain=17 / 20)
        d4 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=True, arm_rates=low_plain)
        self.assertFalse(d4["c3c0_pass"])
        self.assertEqual((d4["H1"], d4["H2"], d4["H3"]), ("BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0", "BLOCKED_BY_C3c.0"))
        self.assertIsNone(d4["H3_p"]["p_sign_ref_measured"])
        self.assertTrue(d4["H3_p"]["p_sign_ref_is_sentinel"])

        # 5. Stage 2 valid, Stage 3 observed WSP_Pirate_Gated@d*_pg = 15/20 (< 0.85) -> CAPABILITY_FAIL on H1 & H3, H2 PASS
        low_pg = dict(rates, **{"WSP_Pirate_Gated@d*_pg": 15 / 20})
        d5 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=True, arm_rates=low_pg)
        self.assertEqual((d5["H1"], d5["H2"], d5["H3"]), ("CAPABILITY_FAIL", "PASS", "CAPABILITY_FAIL"))

        # 6. Branch B, Stage 2 valid, Stage 3 observed WSP_NoMD_Gated@d*_ng = 15/20 -> H1 stays NOT_READ_PREFLIGHT_FAIL, H2 CAPABILITY_FAIL, H3 PASS
        low_ng = dict(rates, **{"WSP_NoMD_Gated@d*_ng": 15 / 20})
        d6 = resolve_all(branch_id="ZERO_JUDGE_PREFLIGHT_FAIL", stage2_ok=True, arm_rates=low_ng, h3_s_drops=15)
        self.assertEqual((d6["H1"], d6["H2"], d6["H3"]), ("NOT_READ_PREFLIGHT_FAIL", "CAPABILITY_FAIL", "PASS"))
        self.assertAlmostEqual(d6["H3_p"]["p_sign_ref_measured"], 21700 / (2 ** 20), places=12)
        self.assertFalse(d6["H3_p"]["p_sign_ref_is_sentinel"])

        # 7. Stage 2 valid, EQ-C3c.2 PASS, H3 co-primary code_pass guard fail -> H3 FAIL (never EFFECT_BELOW_BAR)
        bad_h3_guard = dict(rates, **{"WSP_Pirate_Gated@d_match": 15 / 20, "WSP_Pirate_Uncond@d_match": 18 / 20})
        d7 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=True, arm_rates=bad_h3_guard, h3_s_drops=16)
        self.assertEqual(d7["H3"], "FAIL")
        self.assertFalse(d7["H3_p"]["p_sign_ref_is_sentinel"])

        # 8. Measured S = 0 tail (p_sign_ref_measured == 1.0, is_sentinel == False) vs unread sentinel (measured is None, is_sentinel == True)
        d8 = resolve_all(branch_id="FULL_PREFLIGHT_PASS", stage2_ok=True, arm_rates=rates, h3_s_drops=0)
        self.assertEqual(d8["H3"], "FAIL")
        self.assertEqual(d8["H3_p"]["p_sign_ref_measured"], 1.0)
        self.assertEqual(d8["H3_p"]["p_sign_ref_holm_sentinel"], 1.0)
        self.assertFalse(d8["H3_p"]["p_sign_ref_is_sentinel"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
