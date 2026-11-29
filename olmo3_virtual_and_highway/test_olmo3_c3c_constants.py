#!/usr/bin/env python3
"""test_olmo3_c3c_constants.py — Full 0-CU bank, sandbox, inference & geometry verifier for Stage C3c (WSP v3, Draft v4)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_olmo3_c3c_constants as c3c  # noqa: E402

CONST_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"


class TestStageC3cConstantsAndBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.const = json.loads(CONST_PATH.read_text(encoding="utf-8"))

    def test_01_disjoint_splits_and_sandboxed_code20_unit_tests(self) -> None:
        counts = c3c.verify_disjoint_prompts()
        self.assertEqual(counts["calib_chat_16"], 16)
        self.assertEqual(counts["calib_protect_24"], 24)
        self.assertEqual(counts["gate_oos_code_8"], 8)
        self.assertEqual(counts["gate_oos_math_8"], 8)
        self.assertEqual(counts["hybrid_diag_4"], 4)
        self.assertEqual(counts["calib_nomd_12"], 12)
        self.assertEqual(counts["code_20"], 20)
        self.assertEqual(counts["nomd_32"], 32)
        self.assertEqual(counts["reader_gold_20_v3"], 20)
        self.assertEqual(counts["reader_preflight_canary_3"], 3)
        ref = c3c.verify_code_20_sandboxed_tests()
        self.assertTrue(ref["inert_controls"]["all_passed"])
        self.assertEqual(ref["inert_controls"]["n_passed"], 18)
        self.assertEqual(ref["inert_controls"]["n_total"], 18)
        ctrl_names = {c["name"] for c in ref["inert_controls"]["controls"]}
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
            self.assertIn(req, ctrl_names)
        self.assertEqual(ref["n_tasks"], 20)
        self.assertEqual(ref["ref_passed"], 20)
        self.assertEqual(ref["trivial_wrong_rejected"], 20)

    def test_02_vector_bank_shapes_norms_gamma_masks_and_postnorm_gains(self) -> None:
        with safe_open(str(BANK_PATH), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            self.assertEqual(len(keys), 84)
            self.assertEqual(keys, self.const["provenance"]["c3c_bank_tensor_names"])
            for L in c3c.EDIT_LAYERS:
                idx = f.get_tensor(f"L{L}_gamma_drop_idx")
                self.assertEqual(tuple(idx.shape), (4,))
                self.assertEqual(idx.dtype, torch.int64)
                lg = self.const["layer_geometry_0cu"][str(L)]
                for key_g in ("rand_pirate_post_norm_gain_over_rms_gamma", "rand_nomd_post_norm_gain_over_rms_gamma"):
                    self.assertEqual(len(lg[key_g]), 3)
                    for ratio in lg[key_g]:
                        self.assertGreaterEqual(ratio, 0.95)
                        self.assertLessEqual(ratio, 1.05)
                for fam in ("rand_pirate_gated_pre_unit", "rand_nomd_gated_pre_unit"):
                    vecs = []
                    for s in range(3):
                        v = f.get_tensor(f"L{L}_{fam}_s{s}")
                        self.assertEqual(tuple(v.shape), (4096,))
                        self.assertEqual(v.dtype, torch.float32)
                        self.assertTrue(torch.isfinite(v).all())
                        self.assertAlmostEqual(float(v.norm().item()), 1.0, places=5)
                        self.assertEqual(float(v[idx].abs().max().item()), 0.0)
                        vecs.append(v)
                    for i in range(3):
                        for j in range(i + 1, 3):
                            self.assertLess(abs(float(torch.dot(vecs[i], vecs[j]).item())), 0.10)

    def test_03_nullspace_identity_and_code_suppression_toy_proof(self) -> None:
        """Exact algebraic check: k_gated = unit((I - U U^T) k_chat) yields c_bar_chat = ||m_bar|| * proj_ret > 0 and zeroes U^T k_gated."""
        torch.manual_seed(20261128)
        d = 64
        M_code = torch.randn(30, d, dtype=torch.float64)
        M_math = torch.randn(30, d, dtype=torch.float64) * 3.0
        M_bal = torch.cat([M_code / M_code.norm(), M_math / M_math.norm()], dim=0)
        _, _, Vt = torch.linalg.svd(M_bal, full_matrices=False)
        U = Vt[:8].T
        M_chat = torch.randn(30, d, dtype=torch.float64) + 0.5
        m_bar = M_chat.mean(dim=0)
        k_chat = m_bar / m_bar.norm()
        k_raw = k_chat - U @ (U.T @ k_chat)
        proj_ret = float(k_raw.norm().item())
        k_gated = k_raw / proj_ret
        self.assertLess(float((U.T @ k_gated).abs().max().item()), 1e-12)
        c_bar = float((M_chat @ k_gated).mean().item())
        self.assertAlmostEqual(c_bar, float(m_bar.norm().item()) * proj_ret, places=10)
        self.assertGreater(c_bar, 0.0)

    def test_04_exact_binomial_sign_test_asymmetric_nulls_and_calibration(self) -> None:
        # Exact one-sided binomial sign test boundary checks (N=20, alpha=0.05)
        self.assertAlmostEqual(c3c.exact_binomial_sign_test_p_20(np.ones(20, dtype=np.float64)), 1.0 / 1048576.0, places=12)
        w15 = np.array([1.0] * 15 + [-1.0] * 5, dtype=np.float64)
        self.assertAlmostEqual(c3c.exact_binomial_sign_test_p_20(w15), 21700.0 / 1048576.0, places=12)
        self.assertLessEqual(c3c.exact_binomial_sign_test_p_20(w15), 0.05)
        w14 = np.array([1.0] * 14 + [-1.0] * 6, dtype=np.float64)
        self.assertAlmostEqual(c3c.exact_binomial_sign_test_p_20(w14), 60460.0 / 1048576.0, places=12)
        self.assertGreater(c3c.exact_binomial_sign_test_p_20(w14), 0.05)
        # Conservative tie rule: exact ties (0.0) count as non-drops (0)
        w14_ties = np.array([1.0] * 14 + [0.0] * 6, dtype=np.float64)
        self.assertAlmostEqual(c3c.exact_binomial_sign_test_p_20(w14_ties), 60460.0 / 1048576.0, places=12)
        self.assertEqual(c3c.exact_binomial_sign_test_p_20(np.zeros(20, dtype=np.float64)), 1.0)
        # NaN fail-closed -> p = 1.0
        w_nan = np.ones(20, dtype=np.float64)
        w_nan[5] = np.nan
        self.assertEqual(c3c.exact_binomial_sign_test_p_20(w_nan), 1.0)
        self.assertEqual(c3c._exact_signflip_p_20(w_nan), 1.0)
        # Descriptive sign-flip sanity check
        self.assertAlmostEqual(c3c._exact_signflip_p_20(np.ones(20, dtype=np.float64)), 1.0 / 1048576.0, places=12)
        self.assertAlmostEqual(c3c._exact_signflip_p_20(-np.ones(20, dtype=np.float64)), 1.0, places=12)

        # Null calibration in power table (m=1 alpha=0.05 confirmatory H3; asymmetric null controls; exploratory H1/H2)
        pw = self.const["power_analysis_0cu"]
        self.assertEqual(pw["confirmatory_m"], 1)
        self.assertEqual(pw["registered_scorer_h3_exact_sign_test_critical_S"], 15)
        h3 = pw["H3_FIXED_PANEL_CODE20_N20_sign_bar15_ref"]
        # Symmetric & skewed p_drop=0.50 nulls all stay <= 0.045 (exact size 0.0207 <= 0.05)
        self.assertLessEqual(h3["null_symmetric_uncond0.50_ratio1.00"]["p_exact_binomial_sign_alpha05"], 0.045)
        self.assertEqual(h3["null_symmetric_uncond0.50_ratio1.00"]["p_composite_pass_iid"], 0.0)
        self.assertLessEqual(h3["null_asymmetric_pdrop050_zero_mean_skewed"]["p_exact_binomial_sign_alpha05"], 0.045)
        self.assertLessEqual(h3["null_asymmetric_pdrop050_pos_mean_skewed"]["p_exact_binomial_sign_alpha05"], 0.045)
        # Whereas descriptive sign-flip inflates wildly on skewed positive-mean p_drop=0.50 null
        self.assertGreater(h3["null_asymmetric_pdrop050_pos_mean_skewed"]["p_signflip_descriptive_alpha05"], 0.90)
        # Alden counterexample logged explicitly (p_drop=0.90 true; descriptive signflip ~ 0.9^20 = 0.1216)
        alden_ce = h3["asymmetric_mean_null_alden_counterexample_pdrop090"]
        self.assertGreater(alden_ce["p_exact_binomial_sign_alpha05"], 0.95)
        self.assertGreater(alden_ce["p_signflip_descriptive_alpha05"], 0.09)

        h1_pw = pw["H1_EXPLORATORY_N40_bar020_ws015_alpha05"]
        self.assertLessEqual(h1_pw["null_exact_pRand_0.05_sd0.00"]["p_perm_alpha05"], 0.065)
        self.assertGreater(h1_pw["null_sensitivity_high_logit_sd1.00_p0.15"]["p_perm_alpha05"], 0.10)
        h2_pw = pw["H2_EXPLORATORY_N32_3bar_u050_ws035_alpha05"]
        self.assertLessEqual(h2_pw["null_exact_lp3.4_lr3.3_la3.30_sd0.00"]["p_perm_alpha05"], 0.065)
        self.assertGreater(h2_pw["null_sensitivity_sd0.50_lr3.3_la3.30"]["p_perm_alpha05"], 0.10)

    def test_05_golden_vector_within_item_arm_perm_and_nan_fail_closed(self) -> None:
        """Golden-vector determinism & NaN fail-closed test for pinned within-item arm-label RNG (DS F9/F15)."""
        m1 = np.array([
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        ], dtype=np.float64)
        p1 = c3c.within_item_arm_perm_p(m1, higher_is_better=True, n_perm=100000, seed=2026112801)
        self.assertAlmostEqual(p1, 20.0 / 100001.0, places=12)

        m2 = np.array([
            [0, 1, 0, 1, 1, 0, 1, 0],
            [3, 3, 2, 4, 3, 3, 2, 3],
            [3, 2, 3, 3, 4, 3, 3, 2],
            [2, 3, 3, 3, 3, 4, 3, 3],
        ], dtype=np.float64)
        p2 = c3c.within_item_arm_perm_p(m2, higher_is_better=False, n_perm=100000, seed=2026112801)
        self.assertAlmostEqual(p2, 2.0 / 100001.0, places=12)

        m_nan = m1.copy()
        m_nan[0, 3] = np.nan
        self.assertEqual(c3c.within_item_arm_perm_p(m_nan, higher_is_better=True), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
