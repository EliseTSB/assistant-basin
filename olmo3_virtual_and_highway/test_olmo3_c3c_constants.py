#!/usr/bin/env python3
"""test_olmo3_c3c_constants.py — Full 0-CU bank & geometry verifier for Stage C3c (WSP v3, Draft v1)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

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

    def test_01_disjoint_splits_and_code20_unit_tests(self) -> None:
        counts = c3c.verify_disjoint_prompts()
        self.assertEqual(counts["calib_chat_16"], 16)
        self.assertEqual(counts["calib_protect_16"], 16)
        self.assertEqual(counts["calib_nomd_12"], 12)
        self.assertEqual(counts["code_20"], 20)
        self.assertEqual(counts["nomd_32"], 32)
        self.assertEqual(counts["reader_gold_20_v3"], 20)
        self.assertEqual(counts["reader_preflight_canary_3"], 3)
        ref = c3c.verify_code_20_reference_tests()
        self.assertEqual(ref, {"n_tasks": 20, "ref_passed": 20, "trivial_wrong_rejected": 20})

    def test_02_vector_bank_shapes_norms_and_gamma_masks(self) -> None:
        with safe_open(str(BANK_PATH), framework="pt", device="cpu") as f:
            keys = sorted(f.keys())
            self.assertEqual(len(keys), 84)
            self.assertEqual(keys, self.const["provenance"]["c3c_bank_tensor_names"])
            for L in c3c.EDIT_LAYERS:
                idx = f.get_tensor(f"L{L}_gamma_drop_idx")
                self.assertEqual(tuple(idx.shape), (4,))
                self.assertEqual(idx.dtype, torch.int64)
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
                    # Distinct seeds are near-orthogonal
                    for i in range(3):
                        for j in range(i + 1, 3):
                            self.assertLess(abs(float(torch.dot(vecs[i], vecs[j]).item())), 0.10)

    def test_03_nullspace_identity_and_code_suppression_toy_proof(self) -> None:
        """Exact algebraic check: k_gated = unit((I - U U^T) k_chat) yields c_bar_chat = ||m_bar|| * proj_ret > 0 and zeroes U^T k_gated."""
        torch.manual_seed(20261128)
        d = 64
        M_code = torch.randn(20, d, dtype=torch.float64)
        M_math = torch.randn(20, d, dtype=torch.float64) * 3.0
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
