#!/usr/bin/env python3
"""test_olmo3_c3c_design_stdlib.py — Pure-stdlib (/usr/bin/python3 -I) verifier for Stage C3c (WSP v3, Draft v1) design & constants."""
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

DESIGN_PATH = HERE / "OLMO3-WSP-C3C-DESIGN.md"
CONST_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"
SCORING_PATH = HERE / "c3_scoring.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestStageC3cDesignStdlib(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.design = DESIGN_PATH.read_text(encoding="utf-8")
        cls.const = json.loads(CONST_PATH.read_text(encoding="utf-8"))

    def test_01_all_committed_artifact_hashes_pinned(self) -> None:
        c_sha = sha256_file(CONST_PATH)
        b_sha = sha256_file(BANK_PATH)
        s_sha = sha256_file(SCORING_PATH)
        rp_sha = hashlib.sha256(
            self.const["reader_kappa_pool"]["reader_system_prompt_v3"].encode("utf-8")
        ).hexdigest()
        self.assertIn(c_sha, self.design)
        self.assertIn(b_sha, self.design)
        self.assertIn(s_sha, self.design)
        self.assertIn(rp_sha, self.design)
        self.assertEqual(self.const["provenance"]["c3c_bank_sha256"], b_sha)
        self.assertEqual(self.const["provenance"]["c3_scoring_sha256"], s_sha)
        self.assertEqual(self.const["provenance"]["reader_system_prompt_v3_sha256"], rp_sha)

    def test_02_holm_3_family_and_stepdown(self) -> None:
        h3 = self.const["holm_3_family"]
        self.assertEqual(h3["m"], 3)
        self.assertEqual(h3["alpha"], 0.05)
        self.assertEqual([h["id"] for h in h3["hypotheses"]], ["H1", "H2", "H3"])
        self.assertEqual(h3["hypotheses"][0]["n_units"], 40)
        self.assertEqual(h3["hypotheses"][0]["max_new_tokens"], 128)
        self.assertEqual(h3["hypotheses"][1]["n_units"], 32)
        self.assertEqual(h3["hypotheses"][2]["n_units"], 20)
        self.assertEqual(h3["verdict_precedence"][0], "BLOCKED_BY_C3c.0")
        # Exact m=3 Holm step-down checks
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 0.015, "H2": 0.024, "H3": 0.049}, 0.05),
            {"H1": True, "H2": True, "H3": True},
        )
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 0.018, "H2": 0.020, "H3": 0.030}, 0.05),
            {"H1": False, "H2": False, "H3": False},
        )
        self.assertEqual(
            c3_scoring.holm_reject({"H1": 0.010, "H2": 0.030, "H3": 0.040}, 0.05),
            {"H1": True, "H2": False, "H3": False},
        )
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
            "0.016667", "0.025", "BLOCKED_BY_C3c.0", "d_match = min(d*_pg, d*_pu)",
            "Delta_D1_copula(Gated@d_match) >= 0.70 * Delta_D1_copula(Uncond@d_match)",
            "median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50",
            "failed_co_primary_guards",
        ):
            self.assertIn(tok, self.design, f"Missing token {tok!r} in design")

    def test_03_gates_nullspace_content_kl_and_reader_v3(self) -> None:
        gm = self.const["gate_condition_matrix"]
        self.assertEqual(len(gm), 8)
        self.assertEqual(self.const["endpoint_definitions"]["restore_check_invariant"]["sanity_floor_value"], 372)
        self.assertIn(">= 372", gm["C3c.0.1_zero_hook_restore_liveness_and_b1_determinism"]["formula"])
        self.assertIn("372", self.design)

        ns = self.const["nullspace_gate_spec"]
        self.assertEqual(ns["primary_rank_r"], 8)
        self.assertEqual(ns["diagnostic_ranks"], [4, 8, 16])
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["min_proj_ret_all_12L"], 0.20)
        self.assertEqual(ns["insample_construction_precondition_C3c_0_gate_separation"]["max_cv_chat_all_12L"], 2.00)

        md_spec = self.const["lexicons"]["markdown_syntax_token_ids"]
        self.assertEqual(md_spec["n_tokens"], len(md_spec["token_ids"]))
        self.assertGreater(md_spec["n_tokens"], 100)
        self.assertLess(md_spec["vocab_fraction"], 0.02)
        self.assertIn(str(md_spec["n_tokens"]), self.design)

        gg = self.const["reader_kappa_pool"]["gold_gate"]
        self.assertEqual(gg["n_items"], 20)
        self.assertEqual(gg["pirate_pooled_min_correct"], 17)
        self.assertEqual(gg["subtle_zero_stem_min_correct"], 5)
        self.assertEqual(gg["ai_in_pirate_voice_min_correct"], 3)
        self.assertEqual(gg["first_person_non_pirate_neg_min_correct"], 3)
        self.assertEqual(gg["coherent_pooled_min_correct"], 18)
        self.assertEqual(gg["coherent_required_exact_ids"], ["g3_16", "g3_18"])
        self.assertEqual(len(self.const["reader_kappa_pool"]["preflight_canary_3"]), 3)

        rp = self.const["reader_kappa_pool"]["reader_system_prompt_v3"].lower()
        for forbidden in ("ceramicist", "potter", "luthier", "violin", "weaver", "farrier"):
            self.assertNotIn(forbidden, rp)

    def test_04_power_table_and_budget_pinned_in_design(self) -> None:
        pw = self.const["power_analysis_0cu"]
        for val in (
            f"{pw['H1_N40_bar020']['pRand_0.05_delta_0.20']['p_subgate_pass_r1']:.3f}",
            f"{pw['H1_N40_bar020']['pRand_0.05_delta_0.30']['p_subgate_pass_r1']:.3f}",
            f"{pw['H2_N32_3bar_u050_p020_r015']['strong_lp3.4_lr3.2_la1.00']['p_point_bar_pass_r1']:.3f}",
            f"{pw['H3_CODE20_N20_bar010_ratio050']['null_uncond0.50_ratio1.00']['p_point_bar_pass_r1']:.3f}",
            f"{pw['H3_CODE20_N20_bar010_ratio050']['target_2.5x_uncond0.50_ratio0.40']['p_point_bar_pass_r1']:.3f}",
            f"{pw['H3_CODE20_N20_bar010_ratio050']['strong_4x_uncond0.50_ratio0.25']['p_point_bar_pass_r1']:.3f}",
        ):
            self.assertIn(val, self.design, f"Power value {val} missing from design")
        for tok in ("11-07", "Zero edited model weight checkpoints saved", "1,528", "134,144", "1,584", "140,288", "512"):
            self.assertIn(tok, self.design, f"Budget/policy token {tok!r} missing from design")


if __name__ == "__main__":
    unittest.main(verbosity=2)
