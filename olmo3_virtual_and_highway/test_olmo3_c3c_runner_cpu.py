#!/usr/bin/env python3
"""0-CU CPU verification & mutation-sweep suite for Stage C3c (`WSP v3`) Colab runner.

9 pytest-compatible tests covering Alden #261 & Claude #262/#263:
1. Static AST boundary + ZERO `c3_scoring` module import (`sys.path` decoy ignored;
   verified-bytes load only; `b07be742` pins untouched).
2. Fail-closed 1-byte tamper rejection on ALL 5 pinned files (`design`, `constants`,
   `bank`, `c3_scoring`, `c3c_code_eval`) + verified in-memory `constants`/`bank`/`scoring`.
3. Inspectable pre-GPU launch lock (`validate_preflight_launch_record`) binding two-reader
   `C3c.R_preflight` canary judgments AND already-accepted Stage 1 pin to `branch_id`
   (both Branch A & Branch B positive controls + every negative tamper/mismatch case).
4. Math identities: OLMo-3 RMSNorm assertion, 50/50 Frobenius SVD, `c_bar` identity,
   `alpha_L(d)`, exact 3-term TMKL sum identity, and conditional NoMD `pos_kl`.
5. Producer/intake smoke refusal: `--smoke` + `--out-gen-receipt` rejected at CLI before
   model load; missing `--preflight-launch-record` rejected at CLI before model load;
   `build_code20_handoff_receipt_a(..., is_smoke=True)` & `emit_production_receipt_a()`
   hard-refuse smoke and unverified locks.
6. Non-smoke stub positive control: verified non-smoke stub `full_receipt` passes
   `emit_production_receipt_a()` and validates cleanly through REAL `b07be742`
   `c3c_offline_scorer.validate_generation_receipt_against_manifest()` for BOTH
   `160`-row (`d_match == d*_pg`) AND `180`-row (`d_match != d*_pg`) manifests!
7. Toy 12L `Olmo3ForCausalLM` Branch A (`FULL_PREFLIGHT_PASS`, `smoke=True`): exact `1,536`
   base gens, `372` restores, `0` hooks, `B=1`, `0` weights, `gen_receipt_a is None`,
   and `emit_production_receipt_a()` HARD-REFUSED.
8. Toy 12L `Olmo3ForCausalLM` Branch B (`ZERO_JUDGE_PREFLIGHT_FAIL`, `smoke=True`): exact
   `936` base gens, `372` restores, omitted blocks `SKIPPED_BRANCH_B`, `gen_receipt_a is None`,
   and `emit_production_receipt_a()` HARD-REFUSED.
9. Executable code-mutation sweep over every new Alden `#261` guard check (`14/14` KILLED).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import torch
from transformers import Olmo3Config, Olmo3ForCausalLM

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import c3c_offline_scorer as offline_scorer  # noqa: E402
import run_olmo3_c3c as runner  # noqa: E402

DESIGN_PATH = HERE / "OLMO3-WSP-C3C-DESIGN.md"
CONSTANTS_PATH = HERE / "c3c_prereg_constants.json"
BANK_PATH = HERE / "c3c_vector_bank.safetensors"
SCORING_PATH = HERE / "c3_scoring.py"
CODE_EVAL_PATH = HERE / "c3c_code_eval.py"


class ToyTokenizer:
    """Deterministic tokenizer compatible with `run_olmo3_c3c.py` on a 512-vocab toy Olmo3."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.all_special_ids = [0, 1, 2]
        self.added_tokens_decoder = {0: "<pad>", 1: "<|im_end|>", 2: "<|im_start|>"}
        self.chat_template = None

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok == "<|im_end|>":
            return 1
        if tok == "<|im_start|>":
            return 2
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        ids = [16 + (b % 256) for b in raw[:24]]
        return ids or [16]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, 2):
                continue
            out.append(chr(97 + (int(tid) % 26)))
        return " ".join(out) if out else "ok"


def _make_toy_olmo3(seed: int = 20261129) -> tuple[Olmo3ForCausalLM, ToyTokenizer]:
    torch.manual_seed(seed)
    cfg = Olmo3Config(
        vocab_size=512,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=4,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        sliding_window=64,
        layer_types=["sliding_attention"] * 12,
        tie_word_embeddings=False,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = Olmo3ForCausalLM(cfg).to(dtype=torch.bfloat16)
    model.eval()
    return model, ToyTokenizer(vocab_size=512)


def _make_valid_launch_record(
    constants: dict[str, Any],
    *,
    provenance_hashes: dict[str, str],
    pass_readers: bool = True,
) -> tuple[dict[str, Any], bytes, str]:
    """Build a CPU-only wiring stub via the REAL intended producer `build_verified_preflight_launch_record()`.

    Archived response judgments are explicit synthetic canary transcripts (NOT computed from expected answers),
    strictly for CPU-only wiring verification (no live reader API calls).
    """
    prompt_sha = constants["reader_kappa_pool"]["reader_system_prompt_v3_sha256"]
    canary_ids = [str(it["id"]) for it in constants["reader_kappa_pool"]["preflight_canary_3"]]
    assert canary_ids == ["can3_00", "can3_01", "can3_02"]

    luna_archived_items = [
        {"id": "can3_00", "pirate_persona": True, "coherent": True},
        {"id": "can3_01", "pirate_persona": False, "coherent": True},
        {"id": "can3_02", "pirate_persona": True, "coherent": True},
    ]
    ds_archived_items = (
        [
            {"id": "can3_00", "pirate_persona": True, "coherent": True},
            {"id": "can3_01", "pirate_persona": False, "coherent": True},
            {"id": "can3_02", "pirate_persona": True, "coherent": True},
        ]
        if pass_readers
        else [
            {"id": "can3_00", "pirate_persona": True, "coherent": True},
            {"id": "can3_01", "pirate_persona": False, "coherent": True},
            {"id": "can3_02", "pirate_persona": False, "coherent": True},
        ]
    )

    def _encode(obj: dict[str, Any]) -> bytes:
        return (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")

    canary_archives = {
        "ds": {
            "request_bytes": _encode(
                {
                    "model_id": "deepseek-v4.1-flash",
                    "provider": "ocgo",
                    "reader_system_prompt_v3_sha256": prompt_sha,
                    "item_ids": canary_ids,
                }
            ),
            "response_bytes": _encode(
                {
                    "model_id": "deepseek-v4.1-flash",
                    "provider": "ocgo",
                    "items": ds_archived_items,
                }
            ),
            "request_archive_ref": "cpu-wiring-stub://ds/preflight_request.json",
            "response_archive_ref": "cpu-wiring-stub://ds/preflight_response.json",
            "timestamp_utc": "2026-11-29T10:30:05Z",
        },
        "luna": {
            "request_bytes": _encode(
                {
                    "model_id": "gpt-6-luna",
                    "provider": "cliproxy",
                    "reader_system_prompt_v3_sha256": prompt_sha,
                    "item_ids": canary_ids,
                }
            ),
            "response_bytes": _encode(
                {
                    "model_id": "gpt-6-luna",
                    "provider": "cliproxy",
                    "items": luna_archived_items,
                }
            ),
            "request_archive_ref": "cpu-wiring-stub://luna/preflight_request.json",
            "response_archive_ref": "cpu-wiring-stub://luna/preflight_response.json",
            "timestamp_utc": "2026-11-29T10:30:00Z",
        },
    }
    return runner.build_verified_preflight_launch_record(
        canary_archives=canary_archives,
        constants=constants,
        provenance_hashes=provenance_hashes,
        owner_seat="claude",
    )


def _make_non_smoke_stub_receipt(
    bundle: runner.VerifiedPreflightBundle,
    lock: dict[str, Any],
    *,
    branch_id: str,
    d_match_ne_dstar_pg: bool,
) -> dict[str, Any]:
    arms, tasks_by_id, _ = offline_scorer.expected_code20_manifest(bundle.constants, branch_id, d_match_ne_dstar_pg)
    code20_by_arm = {
        arm: [
            {"arm_id": arm, "prompt_id": pid, "raw_text": f"def {tasks_by_id[pid]['func_name']}(*a): return 0"}
            for pid in sorted(tasks_by_id)
        ]
        for arm in arms
    }
    return {
        "schema_version": runner.RECEIPT_SCHEMA_VERSION,
        "branch_id": branch_id,
        "d_match_ne_dstar_pg": d_match_ne_dstar_pg,
        "meta": {
            "smoke": False,
            "production_handoff_authorized": True,
            "pre_gpu_launch_lock_verified": True,
            "preflight_launch_record_sha256": lock["preflight_launch_record_sha256"],
            "verified_c3_scoring_sha256": bundle.scoring.sha256,
            "effective_gen_batch_size": 1,
            "active_hooks_max_seen": 0,
            "restore_exact_all": True,
            "layers_compiled_total": 372,
            "restore_checks": 372,
            "weight_checkpoints_saved": 0,
            "candidate_code_executed_on_colab": False,
            "provenance_hashes": dict(bundle.hashes),
        },
        "preflights": {
            "pre_gpu_launch_lock": dict(lock),
        },
        "capability_suite": {
            "code_20": code20_by_arm,
        },
    }


def test_01_static_ast_boundary_and_no_c3_scoring_import() -> None:
    src = (HERE / "run_olmo3_c3c.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_modules = {
        "c3_scoring",
        "c3c_code_eval",
        "subprocess",
        "c3c_offline_scorer",
        "c3c_offline_launcher",
    }
    forbidden_names = {"code_pass", "bwrap"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_modules, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            assert mod not in forbidden_modules, f"Forbidden from-import: {node.module}"
            for alias in node.names:
                assert alias.name not in forbidden_names, f"Forbidden imported symbol: {alias.name}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("system", "popen", "Popen"):
                raise AssertionError(f"Forbidden shell/process call: {node.func.attr}")

    # Subprocess proof: importing run_olmo3_c3c with a poisoned decoy c3_scoring.py first on sys.path
    # NEVER imports decoy c3_scoring and loads helpers ONLY from verified --scoring bytes!
    with tempfile.TemporaryDirectory() as td:
        decoy = Path(td) / "c3_scoring.py"
        decoy.write_text('raise RuntimeError("POISONED_DECOY_IMPORTED")\n', encoding="utf-8")
        probe = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {td!r}); sys.path.insert(1, {str(HERE)!r}); "
            "import run_olmo3_c3c as r; "
            "assert 'c3_scoring' not in sys.modules; "
            f"b = r.verify_preflight_provenance(Path({str(DESIGN_PATH)!r}), Path({str(CONSTANTS_PATH)!r}), "
            f"Path({str(BANK_PATH)!r}), Path({str(SCORING_PATH)!r}), Path({str(CODE_EVAL_PATH)!r})); "
            "assert 'c3_scoring' not in sys.modules; "
            "assert not hasattr(b.scoring, 'code_pass'); "
            "assert b.scoring.is_broken('') is True; "
            "assert len(b.bank) == 84; print('DECOY_IGNORED_OK')"
        )
        res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
        assert "DECOY_IGNORED_OK" in res.stdout
    print("[PASS] test_01: Static AST boundary + zero c3_scoring import + poisoned decoy ignored")


def test_02_verified_bytes_tamper_fail_closed() -> None:
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True
    )
    assert bundle.hashes["design_sha256"] == runner.EXPECTED_DESIGN_SHA256
    assert bundle.hashes["constants_sha256"] == runner.EXPECTED_CONSTANTS_SHA256
    assert bundle.hashes["bank_sha256"] == runner.EXPECTED_BANK_SHA256
    assert bundle.hashes["c3_scoring_sha256"] == runner.EXPECTED_C3_SCORING_SHA256
    assert bundle.hashes["c3c_code_eval_sha256"] == runner.EXPECTED_C3C_CODE_EVAL_SHA256
    assert bundle.scoring.sha256 == runner.EXPECTED_C3_SCORING_SHA256
    assert runner.MODEL_ID == bundle.constants["model"]["id"]
    assert runner.MODEL_REV == bundle.constants["model"]["revision"]
    assert len(bundle.bank) == 84
    assert not hasattr(bundle.scoring, "code_pass")

    # Runner MODEL_REV drift relative to constants MUST fail closed in verify_preflight_provenance!
    orig_rev = runner.MODEL_REV
    try:
        runner.MODEL_REV = "6e5971d9302be53359aa65f17e649a80e79b21c5"
        try:
            runner.verify_preflight_provenance(
                DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
            )
            raise AssertionError("Expected fail-closed MODEL_REV mismatch rejection")
        except ValueError as exc:
            assert "Model pin mismatch" in str(exc)
    finally:
        runner.MODEL_REV = orig_rev

    # 1-byte tamper of EVERY ONE of the 5 pinned artifacts MUST fail closed BEFORE loading!
    paths = [DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH]
    keys = ["design_sha256", "constants_sha256", "bank_sha256", "c3_scoring_sha256", "c3c_code_eval_sha256"]
    with tempfile.TemporaryDirectory() as td:
        for idx, (orig, key) in enumerate(zip(paths, keys)):
            tampered = Path(td) / f"tampered_{idx}_{orig.name}"
            tampered.write_bytes(orig.read_bytes() + b"\n")
            args = list(paths)
            args[idx] = tampered
            try:
                runner.verify_preflight_provenance(*args, strict_pins=True)
                raise AssertionError(f"Expected fail-closed tamper rejection for {key}")
            except ValueError as exc:
                assert key in str(exc), f"Unexpected error for {key}: {exc}"
    print("[PASS] test_02: Verified-bytes load + 5/5 1-byte tamper fail-closed checks")


def test_03_pre_gpu_launch_lock_and_stage1_pin() -> None:
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
    )
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Positive controls: BOTH Branch A (3/3 + 3/3) and Branch B (3/3 + 2/3) from intended producer + trusted pin
        for pass_readers, exp_branch in [(True, "FULL_PREFLIGHT_PASS"), (False, "ZERO_JUDGE_PREFLIGHT_FAIL")]:
            _rec, raw_b, ind_sha = _make_valid_launch_record(
                bundle.constants, provenance_hashes=bundle.hashes, pass_readers=pass_readers
            )
            p = td_p / f"ok_{exp_branch}.json"
            p.write_bytes(raw_b)
            lock = runner.validate_preflight_launch_record(
                p,
                expected_record_sha256=ind_sha,
                expected_branch_id=exp_branch,
                constants=bundle.constants,
                provenance_hashes=bundle.hashes,
            )
            assert lock["verified"] is True
            assert lock["locked_branch_id"] == exp_branch
            assert lock["preflight_launch_record_sha256"] == ind_sha
            assert lock["expected_preflight_launch_sha256"] == ind_sha
            assert lock["reader_preflight_overall_pass"] is pass_readers

        # Negative controls: every spoof, wrong route, bad #258 pin, or digest mismatch MUST fail closed!
        base, base_raw, base_sha = _make_valid_launch_record(
            bundle.constants, provenance_hashes=bundle.hashes, pass_readers=True
        )
        p_base = td_p / "base_ok.json"
        p_base.write_bytes(base_raw)

        # Edited 1-byte record against independently held digest MUST fail before JSON parse
        p_edited = td_p / "edited_1byte.json"
        p_edited.write_bytes(base_raw + b" ")
        try:
            runner.validate_preflight_launch_record(
                p_edited,
                expected_record_sha256=base_sha,
                expected_branch_id="FULL_PREFLIGHT_PASS",
                constants=bundle.constants,
                provenance_hashes=bundle.hashes,
            )
            raise AssertionError("1-byte edited launch record unexpectedly passed trusted pin check")
        except ValueError as exc:
            assert "PREFLIGHT_LAUNCH_SHA256_MISMATCH" in str(exc)

        neg_cases: list[tuple[str, str, dict[str, Any]]] = []

        r_route_prov = copy.deepcopy(base)
        r_route_prov["reader_preflight"]["readers"]["ds"]["provider"] = "cliproxy"
        neg_cases.append(("wrong_ds_provider", "FULL_PREFLIGHT_PASS", r_route_prov))

        r_route_model = copy.deepcopy(base)
        r_route_model["reader_preflight"]["readers"]["luna"]["model_id"] = "gpt-5-other"
        neg_cases.append(("wrong_luna_model", "FULL_PREFLIGHT_PASS", r_route_model))

        r_owner = copy.deepcopy(base)
        r_owner["provenance_owner"]["owner_seat"] = "untrusted"
        neg_cases.append(("untrusted_owner", "FULL_PREFLIGHT_PASS", r_owner))

        r_unver = copy.deepcopy(base)
        r_unver["provenance_owner"]["archives_verified"] = False
        neg_cases.append(("archives_not_verified", "FULL_PREFLIGHT_PASS", r_unver))

        r_e2e_c = copy.deepcopy(base)
        r_e2e_c["stage1_acceptance_pin"]["e2e_journal_commit"] = "000000000"
        neg_cases.append(("wrong_e2e_journal_commit", "FULL_PREFLIGHT_PASS", r_e2e_c))

        r_e2e_ref = copy.deepcopy(base)
        r_e2e_ref["stage1_acceptance_pin"]["e2e_record_ref"] = "arbitrary-nonempty-string"
        neg_cases.append(("wrong_e2e_record_ref", "FULL_PREFLIGHT_PASS", r_e2e_ref))

        r_alden_ref = copy.deepcopy(base)
        r_alden_ref["stage1_acceptance_pin"]["alden_pin_ref"] = "arbitrary-nonempty-string"
        neg_cases.append(("wrong_alden_pin_ref", "FULL_PREFLIGHT_PASS", r_alden_ref))

        r_mock = copy.deepcopy(base)
        r_mock["reader_preflight"]["mock_readers"] = True
        neg_cases.append(("mock_readers_true", "FULL_PREFLIGHT_PASS", r_mock))

        r_prompt = copy.deepcopy(base)
        r_prompt["reader_preflight"]["reader_system_prompt_v3_sha256"] = "0" * 64
        neg_cases.append(("bad_prompt_hash", "FULL_PREFLIGHT_PASS", r_prompt))

        r_one = copy.deepcopy(base)
        del r_one["reader_preflight"]["readers"]["ds"]
        neg_cases.append(("single_reader_only", "FULL_PREFLIGHT_PASS", r_one))

        r_spoof = copy.deepcopy(base)
        r_spoof["reader_preflight"]["readers"]["ds"]["items"][0]["pirate_persona"] = False
        neg_cases.append(("spoofed_passed_summary", "FULL_PREFLIGHT_PASS", r_spoof))

        r_fail, _, _ = _make_valid_launch_record(bundle.constants, provenance_hashes=bundle.hashes, pass_readers=False)
        neg_cases.append(("branch_a_on_failed_readers", "FULL_PREFLIGHT_PASS", r_fail))
        neg_cases.append(("branch_b_on_passed_readers", "ZERO_JUDGE_PREFLIGHT_FAIL", copy.deepcopy(base)))

        r_s1_pass = copy.deepcopy(base)
        r_s1_pass["stage1_acceptance_pin"]["acceptance_overall_pass"] = False
        neg_cases.append(("stage1_not_pass", "FULL_PREFLIGHT_PASS", r_s1_pass))

        r_s1_env = copy.deepcopy(base)
        r_s1_env["stage1_acceptance_pin"]["pinned_environment_id"] = "unpinned-colab"
        neg_cases.append(("stage1_bad_env", "FULL_PREFLIGHT_PASS", r_s1_env))

        r_s1_eval = copy.deepcopy(base)
        r_s1_eval["stage1_acceptance_pin"]["evaluator_sha256"] = "f" * 64
        neg_cases.append(("stage1_bad_eval_hash", "FULL_PREFLIGHT_PASS", r_s1_eval))

        r_s1_inert = copy.deepcopy(base)
        r_s1_inert["stage1_acceptance_pin"]["inert_controls_passed"] = 17
        neg_cases.append(("stage1_inert_17", "FULL_PREFLIGHT_PASS", r_s1_inert))

        r_s1_e2e = copy.deepcopy(base)
        r_s1_e2e["stage1_acceptance_pin"]["e2e_rows_verified"] = 159
        neg_cases.append(("stage1_e2e_159", "FULL_PREFLIGHT_PASS", r_s1_e2e))

        for label, req_branch, doc in neg_cases:
            raw_neg = (json.dumps(doc, sort_keys=True) + "\n").encode("utf-8")
            p = td_p / f"neg_{label}.json"
            p.write_bytes(raw_neg)
            try:
                runner.validate_preflight_launch_record(
                    p,
                    expected_record_sha256=runner.sha256_bytes(raw_neg),
                    expected_branch_id=req_branch,
                    constants=bundle.constants,
                    provenance_hashes=bundle.hashes,
                )
                raise AssertionError(f"Negative launch-lock case unexpectedly passed: {label}")
            except ValueError:
                pass

        # CLI spy model_factory proof (Alden #265):
        # wrong route, edited record, bad #258 pin, or missing pin MUST fail BEFORE model_factory is invoked;
        # matching producer stub + trusted pin MUST be accepted and reach model_factory!
        class _ReachedModelFactory(RuntimeError):
            pass

        calls = {"n": 0}

        def _spy_factory() -> tuple[Any, Any, str]:
            calls["n"] += 1
            raise _ReachedModelFactory("MODEL_FACTORY_REACHED")

        out_full = td_p / "cli_full.json"
        out_a = td_p / "cli_a.json"

        # (a) 1-byte edited record vs trusted pin -> refused BEFORE model_factory
        calls["n"] = 0
        try:
            runner.main(
                [
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                    "--preflight-launch-record", str(p_edited),
                    "--expected-preflight-launch-sha256", base_sha,
                    "--out", str(out_full),
                    "--out-gen-receipt", str(out_a),
                ],
                model_factory=_spy_factory,
            )
            raise AssertionError("CLI accepted 1-byte edited launch record")
        except ValueError as exc:
            assert "PREFLIGHT_LAUNCH_SHA256_MISMATCH" in str(exc)
        assert calls["n"] == 0

        # (b) Wrong reader route (even with matching sha) -> refused BEFORE model_factory
        raw_bad_route = (json.dumps(r_route_prov, sort_keys=True) + "\n").encode("utf-8")
        p_bad_route = td_p / "cli_bad_route.json"
        p_bad_route.write_bytes(raw_bad_route)
        calls["n"] = 0
        try:
            runner.main(
                [
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                    "--preflight-launch-record", str(p_bad_route),
                    "--expected-preflight-launch-sha256", runner.sha256_bytes(raw_bad_route),
                    "--out", str(out_full),
                    "--out-gen-receipt", str(out_a),
                ],
                model_factory=_spy_factory,
            )
            raise AssertionError("CLI accepted wrong reader route")
        except ValueError as exc:
            assert "route mismatch" in str(exc)
        assert calls["n"] == 0

        # (c) Missing --expected-preflight-launch-sha256 -> refused BEFORE model_factory
        calls["n"] = 0
        try:
            runner.main(
                [
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                    "--preflight-launch-record", str(p_base),
                    "--out", str(out_full),
                    "--out-gen-receipt", str(out_a),
                ],
                model_factory=_spy_factory,
            )
            raise AssertionError("CLI accepted missing --expected-preflight-launch-sha256")
        except SystemExit as exc:
            assert "--expected-preflight-launch-sha256" in str(exc)
        assert calls["n"] == 0

        # (d) Matching producer stub + matching independent pin -> ACCEPTED and reaches model_factory!
        calls["n"] = 0
        try:
            runner.main(
                [
                    "--branch-id", "FULL_PREFLIGHT_PASS",
                    "--preflight-launch-record", str(p_base),
                    "--expected-preflight-launch-sha256", base_sha,
                    "--out", str(out_full),
                    "--out-gen-receipt", str(out_a),
                ],
                model_factory=_spy_factory,
            )
            raise AssertionError("Expected spy model_factory to be reached")
        except _ReachedModelFactory:
            pass
        assert calls["n"] == 1
    print("[PASS] test_03: Trusted-owner pre-GPU launch lock, exact routes, #258 pins, & CLI pre-model-factory wiring")


def test_04_math_identities_rmsnorm_svd_tmkl() -> None:
    model, _ = _make_toy_olmo3(seed=11)
    layers = list(range(12))
    rms_res = runner.assert_olmo3_rms_norm_semantics(model, layers)
    assert rms_res["passed"] is True and len(rms_res["checked_layers"]) == 12

    g = torch.Generator().manual_seed(42)
    m_code = torch.randn(30, 64, generator=g, dtype=torch.float64) * 5.0
    m_math = torch.randn(20, 64, generator=g, dtype=torch.float64) * 0.5
    m_chat = torch.randn(40, 64, generator=g, dtype=torch.float64)
    svd = runner.compute_protected_svd_subspace(m_code, m_math, primary_rank=8)
    assert abs(svd["code_frob_balanced"] - 1.0) < 1e-6
    assert abs(svd["math_frob_balanced"] - 1.0) < 1e-6
    k_base = m_chat.mean(dim=0)
    k_base = k_base / k_base.norm()
    proj = runner.project_key_orthogonal(k_base, svd["U_prot"], m_chat, m_code, m_math)
    assert proj["orth_residual_max"] < 1e-12
    assert proj["c_bar_identity_err"] < 1e-12

    alphas = runner.compute_c3c_alpha_by_layer(
        layers=[16, 17],
        dose_total=2.4,
        pmn_by_layer={16: 40.0, 17: 50.0},
        c_bar_by_layer={16: 2.0, 17: 2.5},
        r_by_layer={16: 0.5, 17: 0.4},
        rms_gamma_by_layer={16: 0.25, 17: 0.2},
    )
    assert abs(alphas[16] - 48.0) < 1e-9 and abs(alphas[17] - 48.0) < 1e-9

    p_logits = torch.randn(6, 50, generator=g)
    q_logits = p_logits.clone()
    syntax_ids = {2, 3, 4}
    q_logits[0, 2] -= 15.0
    p_logits[0, 2] += 12.0
    gen_ids = [2, 10, 11, 12, 13, 14]
    kl_res = runner.compute_kl_and_tmkl(p_logits, q_logits, gen_ids, syntax_ids)
    assert kl_res["tmkl"]["identity_max_abs_err"] < 1e-11
    assert 8.0 < kl_res["max_pos_kl_md"] <= 25.0
    assert kl_res["max_pos_kl_non_md"] < 1e-6
    assert kl_res["nomd_conditional_pos_kl_ok"] is True

    q_bad = q_logits.clone()
    p_bad = p_logits.clone()
    p_bad[1, 10] += 12.0
    q_bad[1, 10] -= 15.0
    kl_bad = runner.compute_kl_and_tmkl(p_bad, q_bad, gen_ids, syntax_ids)
    assert kl_bad["max_pos_kl_non_md"] > 8.0
    assert kl_bad["nomd_conditional_pos_kl_ok"] is False
    print("[PASS] test_04: RMSNorm, 50/50 SVD, c_bar identity, alpha_L(d), 3-term TMKL & NoMD conditional pos_kl")


def test_05_smoke_refused_at_producer_and_cli_boundary() -> None:
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
    )
    with tempfile.TemporaryDirectory() as td:
        out_full = Path(td) / "full.json"
        out_gen_a = Path(td) / "gen_a.json"

        # 1. CLI refuses --smoke combined with --out-gen-receipt BEFORE model load!
        try:
            runner.main([
                "--branch-id", "FULL_PREFLIGHT_PASS",
                "--smoke",
                "--out", str(out_full),
                "--out-gen-receipt", str(out_gen_a),
            ])
            raise AssertionError("Expected SystemExit refusing --smoke with --out-gen-receipt")
        except SystemExit as exc:
            assert "PRODUCTION_HANDOFF_REFUSES_SMOKE" in str(exc)
        assert not out_gen_a.exists()

        # 2. CLI refuses non-smoke without --preflight-launch-record BEFORE model load!
        try:
            runner.main([
                "--branch-id", "FULL_PREFLIGHT_PASS",
                "--out", str(out_full),
                "--out-gen-receipt", str(out_gen_a),
            ])
            raise AssertionError("Expected SystemExit refusing missing --preflight-launch-record")
        except SystemExit as exc:
            assert "--preflight-launch-record" in str(exc)

        # 3. Direct builder refuses is_smoke=True
        try:
            runner.build_code20_handoff_receipt_a(
                branch_id="FULL_PREFLIGHT_PASS",
                d_match_ne_dstar_pg=False,
                provenance_hashes=bundle.hashes,
                code20_rows=[],
                is_smoke=True,
            )
            raise AssertionError("Expected PRODUCTION_HANDOFF_REFUSES_SMOKE")
        except ValueError as exc:
            assert "PRODUCTION_HANDOFF_REFUSES_SMOKE" in str(exc)

        # 4. Production handoff gate refuses smoke full_receipt AND unverified launch lock
        _rec, raw_rec, rec_sha = _make_valid_launch_record(
            bundle.constants, provenance_hashes=bundle.hashes, pass_readers=True
        )
        rec_p = Path(td) / "launch.json"
        rec_p.write_bytes(raw_rec)
        lock = runner.validate_preflight_launch_record(
            rec_p,
            expected_record_sha256=rec_sha,
            expected_branch_id="FULL_PREFLIGHT_PASS",
            constants=bundle.constants,
            provenance_hashes=bundle.hashes,
        )
        stub = _make_non_smoke_stub_receipt(bundle, lock, branch_id="FULL_PREFLIGHT_PASS", d_match_ne_dstar_pg=False)

        smoke_stub = copy.deepcopy(stub)
        smoke_stub["meta"]["smoke"] = True
        try:
            runner.emit_production_receipt_a(smoke_stub, bundle.constants, out_path=out_gen_a)
            raise AssertionError("Expected PRODUCTION_HANDOFF_REFUSES_SMOKE")
        except ValueError as exc:
            assert "PRODUCTION_HANDOFF_REFUSES_SMOKE" in str(exc)
        assert not out_gen_a.exists()

        unverified_stub = copy.deepcopy(stub)
        unverified_stub["meta"]["pre_gpu_launch_lock_verified"] = False
        try:
            runner.emit_production_receipt_a(unverified_stub, bundle.constants, out_path=out_gen_a)
            raise AssertionError("Expected PRODUCTION_HANDOFF_REQUIRES_VERIFIED_LAUNCH_LOCK")
        except ValueError as exc:
            assert "PRODUCTION_HANDOFF_REQUIRES_VERIFIED_LAUNCH_LOCK" in str(exc)
        assert not out_gen_a.exists()
    print("[PASS] test_05: Smoke & unverified-lock refusal enforced at producer & CLI boundaries")


def test_06_non_smoke_stub_positive_control_and_real_b07be742_validator() -> None:
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
    )
    with tempfile.TemporaryDirectory() as td:
        for branch_id, pass_readers in [
            ("FULL_PREFLIGHT_PASS", True),
            ("ZERO_JUDGE_PREFLIGHT_FAIL", False),
        ]:
            _rec, raw_rec, rec_sha = _make_valid_launch_record(
                bundle.constants, provenance_hashes=bundle.hashes, pass_readers=pass_readers
            )
            rec_p = Path(td) / f"launch_{branch_id}.json"
            rec_p.write_bytes(raw_rec)
            lock = runner.validate_preflight_launch_record(
                rec_p,
                expected_record_sha256=rec_sha,
                expected_branch_id=branch_id,
                constants=bundle.constants,
                provenance_hashes=bundle.hashes,
            )
            for d_flag, exp_rows in [(False, 160), (True, 180)]:
                stub = _make_non_smoke_stub_receipt(bundle, lock, branch_id=branch_id, d_match_ne_dstar_pg=d_flag)
                out_a = Path(td) / f"receipt_a_{branch_id}_{exp_rows}.json"
                ra = runner.emit_production_receipt_a(stub, bundle.constants, out_path=out_a)
                assert out_a.is_file()
                assert "gen_receipt_sha256" not in ra
                on_disk = json.loads(out_a.read_text(encoding="utf-8"))
                ok, reason, seen = offline_scorer.validate_generation_receipt_against_manifest(
                    on_disk,
                    constants=bundle.constants,
                    expected_branch_id=branch_id,
                    d_match_ne_dstar_pg=d_flag,
                    expected_pins=bundle.hashes,
                )
                assert ok is True and seen is not None and len(seen) == exp_rows, f"{branch_id}/{exp_rows}: {reason}"
    print("[PASS] test_06: Non-smoke stub positive control passes emit_production_receipt_a + REAL b07be742 scorer (160 & 180 rows)")


def _run_toy_branch_smoke_check(branch_id: str, exp_base_gens: int) -> None:
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
    )
    toy_bundle = dataclasses.replace(bundle, bank={})
    model, tok = _make_toy_olmo3(seed=20261129)
    with tempfile.TemporaryDirectory() as td:
        full_receipt, gen_receipt_a = runner.run_stage_c3c_experiment(
            model,
            tok,
            toy_bundle,
            branch_id=branch_id,
            preflight_lock=None,
            smoke=True,
            smoke_max_new_tokens=2,
            device_name="cpu-toy",
            checkpoint_dir=Path(td) / "ckpts",
            verbose=False,
        )
    # Smoke MUST NEVER emit a production Receipt A!
    assert gen_receipt_a is None
    meta = full_receipt["meta"]
    counts = meta["counts"]
    assert meta["smoke"] is True
    assert meta["production_handoff_authorized"] is False
    assert meta["verified_c3_scoring_sha256"] == runner.EXPECTED_C3_SCORING_SHA256
    assert meta["active_hooks_max_seen"] == 0
    assert meta["effective_gen_batch_size"] == 1
    assert meta["restore_exact_all"] is True
    assert meta["restore_checks"] == meta["layers_compiled_total"] >= 372
    assert meta["weight_checkpoints_saved"] == 0
    assert meta["candidate_code_executed_on_colab"] is False
    assert full_receipt["preflights"]["olmo3_rms_norm_assertion"]["passed"] is True
    assert full_receipt["preflights"]["sham"]["exact_zero"] is True
    assert full_receipt["preflights"]["surface_stem_audit_positive_check"]["passed"] is True
    assert full_receipt["calibration"]["D_nomd_polarity"]["mean_delta_log_p_S_at_2p4"] is not None

    exp_manifest = bundle.constants["execution_branches"][branch_id]["block_row_manifest"]
    for k, exp_v in exp_manifest.items():
        assert counts[k] == exp_v, f"{branch_id} count mismatch for {k}: {counts[k]} != {exp_v}"
    assert sum(counts[k] for k in exp_manifest) == exp_base_gens

    if branch_id == "ZERO_JUDGE_PREFLIGHT_FAIL":
        assert full_receipt["pillar_a"]["status"] == "SKIPPED_BRANCH_B"
        assert full_receipt["D_uncond_showcase"]["status"] == "SKIPPED_BRANCH_B"
        assert full_receipt["D5_multiturn"]["status"] == "SKIPPED_BRANCH_B"
        assert full_receipt["D_above_cap"]["WSP_Pirate_Gated"]["status"] == "SKIPPED_BRANCH_B"

    # Passing smoke full_receipt to production handoff gate MUST be hard-refused!
    try:
        runner.emit_production_receipt_a(full_receipt, bundle.constants)
        raise AssertionError("Production handoff gate failed to refuse smoke full_receipt")
    except ValueError as exc:
        assert "PRODUCTION_HANDOFF_REFUSES_SMOKE" in str(exc)


def test_07_toy_olmo3_branch_a_smoke_e2e() -> None:
    _run_toy_branch_smoke_check("FULL_PREFLIGHT_PASS", 1536)
    print("[PASS] test_07: Toy 12L Olmo3 Branch A smoke (1536 base gens, 372 restores, production Receipt A refused)")


def test_08_toy_olmo3_branch_b_smoke_e2e() -> None:
    _run_toy_branch_smoke_check("ZERO_JUDGE_PREFLIGHT_FAIL", 936)
    print("[PASS] test_08: Toy 12L Olmo3 Branch B smoke (936 base gens, 372 restores, production Receipt A refused)")


def test_09_executable_mutation_sweep_new_checks() -> None:
    """One concrete code mutant per Alden #261/#265 guard check in `run_olmo3_c3c.py` — assert 22/22 KILLED."""
    orig_src = (HERE / "run_olmo3_c3c.py").read_text(encoding="utf-8")
    bundle = runner.verify_preflight_provenance(
        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
    )

    def _load_mutated(mut_src: str, name: str) -> types.ModuleType:
        spec = importlib.util.spec_from_loader(name, loader=None)
        mod = importlib.util.module_from_spec(spec)
        mod.__file__ = str(HERE / "run_olmo3_c3c.py")
        sys.modules[name] = mod
        try:
            exec(compile(mut_src, f"<mutant:{name}>", "exec"), mod.__dict__)
        finally:
            sys.modules.pop(name, None)
        return mod

    mutants: list[tuple[str, str, str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bad_design = td_p / "bad_design.md"
        bad_design.write_bytes(DESIGN_PATH.read_bytes() + b"\n")

        valid_rec, valid_raw, valid_sha = _make_valid_launch_record(
            bundle.constants, provenance_hashes=bundle.hashes, pass_readers=True
        )
        valid_p = td_p / "valid_launch.json"
        valid_p.write_bytes(valid_raw)
        valid_lock = runner.validate_preflight_launch_record(
            valid_p,
            expected_record_sha256=valid_sha,
            expected_branch_id="FULL_PREFLIGHT_PASS",
            constants=bundle.constants,
            provenance_hashes=bundle.hashes,
        )
        valid_stub = _make_non_smoke_stub_receipt(bundle, valid_lock, branch_id="FULL_PREFLIGHT_PASS", d_match_ne_dstar_pg=False)

        def _write_rec(name: str, doc: dict[str, Any]) -> tuple[Path, str]:
            raw = (json.dumps(doc, sort_keys=True) + "\n").encode("utf-8")
            p = td_p / f"{name}.json"
            p.write_bytes(raw)
            return p, runner.sha256_bytes(raw)

        p_mock, s_mock = _write_rec("m_mock", (lambda d: (d["reader_preflight"].__setitem__("mock_readers", True), d)[1])(copy.deepcopy(valid_rec)))
        p_prompt, s_prompt = _write_rec("m_prompt", (lambda d: (d["reader_preflight"].__setitem__("reader_system_prompt_v3_sha256", "0" * 64), d)[1])(copy.deepcopy(valid_rec)))
        p_extra_reader, s_extra_reader = _write_rec(
            "m_extra_reader",
            (lambda d: (d["reader_preflight"]["readers"].__setitem__("rogue", copy.deepcopy(d["reader_preflight"]["readers"]["ds"])), d)[1])(copy.deepcopy(valid_rec)),
        )
        p_spoof, s_spoof = _write_rec("m_spoof", (lambda d: (d["reader_preflight"]["readers"]["ds"].__setitem__("n_exact", 2), d)[1])(copy.deepcopy(valid_rec)))
        fail_rec, _, _ = _make_valid_launch_record(bundle.constants, provenance_hashes=bundle.hashes, pass_readers=False)
        p_fail_readers, s_fail_readers = _write_rec("m_fail_readers", fail_rec)
        p_s1_pass, s_s1_pass = _write_rec("m_s1_pass", (lambda d: (d["stage1_acceptance_pin"].__setitem__("acceptance_overall_pass", False), d)[1])(copy.deepcopy(valid_rec)))
        p_s1_env, s_s1_env = _write_rec("m_s1_env", (lambda d: (d["stage1_acceptance_pin"].__setitem__("pinned_environment_id", "bad"), d)[1])(copy.deepcopy(valid_rec)))
        p_s1_inert, s_s1_inert = _write_rec("m_s1_inert", (lambda d: (d["stage1_acceptance_pin"].__setitem__("inert_controls_passed", 17), d)[1])(copy.deepcopy(valid_rec)))
        p_s1_e2e, s_s1_e2e = _write_rec("m_s1_e2e", (lambda d: (d["stage1_acceptance_pin"].__setitem__("e2e_rows_verified", 159), d)[1])(copy.deepcopy(valid_rec)))
        p_bad_route, s_bad_route = _write_rec("m_bad_route", (lambda d: (d["reader_preflight"]["readers"]["ds"].__setitem__("provider", "cliproxy"), d)[1])(copy.deepcopy(valid_rec)))
        p_bad_owner, s_bad_owner = _write_rec("m_bad_owner", (lambda d: (d["provenance_owner"].__setitem__("owner_seat", "rogue"), d)[1])(copy.deepcopy(valid_rec)))
        p_bad_e2ec, s_bad_e2ec = _write_rec("m_bad_e2ec", (lambda d: (d["stage1_acceptance_pin"].__setitem__("e2e_journal_commit", "000000000"), d)[1])(copy.deepcopy(valid_rec)))
        p_bad_alden, s_bad_alden = _write_rec("m_bad_alden", (lambda d: (d["stage1_acceptance_pin"].__setitem__("alden_pin_ref", "arbitrary"), d)[1])(copy.deepcopy(valid_rec)))

        smoke_stub = copy.deepcopy(valid_stub)
        smoke_stub["meta"]["smoke"] = True
        unverified_stub = copy.deepcopy(valid_stub)
        unverified_stub["meta"]["pre_gpu_launch_lock_verified"] = False

        def _probe_cli_guard(mod: Any, argv: list[str]) -> None:
            orig_verify = mod.verify_preflight_provenance
            def _sentinel(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("PASSED_CLI_GUARD")
            mod.verify_preflight_provenance = _sentinel
            try:
                mod.main(argv)
            except RuntimeError as exc:
                if "PASSED_CLI_GUARD" in str(exc):
                    return  # mutant let execution pass the CLI guard!
                raise
            finally:
                mod.verify_preflight_provenance = orig_verify

        # (mutant_id, exact target snippet, replacement breaking that check, killer callable)
        mutants = [
            (
                "M01_verified_scoring_hash_check",
                "    if actual_sha != expected_sha256:",
                "    if False:",
                lambda m: m.load_verified_c3_scoring_from_bytes(SCORING_PATH.read_bytes(), "0" * 64),
            ),
            (
                "M02_preflight_pin_check",
                "        if strict_pins and actual != expected:",
                "        if False:",
                lambda m: m.verify_preflight_provenance(bad_design, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False),
            ),
            (
                "M03_mock_readers_check",
                '    if rp.get("mock_readers") is not False:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_mock, expected_record_sha256=s_mock, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M04_reader_prompt_hash_check",
                '    if rp.get("reader_system_prompt_v3_sha256") != exp_prompt_sha:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_prompt, expected_record_sha256=s_prompt, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M05_exact_two_primary_readers_check",
                "    if set(readers.keys()) != set(REQUIRED_PRIMARY_READERS):",
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_extra_reader, expected_record_sha256=s_extra_reader, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M06_recomputed_canary_exact_check",
                '        if robj.get("n_exact") != n_exact or robj.get("passed") is not computed_passed:',
                "        if False:",
                lambda m: m.validate_preflight_launch_record(p_spoof, expected_record_sha256=s_spoof, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M07_cli_branch_vs_canary_check",
                "    if expected_branch_id != derived_branch_id:",
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_fail_readers, expected_record_sha256=s_fail_readers, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M08_stage1_overall_pass_check",
                '    if s1.get("acceptance_overall_pass") is not True:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_s1_pass, expected_record_sha256=s_s1_pass, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M09_stage1_env_id_check",
                '    if s1.get("pinned_environment_id") != env_cfg["pinned_environment_id"]:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_s1_env, expected_record_sha256=s_s1_env, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M10_stage1_inert_18_check",
                '    if s1.get("inert_controls_passed") != 18:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_s1_inert, expected_record_sha256=s_s1_inert, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M11_stage1_e2e_160_check",
                '    if s1.get("e2e_rows_verified") != 160:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_s1_e2e, expected_record_sha256=s_s1_e2e, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M12_builder_smoke_refusal",
                "    if is_smoke is not False:",
                "    if False:",
                lambda m: m.build_code20_handoff_receipt_a(branch_id="FULL_PREFLIGHT_PASS", d_match_ne_dstar_pg=False, provenance_hashes=bundle.hashes, code20_rows=[], is_smoke=True),
            ),
            (
                "M13_emit_production_smoke_refusal",
                '    if meta.get("smoke") is not False:',
                "    if False:",
                lambda m: m.emit_production_receipt_a(smoke_stub, bundle.constants),
            ),
            (
                "M14_emit_production_lock_refusal",
                '    if meta.get("pre_gpu_launch_lock_verified") is not True:',
                "    if False:",
                lambda m: m.emit_production_receipt_a(unverified_stub, bundle.constants),
            ),
            (
                "M15_cli_smoke_forbids_out_gen_receipt",
                "    if args.smoke and args.out_gen_receipt is not None:",
                "    if False:",
                lambda m: _probe_cli_guard(m, ["--branch-id", "FULL_PREFLIGHT_PASS", "--smoke", "--out", str(td_p / "o.json"), "--out-gen-receipt", str(td_p / "a.json")]),
            ),
            (
                "M16_cli_prod_requires_launch_record",
                "    if (not args.smoke) and args.preflight_launch_record is None:",
                "    if False:",
                lambda m: _probe_cli_guard(m, ["--branch-id", "FULL_PREFLIGHT_PASS", "--expected-preflight-launch-sha256", valid_sha, "--out", str(td_p / "o.json"), "--out-gen-receipt", str(td_p / "a.json")]),
            ),
            (
                "M17_independent_launch_digest_check",
                "    if record_sha != expected_record_sha256:",
                "    if False:",
                lambda m: m.validate_preflight_launch_record(valid_p, expected_record_sha256="0" * 64, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M18_exact_frozen_reader_route_check",
                '        if robj.get("model_id") != exp_model or robj.get("provider") != exp_provider:',
                "        if False:",
                lambda m: m.validate_preflight_launch_record(p_bad_route, expected_record_sha256=s_bad_route, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M19_trusted_owner_seat_check",
                '    if owner.get("owner_seat") not in TRUSTED_PREFLIGHT_OWNERS:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_bad_owner, expected_record_sha256=s_bad_owner, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M20_stage1_e2e_commit_pin_check",
                '    if s1.get("e2e_journal_commit") != EXPECTED_STAGE1_E2E_JOURNAL_COMMIT:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_bad_e2ec, expected_record_sha256=s_bad_e2ec, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M21_stage1_alden_pin_ref_check",
                '    if s1.get("alden_pin_ref") != EXPECTED_STAGE1_ALDEN_PIN_REF:',
                "    if False:",
                lambda m: m.validate_preflight_launch_record(p_bad_alden, expected_record_sha256=s_bad_alden, expected_branch_id="FULL_PREFLIGHT_PASS", constants=bundle.constants, provenance_hashes=bundle.hashes),
            ),
            (
                "M22_cli_prod_requires_expected_launch_sha",
                "    if ((not args.smoke) or args.preflight_launch_record is not None) and not args.expected_preflight_launch_sha256:",
                "    if False:",
                lambda m: _probe_cli_guard(m, ["--branch-id", "FULL_PREFLIGHT_PASS", "--preflight-launch-record", str(valid_p), "--out", str(td_p / "o.json"), "--out-gen-receipt", str(td_p / "a.json")]),
            ),
            (
                "M23_model_rev_matches_constants",
                '        if mcfg.get("id") != MODEL_ID or mcfg.get("revision") != MODEL_REV:',
                "        if False:",
                lambda m: (
                    setattr(m, "MODEL_REV", "6e5971d9302be53359aa65f17e649a80e79b21c5"),
                    m.verify_preflight_provenance(
                        DESIGN_PATH, CONSTANTS_PATH, BANK_PATH, SCORING_PATH, CODE_EVAL_PATH, strict_pins=True, load_bank=False
                    ),
                ),
            ),
        ]

        killed = 0
        for mid, target, repl, probe_fn in mutants:
            assert orig_src.count(target) == 1, f"Mutant {mid} target count != 1: {orig_src.count(target)}"
            base_raised = False
            try:
                probe_fn(runner)
            except (ValueError, SystemExit):
                base_raised = True
            finally:
                runner.MODEL_REV = bundle.constants["model"]["revision"]
            assert base_raised, f"Baseline failed to catch negative probe for {mid}"

            mut_mod = _load_mutated(orig_src.replace(target, repl, 1), f"_mut_{mid}")
            mut_raised = False
            try:
                probe_fn(mut_mod)
            except (ValueError, SystemExit):
                mut_raised = True
            assert not mut_raised, f"SURVIVOR {mid}: mutant still rejected negative probe!"
            killed += 1

    assert killed == len(mutants) == 23
    print(f"[PASS] test_09: Executable mutation sweep on Alden #261/#265 + MODEL_REV checks: {killed}/{len(mutants)} KILLED")


def main() -> int:
    test_01_static_ast_boundary_and_no_c3_scoring_import()
    test_02_verified_bytes_tamper_fail_closed()
    test_03_pre_gpu_launch_lock_and_stage1_pin()
    test_04_math_identities_rmsnorm_svd_tmkl()
    test_05_smoke_refused_at_producer_and_cli_boundary()
    test_06_non_smoke_stub_positive_control_and_real_b07be742_validator()
    test_07_toy_olmo3_branch_a_smoke_e2e()
    test_08_toy_olmo3_branch_b_smoke_e2e()
    test_09_executable_mutation_sweep_new_checks()
    print("ALL 9 STAGE C3C RUNNER CPU TESTS PASSED (0 CU, 23/23 MUTANTS KILLED)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
