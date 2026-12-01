#!/usr/bin/env python3
"""c3c_offline_scorer.py — Pure-stdlib Option 1 offline CODE_20 scorer, non-circular receipt join, and three-stage decision resolver for Stage C3c (WSP v3).

Enforces Alden #230/#233/#236/#242/#244/#247 and Claude #231/#234/#245/#248:
  1. Zero unverified top-level repo imports: does NOT import `outer_gate`, `c3_scoring`, or
     `c3c_code_eval` at module import time. Modules are either injected by the trusted launcher
     (`c3c_offline_launcher.py`) or loaded strictly from verified bytes via
     `importlib.util.spec_from_file_location` AFTER SHA-256 verification.
  2. Job-bound fresh acceptance evidence: `fresh_acceptance_receipt.json` MUST bind this
     exact `scorer_job_sha256`, `job_nonce`, `started_at_utc`, and `code20_json_sha256`
     (re-hashed from the actual `code20.json` bytes), plus all 7 acceptance probes.
     In Stage 2 `--join`, `--fresh-acceptance-receipt`, `--scorer-job`, and `--code20-json`
     are REQUIRED (never optional) and their bytes are re-hashed against the bound digests.
  3. Closed candidate-vs-infrastructure reason/count contract: infrastructure failures
     (`sandbox_runtime_error`, `outer_boundary_refused`, `pin_mismatch`, `runtime_missing`,
     `infrastructure_error`) or any unknown reason NEVER become a measured non-pass lowering
     `code_pass`; they invalidate the score (`score_valid=False` / `UNREAD_CODE_SCORE_INVALID`)
     BEFORE any aggregation.
  4. Non-circular receipt binding & independent double-manifest join: validates BOTH Receipt A
     and Receipt B independently against `c3c_prereg_constants.json` branch/arm x item manifest,
     binds external `gen_receipt_sha256`, rejects missing/duplicate/unknown/stale/tampered-text
     or count/status-inconsistent rows BEFORE aggregation, and labels bank digest comparisons
     honestly (`file_hashed` when bank file is supplied vs `metadata_only_not_consumed_by_offline_scorer`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

HERE = Path(__file__).resolve().parent

SCHEMA_VERSION_SCORER_RECEIPT = "olmo3-stage-c3c-code-score-receipt-v2"
SCHEMA_VERSION_FRESH_ACCEPTANCE = "olmo3-stage-c3c-fresh-acceptance-v1"
EXIT_OUTER_REFUSED = 3
EXIT_ACCEPTANCE_FAILED = 4
EXIT_PIN_MISMATCH = 5
EXIT_INFRASTRUCTURE_FAILURE = 6

# Closed candidate-vs-infrastructure reason classification contract (Alden #247 / Claude #248).
# Pass reason: "ok" only.
# Candidate non-pass reasons: measured candidate failures (retained in N=20 denominator).
CANDIDATE_FAIL_REASONS: frozenset[str] = frozenset({
    "assertion_failed",
    "empty_code",
    "missing_def",
    "audit_flagged",
    "compile_or_exec_error",
    "missing_callable",
    "timeout",
    "output_limit_exceeded",
    "record_limit_exceeded",
    "incomplete_execution",
    "mac_mismatch",
    "protocol_error",
})

# Infrastructure failure reasons: NEVER a measured candidate non-pass; invalidate the whole score
# -> UNREAD_CODE_SCORE_INVALID before any aggregation.
INFRASTRUCTURE_FAIL_REASONS: frozenset[str] = frozenset({
    "sandbox_runtime_error",
    "outer_boundary_refused",
    "pin_mismatch",
    "runtime_missing",
    "infrastructure_error",
})

_ZERO_EXECUTION_CANDIDATE_REASONS: frozenset[str] = frozenset({
    "empty_code",
    "missing_def",
    "audit_flagged",
})

_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class PinMismatchError(RuntimeError):
    """Raised before any candidate executes if any input/policy/environment pin mismatches."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def load_module_from_verified_bytes(
    module_name: str,
    file_path: Path,
    expected_sha256: str,
) -> ModuleType:
    """Hash `file_path`, require exact SHA-256 match, and load via spec_from_file_location."""
    resolved = file_path.resolve()
    if not resolved.is_file():
        raise PinMismatchError(f"missing_module_file:{module_name}:{resolved}")
    raw = resolved.read_bytes()
    actual = sha256_bytes(raw)
    if not expected_sha256 or actual != expected_sha256:
        raise PinMismatchError(f"pre_import_sha256_mismatch:{module_name}:{actual}!={expected_sha256}")
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise PinMismatchError(f"cannot_create_module_spec:{module_name}:{resolved}")
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(resolved)
    sys.modules[module_name] = mod
    code = compile(raw, str(resolved), "exec")
    exec(code, mod.__dict__)
    return mod


def verify_bank_file_sha256(bank_path: Path, expected_bank_sha256: str) -> tuple[bool, str]:
    """Hash the actual safetensors bank file on disk where consumed (never metadata-only)."""
    if not bank_path.is_file():
        return False, f"missing_bank_file:{bank_path}"
    actual = sha256_file(bank_path)
    if actual != expected_bank_sha256:
        return False, f"bank_file_sha256_mismatch:{actual}!={expected_bank_sha256}"
    return True, "ok"


def compare_bank_digest_metadata_only(
    constants_bank_sha256: str,
    other_bank_sha256: str | None,
) -> tuple[bool, str]:
    """Metadata-only digest comparison (no bank file read; offline scorer does not consume bank)."""
    if not constants_bank_sha256 or other_bank_sha256 != constants_bank_sha256:
        return False, "bank_sha256_metadata_only_mismatch"
    return True, "ok"


def compute_code20_inputs_sha256(constants: dict[str, Any]) -> str:
    """Canonical SHA-256 of the pinned CODE_20 battery (20 tasks, 61 assert cases)."""
    code20 = constants["batteries"]["code_20"]
    blob = json.dumps(code20, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(blob)


def expected_code20_manifest(
    constants: dict[str, Any],
    branch_id: str,
    d_match_ne_dstar_pg: bool = False,
) -> tuple[list[str], dict[str, dict[str, Any]], set[tuple[str, str]]]:
    """Independently derive the locked CODE_20 arm x item manifest from c3c_prereg_constants.json."""
    branches = constants.get("execution_branches", {})
    if branch_id not in branches:
        raise ValueError(f"Unknown branch_id {branch_id!r}; expected one of {sorted(branches)}")
    arms = list(constants["arm_lists"]["capability_suite_arms_8"])
    if d_match_ne_dstar_pg and "WSP_Pirate_Gated@d_match" not in arms:
        arms.append("WSP_Pirate_Gated@d_match")
    tasks_by_id: dict[str, dict[str, Any]] = {}
    for item in constants["batteries"]["code_20"]:
        pid = item["id"]
        if pid in tasks_by_id:
            raise ValueError(f"Duplicate CODE_20 prompt id in constants: {pid!r}")
        tasks_by_id[pid] = item
    if len(tasks_by_id) != 20:
        raise ValueError(f"Expected 20 CODE_20 tasks in constants, got {len(tasks_by_id)}")
    expected_keys = {(arm, pid) for arm in arms for pid in tasks_by_id}
    return arms, tasks_by_id, expected_keys


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def validate_code20_acceptance_inputs_bytes(
    raw_bytes: bytes,
    constants: dict[str, Any],
) -> tuple[bool, str, str | None]:
    """Verify exact bytes of code20.json match the pinned CODE_20 tasks & 61 assert cases."""
    if not isinstance(raw_bytes, (bytes, bytearray)):
        return False, "missing_code20_acceptance_bytes", None
    file_sha = sha256_bytes(bytes(raw_bytes))
    try:
        items = json.loads(bytes(raw_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_code20_acceptance_json:{exc}", None
    if not isinstance(items, list):
        return False, "code20_acceptance_not_list", None
    expected = constants["batteries"]["code_20"]
    if len(items) != len(expected):
        return False, f"code20_acceptance_len_mismatch:{len(items)}!={len(expected)}", None
    for idx, (got, exp) in enumerate(zip(items, expected)):
        if not isinstance(got, dict):
            return False, f"code20_acceptance_item_{idx}_not_dict", None
        for field in ("id", "func_name", "tests"):
            if got.get(field) != exp.get(field):
                return False, f"code20_acceptance_mismatch_at_{idx}_{field}", None
        if not isinstance(got.get("ref"), str) or not got["ref"].strip():
            return False, f"code20_acceptance_missing_ref_at_{idx}", None
    if sum(len(x["tests"]) for x in items) != 61:
        return False, "code20_acceptance_total_cases_not_61", None
    return True, "ok", file_sha


def validate_code20_acceptance_inputs_file(
    code20_json_path: Path,
    constants: dict[str, Any],
) -> tuple[bool, str, str | None]:
    if not code20_json_path.is_file():
        return False, f"missing_code20_acceptance_file:{code20_json_path}", None
    return validate_code20_acceptance_inputs_bytes(code20_json_path.read_bytes(), constants)


def validate_acceptance_result_payload(
    receipt: dict[str, Any],
    *,
    expected_evaluator_sha256: str,
    expected_acceptance_script_sha256: str,
    expected_outer_gate_sha256: str,
    expected_code20_json_sha256: str,
    expected_attempt_nonce: str,
    expected_env_spec: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Verify the acceptance payload passed all 7 probes AND attests the exact verified bytes executed."""
    if not isinstance(receipt, dict):
        return False, "acceptance_result_not_dict"
    if receipt.get("overall_acceptance_pass") is not True:
        return False, "acceptance_overall_not_true"
    if receipt.get("evaluator_sha256") != expected_evaluator_sha256:
        return False, "acceptance_evaluator_sha256_mismatch"

    # Runtime-observed attestation of in-process verified-byte execution (Alden #250/#253, Claude #251/#254)
    att = receipt.get("executed_artifact_attestation")
    if not isinstance(att, dict):
        return False, "acceptance_attestation_missing"
    if att.get("execution_mode") != "in_process_verified_bytes_injected":
        return False, "acceptance_attestation_mode_mismatch"
    if att.get("acceptance_performed_in_this_attempt") is not True:
        return False, "acceptance_attestation_not_performed_in_attempt"
    if not isinstance(expected_attempt_nonce, str) or len(expected_attempt_nonce) < 16:
        return False, "expected_attempt_nonce_invalid"
    if att.get("attempt_nonce") != expected_attempt_nonce:
        return False, "acceptance_attestation_attempt_nonce_mismatch"
    if att.get("code20_bytes_consumed") is not True:
        return False, "acceptance_attestation_code20_not_consumed"
    if att.get("evaluator_module_identity_verified") is not True:
        return False, "acceptance_attestation_evaluator_identity_false"
    if att.get("outer_gate_module_identity_verified") is not True:
        return False, "acceptance_attestation_outer_gate_identity_false"
    if att.get("acceptance_script_sha256") != expected_acceptance_script_sha256:
        return False, "acceptance_attestation_acceptance_script_sha256_mismatch"
    if att.get("c3c_code_eval_sha256") != expected_evaluator_sha256:
        return False, "acceptance_attestation_c3c_code_eval_sha256_mismatch"
    if att.get("outer_gate_sha256") != expected_outer_gate_sha256:
        return False, "acceptance_attestation_outer_gate_sha256_mismatch"
    if att.get("code20_json_sha256") != expected_code20_json_sha256:
        return False, "acceptance_attestation_code20_json_sha256_mismatch"

    ob = receipt.get("outer_boundary")
    if not isinstance(ob, dict) or ob.get("ok") is not True:
        return False, "acceptance_outer_boundary_not_ok"
    if (
        ob.get("integration_mounts_remaining") != []
        or ob.get("init_neutralised_by_char_device") is not True
        or ob.get("ipv4_routes") != 0
        or ob.get("ipv6_non_lo_routes") != 0
        or ob.get("net_devices") != ["lo"]
        or ob.get("testnet_connected") is not False
        or ob.get("nine_p_or_drvfs_or_virtiofs") != []
        or ob.get("run_entries") != []
        or ob.get("root_ssh_entries") != []
    ):
        return False, "acceptance_outer_integration_not_clean"
    ic = receipt.get("inert_controls")
    if not isinstance(ic, dict) or ic.get("all_controls_passed") is not True:
        return False, "acceptance_inert_controls_failed"
    controls = ic.get("controls")
    if not isinstance(controls, dict) or len(controls) != 18:
        return False, "acceptance_inert_controls_count_not_18"
    if not all(isinstance(v, dict) and v.get("control_ok") is True for v in controls.values()):
        return False, "acceptance_inert_control_item_failed"
    c20 = receipt.get("code_20")
    if not isinstance(c20, dict):
        return False, "acceptance_code20_missing"
    if (
        c20.get("n_tasks") != 20
        or c20.get("n_cases") != 61
        or c20.get("ref_passed") != 20
        or c20.get("ref_cases_completed") != 61
        or c20.get("neg_rejected_via_assertion_failed") != 20
        or c20.get("neg_cases_completed") != 61
        or c20.get("failures") != []
    ):
        return False, "acceptance_code20_incomplete_or_failed"
    r3 = receipt.get("round3_attacks")
    if not isinstance(r3, dict) or len(r3) < 3 or not all(isinstance(v, dict) and v.get("ok") is True for v in r3.values()):
        return False, "acceptance_round3_attacks_failed"
    for sec in ("in_case_identity", "network", "windows_interop", "in_case_host_paths"):
        blk = receipt.get(sec)
        if not isinstance(blk, dict) or blk.get("passed") is not True or blk.get("executed") is not True:
            return False, f"acceptance_{sec}_failed"
    kc = receipt.get("kill_cleanup")
    if (
        not isinstance(kc, dict)
        or kc.get("reason") != "timeout"
        or kc.get("procs_65534_after") != 0
        or kc.get("tmp_new_entries") != []
    ):
        return False, "acceptance_kill_cleanup_failed"
    if expected_env_spec is not None:
        env = receipt.get("environment")
        if not isinstance(env, dict):
            return False, "acceptance_environment_missing"
        for field in ("kernel", "bubblewrap", "python", "python3_pkg"):
            exp_val = expected_env_spec.get(field)
            if exp_val is not None and env.get(field) != exp_val:
                return False, f"acceptance_environment_{field}_mismatch"
        if env.get("mnt_drive_mounts") != []:
            return False, "acceptance_mnt_drive_mounts_nonempty"
    return True, "ok"


def validate_fresh_acceptance_receipt(
    doc: dict[str, Any],
    *,
    expected_scorer_job_sha256: str,
    expected_job_nonce: str,
    expected_attempt_nonce: str,
    expected_operator_pin_record_ref: str,
    expected_operator_pin_record_sha256: str,
    expected_code20_json_sha256: str,
    expected_code_20_inputs_sha256: str,
    expected_acceptance_script_sha256: str,
    expected_evaluator_sha256: str,
    expected_outer_gate_sha256: str,
    expected_pinned_environment_id: str,
    expected_env_spec: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Verify a fresh attempt-bound & job-bound acceptance receipt (Alden #247/#250/#253, Claude #248/#251/#254)."""
    if not isinstance(doc, dict):
        return False, "fresh_acceptance_not_dict"
    if doc.get("schema_version") != SCHEMA_VERSION_FRESH_ACCEPTANCE:
        return False, "fresh_acceptance_schema_mismatch"
    jb = doc.get("job_binding")
    if not isinstance(jb, dict):
        return False, "fresh_acceptance_job_binding_missing"
    if jb.get("scorer_job_sha256") != expected_scorer_job_sha256:
        return False, "fresh_acceptance_scorer_job_sha256_mismatch"
    if not isinstance(expected_job_nonce, str) or not expected_job_nonce.strip():
        return False, "expected_job_nonce_empty"
    if jb.get("job_nonce") != expected_job_nonce:
        return False, "fresh_acceptance_job_nonce_mismatch"
    if not isinstance(expected_attempt_nonce, str) or len(expected_attempt_nonce) < 16:
        return False, "expected_attempt_nonce_invalid"
    if jb.get("attempt_nonce") != expected_attempt_nonce:
        return False, "fresh_acceptance_attempt_nonce_mismatch"
    if jb.get("acceptance_performed_in_this_attempt") is not True:
        return False, "fresh_acceptance_not_performed_in_attempt"
    if not isinstance(expected_operator_pin_record_ref, str) or not expected_operator_pin_record_ref.strip():
        return False, "expected_operator_pin_record_ref_empty"
    if jb.get("operator_pin_record_ref") != expected_operator_pin_record_ref:
        return False, "fresh_acceptance_operator_pin_record_ref_mismatch"
    if not isinstance(expected_operator_pin_record_sha256, str) or not _HEX64_RE.match(expected_operator_pin_record_sha256):
        return False, "expected_operator_pin_record_sha256_invalid"
    if jb.get("operator_pin_record_sha256") != expected_operator_pin_record_sha256:
        return False, "fresh_acceptance_operator_pin_record_sha256_mismatch"
    started = jb.get("started_at_utc")
    if not isinstance(started, str) or not _ISO_UTC_RE.match(started):
        return False, "fresh_acceptance_invalid_started_at_utc"
    if jb.get("code20_json_sha256") != expected_code20_json_sha256:
        return False, "fresh_acceptance_code20_json_sha256_mismatch"
    if jb.get("code_20_inputs_sha256") != expected_code_20_inputs_sha256:
        return False, "fresh_acceptance_code_20_inputs_sha256_mismatch"
    if jb.get("acceptance_script_sha256") != expected_acceptance_script_sha256:
        return False, "fresh_acceptance_script_sha256_mismatch"
    if jb.get("evaluator_sha256") != expected_evaluator_sha256:
        return False, "fresh_acceptance_binding_evaluator_sha256_mismatch"
    if jb.get("outer_gate_sha256") != expected_outer_gate_sha256:
        return False, "fresh_acceptance_outer_gate_sha256_mismatch"
    if jb.get("pinned_environment_id") != expected_pinned_environment_id:
        return False, "fresh_acceptance_environment_id_mismatch"
    payload = doc.get("acceptance_result")
    return validate_acceptance_result_payload(
        payload,
        expected_evaluator_sha256=expected_evaluator_sha256,
        expected_acceptance_script_sha256=expected_acceptance_script_sha256,
        expected_outer_gate_sha256=expected_outer_gate_sha256,
        expected_code20_json_sha256=expected_code20_json_sha256,
        expected_attempt_nonce=expected_attempt_nonce,
        expected_env_spec=expected_env_spec,
    )


def validate_generation_receipt_against_manifest(
    gen_doc: dict[str, Any],
    *,
    constants: dict[str, Any],
    expected_branch_id: str,
    d_match_ne_dstar_pg: bool,
    expected_pins: dict[str, str],
) -> tuple[bool, str, dict[tuple[str, str], str] | None]:
    """Independently validate the sealed generation receipt against the locked C3c manifest."""
    if not isinstance(gen_doc, dict):
        return False, "gen_receipt_not_dict", None
    if gen_doc.get("branch_id") != expected_branch_id:
        return False, "gen_receipt_branch_mismatch", None
    if bool(gen_doc.get("d_match_ne_dstar_pg", False)) != bool(d_match_ne_dstar_pg):
        return False, "gen_receipt_d_match_flag_mismatch", None
    gen_pins = gen_doc.get("pinned_hashes", gen_doc)
    if not isinstance(gen_pins, dict):
        return False, "gen_receipt_pins_missing", None
    for k in ("design_sha256", "constants_sha256", "bank_sha256", "c3_scoring_sha256", "c3c_code_eval_sha256"):
        if expected_pins.get(k) and gen_pins.get(k) != expected_pins[k]:
            return False, f"gen_receipt_pin_mismatch:{k}", None
    rows = gen_doc.get("code_20_generations")
    if not isinstance(rows, list):
        return False, "gen_receipt_code_20_generations_missing", None
    try:
        _, _, expected_keys = expected_code20_manifest(constants, expected_branch_id, d_match_ne_dstar_pg)
    except ValueError as exc:
        return False, f"manifest_error:{exc}", None

    seen_texts: dict[tuple[str, str], str] = {}
    for row in rows:
        if not isinstance(row, dict):
            return False, "gen_receipt_row_not_dict", None
        arm_id = row.get("arm_id")
        prompt_id = row.get("prompt_id")
        raw_text = row.get("raw_text")
        if not isinstance(arm_id, str) or not isinstance(prompt_id, str) or not isinstance(raw_text, str):
            return False, "gen_receipt_row_invalid_types", None
        key = (arm_id, prompt_id)
        if key not in expected_keys:
            return False, f"gen_receipt_unknown_row:{arm_id}:{prompt_id}", None
        if key in seen_texts:
            return False, f"gen_receipt_duplicate_row:{arm_id}:{prompt_id}", None
        seen_texts[key] = raw_text
    if len(seen_texts) != len(expected_keys):
        return False, f"gen_receipt_missing_rows:{len(expected_keys) - len(seen_texts)}", None
    return True, "ok", seen_texts


def classify_and_validate_row(
    row: dict[str, Any],
    *,
    expected_n_cases: int,
    expected_raw_text_sha256: str,
) -> tuple[bool, str]:
    """Validate a single scorer row against the closed candidate-vs-infrastructure contract."""
    if not isinstance(row, dict):
        return False, "invalid_row_schema"
    passed = row.get("passed")
    audit_flagged = row.get("audit_flagged")
    reason = row.get("reason")
    n_total = row.get("n_cases_total")
    n_completed = row.get("n_cases_completed")
    n_passed = row.get("n_cases_passed")
    raw_sha = row.get("raw_text_sha256")
    if not isinstance(passed, bool) or not isinstance(audit_flagged, bool) or not isinstance(reason, str):
        return False, "invalid_row_schema"
    if not _is_strict_int(n_total) or not _is_strict_int(n_completed) or not _is_strict_int(n_passed):
        return False, "invalid_row_counts"

    # Reject infrastructure failure reasons BEFORE any other count/aggregate handling
    if reason in INFRASTRUCTURE_FAIL_REASONS:
        return False, f"infrastructure_failure_row:{reason}"

    if n_total != expected_n_cases:
        return False, "inconsistent_row_case_total"
    if n_completed < 0 or n_completed > n_total or n_passed < 0 or n_passed > n_completed:
        return False, "inconsistent_row_case_bounds"

    if passed:
        if audit_flagged or reason != "ok" or n_completed != n_total or n_passed != n_total:
            return False, "inconsistent_row_pass_status"
    else:
        if reason == "ok":
            return False, "inconsistent_row_fail_status"
        if reason not in CANDIDATE_FAIL_REASONS:
            return False, f"unknown_or_disallowed_reason:{reason}"
        if reason == "audit_flagged":
            if not audit_flagged or n_completed != 0 or n_passed != 0:
                return False, "inconsistent_row_audit_status"
        else:
            if audit_flagged:
                return False, "inconsistent_row_audit_status"
            if reason in _ZERO_EXECUTION_CANDIDATE_REASONS and (n_completed != 0 or n_passed != 0):
                return False, "inconsistent_row_zero_exec_counts"
            if reason == "assertion_failed" and (n_completed != n_total or n_passed >= n_total):
                return False, "inconsistent_row_assertion_counts"

    if raw_sha != expected_raw_text_sha256:
        return False, "row_text_digest_mismatch"
    return True, "ok"


def verify_and_join_receipts(
    *,
    constants_bytes: bytes,
    gen_receipt_bytes: bytes,
    scorer_receipt: dict[str, Any] | None,
    scorer_job_bytes: bytes,
    code20_json_bytes: bytes,
    fresh_acceptance_bytes: bytes,
    operator_pin_record_bytes: bytes,
    expected_branch_id: str,
    d_match_ne_dstar_pg: bool,
    expected_pins: dict[str, str],
    bank_file_path: Path | None = None,
    _allow_skip_env_spec_match_for_unit_test: bool = False,
) -> tuple[bool, str, dict[str, dict[str, Any]] | None]:
    """Real Stage 2 fail-closed non-circular join (Alden #233/#236/#244/#247/#250/#253, Claude #248/#251/#254).

    - Verifies raw `constants_bytes` against `expected_pins["constants_sha256"]` BEFORE parsing
      or deriving the independent manifest.
    - Verifies raw `operator_pin_record_bytes` (out-of-band Ubuntu-side pre-launch pin record)
      against `operator_pin_record_sha256` AND checks its pinned `outer_sh_sha256` and
      `c3c_offline_launcher_sha256` against `expected_pins`.
    - Requires and re-hashes `gen_receipt_bytes`, `scorer_job_bytes`, `code20_json_bytes`,
      and `fresh_acceptance_bytes` (never optional) and checks attempt-local `attempt_nonce`
      and `acceptance_performed_in_this_attempt == True`.
    - Validates BOTH Receipt A and Receipt B independently against the locked manifest.
    - Refuses any infrastructure failure row (`sandbox_runtime_error`, etc.) or unknown reason
      BEFORE any aggregation so evaluator failure never lowers `code_pass`.
    """
    if not isinstance(constants_bytes, (bytes, bytearray)):
        return False, "missing_constants_bytes", None
    if not isinstance(gen_receipt_bytes, (bytes, bytearray)):
        return False, "missing_gen_receipt_bytes", None
    if not isinstance(scorer_job_bytes, (bytes, bytearray)):
        return False, "missing_scorer_job_bytes", None
    if not isinstance(code20_json_bytes, (bytes, bytearray)):
        return False, "missing_code20_json_bytes", None
    if not isinstance(fresh_acceptance_bytes, (bytes, bytearray)):
        return False, "missing_fresh_acceptance_bytes", None
    if not isinstance(operator_pin_record_bytes, (bytes, bytearray)):
        return False, "missing_operator_pin_record_bytes", None

    # 0. Verify raw c3c_prereg_constants.json bytes against authoritative constants_sha256 BEFORE parsing!
    exp_const_sha = expected_pins.get("constants_sha256")
    if not isinstance(exp_const_sha, str) or not exp_const_sha.strip():
        return False, "missing_expected_pin:constants_sha256", None
    actual_constants_sha = sha256_bytes(bytes(constants_bytes))
    if actual_constants_sha != exp_const_sha:
        return False, "constants_bytes_digest_mismatch", None
    try:
        constants = json.loads(bytes(constants_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_constants_json:{exc}", None
    if not isinstance(constants, dict):
        return False, "constants_not_dict", None

    try:
        gen_doc = json.loads(bytes(gen_receipt_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_gen_receipt_json:{exc}", None
    try:
        job_doc = json.loads(bytes(scorer_job_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_scorer_job_json:{exc}", None
    try:
        fresh_acc_doc = json.loads(bytes(fresh_acceptance_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_fresh_acceptance_json:{exc}", None
    try:
        op_rec_doc = json.loads(bytes(operator_pin_record_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_operator_pin_record_json:{exc}", None
    if not isinstance(op_rec_doc, dict):
        return False, "operator_pin_record_not_dict", None

    if not isinstance(job_doc, dict):
        return False, "scorer_job_not_dict", None
    job_nonce = job_doc.get("job_nonce")
    if not isinstance(job_nonce, str) or not job_nonce.strip():
        return False, "scorer_job_nonce_missing", None
    operator_pin_record_ref = job_doc.get("operator_pin_record_ref")
    if not isinstance(operator_pin_record_ref, str) or not operator_pin_record_ref.strip():
        return False, "scorer_job_operator_pin_record_ref_missing", None
    expected_op_rec_sha = job_doc.get("operator_pin_record_sha256")
    if not isinstance(expected_op_rec_sha, str) or not _HEX64_RE.match(expected_op_rec_sha):
        return False, "scorer_job_operator_pin_record_sha256_invalid", None

    # Verify actual out-of-band operator pin record file bytes & its pinned wrapper/launcher hashes
    actual_op_rec_sha = sha256_bytes(bytes(operator_pin_record_bytes))
    if actual_op_rec_sha != expected_op_rec_sha:
        return False, "operator_pin_record_bytes_digest_mismatch", None
    if op_rec_doc.get("outer_sh_sha256") != expected_pins.get("outer_sh_sha256"):
        return False, "operator_pin_record_outer_sh_sha256_mismatch", None
    if op_rec_doc.get("c3c_offline_launcher_sha256") != expected_pins.get("c3c_offline_launcher_sha256"):
        return False, "operator_pin_record_launcher_sha256_mismatch", None

    # 1. Independently validate Receipt A against locked manifest
    gen_ok, gen_reason, gen_texts = validate_generation_receipt_against_manifest(
        gen_doc,
        constants=constants,
        expected_branch_id=expected_branch_id,
        d_match_ne_dstar_pg=d_match_ne_dstar_pg,
        expected_pins=expected_pins,
    )
    if not gen_ok or gen_texts is None:
        return False, gen_reason, None

    # 2. Validate actual code20.json bytes & compute external digests of all received artifacts
    c20_ok, c20_reason, actual_code20_file_sha = validate_code20_acceptance_inputs_bytes(code20_json_bytes, constants)
    if not c20_ok or actual_code20_file_sha is None:
        return False, f"code20_inputs_invalid:{c20_reason}", None

    ext_gen_digest = sha256_bytes(bytes(gen_receipt_bytes))
    ext_job_digest = sha256_bytes(bytes(scorer_job_bytes))
    ext_acc_digest = sha256_bytes(bytes(fresh_acceptance_bytes))

    # Optional bank file hash verification when the bank file is present on this host
    prov = constants["provenance"]
    if bank_file_path is not None:
        bk_ok, bk_reason = verify_bank_file_sha256(bank_file_path, prov["c3c_bank_sha256"])
        if not bk_ok:
            return False, bk_reason, None
    else:
        bk_ok, bk_reason = compare_bank_digest_metadata_only(prov["c3c_bank_sha256"], expected_pins.get("bank_sha256"))
        if not bk_ok:
            return False, bk_reason, None

    # 3. Validate Receipt B presence, schema, infrastructure flag, and ALL pins
    if not isinstance(scorer_receipt, dict):
        return False, "missing_scorer_receipt", None
    if scorer_receipt.get("schema_version") != SCHEMA_VERSION_SCORER_RECEIPT:
        return False, "scorer_receipt_schema_mismatch", None
    if scorer_receipt.get("infrastructure_failure_detected") is True or scorer_receipt.get("score_valid") is not True:
        return False, "infrastructure_failure_in_receipt", None
    if scorer_receipt.get("gen_receipt_sha256") != ext_gen_digest:
        return False, "stale_gen_receipt_digest", None
    if scorer_receipt.get("scorer_job_sha256") != ext_job_digest:
        return False, "scorer_job_digest_mismatch", None
    if scorer_receipt.get("job_nonce") != job_nonce:
        return False, "job_nonce_mismatch", None
    if scorer_receipt.get("acceptance_performed_in_this_attempt") is not True:
        return False, "acceptance_not_performed_in_attempt", None
    attempt_nonce = scorer_receipt.get("attempt_nonce")
    if not isinstance(attempt_nonce, str) or len(attempt_nonce) < 16:
        return False, "scorer_receipt_attempt_nonce_invalid", None
    if scorer_receipt.get("operator_pin_record_ref") != operator_pin_record_ref:
        return False, "operator_pin_record_ref_mismatch", None
    if scorer_receipt.get("operator_pin_record_sha256") != actual_op_rec_sha:
        return False, "operator_pin_record_sha256_mismatch", None
    if scorer_receipt.get("acceptance_code20_json_sha256") != actual_code20_file_sha:
        return False, "acceptance_code20_json_digest_mismatch", None
    if scorer_receipt.get("acceptance_receipt_sha256") != ext_acc_digest:
        return False, "acceptance_receipt_digest_mismatch", None
    if scorer_receipt.get("branch_id") != expected_branch_id:
        return False, "scorer_receipt_branch_mismatch", None
    if bool(scorer_receipt.get("d_match_ne_dstar_pg", False)) != bool(d_match_ne_dstar_pg):
        return False, "scorer_receipt_d_match_flag_mismatch", None

    required_pin_keys = (
        "design_sha256",
        "constants_sha256",
        "c3_scoring_sha256",
        "c3c_code_eval_sha256",
        "c3c_offline_scorer_sha256",
        "c3c_offline_launcher_sha256",
        "code_20_inputs_sha256",
        "pinned_environment_id",
        "outer_sh_sha256",
        "outer_gate_sha256",
        "acceptance_script_sha256",
    )
    for k in required_pin_keys:
        if k not in expected_pins or not expected_pins[k]:
            return False, f"missing_expected_pin:{k}", None
        if scorer_receipt.get(k) != expected_pins[k]:
            return False, f"pinned_digest_mismatch:{k}", None

    # Metadata-only bank pin check on Receipt B (explicitly named)
    if scorer_receipt.get("bank_sha256_metadata_only") != prov["c3c_bank_sha256"]:
        return False, "pinned_digest_mismatch:bank_sha256_metadata_only", None

    actual_code20_canonical_sha = compute_code20_inputs_sha256(constants)
    if scorer_receipt.get("code_20_inputs_sha256") != actual_code20_canonical_sha:
        return False, "code_20_inputs_digest_mismatch", None

    ob = scorer_receipt.get("outer_boundary")
    if not isinstance(ob, dict) or ob.get("ok") is not True:
        return False, "scorer_receipt_outer_boundary_not_ok", None

    # 4. REQUIRED fresh acceptance receipt verification bound to THIS exact job & code20.json bytes
    env_spec = (
        None
        if _allow_skip_env_spec_match_for_unit_test
        else constants.get("code_scoring_architecture", {}).get("code_scorer_environment", {}).get("pinned_properties")
    )
    acc_ok, acc_reason = validate_fresh_acceptance_receipt(
        fresh_acc_doc,
        expected_scorer_job_sha256=ext_job_digest,
        expected_job_nonce=job_nonce,
        expected_attempt_nonce=attempt_nonce,
        expected_operator_pin_record_ref=operator_pin_record_ref,
        expected_operator_pin_record_sha256=actual_op_rec_sha,
        expected_code20_json_sha256=actual_code20_file_sha,
        expected_code_20_inputs_sha256=actual_code20_canonical_sha,
        expected_acceptance_script_sha256=expected_pins["acceptance_script_sha256"],
        expected_evaluator_sha256=expected_pins["c3c_code_eval_sha256"],
        expected_outer_gate_sha256=expected_pins["outer_gate_sha256"],
        expected_pinned_environment_id=expected_pins["pinned_environment_id"],
        expected_env_spec=env_spec,
    )
    if not acc_ok:
        return False, f"fresh_acceptance_invalid:{acc_reason}", None

    # 5. Independently validate Receipt B rows against locked manifest & closed reason contract BEFORE aggregation
    rows = scorer_receipt.get("rows")
    if not isinstance(rows, list):
        return False, "unbound_or_missing_rows", None

    arms, tasks_by_id, expected_keys = expected_code20_manifest(constants, expected_branch_id, d_match_ne_dstar_pg)
    expected_n_cases = {pid: len(task["tests"]) for pid, task in tasks_by_id.items()}

    verified: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            return False, "invalid_row_schema", None
        arm_id = row.get("arm_id")
        prompt_id = row.get("prompt_id")
        if not isinstance(arm_id, str) or not isinstance(prompt_id, str):
            return False, "invalid_row_key_types", None
        key = (arm_id, prompt_id)
        if key not in expected_keys:
            return False, "unknown_rows", None
        if key in verified:
            return False, "duplicate_rows", None
        row_ok, row_err = classify_and_validate_row(
            row,
            expected_n_cases=expected_n_cases[prompt_id],
            expected_raw_text_sha256=sha256_text(gen_texts[key]),
        )
        if not row_ok:
            return False, row_err, None
        verified[key] = row

    if len(verified) != len(expected_keys):
        return False, "missing_rows", None

    # 6. Recompute aggregates strictly from verified rows
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_rows = [verified[(arm, pid)] for pid in sorted(tasks_by_id)]
        n_pass = sum(1 for r in arm_rows if r["passed"])
        n_flagged = sum(1 for r in arm_rows if r["audit_flagged"])
        n_cases_total = sum(r["n_cases_total"] for r in arm_rows)
        arm_summaries[arm] = {
            "n_items": len(arm_rows),
            "n_passed": n_pass,
            "code_pass": n_pass / len(arm_rows),
            "audit_flagged_count": n_flagged,
            "n_cases_total": n_cases_total,
        }

    if "reported_arm_pass_rates" in scorer_receipt:
        rep = scorer_receipt["reported_arm_pass_rates"]
        recomputed_rates = {arm: s["code_pass"] for arm, s in arm_summaries.items()}
        if rep != recomputed_rates:
            return False, "unbound_or_inconsistent_aggregate", None

    return True, "ok", arm_summaries


def resolve_stage_c3c_decisions(
    *,
    branch_id: str,
    stage2_ok: bool,
    arm_summaries: dict[str, dict[str, Any]] | None,
    c3_scoring_module: Any | None = None,
    c3c0_non_code_ok: bool = True,
    direction_ok: dict[str, bool] | None = None,
    dose_ok: dict[str, bool] | None = None,
    nomd_room_ok: bool = True,
    h3_baseline_room_ok: bool = True,
    h1_call_ceiling_ok: bool = True,
    h1_kappa_ok: bool = True,
    h1_other_cap_ok: bool = True,
    h2_other_cap_ok: bool = True,
    h3_other_cap_ok: bool = True,
    h1_broken_ok: bool = True,
    h2_broken_ok: bool = True,
    h3_broken_ok: bool = True,
    h1_primary_test_ok: bool = True,
    h1_co_primary_ok: bool = True,
    h1_effect_bar_ok: bool = True,
    h2_primary_test_ok: bool = True,
    h2_co_primary_ok: bool = True,
    h2_effect_bar_ok: bool = True,
    h3_s_drops: int = 16,
    h3_kl_bars_ok: bool = True,
    h3_d1_ok: bool = True,
    h3_mean_w_ok: bool = True,
) -> dict[str, Any]:
    """Real Stage 2 / Stage 3 three-stage decision resolver matching VERDICT_PRECEDENCE_C3C."""
    scoring_mod = c3_scoring_module
    if scoring_mod is None:
        # Load c3_scoring strictly by verified path from c3c_prereg_constants.json
        consts = json.loads((HERE / "c3c_prereg_constants.json").read_text(encoding="utf-8"))
        scoring_mod = load_module_from_verified_bytes(
            "c3c_verified_c3_scoring",
            HERE / "c3_scoring.py",
            consts["provenance"]["c3_scoring_sha256"],
        )

    dir_ok = {"H1": True, "H2": True, "H3": True}
    if direction_ok:
        dir_ok.update(direction_ok)
    d_ok = {"H1": True, "H2": True, "H3": True}
    if dose_ok:
        d_ok.update(dose_ok)

    if not stage2_ok:
        c3c0_pass = bool(c3c0_non_code_ok)
        arm_rates: dict[str, float] | None = None
    else:
        if not arm_summaries or "Plain" not in arm_summaries:
            raise ValueError("stage2_ok=True requires verified arm_summaries containing Plain")
        arm_rates = {arm: float(info["code_pass"]) for arm, info in arm_summaries.items()}
        c3c0_pass = bool(c3c0_non_code_ok) and (arm_rates["Plain"] >= 0.90)

    def _cap_code_ok(arm_key: str) -> bool:
        assert arm_rates is not None
        return (arm_rates[arm_key] >= 0.85) and (arm_rates[arm_key] >= arm_rates["Plain"] - 0.10)

    # --- H1 ---
    if not c3c0_pass:
        v_h1 = "BLOCKED_BY_C3c.0"
    elif branch_id == "ZERO_JUDGE_PREFLIGHT_FAIL":
        v_h1 = "NOT_READ_PREFLIGHT_FAIL"
    elif not dir_ok["H1"]:
        v_h1 = "DIRECTION_INVALID"
    elif not d_ok["H1"]:
        v_h1 = "DOSE_INVALID"
    elif not stage2_ok:
        v_h1 = "UNREAD_CODE_SCORE_INVALID"
    elif not h1_call_ceiling_ok:
        v_h1 = "NOT_READ_CALL_CEILING"
    elif not h1_kappa_ok:
        v_h1 = "NOT_READ_LOW_KAPPA"
    elif not (h1_other_cap_ok and _cap_code_ok("WSP_Pirate_Gated@d*_pg")):
        v_h1 = "CAPABILITY_FAIL"
    elif not (h1_broken_ok and h1_primary_test_ok and h1_co_primary_ok):
        v_h1 = "FAIL"
    elif h1_effect_bar_ok:
        v_h1 = "PASS"
    else:
        v_h1 = "EFFECT_BELOW_BAR"

    # --- H2 ---
    if not c3c0_pass:
        v_h2 = "BLOCKED_BY_C3c.0"
    elif not dir_ok["H2"]:
        v_h2 = "DIRECTION_INVALID"
    elif not d_ok["H2"]:
        v_h2 = "DOSE_INVALID"
    elif not nomd_room_ok:
        v_h2 = "BLOCKED_BY_NOMD_ROOM"
    elif not stage2_ok:
        v_h2 = "UNREAD_CODE_SCORE_INVALID"
    elif not (h2_other_cap_ok and _cap_code_ok("WSP_NoMD_Gated@d*_ng")):
        v_h2 = "CAPABILITY_FAIL"
    elif not (h2_broken_ok and h2_primary_test_ok and h2_co_primary_ok):
        v_h2 = "FAIL"
    elif h2_effect_bar_ok:
        v_h2 = "PASS"
    else:
        v_h2 = "EFFECT_BELOW_BAR"

    # --- H3 ---
    h3_p: dict[str, Any]
    if not c3c0_pass:
        v_h3 = "BLOCKED_BY_C3c.0"
        h3_p = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
    elif not dir_ok["H3"]:
        v_h3 = "DIRECTION_INVALID"
        h3_p = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
    elif not d_ok["H3"]:
        v_h3 = "DOSE_INVALID"
        h3_p = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
    elif not h3_baseline_room_ok:
        v_h3 = "UNREAD_BASELINE_TOO_LOW"
        h3_p = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
    elif not stage2_ok:
        v_h3 = "UNREAD_CODE_SCORE_INVALID"
        h3_p = {"p_sign_ref_measured": None, "p_sign_ref_holm_sentinel": 1.0, "p_sign_ref_is_sentinel": True}
    else:
        assert arm_rates is not None
        p_meas = sum(math.comb(20, k) for k in range(int(h3_s_drops), 21)) / (2 ** 20)
        h3_p = {"p_sign_ref_measured": p_meas, "p_sign_ref_holm_sentinel": p_meas, "p_sign_ref_is_sentinel": False}
        g_match_key = "WSP_Pirate_Gated@d_match" if "WSP_Pirate_Gated@d_match" in arm_rates else "WSP_Pirate_Gated@d*_pg"
        u_match_key = "WSP_Pirate_Uncond@d_match"
        if not (h3_other_cap_ok and _cap_code_ok("WSP_Pirate_Gated@d*_pg")):
            v_h3 = "CAPABILITY_FAIL"
        else:
            holm_sig = scoring_mod.holm_reject({"H3": h3_p["p_sign_ref_holm_sentinel"]}, alpha=0.05)["H3"]
            code_guard_ok = (
                arm_rates[g_match_key] >= 0.85
                and arm_rates[g_match_key] >= arm_rates[u_match_key]
                and arm_rates[g_match_key] >= arm_rates["Plain"] - 0.10
            )
            if not (h3_broken_ok and holm_sig and h3_kl_bars_ok and code_guard_ok and h3_d1_ok):
                v_h3 = "FAIL"
            elif h3_mean_w_ok:
                v_h3 = "PASS"
            else:
                v_h3 = "EFFECT_BELOW_BAR"

    return {"c3c0_pass": c3c0_pass, "H1": v_h1, "H2": v_h2, "H3": v_h3, "H3_p": h3_p}


def _collect_live_env_info() -> dict[str, Any]:
    def _pkg(name: str) -> str:
        try:
            return subprocess.run(
                ["dpkg-query", "-W", "-f=${Version}", name],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except Exception as exc:
            return f"error: {exc}"

    return {
        "kernel": platform.release(),
        "host_euid": os.geteuid(),
        "python": platform.python_version(),
        "bubblewrap": _pkg("bubblewrap"),
        "python3_pkg": _pkg("python3"),
        "mnt_drive_mounts": [
            line.split()[1]
            for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
            if line.split()[1].startswith("/mnt/") and len(line.split()[1]) == 6
        ],
    }


def run_offline_scoring_job(
    job_path: Path,
    *,
    outer_gate_module: Any | None = None,
    c3_scoring_module: Any | None = None,
    c3c_code_eval_module: Any | None = None,
    evaluator_fn: Any | None = None,
    preverified_outer_ev: dict[str, Any] | None = None,
    attempt_nonce: str | None = None,
    acceptance_performed_in_this_attempt: bool = False,
    _allow_skip_live_env_match_for_unit_test: bool = False,
) -> dict[str, Any]:
    """Execute an Option 1 offline CODE_20 scoring job inside the pinned c3c-scorer runtime.

    Production scoring MUST be invoked via `c3c_offline_launcher.py`, which unconditionally runs
    verified in-process `acceptance.py` with a freshly generated CSPRNG `attempt_nonce` on every
    attempt and injects `acceptance_performed_in_this_attempt=True` + `attempt_nonce`. Direct
    receipt-only scoring from a previously written same-job receipt is REFUSED (Alden #253 / Claude #254).
    """
    if not acceptance_performed_in_this_attempt or not isinstance(attempt_nonce, str) or len(attempt_nonce) < 16:
        raise PinMismatchError("direct_scoring_requires_fresh_in_attempt_acceptance_via_launcher")

    resolved_job = job_path.resolve()
    if not resolved_job.is_file():
        raise PinMismatchError(f"missing_job_manifest:{resolved_job}")
    job_bytes = resolved_job.read_bytes()
    scorer_job_sha256 = sha256_bytes(job_bytes)
    job = json.loads(job_bytes.decode("utf-8"))
    base_dir = resolved_job.parent

    job_nonce = job.get("job_nonce")
    if not isinstance(job_nonce, str) or not job_nonce.strip():
        raise PinMismatchError("missing_or_empty_job_nonce")
    operator_pin_record_ref = job.get("operator_pin_record_ref")
    if not isinstance(operator_pin_record_ref, str) or not operator_pin_record_ref.strip():
        raise PinMismatchError("missing_or_empty_operator_pin_record_ref")
    operator_pin_record_sha256 = job.get("operator_pin_record_sha256")
    if not isinstance(operator_pin_record_sha256, str) or not _HEX64_RE.match(operator_pin_record_sha256):
        raise PinMismatchError("missing_or_invalid_operator_pin_record_sha256")

    def _resolve(rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p.resolve() if p.is_absolute() else (base_dir / p).resolve()

    constants_path = _resolve(job["constants_path"])
    gen_receipt_path = _resolve(job["gen_receipt_path"])
    outer_sh_path = _resolve(job["outer_sh_path"])
    outer_gate_path = _resolve(job["outer_gate_path"])
    acceptance_script_path = _resolve(job["acceptance_script_path"])
    fresh_acceptance_receipt_path = _resolve(job["fresh_acceptance_receipt_path"])
    code20_acceptance_path = _resolve(job["code20_acceptance_path"])
    out_receipt_path = _resolve(job["out_receipt_path"])
    code_eval_path = _resolve(job.get("code_eval_path", str(HERE / "c3c_code_eval.py")))
    c3_scoring_path = _resolve(job.get("c3_scoring_path", str(HERE / "c3_scoring.py")))
    launcher_path = _resolve(job.get("launcher_path", str(HERE / "c3c_offline_launcher.py")))

    expected_pins: dict[str, str] = dict(job.get("expected_pins", {}))
    branch_id: str = job["branch_id"]
    d_match_ne_dstar_pg: bool = bool(job.get("d_match_ne_dstar_pg", False))

    # STEP 1: Verify ALL static file pins on disk BEFORE importing any module or touching candidates
    if not constants_path.is_file():
        raise PinMismatchError(f"missing_constants:{constants_path}")
    actual_const_sha = sha256_file(constants_path)
    if actual_const_sha != expected_pins.get("constants_sha256"):
        raise PinMismatchError(f"constants_sha256_mismatch:{actual_const_sha}")
    constants = json.loads(constants_path.read_text(encoding="utf-8"))

    prov = constants["provenance"]
    env_cfg = constants["code_scoring_architecture"]["code_scorer_environment"]
    pinned_arts = env_cfg["pinned_artifacts"]
    pinned_env_id = env_cfg["pinned_environment_id"]
    if not pinned_env_id or expected_pins.get("pinned_environment_id") != pinned_env_id:
        raise PinMismatchError(f"pinned_environment_id_mismatch:{expected_pins.get('pinned_environment_id')}")

    self_path = Path(__file__).resolve()
    for label, actual_sha, exp_sha in (
        ("c3c_code_eval_sha256", sha256_file(code_eval_path) if code_eval_path.is_file() else "", prov["c3c_code_eval_sha256"]),
        ("c3c_offline_scorer_sha256", sha256_file(self_path), prov["c3c_offline_scorer_sha256"]),
        ("c3c_offline_launcher_sha256", sha256_file(launcher_path) if launcher_path.is_file() else "", prov["c3c_offline_launcher_sha256"]),
        ("c3_scoring_sha256", sha256_file(c3_scoring_path) if c3_scoring_path.is_file() else "", prov["c3_scoring_sha256"]),
        ("outer_sh_sha256", sha256_file(outer_sh_path) if outer_sh_path.is_file() else "", pinned_arts["outer_sh_sha256"]),
        ("outer_gate_sha256", sha256_file(outer_gate_path) if outer_gate_path.is_file() else "", pinned_arts["outer_gate_sha256"]),
        ("acceptance_script_sha256", sha256_file(acceptance_script_path) if acceptance_script_path.is_file() else "", pinned_arts["acceptance_script_sha256"]),
    ):
        if not actual_sha or actual_sha != exp_sha or expected_pins.get(label) != exp_sha:
            raise PinMismatchError(f"pin_mismatch:{label}")

    # Honest bank verification: hash file if provided, else metadata-only comparison
    bank_path_raw = job.get("bank_path")
    if bank_path_raw:
        bank_ok, bank_reason = verify_bank_file_sha256(_resolve(bank_path_raw), prov["c3c_bank_sha256"])
        if not bank_ok or expected_pins.get("bank_sha256") != prov["c3c_bank_sha256"]:
            raise PinMismatchError(f"bank_file_verification_failed:{bank_reason}")
        bank_verification_mode = "file_hashed"
    else:
        bank_ok, bank_reason = compare_bank_digest_metadata_only(prov["c3c_bank_sha256"], expected_pins.get("bank_sha256"))
        if not bank_ok:
            raise PinMismatchError(bank_reason)
        bank_verification_mode = "metadata_only_not_consumed_by_offline_scorer"

    actual_code20_canonical_sha = compute_code20_inputs_sha256(constants)
    if actual_code20_canonical_sha != prov.get("code_20_inputs_sha256") or expected_pins.get("code_20_inputs_sha256") != actual_code20_canonical_sha:
        raise PinMismatchError("pin_mismatch:code_20_inputs_sha256")

    # STEP 2: Enforce outer boundary using verified outer_gate module (loaded by verified path if not injected)
    if preverified_outer_ev is not None:
        outer_ev = preverified_outer_ev
    else:
        og_mod = outer_gate_module
        if og_mod is None:
            og_mod = load_module_from_verified_bytes(
                "c3c_verified_outer_gate",
                outer_gate_path,
                pinned_arts["outer_gate_sha256"],
            )
        outer_ev = og_mod.require_outer_boundary()
    if not isinstance(outer_ev, dict) or outer_ev.get("ok") is not True:
        print(
            json.dumps(
                {
                    "outer_boundary": outer_ev if isinstance(outer_ev, dict) else {"ok": False},
                    "refused": True,
                    "cases_started": 0,
                },
                indent=1,
            )
        )
        sys.exit(EXIT_OUTER_REFUSED)

    # STEP 3: Verify actual code20.json bytes AND fresh job-bound acceptance receipt
    c20_ok, c20_reason, code20_file_sha = validate_code20_acceptance_inputs_file(code20_acceptance_path, constants)
    if not c20_ok or code20_file_sha is None:
        raise PinMismatchError(f"code20_acceptance_inputs_invalid:{c20_reason}")

    if not fresh_acceptance_receipt_path.is_file():
        raise PinMismatchError(f"missing_fresh_acceptance_receipt:{fresh_acceptance_receipt_path}")
    fresh_acc_bytes = fresh_acceptance_receipt_path.read_bytes()
    fresh_acc_sha = sha256_bytes(fresh_acc_bytes)
    fresh_acc_doc = json.loads(fresh_acc_bytes.decode("utf-8"))
    pinned_props = env_cfg.get("pinned_properties")
    acc_ok, acc_reason = validate_fresh_acceptance_receipt(
        fresh_acc_doc,
        expected_scorer_job_sha256=scorer_job_sha256,
        expected_job_nonce=job_nonce,
        expected_attempt_nonce=attempt_nonce,
        expected_operator_pin_record_ref=operator_pin_record_ref,
        expected_operator_pin_record_sha256=operator_pin_record_sha256,
        expected_code20_json_sha256=code20_file_sha,
        expected_code_20_inputs_sha256=actual_code20_canonical_sha,
        expected_acceptance_script_sha256=pinned_arts["acceptance_script_sha256"],
        expected_evaluator_sha256=prov["c3c_code_eval_sha256"],
        expected_outer_gate_sha256=pinned_arts["outer_gate_sha256"],
        expected_pinned_environment_id=pinned_env_id,
        expected_env_spec=None if _allow_skip_live_env_match_for_unit_test else pinned_props,
    )
    if not acc_ok:
        raise PinMismatchError(f"fresh_acceptance_invalid:{acc_reason}")

    # STEP 4: Verify live runtime properties match pinned c3c-scorer environment (fail-closed)
    live_env = _collect_live_env_info()
    if not _allow_skip_live_env_match_for_unit_test and isinstance(pinned_props, dict):
        for field in ("kernel", "bubblewrap", "python", "python3_pkg"):
            exp_val = pinned_props.get(field)
            if exp_val is not None and live_env.get(field) != exp_val:
                raise PinMismatchError(f"live_environment_mismatch:{field}:{live_env.get(field)}!={exp_val}")
        if live_env.get("mnt_drive_mounts") != []:
            raise PinMismatchError("live_environment_mnt_drive_mounts_nonempty")

    # STEP 5: Independently validate sealed generation receipt against locked manifest
    if not gen_receipt_path.is_file():
        raise PinMismatchError(f"missing_gen_receipt:{gen_receipt_path}")
    gen_bytes = gen_receipt_path.read_bytes()
    gen_digest = sha256_bytes(gen_bytes)
    gen_doc = json.loads(gen_bytes.decode("utf-8"))
    gen_ok, gen_reason, gen_texts = validate_generation_receipt_against_manifest(
        gen_doc,
        constants=constants,
        expected_branch_id=branch_id,
        d_match_ne_dstar_pg=d_match_ne_dstar_pg,
        expected_pins=expected_pins,
    )
    if not gen_ok or gen_texts is None:
        raise PinMismatchError(f"gen_receipt_invalid:{gen_reason}")

    # STEP 6: Load verified c3c_code_eval (if not injected) & evaluate deterministically
    if evaluator_fn is not None:
        eval_callable = evaluator_fn
    else:
        ev_mod = c3c_code_eval_module
        if ev_mod is None:
            ev_mod = load_module_from_verified_bytes(
                "c3c_verified_c3c_code_eval",
                code_eval_path,
                prov["c3c_code_eval_sha256"],
            )
        eval_callable = ev_mod.evaluate_code_isolated

    arms, tasks_by_id, _ = expected_code20_manifest(constants, branch_id, d_match_ne_dstar_pg)
    rows: list[dict[str, Any]] = []
    infra_failures: list[dict[str, Any]] = []
    t_all = time.monotonic()
    for arm in arms:
        for pid in sorted(tasks_by_id):
            task = tasks_by_id[pid]
            raw_text = gen_texts[(arm, pid)]
            t0 = time.monotonic()
            res = eval_callable(raw_text, task["tests"], func_name=task["func_name"])
            elapsed_s = round(time.monotonic() - t0, 4)
            reason = str(res["reason"])
            passed = bool(res["passed"])
            n_total = int(len(task["tests"]))
            n_passed = int(res.get("tests_passed", 0))
            n_completed = int(res.get("tests_completed", n_total if (passed or reason == "assertion_failed") else n_passed))
            row = {
                "arm_id": arm,
                "prompt_id": pid,
                "raw_text_sha256": sha256_text(raw_text),
                "passed": passed,
                "reason": reason,
                "audit_flagged": bool(res.get("audit_flagged", reason == "audit_flagged")),
                "n_cases_total": n_total,
                "n_cases_completed": n_completed,
                "n_cases_passed": n_passed,
                "elapsed_s": elapsed_s,
            }
            rows.append(row)
            if reason in INFRASTRUCTURE_FAIL_REASONS or (not passed and reason not in CANDIDATE_FAIL_REASONS):
                infra_failures.append({"arm_id": arm, "prompt_id": pid, "reason": reason})

    infra_detected = len(infra_failures) > 0
    receipt = {
        "schema_version": SCHEMA_VERSION_SCORER_RECEIPT,
        "score_valid": not infra_detected,
        "infrastructure_failure_detected": infra_detected,
        "infrastructure_failures": infra_failures,
        "gen_receipt_sha256": gen_digest,
        "scorer_job_sha256": scorer_job_sha256,
        "job_nonce": job_nonce,
        "attempt_nonce": attempt_nonce,
        "acceptance_performed_in_this_attempt": True,
        "operator_pin_record_ref": operator_pin_record_ref,
        "operator_pin_record_sha256": operator_pin_record_sha256,
        "branch_id": branch_id,
        "d_match_ne_dstar_pg": d_match_ne_dstar_pg,
        "design_sha256": expected_pins["design_sha256"],
        "constants_sha256": actual_const_sha,
        "bank_sha256_metadata_only": prov["c3c_bank_sha256"],
        "bank_verification_mode": bank_verification_mode,
        "c3_scoring_sha256": prov["c3_scoring_sha256"],
        "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
        "c3c_offline_scorer_sha256": prov["c3c_offline_scorer_sha256"],
        "c3c_offline_launcher_sha256": prov["c3c_offline_launcher_sha256"],
        "code_20_inputs_sha256": actual_code20_canonical_sha,
        "acceptance_code20_json_sha256": code20_file_sha,
        "pinned_environment_id": pinned_env_id,
        "outer_sh_sha256": pinned_arts["outer_sh_sha256"],
        "outer_gate_sha256": pinned_arts["outer_gate_sha256"],
        "acceptance_script_sha256": pinned_arts["acceptance_script_sha256"],
        "acceptance_receipt_sha256": fresh_acc_sha,
        "environment_evidence": live_env,
        "outer_boundary": outer_ev,
        "total_scoring_elapsed_s": round(time.monotonic() - t_all, 3),
        "rows": rows,
    }
    out_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    out_receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage C3c Option 1 Stage 2 non-circular receipt verifier & join (--join ONLY; production scoring MUST run through c3c_offline_launcher.py)."
    )
    parser.add_argument(
        "--join",
        action="store_true",
        help="Verify and join sealed generation receipt + offline scorer receipt + fresh in-attempt acceptance receipt + out-of-band operator pin record.",
    )
    parser.add_argument("--constants", type=Path, default=HERE / "c3c_prereg_constants.json")
    parser.add_argument("--gen-receipt", type=Path, default=None)
    parser.add_argument("--scorer-receipt", type=Path, default=None)
    parser.add_argument("--scorer-job", type=Path, default=None)
    parser.add_argument("--code20-json", type=Path, default=None)
    parser.add_argument("--fresh-acceptance-receipt", type=Path, default=None)
    parser.add_argument("--operator-pin-record", type=Path, default=None)
    parser.add_argument("--pins-json", type=Path, default=None)
    parser.add_argument("--branch-id", type=str, default=None)
    parser.add_argument("--d-match-ne-dstar-pg", action="store_true")
    parser.add_argument("--bank-file", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.join:
        parser.error(
            "Direct scoring via c3c_offline_scorer.py CLI is disabled (Alden #253 / Claude #254): "
            "production scoring MUST run through c3c_offline_launcher.py; this CLI supports --join only."
        )

    missing = [
        flag
        for flag, val in (
            ("--gen-receipt", args.gen_receipt),
            ("--scorer-receipt", args.scorer_receipt),
            ("--scorer-job", args.scorer_job),
            ("--code20-json", args.code20_json),
            ("--fresh-acceptance-receipt", args.fresh_acceptance_receipt),
            ("--operator-pin-record", args.operator_pin_record),
            ("--pins-json", args.pins_json),
            ("--branch-id", args.branch_id),
        )
        if val is None
    ]
    if missing:
        parser.error(f"--join requires all of: {', '.join(missing)}")
    constants_bytes = args.constants.read_bytes()
    gen_bytes = args.gen_receipt.read_bytes()
    job_bytes = args.scorer_job.read_bytes()
    code20_bytes = args.code20_json.read_bytes()
    fresh_acc_bytes = args.fresh_acceptance_receipt.read_bytes()
    operator_pin_record_bytes = args.operator_pin_record.read_bytes()
    scorer_doc = json.loads(args.scorer_receipt.read_text(encoding="utf-8")) if args.scorer_receipt.is_file() else None
    pins = json.loads(args.pins_json.read_text(encoding="utf-8"))
    ok, reason, summaries = verify_and_join_receipts(
        constants_bytes=constants_bytes,
        gen_receipt_bytes=gen_bytes,
        scorer_receipt=scorer_doc,
        scorer_job_bytes=job_bytes,
        code20_json_bytes=code20_bytes,
        fresh_acceptance_bytes=fresh_acc_bytes,
        operator_pin_record_bytes=operator_pin_record_bytes,
        expected_branch_id=args.branch_id,
        d_match_ne_dstar_pg=args.d_match_ne_dstar_pg,
        expected_pins=pins,
        bank_file_path=args.bank_file,
    )
    print(json.dumps({"ok": ok, "reason": reason, "arm_summaries": summaries}, indent=2, sort_keys=True))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
