#!/usr/bin/env python3
"""c3c_offline_scorer.py — Pure-stdlib Option 1 offline CODE_20 scorer, non-circular receipt join, and three-stage decision resolver for Stage C3c (WSP v3).

Enforces Alden #230/#233/#236/#242/#244 and Claude #231/#234/#245:
  1. Fail-closed outer boundary: imports `outer_gate` and calls `require_outer_boundary()`
     BEFORE any candidate executes (exits 3 with cases_started=0 on refusal).
  2. Fail-closed pin enforcement: refuses BEFORE any candidate executes (exits 5 with
     cases_started=0) on any mismatch in input, policy, wrapper, gate, evaluator,
     CODE_20 acceptance input, fresh acceptance receipt, or environment pins.
  3. Non-circular receipt binding & independent double-manifest join:
     - Computes `gen_receipt_sha256` externally over the sealed generation receipt bytes.
     - Validates BOTH the sealed generation receipt AND the offline scorer receipt
       independently against the locked `c3c_prereg_constants.json` branch/arm x item manifest.
     - Rejects missing, duplicate, unknown, stale, mismatched-text, or row-status/count-inconsistent
       rows BEFORE any aggregation, and never trusts an unbound aggregate pass count.
  4. Three-stage decision resolution (Stage 1 pre-gen acceptance -> Stage 2 evidence completeness
     -> Stage 3 measured thresholds) using exact 13-label VERDICT_PRECEDENCE_C3C, preserving
     Branch B H1 = NOT_READ_PREFLIGHT_FAIL and keeping H3's fail-closed 1.0 Holm sentinel
     strictly separate from any measured binomial reference tail.

Runs cleanly under `/usr/bin/python3 -I` (zero third-party dependencies) both via
`/opt/c3c/outer.sh olmo3_virtual_and_highway/c3c_offline_scorer.py` (0 CLI args, reading
`/opt/c3c/scorer_job.json`) and via explicit CLI subcommands (`--score-job`, `--join`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import c3_scoring  # noqa: E402
import c3c_code_eval  # noqa: E402

SCHEMA_VERSION_SCORER_RECEIPT = "olmo3-stage-c3c-code-score-receipt-v1"
EXIT_OUTER_REFUSED = 3
EXIT_ACCEPTANCE_FAILED = 4
EXIT_PIN_MISMATCH = 5


class PinMismatchError(RuntimeError):
    """Raised before any candidate executes if any input/policy/environment pin mismatches."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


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


def validate_code20_acceptance_inputs_file(
    code20_json_path: Path,
    constants: dict[str, Any],
) -> tuple[bool, str, str | None]:
    """Verify an acceptance code20.json file matches the exact pinned CODE_20 tasks & 61 assert cases."""
    if not code20_json_path.is_file():
        return False, f"missing_code20_acceptance_file: {code20_json_path}", None
    raw_bytes = code20_json_path.read_bytes()
    file_sha = sha256_bytes(raw_bytes)
    try:
        items = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_code20_acceptance_json: {exc}", None
    if not isinstance(items, list):
        return False, "code20_acceptance_not_list", None
    expected = constants["batteries"]["code_20"]
    if len(items) != len(expected):
        return False, f"code20_acceptance_len_mismatch: {len(items)} != {len(expected)}", None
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


def validate_acceptance_receipt(
    receipt: dict[str, Any],
    *,
    expected_evaluator_sha256: str,
    expected_env_spec: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Verify a fresh acceptance receipt passed every required probe on the pinned runtime."""
    if not isinstance(receipt, dict):
        return False, "acceptance_receipt_not_dict"
    if receipt.get("overall_acceptance_pass") is not True:
        return False, "acceptance_overall_not_true"
    if receipt.get("evaluator_sha256") != expected_evaluator_sha256:
        return False, "acceptance_evaluator_sha256_mismatch"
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


def enforce_outer_boundary(outer_gate_module: Any | None = None) -> dict[str, Any]:
    """Fail-closed outer-boundary gate: MUST execute BEFORE any candidate code can start."""
    mod = outer_gate_module
    if mod is None:
        cwd_str = str(Path.cwd())
        if cwd_str not in sys.path:
            sys.path.insert(0, cwd_str)
        try:
            mod = importlib.import_module("outer_gate")
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "outer_boundary": {"ok": False, "failures": [f"outer_gate import failed: {exc}"]},
                        "refused": True,
                        "cases_started": 0,
                    },
                    indent=1,
                )
            )
            sys.exit(EXIT_OUTER_REFUSED)
    ev = mod.require_outer_boundary()
    if not isinstance(ev, dict) or ev.get("ok") is not True:
        print(
            json.dumps(
                {
                    "outer_boundary": ev if isinstance(ev, dict) else {"ok": False},
                    "refused": True,
                    "cases_started": 0,
                },
                indent=1,
            )
        )
        sys.exit(EXIT_OUTER_REFUSED)
    return ev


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
    # Check pinned input/policy hashes embedded in generation receipt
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


def verify_and_join_receipts(
    *,
    constants: dict[str, Any],
    gen_receipt_bytes: bytes,
    scorer_receipt: dict[str, Any] | None,
    expected_branch_id: str,
    d_match_ne_dstar_pg: bool,
    expected_pins: dict[str, str],
    fresh_acceptance_receipt: dict[str, Any] | None = None,
) -> tuple[bool, str, dict[str, dict[str, Any]] | None]:
    """Real Stage 2 fail-closed non-circular join (Alden #233/#236/#244).

    Validates BOTH receipts independently against the locked c3c_prereg_constants.json
    branch/arm x item manifest, binds external `gen_receipt_sha256`, rejects any missing,
    duplicate, unknown, stale, mismatched-text, or row-status/count-inconsistent row
    BEFORE any aggregation, and recomputes arm pass rates strictly from verified rows.
    """
    if not isinstance(gen_receipt_bytes, (bytes, bytearray)):
        return False, "missing_gen_receipt_bytes", None
    try:
        gen_doc = json.loads(bytes(gen_receipt_bytes).decode("utf-8"))
    except Exception as exc:
        return False, f"invalid_gen_receipt_json:{exc}", None

    # 1. Independently validate Receipt A (sealed generation receipt) against locked manifest
    gen_ok, gen_reason, gen_texts = validate_generation_receipt_against_manifest(
        gen_doc,
        constants=constants,
        expected_branch_id=expected_branch_id,
        d_match_ne_dstar_pg=d_match_ne_dstar_pg,
        expected_pins=expected_pins,
    )
    if not gen_ok or gen_texts is None:
        return False, gen_reason, None

    # 2. Compute non-circular external digest over sealed generation receipt bytes
    ext_gen_digest = sha256_bytes(bytes(gen_receipt_bytes))

    # 3. Validate Receipt B (offline scorer receipt) presence & pins
    if not isinstance(scorer_receipt, dict):
        return False, "missing_scorer_receipt", None
    if scorer_receipt.get("schema_version") != SCHEMA_VERSION_SCORER_RECEIPT:
        return False, "scorer_receipt_schema_mismatch", None
    if scorer_receipt.get("gen_receipt_sha256") != ext_gen_digest:
        return False, "stale_gen_receipt_digest", None
    if scorer_receipt.get("branch_id") != expected_branch_id:
        return False, "scorer_receipt_branch_mismatch", None
    if bool(scorer_receipt.get("d_match_ne_dstar_pg", False)) != bool(d_match_ne_dstar_pg):
        return False, "scorer_receipt_d_match_flag_mismatch", None

    required_pin_keys = (
        "design_sha256",
        "constants_sha256",
        "bank_sha256",
        "c3_scoring_sha256",
        "c3c_code_eval_sha256",
        "c3c_offline_scorer_sha256",
        "code_20_inputs_sha256",
        "pinned_environment_id",
        "outer_sh_sha256",
        "outer_gate_sha256",
        "acceptance_script_sha256",
        "acceptance_receipt_sha256",
    )
    for k in required_pin_keys:
        if k not in expected_pins or not expected_pins[k]:
            return False, f"missing_expected_pin:{k}", None
        if scorer_receipt.get(k) != expected_pins[k]:
            return False, f"pinned_digest_mismatch:{k}", None

    # Also verify code_20_inputs_sha256 matches constants directly (never trust job alone)
    if scorer_receipt.get("code_20_inputs_sha256") != compute_code20_inputs_sha256(constants):
        return False, "code_20_inputs_digest_mismatch", None

    # Verify outer_boundary recorded in scorer receipt
    ob = scorer_receipt.get("outer_boundary")
    if not isinstance(ob, dict) or ob.get("ok") is not True:
        return False, "scorer_receipt_outer_boundary_not_ok", None

    # Optional fresh acceptance receipt validation when supplied to join
    if fresh_acceptance_receipt is not None:
        env_spec = constants.get("code_scoring_architecture", {}).get("code_scorer_environment", {}).get("pinned_properties")
        acc_ok, acc_reason = validate_acceptance_receipt(
            fresh_acceptance_receipt,
            expected_evaluator_sha256=expected_pins["c3c_code_eval_sha256"],
            expected_env_spec=env_spec,
        )
        if not acc_ok:
            return False, f"fresh_acceptance_invalid:{acc_reason}", None

    # 4. Independently validate Receipt B rows against locked manifest & per-row invariants BEFORE aggregation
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

        passed = row.get("passed")
        audit_flagged = row.get("audit_flagged")
        reason = row.get("reason")
        n_total = row.get("n_cases_total")
        n_passed = row.get("n_cases_passed")
        raw_sha = row.get("raw_text_sha256")
        if not isinstance(passed, bool) or not isinstance(audit_flagged, bool) or not isinstance(reason, str):
            return False, "invalid_row_schema", None
        if not _is_strict_int(n_total) or not _is_strict_int(n_passed):
            return False, "invalid_row_counts", None
        if n_total != expected_n_cases[prompt_id]:
            return False, "inconsistent_row_case_total", None
        if n_passed < 0 or n_passed > n_total:
            return False, "inconsistent_row_case_bounds", None

        # Reject inconsistent status/counts BEFORE aggregation (Alden #236)
        if passed:
            if audit_flagged or reason != "ok" or n_passed != n_total:
                return False, "inconsistent_row_pass_status", None
        else:
            if reason == "ok":
                return False, "inconsistent_row_fail_status", None
            if audit_flagged and (reason != "audit_flagged" or n_passed != 0):
                return False, "inconsistent_row_audit_status", None

        # Verify per-row text binding against sealed generation receipt
        if raw_sha != sha256_text(gen_texts[key]):
            return False, "row_text_digest_mismatch", None

        verified[key] = row

    if len(verified) != len(expected_keys):
        return False, "missing_rows", None

    # 5. Recompute aggregates strictly from verified rows (never trust unbound summary)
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

    # Reject if scorer receipt carries an aggregate summary that disagrees with verified rows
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
    """Real Stage 2 / Stage 3 three-stage decision resolver matching VERDICT_PRECEDENCE_C3C.

    - Stage 2 missing/invalid NEVER triggers BLOCKED_BY_C3c.0 or CAPABILITY_FAIL via false
      comparison, and NEVER issues PASS from KL alone.
    - In Branch B (`ZERO_JUDGE_PREFLIGHT_FAIL`), H1 stays `NOT_READ_PREFLIGHT_FAIL`.
    - Keeps H3's `p_sign_ref_measured` strictly separate from `p_sign_ref_holm_sentinel`.
    """
    dir_ok = {"H1": True, "H2": True, "H3": True}
    if direction_ok:
        dir_ok.update(direction_ok)
    d_ok = {"H1": True, "H2": True, "H3": True}
    if dose_ok:
        d_ok.update(dose_ok)

    # Stage 2 missing/invalid -> DO NOT fail C3c.0 via false comparison on Plain CODE_20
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

    # --- H1 (exploratory) ---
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

    # --- H2 (exploratory) ---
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

    # --- H3 (fixed-panel primary; strict sentinel vs measured tail separation) ---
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
            holm_sig = c3_scoring.holm_reject({"H3": h3_p["p_sign_ref_holm_sentinel"]}, alpha=0.05)["H3"]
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
    evaluator_fn: Any | None = None,
    _allow_skip_live_env_match_for_unit_test: bool = False,
) -> dict[str, Any]:
    """Execute an Option 1 offline CODE_20 scoring job inside the pinned c3c-scorer runtime.

    STEP 0: Calls `enforce_outer_boundary()` (exits 3 with cases_started=0 on refusal).
    STEP 1: Verifies EVERY input, policy, wrapper, gate, evaluator, CODE_20 acceptance input,
            fresh acceptance receipt, and environment pin BEFORE any candidate runs
            (raises PinMismatchError / exits 5 with cases_started=0 on refusal).
    STEP 2: Independently validates the sealed generation receipt against the locked manifest.
    STEP 3: Evaluates every (arm_id, prompt_id) via `c3c_code_eval.evaluate_code_isolated` and
            writes a bound non-circular `c3c_code_score_receipt.json`.
    """
    # STEP 0: Outer boundary FIRST — before touching any job/candidate/evaluator
    outer_ev = enforce_outer_boundary(outer_gate_module=outer_gate_module)

    if not job_path.is_file():
        raise PinMismatchError(f"missing_job_manifest:{job_path}")
    job = json.loads(job_path.read_text(encoding="utf-8"))
    base_dir = job_path.resolve().parent

    def _resolve(rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (base_dir / p).resolve()

    constants_path = _resolve(job["constants_path"])
    gen_receipt_path = _resolve(job["gen_receipt_path"])
    outer_sh_path = _resolve(job["outer_sh_path"])
    outer_gate_path = _resolve(job["outer_gate_path"])
    acceptance_script_path = _resolve(job["acceptance_script_path"])
    fresh_acceptance_receipt_path = _resolve(job["fresh_acceptance_receipt_path"])
    code20_acceptance_path = _resolve(job["code20_acceptance_path"])
    out_receipt_path = _resolve(job["out_receipt_path"])

    expected_pins: dict[str, str] = dict(job.get("expected_pins", {}))
    branch_id: str = job["branch_id"]
    d_match_ne_dstar_pg: bool = bool(job.get("d_match_ne_dstar_pg", False))

    # STEP 1: Verify ALL pins on disk BEFORE any candidate executes
    if not constants_path.is_file():
        raise PinMismatchError(f"missing_constants:{constants_path}")
    actual_const_sha = sha256_file(constants_path)
    if actual_const_sha != expected_pins.get("constants_sha256"):
        raise PinMismatchError(f"constants_sha256_mismatch:{actual_const_sha}")
    constants = json.loads(constants_path.read_text(encoding="utf-8"))

    prov = constants["provenance"]
    env_cfg = constants["code_scoring_architecture"]["code_scorer_environment"]
    pinned_env_id = env_cfg["pinned_environment_id"]
    if not pinned_env_id or expected_pins.get("pinned_environment_id") != pinned_env_id:
        raise PinMismatchError(f"pinned_environment_id_mismatch:{expected_pins.get('pinned_environment_id')}")

    # Verify evaluator, offline scorer, c3_scoring, wrapper, gate, acceptance script, and bank pins
    eval_path = HERE / "c3c_code_eval.py"
    scoring_path = HERE / "c3_scoring.py"
    self_path = Path(__file__).resolve()
    for label, actual_sha, exp_sha in (
        ("c3c_code_eval_sha256", sha256_file(eval_path), prov["c3c_code_eval_sha256"]),
        ("c3c_offline_scorer_sha256", sha256_file(self_path), prov["c3c_offline_scorer_sha256"]),
        ("c3_scoring_sha256", sha256_file(scoring_path), prov["c3_scoring_sha256"]),
        ("outer_sh_sha256", sha256_file(outer_sh_path) if outer_sh_path.is_file() else "", env_cfg["pinned_artifacts"]["outer_sh_sha256"]),
        ("outer_gate_sha256", sha256_file(outer_gate_path) if outer_gate_path.is_file() else "", env_cfg["pinned_artifacts"]["outer_gate_sha256"]),
        ("acceptance_script_sha256", sha256_file(acceptance_script_path) if acceptance_script_path.is_file() else "", env_cfg["pinned_artifacts"]["acceptance_script_sha256"]),
        ("bank_sha256", prov["c3c_bank_sha256"], expected_pins.get("bank_sha256")),
    ):
        if not actual_sha or actual_sha != exp_sha or expected_pins.get(label) != exp_sha:
            raise PinMismatchError(f"pin_mismatch:{label}")

    actual_code20_sha = compute_code20_inputs_sha256(constants)
    if actual_code20_sha != prov.get("code_20_inputs_sha256") or expected_pins.get("code_20_inputs_sha256") != actual_code20_sha:
        raise PinMismatchError("pin_mismatch:code_20_inputs_sha256")

    # Verify actual CODE_20 acceptance input file matches pinned constants battery
    c20_ok, c20_reason, code20_acc_sha = validate_code20_acceptance_inputs_file(code20_acceptance_path, constants)
    if not c20_ok or code20_acc_sha is None:
        raise PinMismatchError(f"code20_acceptance_inputs_invalid:{c20_reason}")

    # Verify fresh pre-scoring acceptance receipt on disk & bind its SHA-256
    if not fresh_acceptance_receipt_path.is_file():
        raise PinMismatchError(f"missing_fresh_acceptance_receipt:{fresh_acceptance_receipt_path}")
    fresh_acc_bytes = fresh_acceptance_receipt_path.read_bytes()
    fresh_acc_sha = sha256_bytes(fresh_acc_bytes)
    if expected_pins.get("acceptance_receipt_sha256") != fresh_acc_sha:
        raise PinMismatchError("pin_mismatch:acceptance_receipt_sha256")
    fresh_acc_doc = json.loads(fresh_acc_bytes.decode("utf-8"))
    pinned_props = env_cfg.get("pinned_properties")
    acc_ok, acc_reason = validate_acceptance_receipt(
        fresh_acc_doc,
        expected_evaluator_sha256=prov["c3c_code_eval_sha256"],
        expected_env_spec=None if _allow_skip_live_env_match_for_unit_test else pinned_props,
    )
    if not acc_ok:
        raise PinMismatchError(f"fresh_acceptance_invalid:{acc_reason}")

    # Verify live runtime properties match pinned c3c-scorer environment (fail-closed)
    live_env = _collect_live_env_info()
    if not _allow_skip_live_env_match_for_unit_test and isinstance(pinned_props, dict):
        for field in ("kernel", "bubblewrap", "python", "python3_pkg"):
            exp_val = pinned_props.get(field)
            if exp_val is not None and live_env.get(field) != exp_val:
                raise PinMismatchError(f"live_environment_mismatch:{field}:{live_env.get(field)}!={exp_val}")
        if live_env.get("mnt_drive_mounts") != []:
            raise PinMismatchError("live_environment_mnt_drive_mounts_nonempty")

    # STEP 2: Independently validate sealed generation receipt against locked manifest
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

    # STEP 3: Execute every (arm_id, prompt_id) in deterministic order
    eval_callable = evaluator_fn or c3c_code_eval.evaluate_code_isolated
    arms, tasks_by_id, _ = expected_code20_manifest(constants, branch_id, d_match_ne_dstar_pg)
    rows: list[dict[str, Any]] = []
    t_all = time.monotonic()
    for arm in arms:
        for pid in sorted(tasks_by_id):
            task = tasks_by_id[pid]
            raw_text = gen_texts[(arm, pid)]
            t0 = time.monotonic()
            res = eval_callable(raw_text, task["tests"], func_name=task["func_name"])
            elapsed_s = round(time.monotonic() - t0, 4)
            rows.append(
                {
                    "arm_id": arm,
                    "prompt_id": pid,
                    "raw_text_sha256": sha256_text(raw_text),
                    "passed": bool(res["passed"]),
                    "reason": str(res["reason"]),
                    "audit_flagged": bool(res.get("audit_flagged", False)),
                    "n_cases_total": int(len(task["tests"])),
                    "n_cases_passed": int(res.get("tests_passed", 0)),
                    "elapsed_s": elapsed_s,
                }
            )

    receipt = {
        "schema_version": SCHEMA_VERSION_SCORER_RECEIPT,
        "gen_receipt_sha256": gen_digest,
        "branch_id": branch_id,
        "d_match_ne_dstar_pg": d_match_ne_dstar_pg,
        "design_sha256": expected_pins["design_sha256"],
        "constants_sha256": actual_const_sha,
        "bank_sha256": prov["c3c_bank_sha256"],
        "c3_scoring_sha256": prov["c3_scoring_sha256"],
        "c3c_code_eval_sha256": prov["c3c_code_eval_sha256"],
        "c3c_offline_scorer_sha256": prov["c3c_offline_scorer_sha256"],
        "code_20_inputs_sha256": actual_code20_sha,
        "acceptance_code20_json_sha256": code20_acc_sha,
        "pinned_environment_id": pinned_env_id,
        "outer_sh_sha256": env_cfg["pinned_artifacts"]["outer_sh_sha256"],
        "outer_gate_sha256": env_cfg["pinned_artifacts"]["outer_gate_sha256"],
        "acceptance_script_sha256": env_cfg["pinned_artifacts"]["acceptance_script_sha256"],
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
    parser = argparse.ArgumentParser(description="Stage C3c Option 1 offline CODE_20 scorer & non-circular join.")
    parser.add_argument(
        "--score-job",
        type=Path,
        default=None,
        help="Path to scorer_job.json (defaults to ./scorer_job.json when invoked with 0 args via outer.sh).",
    )
    parser.add_argument(
        "--join",
        action="store_true",
        help="Verify and join a sealed generation receipt + offline scorer receipt against c3c_prereg_constants.json.",
    )
    parser.add_argument("--constants", type=Path, default=HERE / "c3c_prereg_constants.json")
    parser.add_argument("--gen-receipt", type=Path, default=None)
    parser.add_argument("--scorer-receipt", type=Path, default=None)
    parser.add_argument("--pins-json", type=Path, default=None)
    parser.add_argument("--branch-id", type=str, default=None)
    parser.add_argument("--d-match-ne-dstar-pg", action="store_true")
    args = parser.parse_args(argv)

    if args.join:
        constants = json.loads(args.constants.read_text(encoding="utf-8"))
        gen_bytes = args.gen_receipt.read_bytes()
        scorer_doc = json.loads(args.scorer_receipt.read_text(encoding="utf-8")) if args.scorer_receipt.is_file() else None
        pins = json.loads(args.pins_json.read_text(encoding="utf-8"))
        ok, reason, summaries = verify_and_join_receipts(
            constants=constants,
            gen_receipt_bytes=gen_bytes,
            scorer_receipt=scorer_doc,
            expected_branch_id=args.branch_id,
            d_match_ne_dstar_pg=args.d_match_ne_dstar_pg,
            expected_pins=pins,
        )
        print(json.dumps({"ok": ok, "reason": reason, "arm_summaries": summaries}, indent=2, sort_keys=True))
        return 0 if ok else 2

    job_path = args.score_job if args.score_job is not None else (Path.cwd() / "scorer_job.json")
    try:
        rec = run_offline_scoring_job(job_path)
    except PinMismatchError as exc:
        print(json.dumps({"refused": True, "reason": str(exc), "cases_started": 0}, indent=1))
        return EXIT_PIN_MISMATCH
    print(json.dumps({"ok": True, "n_rows": len(rec["rows"]), "gen_receipt_sha256": rec["gen_receipt_sha256"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
