#!/usr/bin/env python3
"""c3c_offline_launcher.py — Trusted pure-stdlib (-I) launcher for Stage C3c Option 1 offline scoring.

Closes Alden #247/#250 and Claude #248/#251:
  - Out-of-band operator pin prerequisite: self-checking `outer.sh` and this launcher after start
    is defense-in-depth ONLY. Before launching inside `c3c-scorer`, the operator (Ubuntu host side,
    outside the distro) MUST hash both `outer.sh` and `c3c_offline_launcher.py` against
    `c3c_prereg_constants.json` and record those pre-launch digests in an operator pin record
    referenced by `scorer_job.json["operator_pin_record_ref"]` (carried into fresh acceptance
    and Receipt B).
  - Imports ONLY Python standard library at top level (zero imports of outer_gate,
    c3_scoring, c3c_code_eval, or c3c_offline_scorer before their exact bytes are verified).
  - Hashes EVERY file it is about to import or run (itself, c3c_offline_scorer.py,
    outer.sh, outer_gate.py, acceptance.py, c3_scoring.py, c3c_code_eval.py,
    c3c_prereg_constants.json, and code20.json) against BOTH `scorer_job.json["expected_pins"]`
    AND `c3c_prereg_constants.json` BEFORE importing any of them.
  - Loads each verified Python module strictly by file path using
    `importlib.util.spec_from_file_location` and compiles/executes the EXACT verified bytes
    (never by module name on sys.path; zero TOCTOU between hash check and import).
  - Calls verified `outer_gate.require_outer_boundary()` BEFORE loading `c3_scoring`,
    `c3c_code_eval`, or `c3c_offline_scorer` (exits 3 with cases_started=0 on refusal).
  - Runs verified `acceptance.py` IN-PROCESS from its exact verified bytes with the already-verified
    `c3c_code_eval` and `outer_gate` module objects injected (never importing by name in a fresh
    interpreter and refusing any other non-stdlib import) and serving verified `code20.json` and
    `c3c_code_eval.py` bytes directly from memory. The acceptance result itself attests the
    runtime-observed digests of the bytes actually executed/consumed in
    `executed_artifact_attestation`.

Invoked inside `c3c-scorer` via:
    /opt/c3c/outer.sh olmo3_virtual_and_highway/c3c_offline_launcher.py
(0 CLI args -> reads `./scorer_job.json`) or with `--score-job <path>`.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import os
import re
import secrets
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

EXIT_OUTER_REFUSED = 3
EXIT_ACCEPTANCE_FAILED = 4
EXIT_PIN_MISMATCH = 5
EXIT_INFRASTRUCTURE_FAILURE = 6

FRESH_ACCEPTANCE_SCHEMA = "olmo3-stage-c3c-fresh-acceptance-v1"
IN_PROCESS_ACCEPTANCE_MODE = "in_process_verified_bytes_injected"
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class LauncherPinMismatchError(RuntimeError):
    """Raised before importing any module or executing any candidate on pin mismatch."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    if not path.is_file():
        raise LauncherPinMismatchError(f"missing_file:{path}")
    return sha256_bytes(path.read_bytes())


def load_module_from_verified_bytes(
    module_name: str,
    file_path: Path,
    expected_sha256: str,
) -> ModuleType:
    """Hash `file_path` bytes, require exact SHA-256 match, and load via spec_from_file_location.

    Compiles and executes the exact verified byte buffer so no module-name lookup or
    post-hash file swap can change what executes. Stamps `__c3c_verified_sha256__` and
    `__c3c_verified_bytes__` on the loaded module for downstream runtime attestation.
    """
    resolved = file_path.resolve()
    if not resolved.is_file():
        raise LauncherPinMismatchError(f"missing_module_file:{module_name}:{resolved}")
    raw = resolved.read_bytes()
    actual = sha256_bytes(raw)
    if not expected_sha256 or actual != expected_sha256:
        raise LauncherPinMismatchError(
            f"pre_import_sha256_mismatch:{module_name}:got={actual}:expected={expected_sha256}"
        )
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise LauncherPinMismatchError(f"cannot_create_module_spec:{module_name}:{resolved}")
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(resolved)
    mod.__c3c_verified_sha256__ = actual  # type: ignore[attr-defined]
    mod.__c3c_verified_bytes__ = raw  # type: ignore[attr-defined]
    sys.modules[module_name] = mod
    code = compile(raw, str(resolved), "exec")
    exec(code, mod.__dict__)
    return mod


def run_verified_acceptance_in_process(
    *,
    acceptance_script_path: Path,
    expected_acceptance_sha256: str,
    code20_acceptance_path: Path,
    code20_raw_bytes: bytes,
    expected_code20_sha256: str,
    c3c_code_eval_mod: ModuleType,
    code_eval_path: Path,
    code_eval_raw_bytes: bytes,
    outer_gate_mod: ModuleType,
    attempt_nonce: str,
) -> dict[str, Any]:
    """Execute pinned `acceptance.py` in-process from exact verified bytes (Alden #250 / Claude #251).

    - Verifies `acceptance.py` bytes directly before compiling/executing (no subprocess).
    - Injects the already-verified `c3c_code_eval` and `outer_gate` module objects directly;
      blocks any non-stdlib import other than those two verified modules.
    - Serves verified `code20.json` and `c3c_code_eval.py` bytes directly from memory (zero
      disk re-read / zero TOCTOU).
    - Attaches `executed_artifact_attestation` inside the acceptance result using ONLY the
      runtime-observed digests of the bytes actually executed and consumed.
    """
    resolved_acc = acceptance_script_path.resolve()
    if not resolved_acc.is_file():
        raise LauncherPinMismatchError(f"missing_acceptance_script:{resolved_acc}")
    acc_raw = resolved_acc.read_bytes()
    acc_actual_sha = sha256_bytes(acc_raw)
    if not expected_acceptance_sha256 or acc_actual_sha != expected_acceptance_sha256:
        raise LauncherPinMismatchError(
            f"pre_exec_sha256_mismatch:acceptance_script:got={acc_actual_sha}:expected={expected_acceptance_sha256}"
        )

    c20_actual_sha = sha256_bytes(code20_raw_bytes)
    if not expected_code20_sha256 or c20_actual_sha != expected_code20_sha256:
        raise LauncherPinMismatchError(
            f"pre_exec_sha256_mismatch:code20_json:got={c20_actual_sha}:expected={expected_code20_sha256}"
        )

    eval_mod_sha = getattr(c3c_code_eval_mod, "__c3c_verified_sha256__", None)
    eval_bytes_sha = sha256_bytes(code_eval_raw_bytes)
    if not eval_mod_sha or eval_mod_sha != eval_bytes_sha:
        raise LauncherPinMismatchError("unverified_c3c_code_eval_module_for_acceptance")

    og_mod_sha = getattr(outer_gate_mod, "__c3c_verified_sha256__", None)
    if not isinstance(og_mod_sha, str) or not og_mod_sha:
        raise LauncherPinMismatchError("unverified_outer_gate_module_for_acceptance")

    resolved_c20 = code20_acceptance_path.resolve()
    expected_c20_for_acc = (resolved_acc.parent / "code20.json").resolve()
    if resolved_c20 != expected_c20_for_acc:
        raise LauncherPinMismatchError(
            f"code20_path_not_bound_to_acceptance_dir:{resolved_c20}!={expected_c20_for_acc}"
        )

    resolved_eval_paths = {
        code_eval_path.resolve(),
        (resolved_acc.parent / "olmo3_virtual_and_highway" / "c3c_code_eval.py").resolve(),
    }

    observed: dict[str, Any] = {
        "c3c_code_eval_imported": False,
        "c3c_code_eval_sha256": None,
        "outer_gate_imported": False,
        "outer_gate_sha256": None,
        "code20_bytes_consumed": False,
        "code20_json_sha256": None,
    }

    real_import = builtins.__import__
    real_open = builtins.open

    def _verified_import(
        name: str,
        globals: Any = None,
        locals: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise LauncherPinMismatchError(f"acceptance_relative_import_disallowed:{name}")
        if name == "c3c_code_eval":
            observed["c3c_code_eval_imported"] = True
            observed["c3c_code_eval_sha256"] = eval_mod_sha
            return c3c_code_eval_mod
        if name == "outer_gate":
            observed["outer_gate_imported"] = True
            observed["outer_gate_sha256"] = og_mod_sha
            return outer_gate_mod
        top = name.split(".", 1)[0]
        if top not in sys.stdlib_module_names:
            raise LauncherPinMismatchError(f"acceptance_disallowed_non_stdlib_import:{name}")
        return real_import(name, globals, locals, fromlist, level)

    def _verified_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, os.PathLike)):
            target = Path(file).resolve()
            if target == resolved_c20:
                observed["code20_bytes_consumed"] = True
                observed["code20_json_sha256"] = c20_actual_sha
                if "b" in mode:
                    return io.BytesIO(code20_raw_bytes)
                return io.StringIO(code20_raw_bytes.decode("utf-8"))
            if target in resolved_eval_paths:
                if "b" in mode:
                    return io.BytesIO(code_eval_raw_bytes)
                return io.StringIO(code_eval_raw_bytes.decode("utf-8"))
        return real_open(file, mode, *args, **kwargs)

    custom_builtins = dict(builtins.__dict__)
    custom_builtins["__import__"] = _verified_import
    custom_builtins["open"] = _verified_open

    spec = importlib.util.spec_from_file_location("c3c_verified_acceptance", str(resolved_acc))
    if spec is None or spec.loader is None:
        raise LauncherPinMismatchError(f"cannot_create_acceptance_spec:{resolved_acc}")
    acc_mod = importlib.util.module_from_spec(spec)
    acc_mod.__file__ = str(resolved_acc)
    acc_mod.__dict__["__builtins__"] = custom_builtins

    orig_sys_path = list(sys.path)
    orig_c3c = sys.modules.get("c3c_code_eval")
    orig_og = sys.modules.get("outer_gate")
    orig_eval_fn = getattr(c3c_code_eval_mod, "evaluate_code_isolated", None)

    stdout_buf = io.StringIO()
    exit_code = 0
    try:
        sys.modules["c3c_code_eval"] = c3c_code_eval_mod
        sys.modules["outer_gate"] = outer_gate_mod
        code_obj = compile(acc_raw, str(resolved_acc), "exec")
        with contextlib.redirect_stdout(stdout_buf):
            try:
                exec(code_obj, acc_mod.__dict__)
            except SystemExit as se:
                if se.code is None:
                    exit_code = 0
                elif isinstance(se.code, int):
                    exit_code = se.code
                else:
                    exit_code = 1
    finally:
        if orig_eval_fn is not None:
            c3c_code_eval_mod.evaluate_code_isolated = orig_eval_fn  # type: ignore[attr-defined]
        sys.path[:] = orig_sys_path
        if orig_c3c is None:
            sys.modules.pop("c3c_code_eval", None)
        else:
            sys.modules["c3c_code_eval"] = orig_c3c
        if orig_og is None:
            sys.modules.pop("outer_gate", None)
        else:
            sys.modules["outer_gate"] = orig_og

    if exit_code != 0:
        print(
            json.dumps(
                {
                    "refused": True,
                    "reason": f"fresh_acceptance_script_failed:rc={exit_code}",
                    "cases_started": 0,
                    "stdout_tail": stdout_buf.getvalue()[-1000:],
                },
                indent=1,
            )
        )
        sys.exit(EXIT_ACCEPTANCE_FAILED)

    try:
        acc_result = json.loads(stdout_buf.getvalue())
    except Exception as exc:
        raise LauncherPinMismatchError(f"acceptance_invalid_stdout_json:{exc}") from exc
    if not isinstance(acc_result, dict):
        raise LauncherPinMismatchError("acceptance_result_not_dict")

    # Verify runtime identity of injected modules & actual consumption of verified code20.json bytes
    ev_identity_ok = observed["c3c_code_eval_imported"] and (acc_mod.__dict__.get("ev") is c3c_code_eval_mod)
    og_identity_ok = observed["outer_gate_imported"] and (acc_mod.__dict__.get("outer_gate") is outer_gate_mod)
    if not ev_identity_ok:
        raise LauncherPinMismatchError("acceptance_did_not_use_verified_c3c_code_eval_module")
    if not og_identity_ok:
        raise LauncherPinMismatchError("acceptance_did_not_use_verified_outer_gate_module")
    if not observed["code20_bytes_consumed"] or not observed["code20_json_sha256"]:
        raise LauncherPinMismatchError("acceptance_code20_bytes_not_consumed")

    # Attach runtime-observed attestation directly inside the acceptance result
    if not isinstance(attempt_nonce, str) or len(attempt_nonce) < 16:
        raise LauncherPinMismatchError("invalid_attempt_nonce_for_acceptance")
    acc_result["executed_artifact_attestation"] = {
        "execution_mode": IN_PROCESS_ACCEPTANCE_MODE,
        "attempt_nonce": attempt_nonce,
        "acceptance_performed_in_this_attempt": True,
        "acceptance_script_sha256": acc_actual_sha,
        "c3c_code_eval_sha256": observed["c3c_code_eval_sha256"],
        "outer_gate_sha256": observed["outer_gate_sha256"],
        "code20_json_sha256": observed["code20_json_sha256"],
        "code20_bytes_consumed": True,
        "evaluator_module_identity_verified": True,
        "outer_gate_module_identity_verified": True,
    }
    return acc_result


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p.resolve() if p.is_absolute() else (base_dir / p).resolve()


def _verify_and_read_file_bytes(
    label: str,
    path: Path,
    *,
    expected_from_constants: str,
    expected_from_job: str | None,
) -> tuple[bytes, str]:
    if not path.is_file():
        raise LauncherPinMismatchError(f"missing_pinned_file:{label}:{path}")
    raw = path.read_bytes()
    actual = sha256_bytes(raw)
    if not expected_from_constants or actual != expected_from_constants:
        raise LauncherPinMismatchError(f"pin_mismatch_vs_constants:{label}:{actual}!={expected_from_constants}")
    if expected_from_job != expected_from_constants:
        raise LauncherPinMismatchError(f"pin_mismatch_vs_job:{label}:{expected_from_job}!={expected_from_constants}")
    return raw, actual


def verify_and_launch_job(
    job_path: Path,
    *,
    _allow_skip_live_env_match_for_unit_test: bool = False,
    _override_outer_gate_module: Any | None = None,
    _override_evaluator_fn: Any | None = None,
) -> dict[str, Any]:
    """Verify every artifact byte-for-byte BEFORE importing, enforce outer_gate, and run job."""
    resolved_job = job_path.resolve()
    if not resolved_job.is_file():
        raise LauncherPinMismatchError(f"missing_job_manifest:{resolved_job}")
    job_bytes = resolved_job.read_bytes()
    scorer_job_sha256 = sha256_bytes(job_bytes)
    try:
        job = json.loads(job_bytes.decode("utf-8"))
    except Exception as exc:
        raise LauncherPinMismatchError(f"invalid_job_json:{exc}") from exc
    if not isinstance(job, dict):
        raise LauncherPinMismatchError("job_manifest_not_dict")

    job_nonce = job.get("job_nonce")
    if not isinstance(job_nonce, str) or not job_nonce.strip():
        raise LauncherPinMismatchError("missing_or_empty_job_nonce")

    operator_pin_record_ref = job.get("operator_pin_record_ref")
    if not isinstance(operator_pin_record_ref, str) or not operator_pin_record_ref.strip():
        raise LauncherPinMismatchError("missing_or_empty_operator_pin_record_ref")

    operator_pin_record_sha256 = job.get("operator_pin_record_sha256")
    if not isinstance(operator_pin_record_sha256, str) or not _HEX64_RE.match(operator_pin_record_sha256):
        raise LauncherPinMismatchError("missing_or_invalid_operator_pin_record_sha256")

    # Fresh acceptance is UNCONDITIONAL in production — impossible to disable (Alden #253 / Claude #254)
    if job.get("run_fresh_acceptance_before_scoring") is False:
        raise LauncherPinMismatchError("fresh_acceptance_cannot_be_disabled_in_production")
    if "run_fresh_acceptance_before_scoring" in job and job["run_fresh_acceptance_before_scoring"] is not True:
        raise LauncherPinMismatchError("invalid_run_fresh_acceptance_before_scoring_value")

    base_dir = resolved_job.parent
    expected_pins = job.get("expected_pins")
    if not isinstance(expected_pins, dict):
        raise LauncherPinMismatchError("missing_expected_pins")

    # 1. Verify c3c_prereg_constants.json bytes BEFORE trusting anything inside it
    constants_path = _resolve_path(base_dir, job["constants_path"])
    if not constants_path.is_file():
        raise LauncherPinMismatchError(f"missing_constants:{constants_path}")
    const_bytes = constants_path.read_bytes()
    actual_const_sha = sha256_bytes(const_bytes)
    if actual_const_sha != expected_pins.get("constants_sha256"):
        raise LauncherPinMismatchError(f"pin_mismatch:constants_sha256:{actual_const_sha}")
    constants = json.loads(const_bytes.decode("utf-8"))

    prov = constants["provenance"]
    env_cfg = constants["code_scoring_architecture"]["code_scorer_environment"]
    pinned_arts = env_cfg["pinned_artifacts"]
    pinned_env_id = env_cfg["pinned_environment_id"]
    if not pinned_env_id or expected_pins.get("pinned_environment_id") != pinned_env_id:
        raise LauncherPinMismatchError(f"pin_mismatch:pinned_environment_id:{expected_pins.get('pinned_environment_id')}")
    if expected_pins.get("code_20_inputs_sha256") != prov.get("code_20_inputs_sha256"):
        raise LauncherPinMismatchError("pin_mismatch:code_20_inputs_sha256")

    # 2. Resolve EVERY file path to be executed/imported
    here_dir = Path(__file__).resolve().parent
    launcher_path = Path(__file__).resolve()
    offline_scorer_path = _resolve_path(base_dir, job.get("offline_scorer_path", str(here_dir / "c3c_offline_scorer.py")))
    code_eval_path = _resolve_path(base_dir, job.get("code_eval_path", str(here_dir / "c3c_code_eval.py")))
    c3_scoring_path = _resolve_path(base_dir, job.get("c3_scoring_path", str(here_dir / "c3_scoring.py")))
    outer_sh_path = _resolve_path(base_dir, job["outer_sh_path"])
    outer_gate_path = _resolve_path(base_dir, job["outer_gate_path"])
    acceptance_script_path = _resolve_path(base_dir, job["acceptance_script_path"])
    code20_acceptance_path = _resolve_path(base_dir, job["code20_acceptance_path"])
    fresh_acceptance_receipt_path = _resolve_path(base_dir, job["fresh_acceptance_receipt_path"])

    # 3. Verify EVERY executable/imported file's exact bytes on disk BEFORE importing ANY of them
    # Note: launcher self-hash & outer.sh hash here are defense-in-depth ONLY; primary trust root
    # for outer.sh + launcher is the out-of-band Ubuntu-side operator pin in `operator_pin_record_ref`.
    _verify_and_read_file_bytes(
        "c3c_offline_launcher_sha256",
        launcher_path,
        expected_from_constants=prov["c3c_offline_launcher_sha256"],
        expected_from_job=expected_pins.get("c3c_offline_launcher_sha256"),
    )
    _verify_and_read_file_bytes(
        "c3c_offline_scorer_sha256",
        offline_scorer_path,
        expected_from_constants=prov["c3c_offline_scorer_sha256"],
        expected_from_job=expected_pins.get("c3c_offline_scorer_sha256"),
    )
    _verify_and_read_file_bytes(
        "c3_scoring_sha256",
        c3_scoring_path,
        expected_from_constants=prov["c3_scoring_sha256"],
        expected_from_job=expected_pins.get("c3_scoring_sha256"),
    )
    code_eval_raw_bytes, _ = _verify_and_read_file_bytes(
        "c3c_code_eval_sha256",
        code_eval_path,
        expected_from_constants=prov["c3c_code_eval_sha256"],
        expected_from_job=expected_pins.get("c3c_code_eval_sha256"),
    )
    _verify_and_read_file_bytes(
        "outer_sh_sha256",
        outer_sh_path,
        expected_from_constants=pinned_arts["outer_sh_sha256"],
        expected_from_job=expected_pins.get("outer_sh_sha256"),
    )
    _verify_and_read_file_bytes(
        "outer_gate_sha256",
        outer_gate_path,
        expected_from_constants=pinned_arts["outer_gate_sha256"],
        expected_from_job=expected_pins.get("outer_gate_sha256"),
    )
    _verify_and_read_file_bytes(
        "acceptance_script_sha256",
        acceptance_script_path,
        expected_from_constants=pinned_arts["acceptance_script_sha256"],
        expected_from_job=expected_pins.get("acceptance_script_sha256"),
    )

    # Bank verification: hash the actual file when bank_path is supplied; otherwise label as metadata-only
    bank_path_raw = job.get("bank_path")
    if bank_path_raw:
        bank_path = _resolve_path(base_dir, bank_path_raw)
        _verify_and_read_file_bytes(
            "bank_sha256",
            bank_path,
            expected_from_constants=prov["c3c_bank_sha256"],
            expected_from_job=expected_pins.get("bank_sha256"),
        )
    else:
        if expected_pins.get("bank_sha256") != prov["c3c_bank_sha256"]:
            raise LauncherPinMismatchError("bank_sha256_metadata_only_mismatch")

    # 4. Load verified outer_gate by file path (verified bytes) & enforce outer boundary FIRST
    if _override_outer_gate_module is not None:
        outer_gate_mod = _override_outer_gate_module
    else:
        outer_gate_mod = load_module_from_verified_bytes(
            "c3c_verified_outer_gate",
            outer_gate_path,
            pinned_arts["outer_gate_sha256"],
        )
    outer_ev = outer_gate_mod.require_outer_boundary()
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

    # 5. Load c3_scoring, c3c_code_eval, and c3c_offline_scorer strictly from verified bytes by file path
    c3_scoring_mod = load_module_from_verified_bytes(
        "c3c_verified_c3_scoring",
        c3_scoring_path,
        prov["c3_scoring_sha256"],
    )
    c3c_code_eval_mod = load_module_from_verified_bytes(
        "c3c_verified_c3c_code_eval",
        code_eval_path,
        prov["c3c_code_eval_sha256"],
    )
    scorer_mod = load_module_from_verified_bytes(
        "c3c_verified_c3c_offline_scorer",
        offline_scorer_path,
        prov["c3c_offline_scorer_sha256"],
    )

    # 6. UNCONDITIONALLY run pinned acceptance.py IN-PROCESS from verified bytes on EVERY attempt
    #    with a freshly generated CSPRNG attempt_nonce (never reuses any prior receipt on disk).
    attempt_nonce = secrets.token_hex(16)
    if not code20_acceptance_path.is_file():
        raise LauncherPinMismatchError(f"missing_code20_acceptance_file:{code20_acceptance_path}")
    code20_raw_bytes = code20_acceptance_path.read_bytes()
    c20_ok, c20_reason, code20_file_sha = scorer_mod.validate_code20_acceptance_inputs_bytes(
        code20_raw_bytes, constants
    )
    if not c20_ok or code20_file_sha is None:
        raise LauncherPinMismatchError(f"code20_acceptance_inputs_invalid:{c20_reason}")

    started_at_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    acc_result = run_verified_acceptance_in_process(
        acceptance_script_path=acceptance_script_path,
        expected_acceptance_sha256=pinned_arts["acceptance_script_sha256"],
        code20_acceptance_path=code20_acceptance_path,
        code20_raw_bytes=code20_raw_bytes,
        expected_code20_sha256=code20_file_sha,
        c3c_code_eval_mod=c3c_code_eval_mod,
        code_eval_path=code_eval_path,
        code_eval_raw_bytes=code_eval_raw_bytes,
        outer_gate_mod=outer_gate_mod,
        attempt_nonce=attempt_nonce,
    )
    att = acc_result["executed_artifact_attestation"]
    wrapped_fresh_acc = {
        "schema_version": FRESH_ACCEPTANCE_SCHEMA,
        "job_binding": {
            "scorer_job_sha256": scorer_job_sha256,
            "job_nonce": job_nonce,
            "attempt_nonce": attempt_nonce,
            "acceptance_performed_in_this_attempt": True,
            "operator_pin_record_ref": operator_pin_record_ref,
            "operator_pin_record_sha256": operator_pin_record_sha256,
            "started_at_utc": started_at_utc,
            "code20_json_sha256": att["code20_json_sha256"],
            "code_20_inputs_sha256": scorer_mod.compute_code20_inputs_sha256(constants),
            "acceptance_script_sha256": att["acceptance_script_sha256"],
            "evaluator_sha256": att["c3c_code_eval_sha256"],
            "outer_gate_sha256": att["outer_gate_sha256"],
            "pinned_environment_id": pinned_env_id,
        },
        "acceptance_result": acc_result,
    }
    fresh_acceptance_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    fresh_acceptance_receipt_path.write_text(
        json.dumps(wrapped_fresh_acc, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 7. Invoke verified offline scorer with all verified modules & in-attempt acceptance proof injected
    return scorer_mod.run_offline_scoring_job(
        resolved_job,
        outer_gate_module=outer_gate_mod,
        c3_scoring_module=c3_scoring_mod,
        c3c_code_eval_module=c3c_code_eval_mod,
        evaluator_fn=_override_evaluator_fn,
        preverified_outer_ev=outer_ev,
        attempt_nonce=attempt_nonce,
        acceptance_performed_in_this_attempt=True,
        _allow_skip_live_env_match_for_unit_test=_allow_skip_live_env_match_for_unit_test,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Trusted pure-stdlib (-I) launcher for Stage C3c Option 1 offline scoring."
    )
    parser.add_argument(
        "--score-job",
        type=Path,
        default=None,
        help="Path to scorer_job.json (defaults to ./scorer_job.json when run via outer.sh).",
    )
    args = parser.parse_args(argv)
    job_path = args.score_job if args.score_job is not None else (Path.cwd() / "scorer_job.json")
    try:
        rec = verify_and_launch_job(job_path)
    except LauncherPinMismatchError as exc:
        print(json.dumps({"refused": True, "reason": str(exc), "cases_started": 0}, indent=1))
        return EXIT_PIN_MISMATCH
    except Exception as exc:
        if type(exc).__name__ == "PinMismatchError":
            print(json.dumps({"refused": True, "reason": str(exc), "cases_started": 0}, indent=1))
            return EXIT_PIN_MISMATCH
        raise

    if rec.get("infrastructure_failure_detected") or not rec.get("score_valid", False):
        print(
            json.dumps(
                {
                    "ok": False,
                    "score_valid": False,
                    "reason": "infrastructure_failure_detected",
                    "infrastructure_failures": rec.get("infrastructure_failures", []),
                    "n_rows": len(rec.get("rows", [])),
                },
                indent=1,
            )
        )
        return EXIT_INFRASTRUCTURE_FAILURE

    print(
        json.dumps(
            {
                "ok": True,
                "score_valid": True,
                "n_rows": len(rec["rows"]),
                "gen_receipt_sha256": rec["gen_receipt_sha256"],
                "scorer_job_sha256": rec["scorer_job_sha256"],
                "acceptance_receipt_sha256": rec["acceptance_receipt_sha256"],
                "acceptance_performed_in_this_attempt": rec["acceptance_performed_in_this_attempt"],
                "attempt_nonce": rec["attempt_nonce"],
                "operator_pin_record_ref": rec["operator_pin_record_ref"],
                "operator_pin_record_sha256": rec["operator_pin_record_sha256"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
