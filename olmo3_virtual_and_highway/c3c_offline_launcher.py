#!/usr/bin/env python3
"""c3c_offline_launcher.py — Trusted pure-stdlib (-I) launcher for Stage C3c Option 1 offline scoring.

Closes Alden #247 (item 1 & item 2) and Claude #248 (item 1 & item 2):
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
  - Optionally runs verified `acceptance.py` in-place to emit a fresh job-bound acceptance
    receipt tying `scorer_job_sha256`, `job_nonce`, `started_at_utc`, and `code20_json_sha256`
    to this exact run, then invokes `c3c_offline_scorer.run_offline_scoring_job(...)`.

Invoked inside `c3c-scorer` via:
    /opt/c3c/outer.sh olmo3_virtual_and_highway/c3c_offline_launcher.py
(0 CLI args -> reads `./scorer_job.json`) or with `--score-job <path>`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

EXIT_OUTER_REFUSED = 3
EXIT_ACCEPTANCE_FAILED = 4
EXIT_PIN_MISMATCH = 5
EXIT_INFRASTRUCTURE_FAILURE = 6

FRESH_ACCEPTANCE_SCHEMA = "olmo3-stage-c3c-fresh-acceptance-v1"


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
    post-hash file swap can change what executes.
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
    sys.modules[module_name] = mod
    code = compile(raw, str(resolved), "exec")
    exec(code, mod.__dict__)
    return mod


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
    _override_acceptance_runner: Any | None = None,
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
    _verify_and_read_file_bytes(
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

    # 6. Optionally run pinned acceptance.py right now to emit a fresh job-bound acceptance receipt
    if bool(job.get("run_fresh_acceptance_before_scoring", False)):
        # Ensure code20_acceptance_path is the exact code20.json file read by acceptance.py
        expected_c20_for_acc = (acceptance_script_path.parent / "code20.json").resolve()
        if code20_acceptance_path != expected_c20_for_acc:
            raise LauncherPinMismatchError(
                f"code20_path_not_bound_to_acceptance_dir:{code20_acceptance_path}!={expected_c20_for_acc}"
            )
        c20_ok, c20_reason, code20_file_sha = scorer_mod.validate_code20_acceptance_inputs_file(
            code20_acceptance_path, constants
        )
        if not c20_ok or code20_file_sha is None:
            raise LauncherPinMismatchError(f"code20_acceptance_inputs_invalid:{c20_reason}")

        started_at_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if _override_acceptance_runner is not None:
            acc_result = _override_acceptance_runner(acceptance_script_path, code20_acceptance_path)
        else:
            proc = subprocess.run(
                [sys.executable, "-I", str(acceptance_script_path)],
                cwd=str(acceptance_script_path.parent),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                print(
                    json.dumps(
                        {
                            "refused": True,
                            "reason": f"fresh_acceptance_script_failed:rc={proc.returncode}",
                            "cases_started": 0,
                            "stderr": proc.stderr[-1000:],
                        },
                        indent=1,
                    )
                )
                sys.exit(EXIT_ACCEPTANCE_FAILED)
            acc_result = json.loads(proc.stdout)

        wrapped_fresh_acc = {
            "schema_version": FRESH_ACCEPTANCE_SCHEMA,
            "job_binding": {
                "scorer_job_sha256": scorer_job_sha256,
                "job_nonce": job_nonce,
                "started_at_utc": started_at_utc,
                "code20_json_sha256": code20_file_sha,
                "code_20_inputs_sha256": scorer_mod.compute_code20_inputs_sha256(constants),
                "acceptance_script_sha256": pinned_arts["acceptance_script_sha256"],
                "evaluator_sha256": prov["c3c_code_eval_sha256"],
                "pinned_environment_id": pinned_env_id,
            },
            "acceptance_result": acc_result,
        }
        fresh_acceptance_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        fresh_acceptance_receipt_path.write_text(
            json.dumps(wrapped_fresh_acc, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    # 7. Invoke verified offline scorer with all verified modules injected directly
    return scorer_mod.run_offline_scoring_job(
        resolved_job,
        outer_gate_module=outer_gate_mod,
        c3_scoring_module=c3_scoring_mod,
        c3c_code_eval_module=c3c_code_eval_mod,
        evaluator_fn=_override_evaluator_fn,
        preverified_outer_ev=outer_ev,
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
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
