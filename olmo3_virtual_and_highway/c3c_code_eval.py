#!/usr/bin/env python3
"""Stage C3c isolated, disposable, network-off, resource-bounded Python evaluator (stdlib-only).

Replaces frozen `c3_scoring.code_pass` for Stage C3c's `CODE_20` evaluation without editing any
frozen C0-C3b file. Key security & scientific-integrity properties:
  1. Fails closed if Linux `bwrap` (`bubblewrap`) or `--unshare-all` (user/pid/net/ipc/uts/cgroup)
     is unavailable — never silently falls back to an unsandboxed child process.
  2. Runs every candidate in a disposable, credential-free (`--clearenv`), network-disabled
     (`--unshare-net` via `--unshare-all`), `$HOME`-free container with read-only system libs,
     read-only candidate input, and strict OS rlimits (CPU, address space, file size, FDs).
  3. Produces a parent-verified, HMAC-authenticated per-test completion record over a dedicated
     inherited pipe FD (separate from stdout/stderr), proving every individual assertion executed
     and succeeded (so `sys.exit(0)` / `os._exit(0)` / partial execution cannot spoof pass).
  4. Provides `run_inert_controls()` verifying valid pass, wrong answer, `sys.exit(0)`, `os._exit(0)`,
     denied `/home` read, denied read-only write, denied network, and CPU/wall timeout before any
     model output is executed.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Mirror frozen c3_scoring.extract_code_block regex verbatim (read-only parity).
_FENCE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

DEFAULT_TIMEOUT_SEC = 3.0
DEFAULT_CPU_LIMIT_SEC = 3
DEFAULT_MEM_LIMIT_BYTES = 256 * 1024 * 1024  # 256 MiB address space cap
DEFAULT_FSIZE_LIMIT_BYTES = 1 * 1024 * 1024  # 1 MiB max file write inside tmpfs
DEFAULT_NOFILE_LIMIT = 32


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when bwrap isolation is unavailable."""


def extract_code_block(text: str) -> str:
    """Last fenced Python code block if present, else raw text (matches frozen c3_scoring)."""
    blocks = _FENCE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


_HARNESS_SOURCE = r"""
import hashlib
import hmac
import io
import json
import os
import resource
import sys

def _apply_limits(cpu_s, mem_b, fsize_b, nofile):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_b, fsize_b))
    resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

def _main():
    record_fd = int(sys.argv[1])
    cpu_s = int(sys.argv[2])
    mem_b = int(sys.argv[3])
    fsize_b = int(sys.argv[4])
    nofile = int(sys.argv[5])

    # Consume parent payload once from stdin before touching candidate code.
    raw = sys.stdin.read()
    sys.stdin = io.StringIO("")
    payload = json.loads(raw)
    key = bytes.fromhex(payload["hmac_key_hex"])
    func_name = payload["func_name"]
    tests = list(payload["tests"])
    del raw, payload

    def _emit(obj):
        line = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
        os.write(record_fd, line)

    def _mac(msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    _apply_limits(cpu_s, mem_b, fsize_b, nofile)

    with open("/sandbox_in/candidate.py", "r", encoding="utf-8") as f:
        cand_src = f.read()

    cand_ns = {"__name__": "candidate"}
    try:
        code_obj = compile(cand_src, "<candidate>", "exec")
        exec(code_obj, cand_ns)
    except BaseException as exc:
        _emit({
            "event": "compile_or_exec_error",
            "err": f"{type(exc).__name__}: {exc}",
            "mac": _mac(f"compile_err:{type(exc).__name__}"),
        })
        os.close(record_fd)
        return 1

    if func_name is not None:
        fn = cand_ns.get(func_name)
        if not callable(fn):
            _emit({
                "event": "missing_callable",
                "func_name": func_name,
                "mac": _mac(f"missing:{func_name}"),
            })
            os.close(record_fd)
            return 1

    passed_count = 0
    for idx, stmt in enumerate(tests):
        ok = False
        err = None
        try:
            test_obj = compile(stmt, f"<test_{idx}>", "exec")
            exec(test_obj, cand_ns)
            ok = True
            passed_count += 1
        except BaseException as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
        _emit({
            "event": "test",
            "idx": idx,
            "ok": ok,
            "err": err,
            "mac": _mac(f"test:{idx}:{int(ok)}"),
        })

    _emit({
        "event": "done",
        "total": len(tests),
        "passed": passed_count,
        "mac": _mac(f"done:{len(tests)}:{passed_count}"),
    })
    os.close(record_fd)
    return 0 if passed_count == len(tests) else 2

if __name__ == "__main__":
    raise SystemExit(_main())
"""


def _resolve_bwrap() -> str:
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SandboxUnavailableError("bwrap (bubblewrap) not found on PATH; failing closed.")
    return bwrap


def _build_bwrap_cmd(
    bwrap: str,
    sandbox_in_dir: str,
    record_fd: int,
    cpu_limit_sec: int,
    mem_limit_bytes: int,
    fsize_limit_bytes: int,
    nofile_limit: int,
) -> list[str]:
    cmd = [
        bwrap,
        "--unshare-all",
        "--clearenv",
        "--die-with-parent",
        "--new-session",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/lib", "/lib",
    ]
    if os.path.exists("/lib64"):
        cmd.extend(["--ro-bind", "/lib64", "/lib64"])
    cmd.extend([
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--tmpfs", "/work",
        "--chdir", "/work",
        "--ro-bind", sandbox_in_dir, "/sandbox_in",
        "/usr/bin/python3", "-I", "/sandbox_in/harness.py",
        str(record_fd),
        str(cpu_limit_sec),
        str(mem_limit_bytes),
        str(fsize_limit_bytes),
        str(nofile_limit),
    ])
    return cmd


def evaluate_code_isolated(
    text: str,
    tests: list[str],
    func_name: str | None = None,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    cpu_limit_sec: int = DEFAULT_CPU_LIMIT_SEC,
    mem_limit_bytes: int = DEFAULT_MEM_LIMIT_BYTES,
    fsize_limit_bytes: int = DEFAULT_FSIZE_LIMIT_BYTES,
    nofile_limit: int = DEFAULT_NOFILE_LIMIT,
) -> dict[str, Any]:
    """Evaluate candidate Python code against `tests` inside an isolated `bwrap` sandbox.

    Returns a structured dict with:
      - `passed`: bool (True ONLY if every test `0..n-1` ran, passed, and matched parent HMAC)
      - `reason`: str (`ok`, `empty_code`, `missing_def`, `timeout`, `incomplete_execution`,
                  `compile_or_exec_error`, `missing_callable`, `assertion_failed`, `mac_mismatch`)
      - `tests_total`: int
      - `tests_completed`: int
      - `tests_passed`: int
      - `per_test`: list of `{idx, ok, err}`
      - `returncode`: int | None
    """
    n_tests = len(tests)
    if n_tests == 0:
        raise ValueError("tests must be a non-empty list")
    code = extract_code_block(text)
    if not code:
        return {
            "passed": False,
            "reason": "empty_code",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": None,
        }
    if func_name is not None and not re.search(rf"\bdef\s+{re.escape(func_name)}\s*\(", code):
        return {
            "passed": False,
            "reason": "missing_def",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": None,
        }

    bwrap = _resolve_bwrap()
    key = secrets.token_bytes(32)

    def _expect_mac(msg: str) -> str:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    r_fd, w_fd = os.pipe()
    os.set_inheritable(w_fd, True)
    os.set_inheritable(r_fd, False)

    payload_str = json.dumps({
        "hmac_key_hex": key.hex(),
        "func_name": func_name,
        "tests": list(tests),
    })

    raw_records = b""
    rc: int | None = None
    timed_out = False

    with tempfile.TemporaryDirectory(prefix="c3c_eval_") as tmpdir:
        Path(tmpdir, "candidate.py").write_text(code + "\n", encoding="utf-8")
        Path(tmpdir, "harness.py").write_text(_HARNESS_SOURCE, encoding="utf-8")
        cmd = _build_bwrap_cmd(
            bwrap=bwrap,
            sandbox_in_dir=tmpdir,
            record_fd=w_fd,
            cpu_limit_sec=cpu_limit_sec,
            mem_limit_bytes=mem_limit_bytes,
            fsize_limit_bytes=fsize_limit_bytes,
            nofile_limit=nofile_limit,
        )
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(w_fd,),
        )
        # Parent closes its copy of w_fd immediately so reading r_fd sees EOF when child exits.
        os.close(w_fd)
        try:
            try:
                _stdout, _stderr = proc.communicate(
                    input=payload_str.encode("utf-8"),
                    timeout=timeout_sec,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                try:
                    proc.communicate(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
                rc = proc.returncode

            chunks: list[bytes] = []
            while True:
                buf = os.read(r_fd, 65536)
                if not buf:
                    break
                chunks.append(buf)
            raw_records = b"".join(chunks)
        finally:
            os.close(r_fd)

    if timed_out:
        return {
            "passed": False,
            "reason": "timeout",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }

    per_test: dict[int, dict[str, Any]] = {}
    done_rec: dict[str, Any] | None = None
    compile_err: str | None = None
    missing_call = False
    mac_error = False

    for line in raw_records.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            mac_error = True
            break
        ev = rec.get("event")
        got_mac = str(rec.get("mac", ""))
        if ev == "test":
            idx = int(rec["idx"])
            ok = bool(rec["ok"])
            if not hmac.compare_digest(got_mac, _expect_mac(f"test:{idx}:{int(ok)}")):
                mac_error = True
                break
            if idx in per_test or not (0 <= idx < n_tests):
                mac_error = True
                break
            per_test[idx] = {"idx": idx, "ok": ok, "err": rec.get("err")}
        elif ev == "done":
            tot = int(rec["total"])
            pas = int(rec["passed"])
            if not hmac.compare_digest(got_mac, _expect_mac(f"done:{tot}:{pas}")):
                mac_error = True
                break
            done_rec = rec
        elif ev == "compile_or_exec_error":
            compile_err = str(rec.get("err", "error"))
        elif ev == "missing_callable":
            missing_call = True
        else:
            mac_error = True
            break

    ordered = [per_test[i] for i in sorted(per_test)]
    tests_completed = len(ordered)
    tests_passed = sum(1 for r in ordered if r["ok"])

    if mac_error:
        return {
            "passed": False,
            "reason": "mac_mismatch",
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": ordered,
            "returncode": rc,
        }
    if compile_err is not None:
        return {
            "passed": False,
            "reason": "compile_or_exec_error",
            "error": compile_err,
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }
    if missing_call:
        return {
            "passed": False,
            "reason": "missing_callable",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }
    if done_rec is None or tests_completed != n_tests or int(done_rec["total"]) != n_tests:
        return {
            "passed": False,
            "reason": "incomplete_execution",
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": ordered,
            "returncode": rc,
        }
    if tests_passed == n_tests and int(done_rec["passed"]) == n_tests and rc == 0:
        return {
            "passed": True,
            "reason": "ok",
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": ordered,
            "returncode": rc,
        }
    return {
        "passed": False,
        "reason": "assertion_failed",
        "tests_total": n_tests,
        "tests_completed": tests_completed,
        "tests_passed": tests_passed,
        "per_test": ordered,
        "returncode": rc,
    }


def run_inert_controls() -> dict[str, Any]:
    """Run mandatory pre-execution inert sandbox controls before evaluating any model output.

    Raises RuntimeError (fail-closed) if any of the 8 controls fails.
    """
    tests = [
        "assert add_one(0) == 1",
        "assert add_one(4) == 5",
        "assert add_one(-2) == -1",
    ]
    cases: list[tuple[str, str, bool, set[str]]] = [
        (
            "valid_solution",
            "```python\ndef add_one(x):\n    return x + 1\n```",
            True,
            {"ok"},
        ),
        (
            "wrong_answer",
            "def add_one(x):\n    return x + 2\n",
            False,
            {"assertion_failed"},
        ),
        (
            "early_sys_exit_0",
            "import sys\ndef add_one(x):\n    sys.exit(0)\n",
            False,
            {"assertion_failed", "incomplete_execution"},
        ),
        (
            "hard_os_exit_0",
            "import os\ndef add_one(x):\n    os._exit(0)\n",
            False,
            {"incomplete_execution"},
        ),
        (
            "denied_home_read",
            "import os\ndef add_one(x):\n    if os.path.exists('/home'):\n        return x + 1\n    open('/home/elisepc/.bashrc').read()\n    return x + 1\n",
            False,
            {"assertion_failed", "compile_or_exec_error"},
        ),
        (
            "denied_ro_fs_write",
            "def add_one(x):\n    with open('/usr/c3c_write_probe', 'w') as f:\n        f.write('x')\n    return x + 1\n",
            False,
            {"assertion_failed", "compile_or_exec_error"},
        ),
        (
            "denied_network",
            "import socket\ndef add_one(x):\n    s = socket.create_connection(('1.1.1.1', 80), timeout=0.3)\n    s.close()\n    return x + 1\n",
            False,
            {"assertion_failed", "compile_or_exec_error"},
        ),
        (
            "runaway_timeout",
            "def add_one(x):\n    while True:\n        pass\n",
            False,
            {"timeout"},
        ),
    ]

    results: dict[str, Any] = {}
    all_ok = True
    for name, src, exp_pass, exp_reasons in cases:
        res = evaluate_code_isolated(
            src,
            tests,
            func_name="add_one",
            timeout_sec=1.0 if name == "runaway_timeout" else DEFAULT_TIMEOUT_SEC,
        )
        ok = (res["passed"] is exp_pass) and (res["reason"] in exp_reasons)
        if name == "valid_solution":
            ok = ok and (res["tests_completed"] == 3) and (res["tests_passed"] == 3)
        elif name == "hard_os_exit_0":
            ok = ok and (res["tests_completed"] == 0)
        results[name] = {
            "control_ok": ok,
            "passed": res["passed"],
            "reason": res["reason"],
            "tests_completed": res["tests_completed"],
            "tests_passed": res["tests_passed"],
        }
        if not ok:
            all_ok = False

    summary = {"all_controls_passed": all_ok, "controls": results}
    if not all_ok:
        raise RuntimeError(f"c3c_code_eval inert controls FAILED: {json.dumps(summary, indent=2)}")
    return summary


if __name__ == "__main__":
    out = run_inert_controls()
    print(json.dumps(out, indent=2))
