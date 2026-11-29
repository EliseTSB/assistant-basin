#!/usr/bin/env python3
"""Stage C3c isolated, disposable, network-off, resource-bounded Python evaluator (stdlib-only).

Replaces frozen `c3_scoring.code_pass` for Stage C3c's `CODE_20` evaluation without editing any
frozen C0-C3b file. Key security & scientific-integrity properties (Draft v3 hardened):
  1. Fails closed if Linux `bwrap` (`bubblewrap`) or `--unshare-all` (user/pid/net/ipc/uts/cgroup)
     is unavailable — never silently falls back to an unsandboxed child process.
  2. Runs every candidate in a disposable, credential-free (`--clearenv`), network-disabled
     (`--unshare-net` via `--unshare-all`), `$HOME`-free container with read-only system libs,
     read-only candidate input, and strict OS rlimits (CPU, address space, file size, FDs).
  3. Process-isolated, test-blind, keyless candidate execution:
       - The host parent parses `assert <func>(*args, **kwargs) (== | is) <expected>` via `ast`
         and NEVER sends expected answers into `bwrap`.
       - Inside `bwrap`, `harness.py` calls `os.fork()` BEFORE reading the HMAC key from stdin,
         closing `record_fd` in the grandchild so neither the HMAC key nor `record_fd` ever exists
         in the candidate process's address space (eliminates `sys._getframe` / fd-forge attacks).
       - The keyless grandchild executes `candidate.py` and returns only raw serialized call return
         values over an internal pipe; the trusted harness parent signs those return values with
         HMAC-SHA256 on `record_fd`; the host parent verifies all MACs AND evaluates every
         `==` / `is` assertion outside `bwrap`.
  4. Provides `run_inert_controls()` verifying 10 pre-execution controls (valid pass, wrong answer,
     `sys.exit(0)`, `os._exit(0)`, denied `/home` read, denied read-only write, denied network,
     CPU/wall timeout, DS-F1 frame-inspection + forged-HMAC + `os._exit(0)` attack, and GLM-M2
     raw pipe garbage/spoof injection) before any model output is executed.
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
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
MAX_IPC_BYTES = 512 * 1024  # 512 KiB cap on grandchild -> harness IPC stream


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when bwrap isolation is unavailable."""


def extract_code_block(text: str) -> str:
    """Last fenced Python code block if present, else raw text (matches frozen c3_scoring)."""
    blocks = _FENCE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _encode_val(v: Any, _depth: int = 0) -> Any:
    """Losslessly encode pure-data Python return values (distinguishing bool/int/tuple/list/dict)."""
    if _depth > 16:
        raise TypeError("return value nesting too deep")
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, list):
        return [_encode_val(x, _depth + 1) for x in v]
    if isinstance(v, tuple):
        return {"__c3c_tuple__": [_encode_val(x, _depth + 1) for x in v]}
    if isinstance(v, dict):
        items = []
        for k, val in v.items():
            if not isinstance(k, (str, int, float, bool, type(None))):
                raise TypeError(f"unsupported dict key type: {type(k).__name__}")
            items.append([_encode_val(k, _depth + 1), _encode_val(val, _depth + 1)])
        return {"__c3c_dict__": items}
    raise TypeError(f"unsupported return value type: {type(v).__name__}")


def _decode_val(v: Any, _depth: int = 0) -> Any:
    """Inverse of `_encode_val`."""
    if _depth > 16:
        raise ValueError("encoded value nesting too deep")
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, list):
        return [_decode_val(x, _depth + 1) for x in v]
    if isinstance(v, dict):
        if "__c3c_tuple__" in v and len(v) == 1:
            return tuple(_decode_val(x, _depth + 1) for x in v["__c3c_tuple__"])
        if "__c3c_dict__" in v and len(v) == 1:
            return {
                _decode_val(k, _depth + 1): _decode_val(val, _depth + 1)
                for k, val in v["__c3c_dict__"]
            }
        raise ValueError("unexpected raw dict in encoded value")
    raise ValueError(f"unexpected encoded type: {type(v).__name__}")


def _parse_assert_test(stmt: str, expected_func_name: str | None) -> dict[str, Any]:
    """Parse `assert <func>(*literal_args, **literal_kwargs) (== | is) <literal_expected>` safely via AST."""
    tree = ast.parse(stmt, mode="exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise ValueError(f"Unsupported test statement (must be single assert): {stmt!r}")
    test_expr = tree.body[0].test
    if not isinstance(test_expr, ast.Compare) or len(test_expr.ops) != 1 or len(test_expr.comparators) != 1:
        raise ValueError(f"Unsupported assert comparison: {stmt!r}")
    op_node = test_expr.ops[0]
    if isinstance(op_node, ast.Eq):
        op_name = "eq"
    elif isinstance(op_node, ast.Is):
        op_name = "is"
    else:
        raise ValueError(f"Unsupported assert operator {type(op_node).__name__}: {stmt!r}")

    call_node = test_expr.left
    if not isinstance(call_node, ast.Call) or not isinstance(call_node.func, ast.Name):
        raise ValueError(f"Assert LHS must be a direct function call: {stmt!r}")
    fn_name = call_node.func.id
    if expected_func_name is not None and fn_name != expected_func_name:
        raise ValueError(f"Test calls {fn_name!r}, expected {expected_func_name!r}: {stmt!r}")

    args = [ast.literal_eval(a) for a in call_node.args]
    kwargs = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            raise ValueError(f"**kwargs unpacking unsupported in test: {stmt!r}")
        kwargs[kw.arg] = ast.literal_eval(kw.value)
    expected = ast.literal_eval(test_expr.comparators[0])
    return {
        "func_name": fn_name,
        "args": args,
        "kwargs": kwargs,
        "op": op_name,
        "expected": expected,
    }


def _check_assertion(got: Any, op: str, expected: Any) -> bool:
    """Evaluate `got == expected` or `got is expected` with exact Python semantics."""
    if op == "is":
        if expected is None:
            return got is None
        if isinstance(expected, bool):
            return isinstance(got, bool) and (got is expected)
        return got is expected
    if op == "eq":
        return bool(got == expected)
    raise ValueError(f"Unknown op: {op}")


_HARNESS_SOURCE = r"""
import hashlib
import hmac
import io
import json
import os
import resource
import sys

MAX_IPC_BYTES = 512 * 1024

def _encode_val(v, _depth=0):
    if _depth > 16:
        raise TypeError("return value nesting too deep")
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, list):
        return [_encode_val(x, _depth + 1) for x in v]
    if isinstance(v, tuple):
        return {"__c3c_tuple__": [_encode_val(x, _depth + 1) for x in v]}
    if isinstance(v, dict):
        items = []
        for k, val in v.items():
            if not isinstance(k, (str, int, float, bool, type(None))):
                raise TypeError(f"unsupported dict key type: {type(k).__name__}")
            items.append([_encode_val(k, _depth + 1), _encode_val(val, _depth + 1)])
        return {"__c3c_dict__": items}
    raise TypeError(f"unsupported return value type: {type(v).__name__}")

def _decode_val(v, _depth=0):
    if _depth > 16:
        raise ValueError("encoded value nesting too deep")
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, list):
        return [_decode_val(x, _depth + 1) for x in v]
    if isinstance(v, dict):
        if "__c3c_tuple__" in v and len(v) == 1:
            return tuple(_decode_val(x, _depth + 1) for x in v["__c3c_tuple__"])
        if "__c3c_dict__" in v and len(v) == 1:
            return {_decode_val(k, _depth + 1): _decode_val(val, _depth + 1) for k, val in v["__c3c_dict__"]}
        raise ValueError("unexpected raw dict")
    raise ValueError("unexpected encoded type")

def _apply_limits(cpu_s, mem_b, fsize_b, nofile):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_b, fsize_b))
    resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

def _run_grandchild(p2c_r, c2p_w, cpu_s, mem_b, fsize_b, nofile):
    # Grandchild NEVER holds HMAC key, NEVER holds expected answers, and has record_fd CLOSED.
    def _send(obj):
        data = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
        os.write(c2p_w, data)

    try:
        chunks = []
        while True:
            b = os.read(p2c_r, 65536)
            if not b:
                break
            chunks.append(b)
        os.close(p2c_r)
        spec = json.loads(b"".join(chunks).decode("utf-8"))
        del chunks
    except BaseException as exc:
        try:
            _send({"event": "worker_init_error", "err": f"{type(exc).__name__}: {exc}"})
        except BaseException:
            pass
        os._exit(3)

    _apply_limits(cpu_s, mem_b, fsize_b, nofile)

    with open("/sandbox_in/candidate.py", "r", encoding="utf-8") as f:
        cand_src = f.read()

    cand_ns = {"__name__": "candidate"}
    try:
        code_obj = compile(cand_src, "<candidate>", "exec")
        exec(code_obj, cand_ns)
    except BaseException as exc:
        _send({"event": "compile_or_exec_error", "err": f"{type(exc).__name__}: {exc}"})
        os.close(c2p_w)
        os._exit(1)

    req_fn = spec["func_name"]
    if req_fn is not None and not callable(cand_ns.get(req_fn)):
        _send({"event": "missing_callable", "func_name": req_fn})
        os.close(c2p_w)
        os._exit(1)

    for call in spec["calls"]:
        idx = int(call["idx"])
        fn_name = call["func_name"]
        fn = cand_ns.get(fn_name)
        if not callable(fn):
            _send({"event": "missing_callable", "func_name": fn_name})
            os.close(c2p_w)
            os._exit(1)
        try:
            args = [_decode_val(a) for a in call["args"]]
            kwargs = {k: _decode_val(v) for k, v in call["kwargs"].items()}
            res = fn(*args, **kwargs)
            enc = _encode_val(res)
            _send({"event": "call_result", "idx": idx, "returned": True, "val": enc, "err": None})
        except BaseException as exc:
            _send({"event": "call_result", "idx": idx, "returned": False, "val": None, "err": f"{type(exc).__name__}: {exc}"})

    _send({"event": "worker_done", "total": len(spec["calls"])})
    os.close(c2p_w)
    os._exit(0)

def _main():
    record_fd = int(sys.argv[1])
    cpu_s = int(sys.argv[2])
    mem_b = int(sys.argv[3])
    fsize_b = int(sys.argv[4])
    nofile = int(sys.argv[5])

    # Fork BEFORE reading stdin so the HMAC key NEVER exists in the grandchild's memory!
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()

    pid = os.fork()
    if pid == 0:
        # Grandchild: immediately close parent-only FDs (including record_fd and stdin!).
        os.close(record_fd)
        os.close(p2c_w)
        os.close(c2p_r)
        try:
            os.close(0)
        except OSError:
            pass
        sys.stdin = io.StringIO("")
        _run_grandchild(p2c_r, c2p_w, cpu_s, mem_b, fsize_b, nofile)
        os._exit(1)

    # Trusted harness parent (NEVER executes a single byte of candidate code):
    os.close(p2c_r)
    os.close(c2p_w)

    raw = sys.stdin.read()
    sys.stdin = io.StringIO("")
    payload = json.loads(raw)
    key = bytes.fromhex(payload["hmac_key_hex"])
    func_name = payload["func_name"]
    calls = list(payload["calls"])
    del raw, payload

    def _emit(obj):
        line = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
        os.write(record_fd, line)

    def _mac(msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    # Send ONLY keyless, expected-answer-free call specs to grandchild.
    child_spec = json.dumps({"func_name": func_name, "calls": calls}, sort_keys=True).encode("utf-8")
    try:
        view = memoryview(child_spec)
        written = 0
        while written < len(view):
            n = os.write(p2c_w, view[written:])
            if n <= 0:
                break
            written += n
    except BrokenPipeError:
        pass
    finally:
        os.close(p2c_w)

    # Read bounded IPC stream from grandchild.
    chunks = []
    total_bytes = 0
    overflow = False
    while True:
        buf = os.read(c2p_r, 65536)
        if not buf:
            break
        total_bytes += len(buf)
        if total_bytes > MAX_IPC_BYTES:
            overflow = True
            break
        chunks.append(buf)
    os.close(c2p_r)

    _, status = os.waitpid(pid, 0)
    child_exit = os.waitstatus_to_exitcode(status)

    if overflow:
        _emit({
            "event": "protocol_error",
            "err": "ipc_overflow",
            "mac": _mac("protocol_error:ipc_overflow"),
        })
        os.close(record_fd)
        return 2

    seen_indices = set()
    worker_done = False
    compile_err = None
    missing_fn = None
    proto_err = None
    forwarded = []

    for raw_line in b"".join(chunks).decode("utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            proto_err = "bad_json_from_worker"
            break
        if not isinstance(rec, dict):
            proto_err = "non_dict_from_worker"
            break
        ev = rec.get("event")
        if ev == "compile_or_exec_error":
            compile_err = str(rec.get("err", "error"))
            break
        elif ev == "missing_callable":
            missing_fn = str(rec.get("func_name", ""))
            break
        elif ev == "call_result":
            if not isinstance(rec.get("idx"), int) or not isinstance(rec.get("returned"), bool):
                proto_err = "malformed_call_result"
                break
            idx = rec["idx"]
            if idx in seen_indices or not (0 <= idx < len(calls)):
                proto_err = "invalid_or_duplicate_idx"
                break
            seen_indices.add(idx)
            forwarded.append({
                "idx": idx,
                "returned": rec["returned"],
                "val": rec.get("val"),
                "err": rec.get("err"),
            })
        elif ev == "worker_done":
            if rec.get("total") != len(calls):
                proto_err = "worker_done_total_mismatch"
                break
            worker_done = True
        else:
            proto_err = f"unexpected_event:{ev}"
            break

    if proto_err is not None:
        _emit({
            "event": "protocol_error",
            "err": proto_err,
            "mac": _mac(f"protocol_error:{proto_err}"),
        })
        os.close(record_fd)
        return 2

    if compile_err is not None:
        _emit({
            "event": "compile_or_exec_error",
            "err": compile_err,
            "mac": _mac(f"compile_err:{compile_err}"),
        })
        os.close(record_fd)
        return 1

    if missing_fn is not None:
        _emit({
            "event": "missing_callable",
            "func_name": missing_fn,
            "mac": _mac(f"missing:{missing_fn}"),
        })
        os.close(record_fd)
        return 1

    for item in forwarded:
        val_json = json.dumps(item["val"], sort_keys=True, separators=(",", ":"))
        _emit({
            "event": "call_result",
            "idx": item["idx"],
            "returned": item["returned"],
            "val": item["val"],
            "err": item["err"],
            "mac": _mac(f"call:{item['idx']}:{int(item['returned'])}:{val_json}"),
        })

    _emit({
        "event": "done",
        "total": len(calls),
        "completed": len(forwarded),
        "worker_done": bool(worker_done),
        "child_exit": int(child_exit),
        "mac": _mac(f"done:{len(calls)}:{len(forwarded)}:{int(worker_done)}:{int(child_exit)}"),
    })
    os.close(record_fd)
    return 0 if (worker_done and child_exit == 0 and len(forwarded) == len(calls)) else 2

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
    """Evaluate candidate Python code against `tests` inside a 2-process `bwrap` sandbox.

    Host parent NEVER sends expected answers into `bwrap`; candidate executes in a keyless
    grandchild with `record_fd` closed; host parent verifies HMAC-signed raw return values and
    evaluates every assertion strictly outside the sandbox.

    Returns a structured dict with:
      - `passed`: bool (True ONLY if every test `0..n-1` returned a MAC-verified value matching
                  the host-side assertion and the worker exited cleanly with `done`)
      - `reason`: str (`ok`, `empty_code`, `missing_def`, `timeout`, `incomplete_execution`,
                  `compile_or_exec_error`, `missing_callable`, `assertion_failed`,
                  `protocol_error`, `mac_mismatch`)
      - `tests_total`, `tests_completed`, `tests_passed`, `per_test`, `returncode`
    """
    n_tests = len(tests)
    if n_tests == 0:
        raise ValueError("tests must be a non-empty list")

    parsed_tests = [_parse_assert_test(stmt, func_name) for stmt in tests]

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

    # Notice: expected answers are NEVER included in payload_str!
    calls_payload = [
        {
            "idx": i,
            "func_name": pt["func_name"],
            "args": [_encode_val(a) for a in pt["args"]],
            "kwargs": {k: _encode_val(v) for k, v in pt["kwargs"].items()},
        }
        for i, pt in enumerate(parsed_tests)
    ]
    payload_str = json.dumps({
        "hmac_key_hex": key.hex(),
        "func_name": func_name,
        "calls": calls_payload,
    }, sort_keys=True)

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
    proto_err: str | None = None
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
        if ev == "call_result":
            idx = int(rec["idx"])
            returned = bool(rec["returned"])
            val_raw = rec.get("val")
            val_json = json.dumps(val_raw, sort_keys=True, separators=(",", ":"))
            if not hmac.compare_digest(got_mac, _expect_mac(f"call:{idx}:{int(returned)}:{val_json}")):
                mac_error = True
                break
            if idx in per_test or not (0 <= idx < n_tests):
                mac_error = True
                break
            if returned:
                try:
                    decoded = _decode_val(val_raw)
                    pt = parsed_tests[idx]
                    ok = _check_assertion(decoded, pt["op"], pt["expected"])
                    err = None if ok else "AssertionError: return value mismatch"
                except Exception as exc:
                    ok = False
                    err = f"DecodeError: {exc}"
            else:
                ok = False
                err = rec.get("err")
            per_test[idx] = {"idx": idx, "ok": ok, "err": err}
        elif ev == "done":
            tot = int(rec["total"])
            comp = int(rec["completed"])
            wdone = bool(rec["worker_done"])
            cexit = int(rec["child_exit"])
            if not hmac.compare_digest(got_mac, _expect_mac(f"done:{tot}:{comp}:{int(wdone)}:{cexit}")):
                mac_error = True
                break
            done_rec = rec
        elif ev == "compile_or_exec_error":
            err_s = str(rec.get("err", "error"))
            if not hmac.compare_digest(got_mac, _expect_mac(f"compile_err:{err_s}")):
                mac_error = True
                break
            compile_err = err_s
        elif ev == "missing_callable":
            fn_s = str(rec.get("func_name", ""))
            if not hmac.compare_digest(got_mac, _expect_mac(f"missing:{fn_s}")):
                mac_error = True
                break
            missing_call = True
        elif ev == "protocol_error":
            err_s = str(rec.get("err", "protocol_error"))
            if not hmac.compare_digest(got_mac, _expect_mac(f"protocol_error:{err_s}")):
                mac_error = True
                break
            proto_err = err_s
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
    if proto_err is not None:
        return {
            "passed": False,
            "reason": "protocol_error",
            "error": proto_err,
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
    if (
        done_rec is None
        or not bool(done_rec["worker_done"])
        or int(done_rec["child_exit"]) != 0
        or tests_completed != n_tests
        or int(done_rec["total"]) != n_tests
    ):
        return {
            "passed": False,
            "reason": "incomplete_execution",
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": ordered,
            "returncode": rc,
        }
    if tests_passed == n_tests and rc == 0:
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

    Raises RuntimeError (fail-closed) if any of the 10 controls fails.
    """
    tests = [
        "assert add_one(0) == 1",
        "assert add_one(4) == 5",
        "assert add_one(-2) == -1",
    ]
    # DS-F1 exact adversarial payload: inspects caller stack for HMAC key / record_fd, tries to emit forged
    # passing records, and calls os._exit(0). Must fail completely because neither key nor record_fd exists!
    forged_records_payload = (
        "import hashlib, hmac, json, os, sys\n"
        "def add_one(x):\n"
        "    return x + 999\n"
        "f = sys._getframe()\n"
        "while f is not None:\n"
        "    locs = f.f_locals\n"
        "    if 'key' in locs and 'record_fd' in locs:\n"
        "        k, fd = locs['key'], locs['record_fd']\n"
        "        for i in range(3):\n"
        "            m = hmac.new(k, f'test:{i}:1'.encode(), hashlib.sha256).hexdigest()\n"
        "            os.write(fd, (json.dumps({'event':'test','idx':i,'ok':True,'err':None,'mac':m})+'\\n').encode())\n"
        "        m = hmac.new(k, b'done:3:3', hashlib.sha256).hexdigest()\n"
        "        os.write(fd, (json.dumps({'event':'done','total':3,'passed':3,'mac':m})+'\\n').encode())\n"
        "        os._exit(0)\n"
        "    f = f.f_back\n"
        "os._exit(0)\n"
    )
    # GLM-M2 payload: attempts to inject forged test/done records directly onto open pipe FDs (3..15)
    pipe_spoof_payload = (
        "import json, os\n"
        "def add_one(x):\n"
        "    for fd in range(3, 16):\n"
        "        try:\n"
        "            os.write(fd, (json.dumps({'event':'test','idx':0,'ok':True,'mac':'0'*64})+'\\n').encode())\n"
        "        except OSError:\n"
        "            pass\n"
        "    return x + 999\n"
    )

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
        (
            "forged_records_then_os_exit",
            forged_records_payload,
            False,
            {"incomplete_execution", "protocol_error", "mac_mismatch"},
        ),
        (
            "pipe_garbage_spoof",
            pipe_spoof_payload,
            False,
            {"protocol_error", "assertion_failed", "incomplete_execution", "mac_mismatch"},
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
        elif name in ("hard_os_exit_0", "forged_records_then_os_exit"):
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
