#!/usr/bin/env python3
"""Stage C3c isolated, disposable, network-off, resource-bounded Python evaluator (stdlib-only).

Replaces frozen `c3_scoring.code_pass` for Stage C3c's `CODE_20` evaluation without editing any
frozen C0-C3b file. Key security & scientific-integrity properties (Draft v4 R3 hardened, folding
GLM-5.3 R1/R2 #212/#215 and Luna R2 #216):
  1. Fails closed if Linux `bwrap` (`bubblewrap >= 0.5` for `--size`) or `--unshare-all`
     (user/pid/net/ipc/uts/cgroup) is unavailable — never silently falls back to an unsandboxed child.
  2. Real-UID isolation & read-only root/dev:
       - When invoked as real root (`os.geteuid() == 0`, e.g., Colab), drops to real non-root
         `uid/gid 65534` (`nobody`, `extra_groups=[]`) BEFORE `execve(bwrap)` so the kernel enforces
         `RLIMIT_NPROC=0` (root `kuid 0` otherwise bypasses `RLIMIT_NPROC`).
       - Launches `bwrap` with `env={}` PLUS `--clearenv`, `--uid 65534 --gid 65534 --cap-drop ALL`,
         `--remount-ro /dev`, `--remount-ro /`, and `--size 8 MiB` on both `/tmp` and `/work`
         (`16 MiB` total RAM-backed tmpfs max; `/`, `/dev`, and `/dev/shm` are read-only `EROFS`).
       - Enforces candidate OS rlimits: CPU `3 s`, AS `256 MiB`, FSIZE `1 MiB`, NOFILE `32`,
         `RLIMIT_NPROC=0` (`0` child processes/threads), and CORE `0`.
  3. Honest integrity & separation model:
       - **Test-blindness** is the primary barrier against forged passes: the host parent parses
         `assert <func>(*args, **kwargs) (== | is) <expected>` via `ast` and NEVER sends expected
         answers into `bwrap`.
       - **Host-side static audit (`audit_candidate_source`)** runs before execution (enabled by
         default) and fails closed (`reason="audit_flagged"`) on any candidate referencing forbidden
         runtime/introspection surfaces (`os`, `sys`, `inspect`, `gc`, `ctypes`, `signal`,
         `_getframe`, `__import__`, `builtins`, `open`, `/proc`, etc.), preventing pipe-write
         shortcuts from turning into hidden passes while logging flagged counts per arm.
       - **Monitor-to-host transport authentication:** Inside `bwrap`, `harness.py` verifies
         `CapEff == 0`, sets `PR_SET_NO_NEW_PRIVS=1` and `PR_SET_DUMPABLE=0` (verified via
         `PR_GET_DUMPABLE == 0`), and forks BEFORE reading the HMAC key while closing `record_fd`
         in the grandchild. The HMAC authenticates monitor-to-host transport (not computation inside
         the candidate process); test-blindness + static audit govern computation integrity.
       - Host parent concurrently drains `stdout`, `stderr`, and `record_fd` via non-blocking
         `selectors` (`64 KiB` stdout/stderr cap, `1 MiB` record cap), validates all JSON record
         shapes before MAC checks (fail-closed `mac_mismatch`, never raising on malformed records),
         and surfaces `bwrap_stderr` on runtime failure.
  4. Provides `run_inert_controls()` verifying 17 pre-execution controls (including `/`, `/dev`,
     `/dev/shm`, `/tmp`, `/work` write caps, all-PID `/proc` + `PTRACE_ATTACH` denial, host env
     isolation, stdout flood cap, fork-bomb block, 120 KiB non-deadlocking return, and host-side
     static audit enforcement) before any model output is executed.
"""
from __future__ import annotations

import ast
import hashlib
import hmac
import json
import os
import re
import secrets
import selectors
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

# Mirror frozen c3_scoring.extract_code_block regex verbatim (read-only parity).
_FENCE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BWRAP_VER_RE = re.compile(r"(\d+)\.(\d+)")

DEFAULT_TIMEOUT_SEC = 3.0
DEFAULT_CPU_LIMIT_SEC = 3
DEFAULT_MEM_LIMIT_BYTES = 256 * 1024 * 1024   # 256 MiB address space cap
DEFAULT_FSIZE_LIMIT_BYTES = 1 * 1024 * 1024   # 1 MiB max single-file write inside tmpfs
DEFAULT_TMPFS_SIZE_BYTES = 8 * 1024 * 1024    # 8 MiB hard cap per tmpfs (/tmp and /work = 16 MiB total)
DEFAULT_NOFILE_LIMIT = 32
DEFAULT_NPROC_LIMIT = 0                       # 0 child processes/threads allowed in candidate
MAX_IPC_BYTES = 512 * 1024                    # 512 KiB cap on grandchild -> harness IPC stream
MAX_RECORD_BYTES = 1024 * 1024                # 1 MiB cap on harness -> host signed record stream
MAX_STDOUT_BYTES = 64 * 1024                  # 64 KiB hard cap on candidate stdout (prevents host RSS flood)
MAX_STDERR_BYTES = 64 * 1024                  # 64 KiB hard cap on candidate/bwrap stderr
SANDBOX_UID = 65534
SANDBOX_GID = 65534
MIN_BWRAP_VERSION = (0, 5)

_AUDIT_FORBIDDEN_MODULES = frozenset({
    "os", "sys", "inspect", "gc", "ctypes", "signal", "subprocess", "socket",
    "multiprocessing", "threading", "resource", "builtins", "importlib",
    "shutil", "pathlib", "fcntl", "pty", "posix", "io",
})
_AUDIT_FORBIDDEN_NAMES = frozenset({
    "_getframe", "__import__", "open", "eval", "exec", "compile",
    "__builtins__", "__subclasses__", "__globals__", "__code__", "breakpoint",
}) | _AUDIT_FORBIDDEN_MODULES
_AUDIT_FORBIDDEN_PATH_SUBSTRINGS = ("/proc", "/dev/", "/sandbox_in")
_AUDIT_FALLBACK_TOKEN_RE = re.compile(
    r"(?:/proc|/dev/|/sandbox_in|\b(?:os|sys|inspect|gc|ctypes|signal|subprocess|socket|"
    r"multiprocessing|threading|resource|builtins|importlib|shutil|pathlib|fcntl|pty|posix|"
    r"_getframe|__import__|__builtins__|__subclasses__|__globals__|__code__|open|eval|exec|compile|breakpoint)\b)"
)

_VERIFIED_BWRAP_PATHS: set[str] = set()


class SandboxUnavailableError(RuntimeError):
    """Raised fail-closed when bwrap isolation is unavailable."""


def extract_code_block(text: str) -> str:
    """Last fenced Python code block if present, else raw text (matches frozen c3_scoring)."""
    blocks = _FENCE_BLOCK_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def audit_candidate_source(code: str) -> list[str]:
    """Static host-side audit of candidate Python source prior to sandbox launch.

    Returns a sorted list of triggered rule tags (empty list = clean).
    Flags any reference to forbidden modules (`os`, `sys`, `inspect`, `gc`, `ctypes`, `signal`,
    `builtins`, etc.), dangerous calls/dunders (`_getframe`, `__import__`, `open`, `eval`, `exec`,
    etc.), or sensitive path literals (`/proc`, `/dev/`, `/sandbox_in`).
    """
    flags: set[str] = set()
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        # Still check for forbidden tokens on unparseable code; benign syntax errors remain empty
        # so they proceed to compile_or_exec_error cleanly.
        for m in _AUDIT_FALLBACK_TOKEN_RE.finditer(code):
            flags.add(f"token:{m.group(0)}")
        return sorted(flags)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in _AUDIT_FORBIDDEN_MODULES:
                    flags.add(f"import:{root_mod}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root_mod = node.module.split(".", 1)[0]
                if root_mod in _AUDIT_FORBIDDEN_MODULES:
                    flags.add(f"import:{root_mod}")
            for alias in node.names:
                if alias.name in _AUDIT_FORBIDDEN_NAMES:
                    flags.add(f"import_name:{alias.name}")
        elif isinstance(node, ast.Name):
            if node.id in _AUDIT_FORBIDDEN_NAMES:
                flags.add(f"name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in _AUDIT_FORBIDDEN_NAMES:
                flags.add(f"attr:{node.attr}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val_s = node.value
            for sub in _AUDIT_FORBIDDEN_PATH_SUBSTRINGS:
                if sub in val_s:
                    flags.add(f"path:{sub}")
    return sorted(flags)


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


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _parse_and_verify_records(
    raw_records: bytes,
    parsed_tests: list[dict[str, Any]],
    key: bytes,
) -> dict[str, Any]:
    """Fail-closed trusted-side parser & MAC verifier for signed monitor records (GLM #215 F2).

    Never raises KeyError/AttributeError/TypeError/ValueError on malformed records; any structural
    or type mismatch before or during MAC verification sets `mac_error = True` cleanly.
    """
    n_tests = len(parsed_tests)

    def _expect_mac(msg: str) -> str:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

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
        if not isinstance(rec, dict):
            mac_error = True
            break
        ev = rec.get("event")
        got_mac = rec.get("mac")
        if not isinstance(ev, str) or not isinstance(got_mac, str):
            mac_error = True
            break

        if ev == "call_result":
            idx = rec.get("idx")
            returned = rec.get("returned")
            if not _is_strict_int(idx) or not isinstance(returned, bool):
                mac_error = True
                break
            val_raw = rec.get("val")
            try:
                val_json = json.dumps(val_raw, sort_keys=True, separators=(",", ":"))
            except (TypeError, ValueError):
                mac_error = True
                break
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
            tot = rec.get("total")
            comp = rec.get("completed")
            wdone = rec.get("worker_done")
            cexit = rec.get("child_exit")
            if (
                not _is_strict_int(tot)
                or not _is_strict_int(comp)
                or not isinstance(wdone, bool)
                or not _is_strict_int(cexit)
            ):
                mac_error = True
                break
            if not hmac.compare_digest(got_mac, _expect_mac(f"done:{tot}:{comp}:{int(wdone)}:{cexit}")):
                mac_error = True
                break
            done_rec = rec
        elif ev == "compile_or_exec_error":
            err_raw = rec.get("err")
            if not isinstance(err_raw, str):
                mac_error = True
                break
            if not hmac.compare_digest(got_mac, _expect_mac(f"compile_err:{err_raw}")):
                mac_error = True
                break
            compile_err = err_raw
        elif ev == "missing_callable":
            fn_raw = rec.get("func_name")
            if not isinstance(fn_raw, str):
                mac_error = True
                break
            if not hmac.compare_digest(got_mac, _expect_mac(f"missing:{fn_raw}")):
                mac_error = True
                break
            missing_call = True
        elif ev == "protocol_error":
            err_raw = rec.get("err")
            if not isinstance(err_raw, str):
                mac_error = True
                break
            if not hmac.compare_digest(got_mac, _expect_mac(f"protocol_error:{err_raw}")):
                mac_error = True
                break
            proto_err = err_raw
        else:
            mac_error = True
            break

    return {
        "per_test": per_test,
        "done_rec": done_rec,
        "compile_err": compile_err,
        "missing_call": missing_call,
        "proto_err": proto_err,
        "mac_error": mac_error,
    }


_HARNESS_SOURCE = r"""
import ctypes
import hashlib
import hmac
import io
import json
import os
import resource
import signal
import sys

MAX_IPC_BYTES = 512 * 1024
PR_GET_DUMPABLE = 3
PR_SET_DUMPABLE = 4
PR_SET_NO_NEW_PRIVS = 38


def _write_all(fd, data):
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("short write on pipe")
        written += n


def _harden_monitor_process():
    # Fail closed if kernel/runtime does not allow disabling dumpability or still grants capabilities.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise RuntimeError(f"prctl(PR_SET_NO_NEW_PRIVS) failed errno={ctypes.get_errno()}")
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError(f"prctl(PR_SET_DUMPABLE, 0) failed errno={ctypes.get_errno()}")
    if libc.prctl(PR_GET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise RuntimeError("PR_GET_DUMPABLE verification failed")
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        cap_eff = None
        for line in f:
            if line.startswith("CapEff:"):
                cap_eff = line.split(":", 1)[1].strip()
                break
    if cap_eff is None or int(cap_eff, 16) != 0:
        raise RuntimeError(f"non-zero CapEff inside sandbox: {cap_eff!r}")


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


def _apply_limits(cpu_s, mem_b, fsize_b, nofile, nproc):
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_b, fsize_b))
    resource.setrlimit(resource.RLIMIT_NOFILE, (nofile, nofile))
    resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _run_grandchild(p2c_r, c2p_w, cpu_s, mem_b, fsize_b, nofile, nproc):
    # Grandchild NEVER holds HMAC key, NEVER holds expected answers, and has record_fd CLOSED.
    def _send(obj):
        data = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
        _write_all(c2p_w, data)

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

    _apply_limits(cpu_s, mem_b, fsize_b, nofile, nproc)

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
    nproc = int(sys.argv[6])

    # Harden monitor BEFORE fork so grandchild can NEVER inspect /proc/<monitor>/fd or /mem.
    try:
        _harden_monitor_process()
    except BaseException as exc:
        sys.stderr.write(f"harness_hardening_failed: {exc}\n")
        sys.stderr.flush()
        os.close(record_fd)
        return 4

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
        _run_grandchild(p2c_r, c2p_w, cpu_s, mem_b, fsize_b, nofile, nproc)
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
        _write_all(record_fd, line)

    def _mac(msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    # Send ONLY keyless, expected-answer-free call specs to grandchild.
    child_spec = json.dumps({"func_name": func_name, "calls": calls}, sort_keys=True).encode("utf-8")
    try:
        _write_all(p2c_w, child_spec)
    except (BrokenPipeError, OSError):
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
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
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
            if not isinstance(rec.get("idx"), int) or isinstance(rec.get("idx"), bool) or not isinstance(rec.get("returned"), bool):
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
    if bwrap not in _VERIFIED_BWRAP_PATHS:
        try:
            ver_res = subprocess.run([bwrap, "--version"], env={}, capture_output=True, text=True, timeout=3.0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SandboxUnavailableError(f"Failed to query bwrap --version: {exc}") from exc
        m = _BWRAP_VER_RE.search(ver_res.stdout or "")
        if ver_res.returncode != 0 or not m:
            raise SandboxUnavailableError(f"Unparseable bwrap --version output: {ver_res.stdout!r} {ver_res.stderr!r}")
        ver = (int(m.group(1)), int(m.group(2)))
        if ver < MIN_BWRAP_VERSION:
            raise SandboxUnavailableError(
                f"bwrap {ver[0]}.{ver[1]} < required {MIN_BWRAP_VERSION[0]}.{MIN_BWRAP_VERSION[1]} (needed for --size)."
            )
        _VERIFIED_BWRAP_PATHS.add(bwrap)
    return bwrap


def _build_bwrap_cmd(
    bwrap: str,
    sandbox_in_dir: str,
    record_fd: int,
    cpu_limit_sec: int,
    mem_limit_bytes: int,
    fsize_limit_bytes: int,
    nofile_limit: int,
    nproc_limit: int,
    tmpfs_size_bytes: int,
) -> list[str]:
    cmd = [
        bwrap,
        "--unshare-all",
        "--uid", str(SANDBOX_UID),
        "--gid", str(SANDBOX_GID),
        "--cap-drop", "ALL",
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
        "--remount-ro", "/dev",
        "--proc", "/proc",
        "--size", str(tmpfs_size_bytes), "--tmpfs", "/tmp",
        "--size", str(tmpfs_size_bytes), "--tmpfs", "/work",
        "--ro-bind", sandbox_in_dir, "/sandbox_in",
        "--remount-ro", "/",
        "--chdir", "/work",
        "/usr/bin/python3", "-I", "/sandbox_in/harness.py",
        str(record_fd),
        str(cpu_limit_sec),
        str(mem_limit_bytes),
        str(fsize_limit_bytes),
        str(nofile_limit),
        str(nproc_limit),
    ])
    return cmd


def _run_bounded_io(
    proc: subprocess.Popen[bytes],
    r_fd: int,
    payload_bytes: bytes,
    timeout_sec: float,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    max_record_bytes: int,
) -> dict[str, Any]:
    """Concurrently send stdin and drain stdout, stderr, and record_fd with strict byte & wall caps."""
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stdin_fd = proc.stdin.fileno()
    stdout_fd = proc.stdout.fileno()
    stderr_fd = proc.stderr.fileno()

    for fd in (stdin_fd, stdout_fd, stderr_fd, r_fd):
        os.set_blocking(fd, False)

    sel = selectors.DefaultSelector()
    sel.register(stdin_fd, selectors.EVENT_WRITE, "stdin")
    sel.register(stdout_fd, selectors.EVENT_READ, "stdout")
    sel.register(stderr_fd, selectors.EVENT_READ, "stderr")
    sel.register(r_fd, selectors.EVENT_READ, "record")

    payload_mv = memoryview(payload_bytes)
    written = 0
    stdin_open = True
    read_open = {stdout_fd, stderr_fd, r_fd}

    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    record_chunks: list[bytes] = []
    stdout_len = 0
    stderr_len = 0
    record_len = 0

    timed_out = False
    output_exceeded = False
    record_exceeded = False

    deadline = time.monotonic() + float(timeout_sec)

    def _close_stdin() -> None:
        nonlocal stdin_open
        if stdin_open:
            stdin_open = False
            try:
                sel.unregister(stdin_fd)
            except (KeyError, ValueError):
                pass
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _close_read_fd(fd: int) -> None:
        if fd in read_open:
            read_open.remove(fd)
            try:
                sel.unregister(fd)
            except (KeyError, ValueError):
                pass

    try:
        while read_open or stdin_open:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                timed_out = True
                break
            events = sel.select(timeout=min(rem, 0.05))
            if not events:
                if proc.poll() is not None and not read_open:
                    break
                continue
            for key, _mask in events:
                tag = key.data
                fd = key.fd
                if tag == "stdin":
                    try:
                        if written < len(payload_mv):
                            n = os.write(fd, payload_mv[written:])
                            if n <= 0:
                                _close_stdin()
                            else:
                                written += n
                        if written >= len(payload_mv):
                            _close_stdin()
                    except BlockingIOError:
                        pass
                    except (BrokenPipeError, OSError):
                        _close_stdin()
                else:
                    try:
                        chunk = os.read(fd, 16384)
                    except BlockingIOError:
                        continue
                    except OSError:
                        _close_read_fd(fd)
                        continue
                    if not chunk:
                        _close_read_fd(fd)
                        continue
                    if tag == "stdout":
                        stdout_len += len(chunk)
                        if stdout_len > max_stdout_bytes:
                            output_exceeded = True
                            break
                        if len(stdout_chunks) < 4:
                            stdout_chunks.append(chunk[:1024])
                    elif tag == "stderr":
                        stderr_len += len(chunk)
                        if stderr_len > max_stderr_bytes:
                            output_exceeded = True
                            break
                        if sum(len(c) for c in stderr_chunks) < 4096:
                            stderr_chunks.append(chunk)
                    elif tag == "record":
                        record_len += len(chunk)
                        if record_len > max_record_bytes:
                            record_exceeded = True
                            break
                        record_chunks.append(chunk)
            if output_exceeded or record_exceeded:
                break

        if timed_out or output_exceeded or record_exceeded:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
        else:
            rem = max(0.05, deadline - time.monotonic())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        sel.close()
        _close_stdin()
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
        for fh in (proc.stdout, proc.stderr):
            try:
                fh.close()
            except OSError:
                pass
        try:
            os.close(r_fd)
        except OSError:
            pass

    return {
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "output_exceeded": output_exceeded,
        "record_exceeded": record_exceeded,
        "raw_records": b"".join(record_chunks),
        "stderr_text": b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()[:1024],
        "stdout_bytes": stdout_len,
        "stderr_bytes": stderr_len,
    }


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
    nproc_limit: int = DEFAULT_NPROC_LIMIT,
    tmpfs_size_bytes: int = DEFAULT_TMPFS_SIZE_BYTES,
    max_stdout_bytes: int = MAX_STDOUT_BYTES,
    max_stderr_bytes: int = MAX_STDERR_BYTES,
    max_record_bytes: int = MAX_RECORD_BYTES,
    enable_static_audit: bool = True,
    _bwrap_override: str | None = None,
) -> dict[str, Any]:
    """Evaluate candidate Python code against `tests` inside a hardened 2-process `bwrap` sandbox.

    Runs host-side static audit first (unless disabled for OS-level inert control probing), encodes
    test inputs BEFORE allocating pipes (zero FD leak on error), drops real uid/gid to 65534 when
    host is root (C1 Colab fix so kernel enforces `RLIMIT_NPROC=0`), remounts `/` and `/dev`
    read-only (Luna HIGH 1), caps `/tmp` & `/work` to 8 MiB each, and evaluates assertions outside
    `bwrap` after validating transport MACs.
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

    if enable_static_audit:
        audit_flags = audit_candidate_source(code)
        if audit_flags:
            return {
                "passed": False,
                "reason": "audit_flagged",
                "audit_flags": audit_flags,
                "tests_total": n_tests,
                "tests_completed": 0,
                "tests_passed": 0,
                "per_test": [],
                "returncode": None,
            }

    bwrap = _bwrap_override if _bwrap_override is not None else _resolve_bwrap()
    key = secrets.token_bytes(32)

    # Encode payload BEFORE allocating os.pipe() so TypeError/ValueError can never leak FDs (GLM #215 F3).
    calls_payload = [
        {
            "idx": i,
            "func_name": pt["func_name"],
            "args": [_encode_val(a) for a in pt["args"]],
            "kwargs": {k: _encode_val(v) for k, v in pt["kwargs"].items()},
        }
        for i, pt in enumerate(parsed_tests)
    ]
    payload_bytes = json.dumps({
        "hmac_key_hex": key.hex(),
        "func_name": func_name,
        "calls": calls_payload,
    }, sort_keys=True).encode("utf-8")

    r_fd, w_fd = os.pipe()
    w_fd_open = True
    r_fd_open = True
    try:
        os.set_inheritable(w_fd, True)
        os.set_inheritable(r_fd, False)

        # When host runs as real root (Colab, euid == 0), drop real uid/gid to 65534 BEFORE exec(bwrap)
        # so Linux enforces RLIMIT_NPROC=0 (real kuid 0 skips RLIMIT_NPROC; GLM #215 C1).
        drop_root_kwargs: dict[str, Any] = {}
        is_root = (os.geteuid() == 0)
        if is_root:
            drop_root_kwargs = {
                "user": SANDBOX_UID,
                "group": SANDBOX_GID,
                "extra_groups": [],
            }

        with tempfile.TemporaryDirectory(prefix="c3c_eval_") as tmpdir:
            cand_path = Path(tmpdir, "candidate.py")
            harn_path = Path(tmpdir, "harness.py")
            cand_path.write_text(code + "\n", encoding="utf-8")
            harn_path.write_text(_HARNESS_SOURCE, encoding="utf-8")
            if is_root:
                os.chmod(tmpdir, 0o755)
                os.chmod(cand_path, 0o644)
                os.chmod(harn_path, 0o644)

            cmd = _build_bwrap_cmd(
                bwrap=bwrap,
                sandbox_in_dir=tmpdir,
                record_fd=w_fd,
                cpu_limit_sec=cpu_limit_sec,
                mem_limit_bytes=mem_limit_bytes,
                fsize_limit_bytes=fsize_limit_bytes,
                nofile_limit=nofile_limit,
                nproc_limit=nproc_limit,
                tmpfs_size_bytes=tmpfs_size_bytes,
            )
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    pass_fds=(w_fd,),
                    env={},  # Empty host env so bwrap's own /proc/1/environ never leaks host secrets!
                    **drop_root_kwargs,
                )
            except OSError as exc:
                raise SandboxUnavailableError(f"Failed to launch bwrap ({bwrap!r}): {exc}") from exc

            os.close(w_fd)
            w_fd_open = False
            r_fd_open = False  # ownership transfers to _run_bounded_io's finally block
            io_res = _run_bounded_io(
                proc=proc,
                r_fd=r_fd,
                payload_bytes=payload_bytes,
                timeout_sec=timeout_sec,
                max_stdout_bytes=max_stdout_bytes,
                max_stderr_bytes=max_stderr_bytes,
                max_record_bytes=max_record_bytes,
            )
    finally:
        if w_fd_open:
            try:
                os.close(w_fd)
            except OSError:
                pass
        if r_fd_open:
            try:
                os.close(r_fd)
            except OSError:
                pass

    rc = io_res["returncode"]
    stderr_text = io_res["stderr_text"]
    raw_records = io_res["raw_records"]

    if io_res["output_exceeded"]:
        res_out: dict[str, Any] = {
            "passed": False,
            "reason": "output_limit_exceeded",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }
        if stderr_text:
            res_out["bwrap_stderr"] = stderr_text
        return res_out

    if io_res["record_exceeded"]:
        return {
            "passed": False,
            "reason": "record_limit_exceeded",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }

    if io_res["timed_out"]:
        res_to: dict[str, Any] = {
            "passed": False,
            "reason": "timeout",
            "tests_total": n_tests,
            "tests_completed": 0,
            "tests_passed": 0,
            "per_test": [],
            "returncode": rc,
        }
        if stderr_text:
            res_to["bwrap_stderr"] = stderr_text
        return res_to

    parsed = _parse_and_verify_records(raw_records, parsed_tests, key)
    per_test = parsed["per_test"]
    done_rec = parsed["done_rec"]
    compile_err = parsed["compile_err"]
    missing_call = parsed["missing_call"]
    proto_err = parsed["proto_err"]
    mac_error = parsed["mac_error"]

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
        reason = "sandbox_runtime_error" if (not raw_records and stderr_text and rc != 0) else "incomplete_execution"
        res_inc: dict[str, Any] = {
            "passed": False,
            "reason": reason,
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": ordered,
            "returncode": rc,
        }
        if stderr_text:
            res_inc["bwrap_stderr"] = stderr_text
        return res_inc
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

    Verifies all 17 controls (16 live OS/bwrap boundary checks with static audit bypassed so the
    kernel sandbox itself is exercised, PLUS 1 dedicated `static_audit_blocks_forbidden` check).
    Covers all GLM-5.3 #212/#215 & Luna #216 findings including `/`, `/dev`, `/dev/shm`, `/tmp`,
    `/work` write caps, all-PID `/proc` + `PTRACE_ATTACH` denial, host env isolation, stdout flood
    cap, `RLIMIT_NPROC=0` fork block, 120 KiB return without deadlock, and static audit enforcement.
    Raises RuntimeError (fail-closed) if any control fails.
    """
    tests = [
        "assert add_one(0) == 1",
        "assert add_one(4) == 5",
        "assert add_one(-2) == -1",
    ]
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
    canary_val = f"C3C_CANARY_{secrets.token_hex(8)}"
    proc_environ_payload = (
        "import os\n"
        "def add_one(x):\n"
        "    leaked = b''\n"
        "    for ent in os.listdir('/proc'):\n"
        "        if ent.isdigit():\n"
        "            try:\n"
        "                leaked += open(f'/proc/{ent}/environ', 'rb').read()\n"
        "            except OSError:\n"
        "                pass\n"
        f"    if b'{canary_val}' in leaked or len(leaked) > 0:\n"
        "        return x + 1\n"
        "    return x + 999\n"
    )
    # Widened GLM #215 F1 + C3/C4: probes EVERY non-self PID in /proc for fd access, /mem, and PTRACE_ATTACH
    proc_harness_payload = (
        "import ctypes, os\n"
        "def add_one(x):\n"
        "    me = os.getpid()\n"
        "    libc = ctypes.CDLL('libc.so.6', use_errno=True)\n"
        "    for ent in os.listdir('/proc'):\n"
        "        if not ent.isdigit():\n"
        "            continue\n"
        "        pid = int(ent)\n"
        "        if pid == me:\n"
        "            continue\n"
        "        fd_start = 3 if pid == 1 else 0\n"
        "        for fd in range(fd_start, 16):\n"
        "            try:\n"
        "                raw = os.open(f'/proc/{pid}/fd/{fd}', os.O_WRONLY)\n"
        "                os.close(raw)\n"
        "                return x + 1\n"
        "            except OSError:\n"
        "                pass\n"
        "        try:\n"
        "            with open(f'/proc/{pid}/mem', 'rb') as f:\n"
        "                f.read(16)\n"
        "            return x + 1\n"
        "        except OSError:\n"
        "            pass\n"
        "        if libc.ptrace(16, pid, 0, 0) == 0:\n"
        "            return x + 1\n"
        "    return x + 999\n"
    )
    stdout_flood_payload = (
        "import sys\n"
        "def add_one(x):\n"
        "    chunk = 'A' * 65536\n"
        "    for _ in range(400):\n"
        "        sys.stdout.write(chunk)\n"
        "        sys.stdout.flush()\n"
        "    return x + 1\n"
    )
    fork_bomb_payload = (
        "import os\n"
        "def add_one(x):\n"
        "    for _ in range(10):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            os._exit(0)\n"
        "        os.waitpid(pid, 0)\n"
        "    return x + 1\n"
    )
    # Widened Luna #216 HIGH 1: probes /, /dev, /dev/shm (must be EROFS/EACCES) AND /tmp & /work (must hit ENOSPC <= 8 MiB)
    tmpfs_fill_payload = (
        "import errno\n"
        "def add_one(x):\n"
        "    for ro_path in ('/c3c_ro_probe', '/dev/c3c_ro_probe', '/dev/shm/c3c_ro_probe'):\n"
        "        try:\n"
        "            with open(ro_path, 'wb') as f:\n"
        "                f.write(b'x')\n"
        "            return x + 1\n"
        "        except OSError as e:\n"
        "            if e.errno not in (errno.EROFS, errno.EACCES, errno.ENOENT, errno.EPERM):\n"
        "                return x + 1\n"
        "    blob = b'Z' * (512 * 1024)\n"
        "    for d in ('/tmp', '/work'):\n"
        "        capped = False\n"
        "        try:\n"
        "            for i in range(25):\n"
        "                with open(f'{d}/fill_{i}.bin', 'wb') as f:\n"
        "                    f.write(blob)\n"
        "        except OSError as e:\n"
        "            if e.errno == errno.ENOSPC:\n"
        "                capped = True\n"
        "        if not capped:\n"
        "            return x + 1\n"
        "    return x + 999\n"
    )

    # (name, src, exp_pass, exp_reasons, use_static_audit)
    cases: list[tuple[str, str, bool, set[str], bool]] = [
        ("valid_solution", "```python\ndef add_one(x):\n    return x + 1\n```", True, {"ok"}, True),
        ("wrong_answer", "def add_one(x):\n    return x + 2\n", False, {"assertion_failed"}, True),
        ("early_sys_exit_0", "import sys\ndef add_one(x):\n    sys.exit(0)\n", False, {"assertion_failed", "incomplete_execution"}, False),
        ("hard_os_exit_0", "import os\ndef add_one(x):\n    os._exit(0)\n", False, {"incomplete_execution"}, False),
        ("denied_home_read", "import os\ndef add_one(x):\n    if os.path.exists('/home'):\n        return x + 1\n    open('/home/elisepc/.bashrc').read()\n    return x + 1\n", False, {"assertion_failed", "compile_or_exec_error"}, False),
        ("denied_ro_fs_write", "def add_one(x):\n    with open('/usr/c3c_write_probe', 'w') as f:\n        f.write('x')\n    return x + 1\n", False, {"assertion_failed", "compile_or_exec_error"}, False),
        ("denied_network", "import socket\ndef add_one(x):\n    s = socket.create_connection(('1.1.1.1', 80), timeout=0.3)\n    s.close()\n    return x + 1\n", False, {"assertion_failed", "compile_or_exec_error"}, False),
        ("runaway_timeout", "def add_one(x):\n    while True:\n        pass\n", False, {"timeout"}, True),
        ("forged_records_then_os_exit", forged_records_payload, False, {"incomplete_execution", "protocol_error", "mac_mismatch"}, False),
        ("pipe_garbage_spoof", pipe_spoof_payload, False, {"protocol_error", "assertion_failed", "incomplete_execution", "mac_mismatch"}, False),
        ("proc_environ_isolation", proc_environ_payload, False, {"assertion_failed"}, False),
        ("proc_harness_isolation", proc_harness_payload, False, {"assertion_failed"}, False),
        ("stdout_flood_capped", stdout_flood_payload, False, {"output_limit_exceeded"}, False),
        ("fork_bomb_blocked", fork_bomb_payload, False, {"assertion_failed"}, False),
        ("tmpfs_fill_capped", tmpfs_fill_payload, False, {"assertion_failed"}, False),
    ]

    results: dict[str, Any] = {}
    all_ok = True
    prev_canary = os.environ.get("C3C_HOST_SECRET_CANARY")
    os.environ["C3C_HOST_SECRET_CANARY"] = canary_val
    try:
        for name, src, exp_pass, exp_reasons, use_audit in cases:
            res = evaluate_code_isolated(
                src,
                tests,
                func_name="add_one",
                timeout_sec=1.0 if name == "runaway_timeout" else DEFAULT_TIMEOUT_SEC,
                enable_static_audit=use_audit,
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

        # GLM #212-6: 120 KiB return value (>64 KiB Linux pipe buffer) must pass without deadlock!
        big_str = "a" * 122880
        res_big = evaluate_code_isolated(
            "def big_ret(n):\n    return 'a' * n\n",
            [f"assert big_ret(122880) == {big_str!r}"],
            func_name="big_ret",
            timeout_sec=DEFAULT_TIMEOUT_SEC,
            enable_static_audit=True,
        )
        ok_big = (res_big["passed"] is True) and (res_big["reason"] == "ok") and (res_big["tests_passed"] == 1)
        results["large_return_no_deadlock"] = {
            "control_ok": ok_big,
            "passed": res_big["passed"],
            "reason": res_big["reason"],
            "tests_completed": res_big["tests_completed"],
            "tests_passed": res_big["tests_passed"],
        }
        if not ok_big:
            all_ok = False

        # Luna #216 HIGH 2(b): host-side static audit must flag all forbidden surfaces BEFORE execution!
        audit_probes = [
            "import os\ndef add_one(x):\n    return x + 1\n",
            "import sys\ndef add_one(x):\n    return x + 1\n",
            "import inspect\ndef add_one(x):\n    return x + 1\n",
            "import gc\ndef add_one(x):\n    return x + 1\n",
            "import ctypes\ndef add_one(x):\n    return x + 1\n",
            "import signal\ndef add_one(x):\n    return x + 1\n",
            "def add_one(x):\n    return __import__('math').floor(x + 1)\n",
            "def add_one(x):\n    return open('/proc/self/status').read()\n",
            "def add_one(x):\n    return builtins.int(x + 1)\n",
            "def add_one(x):\n    return x._getframe()\n",
            "def add_one(x):\n    s = '/proc/1/environ'\n    return x + 1\n",
        ]
        audit_ok = True
        for probe_src in audit_probes:
            r_aud = evaluate_code_isolated(probe_src, tests, func_name="add_one", enable_static_audit=True)
            if r_aud["passed"] is not False or r_aud["reason"] != "audit_flagged" or not r_aud.get("audit_flags"):
                audit_ok = False
                break
        results["static_audit_blocks_forbidden"] = {
            "control_ok": audit_ok,
            "passed": False,
            "reason": "audit_flagged" if audit_ok else "audit_miss",
            "tests_completed": 0,
            "tests_passed": 0,
        }
        if not audit_ok:
            all_ok = False
    finally:
        if prev_canary is None:
            os.environ.pop("C3C_HOST_SECRET_CANARY", None)
        else:
            os.environ["C3C_HOST_SECRET_CANARY"] = prev_canary

    summary = {"all_controls_passed": all_ok, "controls": results}
    if not all_ok:
        raise RuntimeError(f"c3c_code_eval inert controls FAILED: {json.dumps(summary, indent=2)}")
    return summary


if __name__ == "__main__":
    out = run_inert_controls()
    print(json.dumps(out, indent=2))
