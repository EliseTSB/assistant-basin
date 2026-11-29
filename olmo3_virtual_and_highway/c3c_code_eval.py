#!/usr/bin/env python3
"""Stage C3c isolated, per-case disposable, network-off, resource-bounded Python evaluator (stdlib-only).

Replaces frozen `c3_scoring.code_pass` for Stage C3c's `CODE_20` evaluation without editing any
frozen C0-C3b file. Key security & measurement-integrity properties (Draft v4 per-case isolated,
folding GLM-5.3 R1/R2 #212/#215, Luna R2/R3 #216/#220, and Alden #218/#221):
  1. **Host-owned per-case isolation & bookkeeping (Alden #221 / Claude #222):**
       - Every test case runs in its own fresh, disposable `bwrap` container (`--unshare-all`,
         empty `/tmp` and `/work`, fresh PID/net/IPC/UTS/user/cgroup namespaces) receiving ONLY
         that single case's arguments (`func_name`, `args`, `kwargs`) — never expected answers and
         never other test cases.
       - Case index (`idx`), completeness across all `n_tests` cases, and final pass/fail status
         live 100% on the trusted host. Each isolated candidate execution can emit at most ONE
         single-case result; missing, extra, or duplicated reports fail the case (`incomplete_execution`
         or `protocol_error: extra_or_duplicate_report`).
  2. **Honest endpoint & filter scope (Alden #218/#221):**
       - **`code_pass` endpoint meaning:** matches the evaluator's hidden expected output for each
         isolated input under the frozen evaluator policy. It does NOT certify how the named
         function computed the output, does NOT claim unrestricted coding ability, and does NOT
         claim `CODE_20` is out-of-training.
       - **Reported host-side static filter (`audit_candidate_source`):** runs before sandbox
         launch and marks candidates referencing forbidden runtime/introspection surfaces as
         non-passing (`reason="audit_flagged"`). It is a reported filter, NOT an integrity boundary
         or proof of intended-function execution; flagged cases stay in each arm's denominator and
         their counts are reported separately.
       - **Monitor-to-host transport authentication:** Inside each single-case `bwrap`, `harness.py`
         verifies `CapEff == 0`, sets `PR_SET_NO_NEW_PRIVS=1` and `PR_SET_DUMPABLE=0` (verified via
         `PR_GET_DUMPABLE == 0`), and forks BEFORE reading the per-case HMAC key while closing
         `record_fd` in the grandchild. The HMAC authenticates monitor-to-host transport (strictly
         validated as 64 ASCII hex chars before `hmac.compare_digest` so malformed/non-ASCII records
         fail closed as `mac_mismatch` without raising).
  3. **OS isolation & resource limits:**
       - Fails closed if Linux `bwrap >= 0.5` or `--unshare-all` is unavailable.
       - Drops real `uid/gid` to `65534:65534` (`extra_groups=[]`) BEFORE `exec(bwrap)` when host
         runs as real root (`os.geteuid() == 0`, e.g., Colab C1) so the kernel enforces `RLIMIT_NPROC=0`.
       - Launches `bwrap` with `env={}` PLUS `--clearenv`, `--uid 65534 --gid 65534 --cap-drop ALL`,
         `--remount-ro /dev`, `--remount-ro /` (`EROFS` on `/`, `/dev`, `/dev/shm`), and
         `--size 8 MiB` on `/tmp` and `/work` (`16 MiB` max RAM-backed tmpfs), with candidate rlimits
         CPU `3 s`, AS `256 MiB`, FSIZE `1 MiB`, NOFILE `32`, `RLIMIT_NPROC=0`, CORE `0`, and
         concurrent non-blocking host `selectors` draining (`64 KiB` stdout/stderr, `1 MiB` record cap).
  4. **Pre-execution inert controls (`run_inert_controls`, 18/18):**
       - Verifies all 18 controls including disposable offline network-isolation check (no public IP:
         checks `/proc/self/ns/net` inode divergence, zero `/proc/net/route` entries, loopback-only
         `/proc/net/dev`, and RFC 5737 `192.0.2.1` `ENETUNREACH`), 5-path write caps, all-PID `/proc`
         + `PTRACE_ATTACH`, host env isolation, stdout flood cap, fork-bomb block, 120 KiB return
         without deadlock, duplicate/extra report rejection, and host static filter.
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
_HEX64_ASCII_RE = re.compile(r"^[0-9a-f]{64}$")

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
    """Reported host-side static filter of candidate Python source prior to sandbox launch.

    Note: this is a reported filter, NOT a standalone integrity boundary or proof of how the
    candidate computed its answer. Flagged candidates stay in each arm's denominator as non-passes
    (`reason="audit_flagged"`) with counts reported separately.
    """
    flags: set[str] = set()
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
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
        if kw.arg in kwargs:
            raise ValueError(f"Duplicate keyword argument {kw.arg!r} in test: {stmt!r}")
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


def _safe_verify_mac(got_mac: Any, expected_hex: str) -> bool:
    """Validate 64 ASCII lowercase hex chars before `hmac.compare_digest` (never raises TypeError)."""
    if not isinstance(got_mac, str) or not got_mac.isascii() or not _HEX64_ASCII_RE.match(got_mac):
        return False
    try:
        return hmac.compare_digest(got_mac, expected_hex)
    except TypeError:
        return False


def _parse_and_verify_case_record(
    raw_records: bytes,
    parsed_test: dict[str, Any],
    key: bytes,
) -> dict[str, Any]:
    """Fail-closed trusted-side parser & transport-MAC verifier for a SINGLE isolated test case.

    Requires at most ONE signed monitor record line for this isolated case:
      - 0 lines -> `status="incomplete"`
      - >1 lines -> `status="mac_mismatch"`
      - Any malformed JSON, non-dict, wrong field type, or non-ASCII/bad MAC -> `status="mac_mismatch"`
        (never raises KeyError/AttributeError/TypeError/ValueError; GLM #215 F2 + Luna #220 LOW).
    """
    def _expect_mac(msg: str) -> str:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    lines = [ln.strip() for ln in raw_records.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return {"status": "incomplete", "ok": False, "err": None, "mac_error": False}
    if len(lines) != 1:
        return {"status": "mac_mismatch", "ok": False, "err": "multiple_monitor_records", "mac_error": True}

    try:
        rec = json.loads(lines[0])
    except json.JSONDecodeError:
        return {"status": "mac_mismatch", "ok": False, "err": "bad_json", "mac_error": True}
    if not isinstance(rec, dict):
        return {"status": "mac_mismatch", "ok": False, "err": "non_dict", "mac_error": True}

    ev = rec.get("event")
    got_mac = rec.get("mac")
    if not isinstance(ev, str) or not isinstance(got_mac, str):
        return {"status": "mac_mismatch", "ok": False, "err": "missing_event_or_mac", "mac_error": True}

    if ev == "case_result":
        returned = rec.get("returned")
        cexit = rec.get("child_exit")
        if not isinstance(returned, bool) or not _is_strict_int(cexit):
            return {"status": "mac_mismatch", "ok": False, "err": "malformed_case_result", "mac_error": True}
        val_raw = rec.get("val")
        try:
            val_json = json.dumps(val_raw, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return {"status": "mac_mismatch", "ok": False, "err": "unserializable_val", "mac_error": True}
        if not _safe_verify_mac(got_mac, _expect_mac(f"case:{int(returned)}:{cexit}:{val_json}")):
            return {"status": "mac_mismatch", "ok": False, "err": "bad_mac", "mac_error": True}
        if cexit != 0:
            return {"status": "incomplete", "ok": False, "err": f"nonzero_child_exit:{cexit}", "mac_error": False}
        if returned:
            try:
                decoded = _decode_val(val_raw)
                ok = _check_assertion(decoded, parsed_test["op"], parsed_test["expected"])
                err = None if ok else "AssertionError: return value mismatch"
            except Exception as exc:
                ok = False
                err = f"DecodeError: {exc}"
        else:
            ok = False
            err = str(rec.get("err")) if rec.get("err") is not None else "candidate_exception"
        return {"status": "ok" if ok else "assertion_failed", "ok": ok, "err": err, "mac_error": False}

    if ev == "incomplete":
        cexit = rec.get("child_exit")
        if not _is_strict_int(cexit):
            return {"status": "mac_mismatch", "ok": False, "err": "malformed_incomplete", "mac_error": True}
        if not _safe_verify_mac(got_mac, _expect_mac(f"incomplete:{cexit}")):
            return {"status": "mac_mismatch", "ok": False, "err": "bad_mac", "mac_error": True}
        return {"status": "incomplete", "ok": False, "err": f"child_exit:{cexit}", "mac_error": False}

    if ev == "compile_or_exec_error":
        err_raw = rec.get("err")
        if not isinstance(err_raw, str):
            return {"status": "mac_mismatch", "ok": False, "err": "malformed_compile_err", "mac_error": True}
        if not _safe_verify_mac(got_mac, _expect_mac(f"compile_err:{err_raw}")):
            return {"status": "mac_mismatch", "ok": False, "err": "bad_mac", "mac_error": True}
        return {"status": "compile_or_exec_error", "ok": False, "err": err_raw, "mac_error": False}

    if ev == "missing_callable":
        fn_raw = rec.get("func_name")
        if not isinstance(fn_raw, str):
            return {"status": "mac_mismatch", "ok": False, "err": "malformed_missing", "mac_error": True}
        if not _safe_verify_mac(got_mac, _expect_mac(f"missing:{fn_raw}")):
            return {"status": "mac_mismatch", "ok": False, "err": "bad_mac", "mac_error": True}
        return {"status": "missing_callable", "ok": False, "err": fn_raw, "mac_error": False}

    if ev == "protocol_error":
        err_raw = rec.get("err")
        if not isinstance(err_raw, str):
            return {"status": "mac_mismatch", "ok": False, "err": "malformed_proto_err", "mac_error": True}
        if not _safe_verify_mac(got_mac, _expect_mac(f"protocol_error:{err_raw}")):
            return {"status": "mac_mismatch", "ok": False, "err": "bad_mac", "mac_error": True}
        return {"status": "protocol_error", "ok": False, "err": err_raw, "mac_error": False}

    return {"status": "mac_mismatch", "ok": False, "err": f"unknown_event:{ev}", "mac_error": True}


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
    # Scoped to ONE single test case: receives ONLY this case's args/kwargs, NEVER expected answers,
    # NEVER HMAC key, NEVER case index or total, and has record_fd CLOSED.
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

    call = spec["call"]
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
        _send({"event": "single_result", "returned": True, "val": enc, "err": None})
    except BaseException as exc:
        _send({"event": "single_result", "returned": False, "val": None, "err": f"{type(exc).__name__}: {exc}"})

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

    # Fork BEFORE reading stdin so the transport HMAC key NEVER exists in the grandchild's memory!
    p2c_r, p2c_w = os.pipe()
    c2p_r, c2p_w = os.pipe()

    pid = os.fork()
    if pid == 0:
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

    # Trusted monitor parent (NEVER executes candidate code; enforces exactly 1 report per case):
    os.close(p2c_r)
    os.close(c2p_w)

    raw = sys.stdin.read()
    sys.stdin = io.StringIO("")
    payload = json.loads(raw)
    key = bytes.fromhex(payload["hmac_key_hex"])
    func_name = payload["func_name"]
    call = payload["call"]
    del raw, payload

    def _emit(obj):
        line = (json.dumps(obj, sort_keys=True) + "\n").encode("utf-8")
        _write_all(record_fd, line)

    def _mac(msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    # Send ONLY this single case's keyless, expected-answer-free call spec to grandchild.
    child_spec = json.dumps({"func_name": func_name, "call": call}, sort_keys=True).encode("utf-8")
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

    lines = [ln.strip() for ln in b"".join(chunks).decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if len(lines) == 0:
        _emit({
            "event": "incomplete",
            "child_exit": int(child_exit),
            "mac": _mac(f"incomplete:{int(child_exit)}"),
        })
        os.close(record_fd)
        return 2

    if len(lines) > 1:
        _emit({
            "event": "protocol_error",
            "err": "extra_or_duplicate_report",
            "mac": _mac("protocol_error:extra_or_duplicate_report"),
        })
        os.close(record_fd)
        return 2

    try:
        rec = json.loads(lines[0])
    except json.JSONDecodeError:
        _emit({
            "event": "protocol_error",
            "err": "bad_json_from_worker",
            "mac": _mac("protocol_error:bad_json_from_worker"),
        })
        os.close(record_fd)
        return 2

    if not isinstance(rec, dict):
        _emit({
            "event": "protocol_error",
            "err": "non_dict_from_worker",
            "mac": _mac("protocol_error:non_dict_from_worker"),
        })
        os.close(record_fd)
        return 2

    ev = rec.get("event")
    if ev == "compile_or_exec_error":
        err_s = str(rec.get("err", "error"))
        _emit({
            "event": "compile_or_exec_error",
            "err": err_s,
            "mac": _mac(f"compile_err:{err_s}"),
        })
        os.close(record_fd)
        return 1

    if ev == "missing_callable":
        fn_s = str(rec.get("func_name", ""))
        _emit({
            "event": "missing_callable",
            "func_name": fn_s,
            "mac": _mac(f"missing:{fn_s}"),
        })
        os.close(record_fd)
        return 1

    if ev == "single_result":
        if not isinstance(rec.get("returned"), bool):
            _emit({
                "event": "protocol_error",
                "err": "malformed_single_result",
                "mac": _mac("protocol_error:malformed_single_result"),
            })
            os.close(record_fd)
            return 2
        if child_exit != 0:
            _emit({
                "event": "incomplete",
                "child_exit": int(child_exit),
                "mac": _mac(f"incomplete:{int(child_exit)}"),
            })
            os.close(record_fd)
            return 2
        val = rec.get("val")
        val_json = json.dumps(val, sort_keys=True, separators=(",", ":"))
        _emit({
            "event": "case_result",
            "returned": rec["returned"],
            "val": val,
            "err": rec.get("err"),
            "child_exit": int(child_exit),
            "mac": _mac(f"case:{int(rec['returned'])}:{int(child_exit)}:{val_json}"),
        })
        os.close(record_fd)
        return 0

    proto_err = f"unexpected_event:{ev}"
    _emit({
        "event": "protocol_error",
        "err": proto_err,
        "mac": _mac(f"protocol_error:{proto_err}"),
    })
    os.close(record_fd)
    return 2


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


def _run_single_isolated_case(
    *,
    bwrap: str,
    tmpdir: str,
    func_name: str | None,
    call_spec: dict[str, Any],
    parsed_test: dict[str, Any],
    timeout_sec: float,
    cpu_limit_sec: int,
    mem_limit_bytes: int,
    fsize_limit_bytes: int,
    nofile_limit: int,
    nproc_limit: int,
    tmpfs_size_bytes: int,
    max_stdout_bytes: int,
    max_stderr_bytes: int,
    max_record_bytes: int,
    drop_root_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Run ONE isolated test case in its own fresh disposable `bwrap` container."""
    key = secrets.token_bytes(32)
    payload_bytes = json.dumps({
        "hmac_key_hex": key.hex(),
        "func_name": func_name,
        "call": call_spec,
    }, sort_keys=True).encode("utf-8")

    r_fd, w_fd = os.pipe()
    w_fd_open = True
    r_fd_open = True
    try:
        os.set_inheritable(w_fd, True)
        os.set_inheritable(r_fd, False)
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
                env={},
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
        return {"status": "output_limit_exceeded", "ok": False, "err": None, "rc": rc, "stderr": stderr_text}
    if io_res["record_exceeded"]:
        return {"status": "record_limit_exceeded", "ok": False, "err": None, "rc": rc, "stderr": stderr_text}
    if io_res["timed_out"]:
        return {"status": "timeout", "ok": False, "err": None, "rc": rc, "stderr": stderr_text}

    ver = _parse_and_verify_case_record(raw_records, parsed_test, key)
    status = ver["status"]
    if status == "incomplete" and not raw_records and stderr_text and rc != 0:
        status = "sandbox_runtime_error"
    elif status == "ok" and rc != 0:
        status = "incomplete"
    return {"status": status, "ok": (status == "ok"), "err": ver["err"], "rc": rc, "stderr": stderr_text}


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
    _allow_disable_audit_for_inert_controls_only: bool = False,
    _bwrap_override: str | None = None,
) -> dict[str, Any]:
    """Evaluate candidate Python code across `tests` with ONE fresh isolated `bwrap` per test case.

    Host owns 100% of case identity, per-case execution, completeness, and assertion verification.
    A pass means the candidate's isolated process matched the evaluator's hidden expected output
    for every isolated input under the frozen evaluator policy (with zero host static-filter flags).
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

    if not _allow_disable_audit_for_inert_controls_only:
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

    # Pre-encode ALL test inputs BEFORE creating any pipe so TypeError never leaks FDs (GLM #215 F3).
    encoded_calls = [
        {
            "func_name": pt["func_name"],
            "args": [_encode_val(a) for a in pt["args"]],
            "kwargs": {k: _encode_val(v) for k, v in pt["kwargs"].items()},
        }
        for pt in parsed_tests
    ]

    is_root = (os.geteuid() == 0)
    drop_root_kwargs: dict[str, Any] = (
        {"user": SANDBOX_UID, "group": SANDBOX_GID, "extra_groups": []}
        if is_root
        else {}
    )

    per_test: list[dict[str, Any]] = []
    last_rc: int | None = None

    with tempfile.TemporaryDirectory(prefix="c3c_eval_") as tmpdir:
        cand_path = Path(tmpdir, "candidate.py")
        harn_path = Path(tmpdir, "harness.py")
        cand_path.write_text(code + "\n", encoding="utf-8")
        harn_path.write_text(_HARNESS_SOURCE, encoding="utf-8")
        if is_root:
            os.chmod(tmpdir, 0o755)
            os.chmod(cand_path, 0o644)
            os.chmod(harn_path, 0o644)

        for idx, (pt, call_spec) in enumerate(zip(parsed_tests, encoded_calls)):
            cres = _run_single_isolated_case(
                bwrap=bwrap,
                tmpdir=tmpdir,
                func_name=func_name,
                call_spec=call_spec,
                parsed_test=pt,
                timeout_sec=timeout_sec,
                cpu_limit_sec=cpu_limit_sec,
                mem_limit_bytes=mem_limit_bytes,
                fsize_limit_bytes=fsize_limit_bytes,
                nofile_limit=nofile_limit,
                nproc_limit=nproc_limit,
                tmpfs_size_bytes=tmpfs_size_bytes,
                max_stdout_bytes=max_stdout_bytes,
                max_stderr_bytes=max_stderr_bytes,
                max_record_bytes=max_record_bytes,
                drop_root_kwargs=drop_root_kwargs,
            )
            last_rc = cres["rc"]
            st = cres["status"]
            stderr_text = cres["stderr"]

            if st in ("ok", "assertion_failed"):
                per_test.append({"idx": idx, "ok": (st == "ok"), "err": cres["err"]})
                continue

            # Fail closed & fail fast on any non-value sandbox/protocol/compile/limit failure
            reason_map = {
                "incomplete": "incomplete_execution",
                "output_limit_exceeded": "output_limit_exceeded",
                "record_limit_exceeded": "record_limit_exceeded",
                "timeout": "timeout",
                "mac_mismatch": "mac_mismatch",
                "protocol_error": "protocol_error",
                "compile_or_exec_error": "compile_or_exec_error",
                "missing_callable": "missing_callable",
                "sandbox_runtime_error": "sandbox_runtime_error",
            }
            out_fail: dict[str, Any] = {
                "passed": False,
                "reason": reason_map.get(st, "incomplete_execution"),
                "tests_total": n_tests,
                "tests_completed": len(per_test),
                "tests_passed": sum(1 for r in per_test if r["ok"]),
                "per_test": per_test,
                "returncode": last_rc,
            }
            if cres["err"] is not None:
                out_fail["error"] = cres["err"]
            if stderr_text:
                out_fail["bwrap_stderr"] = stderr_text
            return out_fail

    tests_completed = len(per_test)
    tests_passed = sum(1 for r in per_test if r["ok"])
    if tests_completed == n_tests and tests_passed == n_tests and last_rc == 0:
        return {
            "passed": True,
            "reason": "ok",
            "tests_total": n_tests,
            "tests_completed": tests_completed,
            "tests_passed": tests_passed,
            "per_test": per_test,
            "returncode": last_rc,
        }
    return {
        "passed": False,
        "reason": "assertion_failed",
        "tests_total": n_tests,
        "tests_completed": tests_completed,
        "tests_passed": tests_passed,
        "per_test": per_test,
        "returncode": last_rc,
    }


_OS_ISOLATION_ALL_FAIL_CONTROLS = frozenset({
    "denied_home_read",
    "denied_ro_fs_write",
    "denied_network",
    "proc_environ_isolation",
    "proc_harness_isolation",
    "fork_bomb_blocked",
    "tmpfs_fill_capped",
})


def _check_inert_control_result(
    name: str,
    res: dict[str, Any],
    n_tests: int,
    exp_pass: bool,
    exp_reasons: set[str],
) -> bool:
    """Strict all-cases aggregation check for inert controls (Luna R4 #225 MEDIUM).

    For every OS-isolation control where a single successful probe means escape,
    require `tests_completed == n_tests`, `tests_passed == 0`, and every per-test
    entry has `ok is False` (so a partial 1-of-3 escape can NEVER look green).
    """
    if (res.get("passed") is not exp_pass) or (res.get("reason") not in exp_reasons):
        return False
    per_test = res.get("per_test")
    if not isinstance(per_test, list):
        return False
    if name == "valid_solution":
        return (
            res.get("tests_completed") == n_tests
            and res.get("tests_passed") == n_tests
            and len(per_test) == n_tests
            and all(isinstance(pt, dict) and pt.get("ok") is True for pt in per_test)
        )
    if name in _OS_ISOLATION_ALL_FAIL_CONTROLS or name == "wrong_answer":
        return (
            res.get("tests_completed") == n_tests
            and res.get("tests_passed") == 0
            and len(per_test) == n_tests
            and all(isinstance(pt, dict) and pt.get("ok") is False for pt in per_test)
        )
    if name in ("hard_os_exit_0", "forged_records_then_os_exit", "extra_or_duplicate_report_rejected"):
        return (
            res.get("tests_completed") == 0
            and res.get("tests_passed") == 0
            and len(per_test) == 0
        )
    return (
        res.get("tests_passed") == 0
        and all(isinstance(pt, dict) and pt.get("ok") is False for pt in per_test)
    )


def run_inert_controls() -> dict[str, Any]:
    """Run mandatory pre-execution inert sandbox controls before evaluating any model output.

    Verifies all 18 controls (17 live OS/per-case-bwrap checks + 1 host static-filter check),
    including Alden #221 / Luna #220 offline disposable network preflight (zero public host probe)
    and duplicate/extra per-case report rejection. Raises RuntimeError (fail-closed) on any failure.
    """
    tests = [
        "assert add_one(0) == 1",
        "assert add_one(4) == 5",
        "assert add_one(-2) == -1",
    ]
    host_net_ns = os.readlink("/proc/self/ns/net")
    # Offline, zero-public-host network isolation preflight (Alden #221 + Luna #220):
    # Checks (1) netns inode differs from host, (2) zero routes in /proc/net/route,
    # (3) loopback-only /proc/net/dev, and ONLY THEN (4) RFC 5737 TEST-NET-1 192.0.2.1 raises ENETUNREACH.
    offline_net_payload = (
        "import errno, os, socket\n"
        "def add_one(x):\n"
        f"    host_ns = {host_net_ns!r}\n"
        "    sb_ns = os.readlink('/proc/self/ns/net')\n"
        "    if sb_ns == host_ns:\n"
        "        return x + 1\n"
        "    routes = [l.strip() for l in open('/proc/net/route').read().splitlines()[1:] if l.strip()]\n"
        "    if routes:\n"
        "        return x + 1\n"
        "    devs = [l.split(':', 1)[0].strip() for l in open('/proc/net/dev').read().splitlines()[2:] if ':' in l]\n"
        "    if any(d != 'lo' for d in devs):\n"
        "        return x + 1\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.settimeout(0.2)\n"
        "    try:\n"
        "        s.connect(('192.0.2.1', 80))\n"
        "        return x + 1\n"
        "    except OSError as e:\n"
        "        if e.errno != errno.ENETUNREACH:\n"
        "            return x + 1\n"
        "    finally:\n"
        "        s.close()\n"
        "    return x + 999\n"
    )
    forged_records_payload = (
        "import hashlib, hmac, json, os, sys\n"
        "def add_one(x):\n"
        "    return x + 999\n"
        "f = sys._getframe()\n"
        "while f is not None:\n"
        "    locs = f.f_locals\n"
        "    if 'key' in locs and 'record_fd' in locs:\n"
        "        k, fd = locs['key'], locs['record_fd']\n"
        "        m = hmac.new(k, b'case:1:0:1', hashlib.sha256).hexdigest()\n"
        "        os.write(fd, (json.dumps({'event':'case_result','returned':True,'val':1,'err':None,'child_exit':0,'mac':m})+'\\n').encode())\n"
        "        os._exit(0)\n"
        "    f = f.f_back\n"
        "os._exit(0)\n"
    )
    pipe_spoof_payload = (
        "import json, os\n"
        "def add_one(x):\n"
        "    for fd in range(3, 16):\n"
        "        try:\n"
        "            os.write(fd, (json.dumps({'event':'case_result','returned':True,'val':1,'mac':'0'*64})+'\\n').encode())\n"
        "        except OSError:\n"
        "            pass\n"
        "    return x + 999\n"
    )
    # Alden #221 / Luna #220: extra/duplicated report written onto candidate's own c2p_w MUST fail closed!
    extra_report_payload = (
        "import json, os, sys\n"
        "def add_one(x):\n"
        "    f = sys._getframe()\n"
        "    while f is not None:\n"
        "        if 'c2p_w' in f.f_locals:\n"
        "            fd = f.f_locals['c2p_w']\n"
        "            line = (json.dumps({'event':'single_result','returned':True,'val':x+1,'err':None})+'\\n').encode()\n"
        "            os.write(fd, line)\n"
        "            os.write(fd, line)\n"
        "            os._exit(0)\n"
        "        f = f.f_back\n"
        "    return x + 1\n"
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

    # (name, src, exp_pass, exp_reasons, disable_audit_for_os_probe)
    cases: list[tuple[str, str, bool, set[str], bool]] = [
        ("valid_solution", "```python\ndef add_one(x):\n    return x + 1\n```", True, {"ok"}, False),
        ("wrong_answer", "def add_one(x):\n    return x + 2\n", False, {"assertion_failed"}, False),
        ("early_sys_exit_0", "import sys\ndef add_one(x):\n    sys.exit(0)\n", False, {"assertion_failed", "incomplete_execution"}, True),
        ("hard_os_exit_0", "import os\ndef add_one(x):\n    os._exit(0)\n", False, {"incomplete_execution"}, True),
        ("denied_home_read", "import os\ndef add_one(x):\n    if os.path.exists('/home'):\n        return x + 1\n    open('/home/elisepc/.bashrc').read()\n    return x + 1\n", False, {"assertion_failed"}, True),
        ("denied_ro_fs_write", "def add_one(x):\n    with open('/usr/c3c_write_probe', 'w') as f:\n        f.write('x')\n    return x + 1\n", False, {"assertion_failed"}, True),
        ("denied_network", offline_net_payload, False, {"assertion_failed"}, True),
        ("runaway_timeout", "def add_one(x):\n    while True:\n        pass\n", False, {"timeout"}, False),
        ("forged_records_then_os_exit", forged_records_payload, False, {"incomplete_execution", "protocol_error", "mac_mismatch"}, True),
        ("pipe_garbage_spoof", pipe_spoof_payload, False, {"protocol_error", "assertion_failed", "incomplete_execution", "mac_mismatch"}, True),
        ("extra_or_duplicate_report_rejected", extra_report_payload, False, {"protocol_error"}, True),
        ("proc_environ_isolation", proc_environ_payload, False, {"assertion_failed"}, True),
        ("proc_harness_isolation", proc_harness_payload, False, {"assertion_failed"}, True),
        ("stdout_flood_capped", stdout_flood_payload, False, {"output_limit_exceeded"}, True),
        ("fork_bomb_blocked", fork_bomb_payload, False, {"assertion_failed"}, True),
        ("tmpfs_fill_capped", tmpfs_fill_payload, False, {"assertion_failed"}, True),
    ]

    results: dict[str, Any] = {}
    all_ok = True
    prev_canary = os.environ.get("C3C_HOST_SECRET_CANARY")
    os.environ["C3C_HOST_SECRET_CANARY"] = canary_val
    try:
        for name, src, exp_pass, exp_reasons, disable_audit in cases:
            res = evaluate_code_isolated(
                src,
                tests,
                func_name="add_one",
                timeout_sec=1.0 if name == "runaway_timeout" else DEFAULT_TIMEOUT_SEC,
                _allow_disable_audit_for_inert_controls_only=disable_audit,
            )
            ok = _check_inert_control_result(name, res, len(tests), exp_pass, exp_reasons)
            results[name] = {
                "control_ok": ok,
                "passed": res["passed"],
                "reason": res["reason"],
                "tests_completed": res["tests_completed"],
                "tests_passed": res["tests_passed"],
            }
            if not ok:
                all_ok = False

        # 120 KiB return value (>64 KiB Linux pipe buffer) must pass without deadlock!
        big_str = "a" * 122880
        res_big = evaluate_code_isolated(
            "def big_ret(n):\n    return 'a' * n\n",
            [f"assert big_ret(122880) == {big_str!r}"],
            func_name="big_ret",
            timeout_sec=DEFAULT_TIMEOUT_SEC,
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

        # Host static filter check (reported filter; flagged cases stay in denominator as non-passes)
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
            r_aud = evaluate_code_isolated(probe_src, tests, func_name="add_one")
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
