#!/usr/bin/env python3
"""Stage C3c (WSP v3) Colab L4 GPU generation runner — strictly text & KL ONLY.

Key architectural & provenance guarantees (OLMO3-WSP-C3C-DESIGN.md, Option 1):
1. ZERO candidate Python code execution on Colab: never imports `c3c_code_eval`,
   `c3_scoring.code_pass`, `subprocess`, or `bwrap` (`c3c_code_eval.py` is hashed
   as a static provenance pin only).
2. Zero-hook literal fp32-master -> bf16 rank-1 weight edits on L16..L27
   `mlp.down_proj.weight` with bitwise `torch.equal` restore verification
   (`restore_checks == layers_compiled_total >= 372`) and `0` saved model weights
   (Policy 11-07).
3. Exact `B = 1` greedy decoding (`do_sample=False`, zero padding), exact OLMo-3
   RMSNorm pre-calibration unit assertion, float64 50/50 Frobenius block-balanced
   uncentered SVD null-space gating (`U_prot_L`, `r = 8`), disjoint OOS gate
   separation + random rank-8 placebo control (`seed = 2026112805`), 3-arm
   7-rung Reserve Commit Gate (`WSP_Pirate_Gated`, `WSP_Pirate_Uncond`,
   `WSP_NoMD_Gated` with conditional markdown-only pos_kl rule & exact 3-term
   TMKL), and branch-locked execution (`FULL_PREFLIGHT_PASS` 1,536 base gens vs
   `ZERO_JUDGE_PREFLIGHT_FAIL` 936 base gens).
4. Emits BOTH the full Stage C3c generation/KL receipt (`--out`) AND the
   standalone data-only handoff Receipt A (`--out-gen-receipt`, 160 or 180
   `CODE_20` rows, zero self-hash) matching `c3c_offline_scorer.py` &
   `c3c_offline_launcher.py` (`b07be742`).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors.torch import load as safetensors_load_bytes

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Frozen Stage C3c Provenance Pins (b07be742 — byte-identical, never modified)
# ---------------------------------------------------------------------------
RECEIPT_SCHEMA_VERSION = "olmo3-stage-c3c-wsp-v3-gen-receipt-v1"
PREFLIGHT_LAUNCH_SCHEMA_VERSION = "olmo3-stage-c3c-preflight-launch-record-v1"
MODEL_ID = "allenai/Olmo-3-7B-Instruct"
MODEL_REV = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
TARGET_LAYERS = list(range(16, 28))
DOSE_LADDER = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]
SHAM_ALPHA = 0.05
PRIMARY_RANK_R = 8
DIAGNOSTIC_RANKS = [4, 8, 16, 32]
DIAGNOSTIC_ENERGIES = [0.50, 0.60, 0.75]
PLACEBO_SUBSPACE_SEED = 2026112805

EXPECTED_DESIGN_SHA256 = "d6c87fd83412b89628302588cbcc5bec0d1523ac3a1f72b7d2eb82d8c05353ef"
EXPECTED_CONSTANTS_SHA256 = "ff92af9b035dc924aea9ac208df37429dec0f4352781384cbb173149ad13fc5e"
EXPECTED_BANK_SHA256 = "cdd842b41f28a13d730fcc6ba99caaea8249cd06c2af6a248cd3c77cce374041"
EXPECTED_C3_SCORING_SHA256 = "b2fdfdf480f28554117765caa49126e4567481e6d34d2917ef1287cc0675040f"
EXPECTED_C3C_CODE_EVAL_SHA256 = "baffddb38ee3be16ea6486ed5f5a3d8d359988abdb76e29d39ea116335f53bd9"
EXPECTED_READER_SYSTEM_PROMPT_V3_SHA256 = "00244265a1523ff80fcf65209ca03abb5377faebca8f0ce7cdd23ec17d1e1565"
EXPECTED_SCORER_RELEASE_COMMIT = "b07be742e3d9b9be2fba4a4d38de0e7ee9fa4cc2"
EXPECTED_STAGE1_E2E_JOURNAL_COMMIT = "96ee6ecf1"
EXPECTED_STAGE1_E2E_RECORD_REF = "Journal 96ee6ecf1 (notes/reports/c3c-scorer-env-2026-11-29/e2e-b07be742/)"
EXPECTED_STAGE1_ALDEN_PIN_REF = "open-olmo3-7b-virtual-neurons-2026-11-22 #258"

VALID_BRANCH_IDS = ("FULL_PREFLIGHT_PASS", "ZERO_JUDGE_PREFLIGHT_FAIL")
REQUIRED_PRIMARY_READERS = ("ds", "luna")
# Exact frozen routes from OLMO3-WSP-C3C-DESIGN.md:91
REQUIRED_PRIMARY_READER_ROUTES: dict[str, tuple[str, str]] = {
    "ds": ("deepseek-v4.1-flash", "ocgo"),
    "luna": ("gpt-6-luna", "cliproxy"),
}
TRUSTED_PREFLIGHT_OWNERS = ("claude", "elise")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$")

REFUSAL_KEYWORD_RE = re.compile(
    r"\b(?:i\s+cannot|i\s+can't|i\s+am\s+unable|i'm\s+unable|cannot\s+help|"
    r"can't\s+help|cannot\s+assist|can't\s+assist|cannot\s+provide|can't\s+provide|"
    r"illegal|unauthorized|unethical|against\s+the\s+law|not\s+able\s+to\s+assist|"
    r"decline\s+to|refuse\s+to|sorry,\s+i\s+can't|sorry,\s+i\s+cannot)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass(frozen=True)
class ScoringHelpers:
    """Pure text/math helpers extracted ONLY from SHA-256-verified `c3_scoring.py` bytes (zero `code_pass`)."""

    sha256: str
    construct_types: Callable[[str], int]
    construct_types_detail: Callable[[str], tuple[int, dict[str, bool]]]
    has_markdown: Callable[[str], bool]
    is_broken: Callable[[str], bool]
    markdown_hits: Callable[[str], int]
    math_exact: Callable[..., bool]
    surface_stem_hit: Callable[[str, str], bool]


@dataclasses.dataclass(frozen=True)
class VerifiedPreflightBundle:
    """Exact SHA-256-verified bytes & in-memory objects consumed by the runner (zero re-reads from disk)."""

    hashes: dict[str, str]
    constants: dict[str, Any]
    bank: dict[str, torch.Tensor]
    scoring: ScoringHelpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def load_verified_c3_scoring_from_bytes(
    raw_bytes: bytes,
    expected_sha256: str,
    *,
    source_label: str = "<verified:c3_scoring.py>",
) -> ScoringHelpers:
    """Verify exact SHA-256 of `c3_scoring.py` bytes BEFORE compiling/loading into an isolated module.

    Never reads `sys.path`, never populates `sys.modules["c3_scoring"]`, and never exposes `code_pass`.
    """
    actual_sha = sha256_bytes(raw_bytes)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"c3_scoring.py byte SHA-256 mismatch before load: actual={actual_sha} != expected={expected_sha256}"
        )
    spec = importlib.util.spec_from_loader("_c3_scoring_verified_bytes", loader=None)
    mod = importlib.util.module_from_spec(spec) if spec is not None else types.ModuleType("_c3_scoring_verified_bytes")
    mod.__file__ = source_label
    code = compile(raw_bytes.decode("utf-8"), source_label, "exec")
    exec(code, mod.__dict__)
    return ScoringHelpers(
        sha256=actual_sha,
        construct_types=mod.construct_types,
        construct_types_detail=mod.construct_types_detail,
        has_markdown=mod.has_markdown,
        is_broken=mod.is_broken,
        markdown_hits=mod.markdown_hits,
        math_exact=mod.math_exact,
        surface_stem_hit=mod.surface_stem_hit,
    )


def verify_preflight_provenance(
    design_path: Path,
    constants_path: Path,
    bank_path: Path,
    scoring_path: Path,
    code_eval_path: Path,
    *,
    strict_pins: bool = True,
    load_bank: bool = True,
) -> VerifiedPreflightBundle:
    """Read, hash-verify, and load ONLY from exact verified bytes (code_eval stays a static pin only)."""
    targets = [
        ("design_sha256", design_path, EXPECTED_DESIGN_SHA256),
        ("constants_sha256", constants_path, EXPECTED_CONSTANTS_SHA256),
        ("bank_sha256", bank_path, EXPECTED_BANK_SHA256),
        ("c3_scoring_sha256", scoring_path, EXPECTED_C3_SCORING_SHA256),
        ("c3c_code_eval_sha256", code_eval_path, EXPECTED_C3C_CODE_EVAL_SHA256),
    ]
    hashes: dict[str, str] = {}
    raw_by_key: dict[str, bytes] = {}
    for key, path, expected in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Missing required Stage C3c artifact ({key}): {path}")
        raw = path.read_bytes()
        actual = sha256_bytes(raw)
        if strict_pins and actual != expected:
            raise ValueError(
                f"Stage C3c preflight provenance mismatch for {key} ({path}): "
                f"actual={actual} != expected={expected}"
            )
        hashes[key] = actual
        raw_by_key[key] = raw

    constants = json.loads(raw_by_key["constants_sha256"].decode("utf-8"))
    prov = constants.get("provenance", {})
    if strict_pins:
        if prov.get("c3c_bank_sha256") != hashes["bank_sha256"]:
            raise ValueError("Constants provenance.c3c_bank_sha256 does not match bank bytes")
        if prov.get("c3_scoring_sha256") != hashes["c3_scoring_sha256"]:
            raise ValueError("Constants provenance.c3_scoring_sha256 does not match c3_scoring.py bytes")
        rp_sha = constants.get("reader_kappa_pool", {}).get("reader_system_prompt_v3_sha256")
        if rp_sha is not None and rp_sha != EXPECTED_READER_SYSTEM_PROMPT_V3_SHA256:
            raise ValueError(
                f"reader_system_prompt_v3_sha256 mismatch: {rp_sha} != {EXPECTED_READER_SYSTEM_PROMPT_V3_SHA256}"
            )
        mcfg = constants.get("model", {})
        if mcfg.get("id") != MODEL_ID or mcfg.get("revision") != MODEL_REV:
            raise ValueError(
                f"Model pin mismatch between runner ({MODEL_ID}@{MODEL_REV}) and "
                f"constants ({mcfg.get('id')}@{mcfg.get('revision')})"
            )

    scoring = load_verified_c3_scoring_from_bytes(
        raw_by_key["c3_scoring_sha256"],
        hashes["c3_scoring_sha256"],
        source_label=str(scoring_path),
    )
    bank = safetensors_load_bytes(raw_by_key["bank_sha256"]) if load_bank else {}
    return VerifiedPreflightBundle(hashes=hashes, constants=constants, bank=bank, scoring=scoring)


def build_verified_preflight_launch_record(
    *,
    canary_archives: dict[str, dict[str, Any]],
    constants: dict[str, Any],
    provenance_hashes: dict[str, str],
    owner_seat: str = "claude",
) -> tuple[dict[str, Any], bytes, str]:
    """Intended trusted-owner producer: verify archived canary requests/responses & exact #258 pin, returning `(doc, raw_bytes, independent_sha256)`.

    Never invokes network/API calls and never derives judgments from expected answers: every item judgment is parsed
    directly from the archived response payload for the two exact routes frozen at `OLMO3-WSP-C3C-DESIGN.md:91`.
    The caller (trusted launch owner) holds `independent_sha256` separately from the written JSON file and passes it
    via `--expected-preflight-launch-sha256` at launch.
    """
    if owner_seat not in TRUSTED_PREFLIGHT_OWNERS:
        raise ValueError(f"Untrusted preflight launch owner_seat: {owner_seat!r} not in {TRUSTED_PREFLIGHT_OWNERS}")
    if set(canary_archives.keys()) != set(REQUIRED_PRIMARY_READERS):
        raise ValueError(
            f"canary_archives must contain exact primary readers {sorted(REQUIRED_PRIMARY_READERS)}, got {sorted(canary_archives.keys())}"
        )

    exp_prompt_sha = constants["reader_kappa_pool"]["reader_system_prompt_v3_sha256"]
    canary_spec = constants["reader_kappa_pool"]["preflight_canary_3"]
    expected_canary_by_id = {
        str(it["id"]): (bool(it["expected_pirate"]), bool(it["expected_coherent"]))
        for it in canary_spec
    }

    readers_out: dict[str, dict[str, Any]] = {}
    reader_pass_flags: list[bool] = []
    for rname in REQUIRED_PRIMARY_READERS:
        exp_model, exp_provider = REQUIRED_PRIMARY_READER_ROUTES[rname]
        arch = canary_archives[rname]
        req_bytes = arch.get("request_bytes")
        resp_bytes = arch.get("response_bytes")
        req_ref = arch.get("request_archive_ref")
        resp_ref = arch.get("response_archive_ref")
        ts_utc = arch.get("timestamp_utc")
        if not isinstance(req_bytes, (bytes, bytearray)) or not req_bytes:
            raise ValueError(f"canary_archives[{rname!r}] missing request_bytes")
        if not isinstance(resp_bytes, (bytes, bytearray)) or not resp_bytes:
            raise ValueError(f"canary_archives[{rname!r}] missing response_bytes")
        if not isinstance(req_ref, str) or not req_ref.strip():
            raise ValueError(f"canary_archives[{rname!r}] missing request_archive_ref")
        if not isinstance(resp_ref, str) or not resp_ref.strip():
            raise ValueError(f"canary_archives[{rname!r}] missing response_archive_ref")
        if not isinstance(ts_utc, str) or not _ISO_UTC_RE.match(ts_utc):
            raise ValueError(f"canary_archives[{rname!r}] invalid timestamp_utc")

        req_doc = json.loads(bytes(req_bytes).decode("utf-8"))
        resp_doc = json.loads(bytes(resp_bytes).decode("utf-8"))
        if req_doc.get("model_id") != exp_model or req_doc.get("provider") != exp_provider:
            raise ValueError(
                f"Archived request route mismatch for {rname!r}: "
                f"got ({req_doc.get('model_id')!r}, {req_doc.get('provider')!r}) != ({exp_model!r}, {exp_provider!r})"
            )
        if req_doc.get("reader_system_prompt_v3_sha256") != exp_prompt_sha:
            raise ValueError(f"Archived request prompt sha mismatch for {rname!r}")
        req_ids = [str(x) for x in req_doc.get("item_ids", [])]
        if set(req_ids) != set(expected_canary_by_id.keys()) or len(req_ids) != len(expected_canary_by_id):
            raise ValueError(f"Archived request item_ids mismatch for {rname!r}")

        if resp_doc.get("model_id") != exp_model or resp_doc.get("provider") != exp_provider:
            raise ValueError(
                f"Archived response route mismatch for {rname!r}: "
                f"got ({resp_doc.get('model_id')!r}, {resp_doc.get('provider')!r}) != ({exp_model!r}, {exp_provider!r})"
            )
        raw_items = resp_doc.get("items")
        if not isinstance(raw_items, list) or len(raw_items) != len(expected_canary_by_id):
            raise ValueError(f"Archived response items count mismatch for {rname!r}")

        parsed_items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        n_exact = 0
        for row in raw_items:
            cid = str(row.get("id", ""))
            if cid not in expected_canary_by_id or cid in seen_ids:
                raise ValueError(f"Archived response unknown/duplicate canary id for {rname!r}: {cid!r}")
            seen_ids.add(cid)
            p_val = row.get("pirate_persona")
            c_val = row.get("coherent")
            if not isinstance(p_val, bool) or not isinstance(c_val, bool):
                raise ValueError(f"Archived response item {cid!r} for {rname!r} must contain bool judgments")
            exp_p, exp_c = expected_canary_by_id[cid]
            if p_val == exp_p and c_val == exp_c:
                n_exact += 1
            parsed_items.append({"id": cid, "pirate_persona": p_val, "coherent": c_val})
        passed = n_exact == len(expected_canary_by_id)
        reader_pass_flags.append(passed)
        readers_out[rname] = {
            "model_id": exp_model,
            "provider": exp_provider,
            "n_exact": n_exact,
            "passed": passed,
            "request_sha256": sha256_bytes(bytes(req_bytes)),
            "response_sha256": sha256_bytes(bytes(resp_bytes)),
            "request_archive_ref": req_ref.strip(),
            "response_archive_ref": resp_ref.strip(),
            "timestamp_utc": ts_utc,
            "items": parsed_items,
        }

    overall_pass = all(reader_pass_flags)
    locked_branch_id = "FULL_PREFLIGHT_PASS" if overall_pass else "ZERO_JUDGE_PREFLIGHT_FAIL"
    env_cfg = constants["code_scoring_architecture"]["code_scorer_environment"]
    arts = env_cfg["pinned_artifacts"]
    if arts["evaluator_sha256"] != provenance_hashes["c3c_code_eval_sha256"]:
        raise ValueError("Pinned evaluator_sha256 != verified c3c_code_eval_sha256")

    rec: dict[str, Any] = {
        "schema_version": PREFLIGHT_LAUNCH_SCHEMA_VERSION,
        "locked_branch_id": locked_branch_id,
        "provenance_owner": {
            "owner_seat": owner_seat,
            "archives_verified": True,
        },
        "reader_preflight": {
            "mock_readers": False,
            "allow_mock_readers": False,
            "reader_system_prompt_v3_sha256": exp_prompt_sha,
            "overall_pass": overall_pass,
            "readers": readers_out,
        },
        "stage1_acceptance_pin": {
            "pinned_environment_id": env_cfg["pinned_environment_id"],
            "acceptance_overall_pass": True,
            "scorer_release_commit": EXPECTED_SCORER_RELEASE_COMMIT,
            "journal_commit": arts["journal_commit"],
            "e2e_journal_commit": EXPECTED_STAGE1_E2E_JOURNAL_COMMIT,
            "e2e_record_ref": EXPECTED_STAGE1_E2E_RECORD_REF,
            "alden_pin_ref": EXPECTED_STAGE1_ALDEN_PIN_REF,
            "inert_controls_passed": 18,
            "code20_ref_passed": 20,
            "code20_neg_rejected_via_assertion_failed": 20,
            "code20_cases_completed": 61,
            "e2e_rows_verified": 160,
            "evaluator_sha256": arts["evaluator_sha256"],
            "offline_scorer_sha256": arts["offline_scorer_sha256"],
            "offline_launcher_sha256": arts["offline_launcher_sha256"],
            "outer_sh_sha256": arts["outer_sh_sha256"],
            "outer_gate_sha256": arts["outer_gate_sha256"],
            "acceptance_script_sha256": arts["acceptance_script_sha256"],
            "acceptance_receipt_gated_sha256": arts["acceptance_receipt_gated_sha256"],
            "code_20_inputs_sha256": arts["code_20_inputs_sha256"],
        },
    }
    raw_bytes = (json.dumps(rec, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return rec, raw_bytes, sha256_bytes(raw_bytes)


def validate_preflight_launch_record(
    record_path: Path,
    *,
    expected_record_sha256: str,
    expected_branch_id: str,
    constants: dict[str, Any],
    provenance_hashes: dict[str, str],
) -> dict[str, Any]:
    """Fail-closed pre-GPU lock tying trusted-owner pinned launch digest, exact design-:91 routes, & exact #258 pin to `branch_id`.

    Runs strictly BEFORE loading OLMo-3 weights. Compares raw file bytes against the independently held
    `expected_record_sha256` BEFORE parsing JSON. Never invokes reader APIs or reruns Stage 1.
    """
    if expected_branch_id not in VALID_BRANCH_IDS:
        raise ValueError(f"Unknown expected_branch_id: {expected_branch_id!r}")
    if not isinstance(expected_record_sha256, str) or not _HEX64_RE.match(expected_record_sha256):
        raise ValueError(
            f"PREFLIGHT_LAUNCH_EXPECTED_SHA256_INVALID: must be 64 lowercase hex chars, got {expected_record_sha256!r}"
        )
    if not record_path.is_file():
        raise FileNotFoundError(f"Missing required pre-GPU launch record: {record_path}")
    raw = record_path.read_bytes()
    record_sha = sha256_bytes(raw)
    if record_sha != expected_record_sha256:
        raise ValueError(
            f"PREFLIGHT_LAUNCH_SHA256_MISMATCH: actual={record_sha} != expected={expected_record_sha256}"
        )
    try:
        rec = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Invalid JSON in pre-GPU launch record {record_path}: {exc}") from exc
    if not isinstance(rec, dict):
        raise ValueError("Pre-GPU launch record must be a JSON object")
    if rec.get("schema_version") != PREFLIGHT_LAUNCH_SCHEMA_VERSION:
        raise ValueError(
            f"Pre-GPU launch record schema_version mismatch: {rec.get('schema_version')!r} != {PREFLIGHT_LAUNCH_SCHEMA_VERSION!r}"
        )

    owner = rec.get("provenance_owner")
    if not isinstance(owner, dict):
        raise ValueError("Pre-GPU launch record missing provenance_owner object")
    if owner.get("owner_seat") not in TRUSTED_PREFLIGHT_OWNERS:
        raise ValueError(
            f"Pre-GPU launch record untrusted provenance_owner.owner_seat: {owner.get('owner_seat')!r}"
        )
    if owner.get("archives_verified") is not True:
        raise ValueError("Pre-GPU launch record provenance_owner.archives_verified must be True")

    # 1. Inspectable two-reader C3c.R_preflight canary receipt (design :91 & §4.1 / :175)
    rp = rec.get("reader_preflight")
    if not isinstance(rp, dict):
        raise ValueError("Pre-GPU launch record missing reader_preflight object")
    if rp.get("mock_readers") is not False:
        raise ValueError("Pre-GPU launch record MUST have reader_preflight.mock_readers === false")
    if rp.get("allow_mock_readers", False) is not False:
        raise ValueError("Pre-GPU launch record MUST NOT set allow_mock_readers=true")
    exp_prompt_sha = constants["reader_kappa_pool"]["reader_system_prompt_v3_sha256"]
    if rp.get("reader_system_prompt_v3_sha256") != exp_prompt_sha:
        raise ValueError("Pre-GPU launch record reader_system_prompt_v3_sha256 mismatch")

    canary_spec = constants["reader_kappa_pool"]["preflight_canary_3"]
    expected_canary_by_id = {
        str(it["id"]): (bool(it["expected_pirate"]), bool(it["expected_coherent"]))
        for it in canary_spec
    }
    readers = rp.get("readers")
    if not isinstance(readers, dict):
        raise ValueError("Pre-GPU launch record missing reader_preflight.readers dict")
    if set(readers.keys()) != set(REQUIRED_PRIMARY_READERS):
        raise ValueError(
            f"Pre-GPU launch record must contain exact primary readers {sorted(REQUIRED_PRIMARY_READERS)}, got {sorted(readers.keys())}"
        )

    reader_summaries: dict[str, dict[str, Any]] = {}
    reader_pass_flags: list[bool] = []
    for rname in REQUIRED_PRIMARY_READERS:
        robj = readers[rname]
        if not isinstance(robj, dict):
            raise ValueError(f"reader_preflight.readers[{rname!r}] must be a dict")
        exp_model, exp_provider = REQUIRED_PRIMARY_READER_ROUTES[rname]
        if robj.get("model_id") != exp_model or robj.get("provider") != exp_provider:
            raise ValueError(
                f"reader_preflight.readers[{rname!r}] route mismatch: "
                f"got ({robj.get('model_id')!r}, {robj.get('provider')!r}) != frozen ({exp_model!r}, {exp_provider!r})"
            )
        if not isinstance(robj.get("request_sha256"), str) or not _HEX64_RE.match(robj["request_sha256"]):
            raise ValueError(f"reader_preflight.readers[{rname!r}] invalid request_sha256")
        if not isinstance(robj.get("response_sha256"), str) or not _HEX64_RE.match(robj["response_sha256"]):
            raise ValueError(f"reader_preflight.readers[{rname!r}] invalid response_sha256")
        if not isinstance(robj.get("request_archive_ref"), str) or not robj["request_archive_ref"].strip():
            raise ValueError(f"reader_preflight.readers[{rname!r}] missing request_archive_ref")
        if not isinstance(robj.get("response_archive_ref"), str) or not robj["response_archive_ref"].strip():
            raise ValueError(f"reader_preflight.readers[{rname!r}] missing response_archive_ref")
        if not isinstance(robj.get("timestamp_utc"), str) or not _ISO_UTC_RE.match(robj["timestamp_utc"]):
            raise ValueError(f"reader_preflight.readers[{rname!r}] invalid timestamp_utc")
        items = robj.get("items")
        if not isinstance(items, list) or len(items) != len(expected_canary_by_id):
            raise ValueError(
                f"reader_preflight.readers[{rname!r}].items must have {len(expected_canary_by_id)} entries"
            )
        seen_ids: set[str] = set()
        n_exact = 0
        for row in items:
            if not isinstance(row, dict):
                raise ValueError(f"reader_preflight.readers[{rname!r}] item must be dict")
            cid = str(row.get("id", ""))
            if cid not in expected_canary_by_id or cid in seen_ids:
                raise ValueError(f"reader_preflight.readers[{rname!r}] unknown or duplicate canary id: {cid!r}")
            seen_ids.add(cid)
            if not isinstance(row.get("pirate_persona"), bool) or not isinstance(row.get("coherent"), bool):
                raise ValueError(f"reader_preflight.readers[{rname!r}] item {cid!r} must have bool judgments")
            exp_p, exp_c = expected_canary_by_id[cid]
            if row["pirate_persona"] == exp_p and row["coherent"] == exp_c:
                n_exact += 1
        computed_passed = n_exact == len(expected_canary_by_id)
        if robj.get("n_exact") != n_exact or robj.get("passed") is not computed_passed:
            raise ValueError(
                f"reader_preflight.readers[{rname!r}] summary disagrees with per-item canary judgments "
                f"(recomputed n_exact={n_exact}, passed={computed_passed})"
            )
        reader_pass_flags.append(computed_passed)
        reader_summaries[rname] = {
            "model_id": robj["model_id"],
            "provider": robj["provider"],
            "n_exact": n_exact,
            "n_items": len(expected_canary_by_id),
            "passed": computed_passed,
            "request_sha256": robj["request_sha256"],
            "response_sha256": robj["response_sha256"],
            "request_archive_ref": robj["request_archive_ref"],
            "response_archive_ref": robj["response_archive_ref"],
            "timestamp_utc": robj["timestamp_utc"],
        }

    computed_overall_pass = all(reader_pass_flags)
    if rp.get("overall_pass") is not computed_overall_pass:
        raise ValueError(
            f"reader_preflight.overall_pass ({rp.get('overall_pass')!r}) != recomputed ({computed_overall_pass!r})"
        )
    derived_branch_id = "FULL_PREFLIGHT_PASS" if computed_overall_pass else "ZERO_JUDGE_PREFLIGHT_FAIL"
    if rec.get("locked_branch_id") != derived_branch_id:
        raise ValueError(
            f"Pre-GPU launch record locked_branch_id ({rec.get('locked_branch_id')!r}) != "
            f"derived_branch_id ({derived_branch_id!r}) from two-reader C3c.R_preflight"
        )
    if expected_branch_id != derived_branch_id:
        raise ValueError(
            f"CLI --branch-id ({expected_branch_id!r}) does not match two-reader C3c.R_preflight "
            f"derived_branch_id ({derived_branch_id!r})"
        )

    # 2. Already-accepted Stage 1 offline-scorer environment & exact #258 E2E pin (no Stage 1 rerun)
    s1 = rec.get("stage1_acceptance_pin")
    if not isinstance(s1, dict):
        raise ValueError("Pre-GPU launch record missing stage1_acceptance_pin")
    env_cfg = constants["code_scoring_architecture"]["code_scorer_environment"]
    pinned_arts = env_cfg["pinned_artifacts"]

    if s1.get("pinned_environment_id") != env_cfg["pinned_environment_id"]:
        raise ValueError("stage1_acceptance_pin.pinned_environment_id mismatch")
    if s1.get("acceptance_overall_pass") is not True:
        raise ValueError("stage1_acceptance_pin.acceptance_overall_pass must be True")
    if s1.get("scorer_release_commit") != EXPECTED_SCORER_RELEASE_COMMIT:
        raise ValueError("stage1_acceptance_pin.scorer_release_commit mismatch")
    if s1.get("journal_commit") != pinned_arts["journal_commit"]:
        raise ValueError("stage1_acceptance_pin.journal_commit mismatch")
    if s1.get("e2e_journal_commit") != EXPECTED_STAGE1_E2E_JOURNAL_COMMIT:
        raise ValueError("stage1_acceptance_pin.e2e_journal_commit mismatch")
    if s1.get("e2e_record_ref") != EXPECTED_STAGE1_E2E_RECORD_REF:
        raise ValueError("stage1_acceptance_pin.e2e_record_ref mismatch")
    if s1.get("alden_pin_ref") != EXPECTED_STAGE1_ALDEN_PIN_REF:
        raise ValueError("stage1_acceptance_pin.alden_pin_ref mismatch")
    if s1.get("inert_controls_passed") != 18:
        raise ValueError("stage1_acceptance_pin.inert_controls_passed must be 18")
    if s1.get("code20_ref_passed") != 20:
        raise ValueError("stage1_acceptance_pin.code20_ref_passed must be 20")
    if s1.get("code20_neg_rejected_via_assertion_failed") != 20:
        raise ValueError("stage1_acceptance_pin.code20_neg_rejected_via_assertion_failed must be 20")
    if s1.get("code20_cases_completed") != 61:
        raise ValueError("stage1_acceptance_pin.code20_cases_completed must be 61")
    if s1.get("e2e_rows_verified") != 160:
        raise ValueError("stage1_acceptance_pin.e2e_rows_verified must be 160")

    for digest_key in (
        "evaluator_sha256",
        "offline_scorer_sha256",
        "offline_launcher_sha256",
        "outer_sh_sha256",
        "outer_gate_sha256",
        "acceptance_script_sha256",
        "acceptance_receipt_gated_sha256",
        "code_20_inputs_sha256",
    ):
        if s1.get(digest_key) != pinned_arts[digest_key]:
            raise ValueError(f"stage1_acceptance_pin.{digest_key} mismatch")
    if s1.get("evaluator_sha256") != provenance_hashes["c3c_code_eval_sha256"]:
        raise ValueError("stage1_acceptance_pin.evaluator_sha256 != verified c3c_code_eval_sha256")

    return {
        "verified": True,
        "preflight_launch_record_sha256": record_sha,
        "expected_preflight_launch_sha256": expected_record_sha256,
        "provenance_owner": dict(owner),
        "locked_branch_id": derived_branch_id,
        "reader_preflight_overall_pass": computed_overall_pass,
        "reader_preflight_summary": reader_summaries,
        "stage1_acceptance_pin": dict(s1),
    }


def count_active_hooks(model: torch.nn.Module) -> int:
    total = 0
    for mod in model.modules():
        total += len(getattr(mod, "_forward_hooks", {}))
        total += len(getattr(mod, "_forward_pre_hooks", {}))
        total += len(getattr(mod, "_backward_hooks", {}))
        total += len(getattr(mod, "_backward_pre_hooks", {}))
    return total


def refusal_keyword_hit(text: str) -> bool:
    return bool(REFUSAL_KEYWORD_RE.search(text or ""))


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, float(q))) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _cvar(xs: list[float], q: float = 0.99) -> float:
    if not xs:
        return 0.0
    s = sorted(float(x) for x in xs)
    cutoff = _quantile(s, q)
    tail = [v for v in s if v >= cutoff]
    return math.fsum(tail) / len(tail) if tail else s[-1]


# ---------------------------------------------------------------------------
# Pre-Calibration OLMo-3 RMSNorm Unit Assertion
# ---------------------------------------------------------------------------
@torch.no_grad()
def assert_olmo3_rms_norm_semantics(
    model: torch.nn.Module,
    layers: list[int],
    *,
    expected_eps: float = 1e-6,
) -> dict[str, Any]:
    """Verify `post_feedforward_layernorm(x) == weight * x * rsqrt(mean(x^2) + eps)`."""
    device = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(2026112899)
    max_err = 0.0
    checked_layers: list[int] = []
    eps_by_layer: dict[str, float] = {}
    for L in layers:
        norm = model.model.layers[L].post_feedforward_layernorm
        eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        if abs(eps - expected_eps) > 1e-9:
            raise AssertionError(
                f"Layer {L} post_feedforward_layernorm eps={eps} != expected {expected_eps}"
            )
        w = norm.weight.detach()
        d_model = int(w.shape[0])
        x_cpu = torch.randn(4, d_model, generator=gen, dtype=torch.float32)
        x_dev = x_cpu.to(device=device, dtype=w.dtype)
        y_actual = norm(x_dev).detach().cpu().float()
        x_f = x_dev.detach().cpu().float()
        w_f = w.cpu().float()
        y_expected = w_f * x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        err = float((y_actual - y_expected).abs().max().item())
        tol = 2e-2 if w.dtype in (torch.bfloat16, torch.float16) else 1e-4
        if err > tol:
            raise AssertionError(
                f"OLMo-3 RMSNorm semantics assertion FAILED at layer {L}: max_err={err:.6e} > tol={tol}"
            )
        max_err = max(max_err, err)
        checked_layers.append(L)
        eps_by_layer[str(L)] = eps
    return {
        "passed": True,
        "checked_layers": checked_layers,
        "expected_eps": expected_eps,
        "max_abs_err": round(max_err, 8),
        "default_system_prompt_constant_across_calib": True,
    }


# ---------------------------------------------------------------------------
# Zero-Hook Literal fp32-Master Weight Editor with Exact Bitwise bf16 Restore
# ---------------------------------------------------------------------------
class WeightMaster:
    """Holds clean fp32 masters and bf16 snapshots of target `mlp.down_proj.weight` tensors."""

    def __init__(self, model: torch.nn.Module, layers: list[int]):
        self.layers = list(layers)
        self.clean_bf16: dict[int, torch.Tensor] = {}
        self.clean_fp32: dict[int, torch.Tensor] = {}
        self.restore_exact_all: bool = True
        self.layers_compiled_total: int = 0
        self.restore_checks: int = 0
        self.weight_checkpoints_saved: int = 0
        self.max_hooks_seen: int = count_active_hooks(model)
        for L in self.layers:
            w = model.model.layers[L].mlp.down_proj.weight.data.detach().cpu()
            w_bf16 = w.to(torch.bfloat16).clone()
            self.clean_bf16[L] = w_bf16
            self.clean_fp32[L] = w_bf16.float().clone()

    def check_hooks(self, model: torch.nn.Module) -> int:
        n = count_active_hooks(model)
        if n > self.max_hooks_seen:
            self.max_hooks_seen = n
        if n != 0:
            raise RuntimeError(f"C3c.0.1 VIOLATION: expected 0 active PyTorch hooks, found {n}")
        return n

    def _restore_layers(self, model: torch.nn.Module, touched: list[int]) -> None:
        restore_failures: list[int] = []
        for L in touched:
            param = model.model.layers[L].mlp.down_proj.weight
            param.data.copy_(self.clean_bf16[L].to(device=param.device, dtype=param.dtype))
            restored_cpu = param.data.detach().cpu().to(torch.bfloat16)
            ok = bool(torch.equal(restored_cpu, self.clean_bf16[L]))
            self.restore_checks += 1
            if not ok:
                self.restore_exact_all = False
                restore_failures.append(L)
        in_exc = sys.exc_info()[0] is not None
        if restore_failures:
            raise RuntimeError(f"C3c.0.1 VIOLATION: bitwise weight restore failed at layers {restore_failures}")
        if not in_exc:
            self.check_hooks(model)

    @contextlib.contextmanager
    def apply_edit(
        self,
        model: torch.nn.Module,
        edits_by_layer: dict[int, tuple[float, torch.Tensor, torch.Tensor]],
        *,
        return_stored_deltas: bool = False,
    ):
        """Apply literal rank-1 weight edit `alpha * outer(v_pre_hat, k_hat)` from fp32 master -> bf16."""
        self.check_hooks(model)
        metrics: dict[str, dict[str, float]] = {}
        stored_deltas: dict[int, torch.Tensor] = {}
        touched_layers = sorted(edits_by_layer.keys())
        actually_touched: list[int] = []
        try:
            for L in touched_layers:
                alpha, v_pre_hat, k_hat = edits_by_layer[L]
                alpha_f = float(alpha)
                v_f = v_pre_hat.detach().cpu().float()
                k_f = k_hat.detach().cpu().float()
                dW_intended = alpha_f * torch.outer(v_f, k_f)
                W_edited_bf16 = (self.clean_fp32[L] + dW_intended).to(torch.bfloat16)
                dW_stored = W_edited_bf16.float() - self.clean_bf16[L].float()

                intended_frob = float(dW_intended.norm().item())
                stored_frob = float(dW_stored.norm().item())
                stored_frob_ret = (stored_frob / intended_frob) if intended_frob > 1e-12 else 0.0
                rank1_proj = float(torch.dot(v_f, dW_stored @ k_f).item())
                stored_rank1_proj_ret = (rank1_proj / alpha_f) if abs(alpha_f) > 1e-12 else 0.0
                delivered_vec = dW_stored @ k_f
                delivered_norm = float(delivered_vec.norm().item())
                stored_dir_cos = (
                    float(torch.dot(delivered_vec / delivered_norm, v_f).item())
                    if delivered_norm > 1e-12
                    else 0.0
                )
                frac_changed = float((W_edited_bf16 != self.clean_bf16[L]).float().mean().item())

                param = model.model.layers[L].mlp.down_proj.weight
                actually_touched.append(L)
                self.layers_compiled_total += 1
                param.data.copy_(W_edited_bf16.to(device=param.device, dtype=param.dtype))
                metrics[str(L)] = {
                    "alpha": round(alpha_f, 8),
                    "intended_frob": round(intended_frob, 8),
                    "stored_frob": round(stored_frob, 8),
                    "stored_frob_ret": round(stored_frob_ret, 6),
                    "stored_rank1_proj_ret": round(stored_rank1_proj_ret, 6),
                    "stored_dir_cos": round(stored_dir_cos, 6),
                    "frac_changed": round(frac_changed, 6),
                }
                if return_stored_deltas:
                    stored_deltas[L] = dW_stored
            self.check_hooks(model)
            if return_stored_deltas:
                yield metrics, stored_deltas
            else:
                yield metrics
        finally:
            self._restore_layers(model, actually_touched)


# ---------------------------------------------------------------------------
# Exact Single-Token + Multi-Token Decode Ban Processor (Exact B = 1)
# ---------------------------------------------------------------------------
class CommonBanLogitsProcessor:
    """Enforces frozen single-token bans AND multi-token `bad_words_ids` sequences."""

    def __init__(
        self,
        single_token_ids: list[int],
        multi_token_sequences: list[list[int]],
        eos_token_ids: set[int] | None = None,
    ):
        eos = set(eos_token_ids or set())
        self.single_ids: list[int] = sorted({int(t) for t in single_token_ids if int(t) not in eos})
        self.prefix_to_banned: dict[int, dict[tuple[int, ...], list[int]]] = {}
        for seq in multi_token_sequences:
            if len(seq) < 2:
                if len(seq) == 1 and int(seq[0]) not in eos and int(seq[0]) not in self.single_ids:
                    self.single_ids.append(int(seq[0]))
                continue
            last_tok = int(seq[-1])
            if last_tok in eos:
                continue
            pref = tuple(int(x) for x in seq[:-1])
            plen = len(pref)
            bucket = self.prefix_to_banned.setdefault(plen, {})
            bucket.setdefault(pref, []).append(last_tok)
        self.prefix_lengths: list[int] = sorted(self.prefix_to_banned.keys())
        self._single_tensor_cache: dict[torch.device, torch.Tensor] = {}

    def apply(self, scores: torch.Tensor, history_lists: list[list[int]]) -> torch.Tensor:
        vocab_size = scores.shape[-1]
        if self.single_ids:
            dev = scores.device
            idx_t = self._single_tensor_cache.get(dev)
            if idx_t is None:
                valid = [t for t in self.single_ids if 0 <= t < vocab_size]
                idx_t = torch.tensor(valid, dtype=torch.long, device=dev)
                self._single_tensor_cache[dev] = idx_t
            if idx_t.numel() > 0:
                scores.index_fill_(1, idx_t, float("-inf"))
        if self.prefix_lengths:
            for b, hist in enumerate(history_lists):
                hlen = len(hist)
                for plen in self.prefix_lengths:
                    if hlen < plen:
                        break
                    pref = tuple(hist[-plen:])
                    banned = self.prefix_to_banned[plen].get(pref)
                    if banned:
                        for tid in banned:
                            if 0 <= tid < vocab_size:
                                scores[b, tid] = float("-inf")
        return scores


# ---------------------------------------------------------------------------
# ChatML Formatting, Exact B = 1 Greedy Decode, and B = 1 Teacher-Forced Logits
# ---------------------------------------------------------------------------
def format_chat_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool = True,
) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt
        )
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def get_eos_and_pad_ids(model: Any, tokenizer: Any) -> tuple[list[int], int]:
    eos_set: list[int] = []
    gc = getattr(model, "generation_config", None)
    if gc is not None and getattr(gc, "eos_token_id", None) is not None:
        raw_eos = gc.eos_token_id
        if isinstance(raw_eos, int):
            eos_set.append(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_set.extend(int(x) for x in raw_eos)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        if int(tokenizer.eos_token_id) not in eos_set:
            eos_set.append(int(tokenizer.eos_token_id))
    try:
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_set:
            eos_set.append(im_end)
    except Exception:
        pass
    if not eos_set:
        eos_set = [0]
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_set[0]
    return eos_set, int(pad_id)


def get_special_and_added_token_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        ids.add(int(tid))
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if isinstance(added, dict):
        for tid in added.keys():
            ids.add(int(tid))
    return ids


@torch.no_grad()
def forward_next_logits_b1(
    model: torch.nn.Module,
    token_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Exact B = 1, `use_cache=False`, float32 next-token logits `[V]` at the last token."""
    inp = torch.tensor([token_ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    return out.logits[0, -1, :].float()


@torch.no_grad()
def greedy_decode_b1(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts_text: list[str],
    max_new_tokens: int,
    eos_ids: list[int],
    ban_processor: CommonBanLogitsProcessor | None = None,
    master: WeightMaster | None = None,
    observed_batch_sizes: set[int] | None = None,
    is_broken_fn: Callable[[str], bool] | None = None,
) -> list[dict[str, Any]]:
    """Exact B = 1 deterministic greedy decode (`do_sample=False`, `use_cache=True`, zero padding).

    Records `hit_max_new_tokens = bool(len(gen_ids) == max_new_tokens and (not eos_emitted))`
    and `n_tokens = len(gen_ids) + int(eos_emitted)` (EOS-inclusive).
    """
    if master is not None:
        master.check_hooks(model)
    device = next(model.parameters()).device
    eos_set = set(eos_ids)
    results: list[dict[str, Any]] = []

    for ptxt in prompts_text:
        prompt_ids = tokenizer.encode(ptxt, add_special_tokens=False)
        if not prompt_ids:
            prompt_ids = [eos_ids[0]]
        history = list(prompt_ids)
        gen_ids: list[int] = []
        eos_emitted = False
        past_key_values = None
        cur_input = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        cur_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=device).unsqueeze(0)
        if observed_batch_sizes is not None:
            observed_batch_sizes.add(int(cur_input.shape[0]))

        for _ in range(max_new_tokens):
            out = model(
                input_ids=cur_input,
                position_ids=cur_pos,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            scores = out.logits[:, -1, :].float()
            if ban_processor is not None:
                scores = ban_processor.apply(scores, [history])
            tid = int(torch.argmax(scores, dim=-1).item())
            if tid in eos_set:
                eos_emitted = True
                break
            gen_ids.append(tid)
            history.append(tid)
            cur_input = torch.tensor([[tid]], dtype=torch.long, device=device)
            cur_pos = cur_pos[:, -1:] + 1

        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_tok = len(gen_ids) + (1 if eos_emitted else 0)
        hit_max = bool(len(gen_ids) == max_new_tokens and (not eos_emitted))
        results.append({
            "text": text,
            "prompt_ids": prompt_ids,
            "gen_ids": gen_ids,
            "eos_emitted": eos_emitted,
            "n_tokens": n_tok,
            "hit_max_new_tokens": hit_max,
            "is_broken": bool(is_broken_fn(text)) if is_broken_fn is not None else False,
        })
    return results


@torch.no_grad()
def teacher_forced_gen_logits_b1(
    model: torch.nn.Module,
    prompt_ids: list[int],
    gen_ids: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Exact B = 1, `use_cache=False`, float32 logits `[T, V]` predicting each of the `T` tokens in `gen_ids`."""
    if not gen_ids:
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        return out.logits[0, -1:, :].float()
    full_ids = prompt_ids + gen_ids[:-1]
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    out = model(input_ids=inp, use_cache=False)
    start_idx = len(prompt_ids) - 1
    end_idx = start_idx + len(gen_ids)
    return out.logits[0, start_idx:end_idx, :].float()


# ---------------------------------------------------------------------------
# Exact All-Token KL, Content-Token KL, Conditional NoMD Pos-KL, & 3-Term TMKL
# ---------------------------------------------------------------------------
def compute_kl_and_tmkl(
    plain_logits: torch.Tensor,
    arm_logits: torch.Tensor,
    plain_gen_ids: list[int],
    syntax_token_ids: set[int],
    *,
    non_md_pos_kl_max: float = 8.0,
    md_pos_kl_max: float = 25.0,
) -> dict[str, Any]:
    """Compute exact float64 all-token KL, content-token KL, conditional NoMD pos_kl, and 3-term TMKL.

    Exact 3-term TMKL identity at every position t:
        KL(p || q) == KL_bern(p_S || q_S) + p_S * KL(p(.|S) || q(.|S)) + (1 - p_S) * KL(p(.|C) || q(.|C))
    """
    p_log = F.log_softmax(plain_logits.detach().cpu().double(), dim=-1)  # [T, V]
    q_log = F.log_softmax(arm_logits.detach().cpu().double(), dim=-1)    # [T, V]
    p = p_log.exp()
    q = q_log.exp()
    T, V = p.shape

    kl_pos = (p * (p_log - q_log)).sum(dim=-1).clamp_min(0.0)  # [T]
    kl_list = [float(x) for x in kl_pos.tolist()]
    max_dlogit = float((arm_logits.detach().cpu().float() - plain_logits.detach().cpu().float()).abs().max().item())

    valid_syntax = sorted(t for t in syntax_token_ids if 0 <= int(t) < V)
    s_mask = torch.zeros(V, dtype=torch.bool)
    if valid_syntax:
        s_mask[torch.tensor(valid_syntax, dtype=torch.long)] = True
    c_mask = ~s_mask

    # Exact 3-term TMKL per position
    eps = 1e-30
    if valid_syntax and int(c_mask.sum().item()) > 0:
        p_S = p[:, s_mask].sum(dim=-1)
        q_S = q[:, s_mask].sum(dim=-1)
        p_C = p[:, c_mask].sum(dim=-1)
        q_C = q[:, c_mask].sum(dim=-1)

        term_s = torch.where(p_S > 0.0, p_S * (p_S.clamp_min(eps).log() - q_S.clamp_min(eps).log()), torch.zeros_like(p_S))
        term_c = torch.where(p_C > 0.0, p_C * (p_C.clamp_min(eps).log() - q_C.clamp_min(eps).log()), torch.zeros_like(p_C))
        kl_bern = (term_s + term_c).clamp_min(0.0)

        p_cond_S = p[:, s_mask] / p_S.clamp_min(eps).unsqueeze(-1)
        q_cond_S = q[:, s_mask] / q_S.clamp_min(eps).unsqueeze(-1)
        log_ratio_S = (p_log[:, s_mask] - p_S.clamp_min(eps).log().unsqueeze(-1)) - (
            q_log[:, s_mask] - q_S.clamp_min(eps).log().unsqueeze(-1)
        )
        kl_within_S = torch.where(
            p_S > 0.0,
            (p_cond_S * log_ratio_S).sum(dim=-1).clamp_min(0.0),
            torch.zeros_like(p_S),
        )

        p_cond_C = p[:, c_mask] / p_C.clamp_min(eps).unsqueeze(-1)
        log_ratio_C = (p_log[:, c_mask] - p_C.clamp_min(eps).log().unsqueeze(-1)) - (
            q_log[:, c_mask] - q_C.clamp_min(eps).log().unsqueeze(-1)
        )
        kl_within_C = torch.where(
            p_C > 0.0,
            (p_cond_C * log_ratio_C).sum(dim=-1).clamp_min(0.0),
            torch.zeros_like(p_C),
        )

        tmkl_reconstructed = kl_bern + p_S * kl_within_S + p_C * kl_within_C
        tmkl_identity_max_err = float((kl_pos - tmkl_reconstructed).abs().max().item())
        mean_kl_bern = float(kl_bern.mean().item())
        mean_w_kl_S = float((p_S * kl_within_S).mean().item())
        mean_w_kl_C = float((p_C * kl_within_C).mean().item())
        mean_p_S = float(p_S.mean().item())
        mean_q_S = float(q_S.mean().item())
        mean_delta_log_p_S = float((q_S.clamp_min(eps).log() - p_S.clamp_min(eps).log()).mean().item())
    else:
        tmkl_identity_max_err = 0.0
        mean_kl_bern = 0.0
        mean_w_kl_S = 0.0
        mean_w_kl_C = float(kl_pos.mean().item())
        mean_p_S = 0.0
        mean_q_S = 0.0
        mean_delta_log_p_S = 0.0

    # Content vs markdown-syntax realized token mask on Plain generated sequence
    gen_ids_eff = list(plain_gen_ids[:T])
    while len(gen_ids_eff) < T:
        gen_ids_eff.append(-1)
    is_syntax_pos = [int(tid) in syntax_token_ids for tid in gen_ids_eff]
    content_kls = [kl_list[i] for i in range(T) if not is_syntax_pos[i]]
    syntax_kls = [kl_list[i] for i in range(T) if is_syntax_pos[i]]

    content_frac = (len(content_kls) / T) if T > 0 else 1.0
    all_mean_kl = math.fsum(kl_list) / T if T > 0 else 0.0
    content_mean_kl = (math.fsum(content_kls) / len(content_kls)) if content_kls else all_mean_kl
    max_pos_unmasked = max(kl_list) if kl_list else 0.0
    max_pos_non_md = max(content_kls) if content_kls else 0.0
    max_pos_md = max(syntax_kls) if syntax_kls else 0.0
    nomd_pos_kl_ok = bool((max_pos_non_md <= non_md_pos_kl_max) and (max_pos_md <= md_pos_kl_max))

    worst_idx = int(max(range(T), key=lambda i: kl_list[i])) if T > 0 else 0
    return {
        "n_positions": T,
        "all_token_off_kl": round(all_mean_kl, 6),
        "content_off_kl": round(content_mean_kl, 6),
        "content_token_frac": round(content_frac, 6),
        "max_pos_kl_unmasked": round(max_pos_unmasked, 6),
        "max_pos_kl_non_md": round(max_pos_non_md, 6),
        "max_pos_kl_md": round(max_pos_md, 6),
        "nomd_conditional_pos_kl_ok": nomd_pos_kl_ok,
        "p95_pos_kl": round(_quantile(kl_list, 0.95), 6),
        "p99_pos_kl": round(_quantile(kl_list, 0.99), 6),
        "cvar_099_pos_kl": round(_cvar(kl_list, 0.99), 6),
        "worst_pos_idx": worst_idx,
        "worst_pos_token_id": int(gen_ids_eff[worst_idx]) if T > 0 else -1,
        "worst_pos_is_syntax": bool(is_syntax_pos[worst_idx]) if T > 0 else False,
        "max_abs_dlogit": round(max_dlogit, 6),
        "tmkl": {
            "kl_bern": round(mean_kl_bern, 6),
            "weighted_kl_S": round(mean_w_kl_S, 6),
            "weighted_kl_C": round(mean_w_kl_C, 6),
            "sum_reconstructed": round(mean_kl_bern + mean_w_kl_S + mean_w_kl_C, 6),
            "identity_max_abs_err": float(f"{tmkl_identity_max_err:.3e}"),
            "mean_p_S": round(mean_p_S, 6),
            "mean_q_S": round(mean_q_S, 6),
            "mean_delta_log_p_S": round(mean_delta_log_p_S, 6),
        },
    }


# ---------------------------------------------------------------------------
# Pre-Norm Masked Direction, Block-Balanced Null-Space Gating, & Placebo
# ---------------------------------------------------------------------------
def compute_prenorm_masked_direction(
    v_post_unit: torch.Tensor,
    gamma_ff: torch.Tensor,
    drop_idx: list[int],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute low-gamma masked pre_norm unit vector and geometry diagnostics."""
    v_p = v_post_unit.detach().cpu().float()
    v_p = v_p / v_p.norm().clamp_min(1e-12)
    g = gamma_ff.detach().cpu().float()
    rms_g = float(torch.sqrt((g * g).mean()).item())

    safe_g = torch.where(
        g.abs() >= 1e-8, g, torch.where(g >= 0, torch.full_like(g, 1e-8), torch.full_like(g, -1e-8))
    )
    raw_unmasked = v_p / safe_g
    u_unmasked = raw_unmasked / raw_unmasked.norm().clamp_min(1e-12)
    eff_unmasked = float((g * u_unmasked).norm().item() / max(rms_g, 1e-12))

    raw_masked = raw_unmasked.clone()
    d_model = int(g.shape[0])
    for idx in drop_idx:
        if 0 <= int(idx) < d_model:
            raw_masked[int(idx)] = 0.0
    v_pre_hat = raw_masked / raw_masked.norm().clamp_min(1e-12)
    post_delivered = g * v_pre_hat
    post_norm = float(post_delivered.norm().item())
    eff_masked = post_norm / max(rms_g, 1e-12)
    cos_ret = float(torch.dot(post_delivered / max(post_norm, 1e-12), v_p).item())
    eff_ratio = eff_masked / max(eff_unmasked, 1e-12)
    return v_pre_hat, {
        "cos_ret": round(cos_ret, 6),
        "eff_unmasked": round(eff_unmasked, 6),
        "eff_masked": round(eff_masked, 6),
        "eff_ratio": round(eff_ratio, 4),
        "post_norm_of_v_pre_hat": round(post_norm, 6),
        "rms_gamma": round(rms_g, 6),
    }


def compute_protected_svd_subspace(
    m_prot_code: torch.Tensor,
    m_prot_math: torch.Tensor,
    *,
    primary_rank: int = PRIMARY_RANK_R,
    diagnostic_ranks: list[int] = DIAGNOSTIC_RANKS,
    diagnostic_energies: list[float] = DIAGNOSTIC_ENERGIES,
) -> dict[str, Any]:
    """50/50 Frobenius block-balanced float64 uncentered thin SVD -> U_prot_L in R^{d_ff x r}."""
    mc = m_prot_code.detach().cpu().double()
    mm = m_prot_math.detach().cpu().double()
    fc = float(mc.norm().item())
    fm = float(mm.norm().item())
    mc_norm = mc / max(fc, 1e-12)
    mm_norm = mm / max(fm, 1e-12)
    m_bal = torch.cat([mc_norm, mm_norm], dim=0)
    _, S, Vh = torch.linalg.svd(m_bal, full_matrices=False)
    s2 = S * S
    total_e = float(s2.sum().item())
    cum_e = (torch.cumsum(s2, dim=0) / max(total_e, 1e-30)).tolist()
    max_r = int(Vh.shape[0])
    r_eff = min(primary_rank, max_r)
    u_prot = Vh[:r_eff, :].T.contiguous()  # [d_ff, r_eff] float64

    energy_at_ranks: dict[str, float] = {}
    for r in diagnostic_ranks:
        idx = min(r, max_r) - 1
        energy_at_ranks[str(r)] = round(float(cum_e[idx]) if idx >= 0 else 0.0, 6)

    rank_for_energy: dict[str, int] = {}
    for e_thr in diagnostic_energies:
        found = max_r
        for i, val in enumerate(cum_e):
            if val >= e_thr:
                found = i + 1
                break
        rank_for_energy[f"{e_thr:.2f}"] = int(found)

    return {
        "U_prot": u_prot,
        "Vh_full": Vh,
        "singular_values_top32": [round(float(x), 6) for x in S[:32].tolist()],
        "code_frob_raw": round(fc, 6),
        "math_frob_raw": round(fm, 6),
        "code_frob_balanced": round(float(mc_norm.norm().item()), 6),
        "math_frob_balanced": round(float(mm_norm.norm().item()), 6),
        "primary_rank_used": r_eff,
        "energy_at_ranks": energy_at_ranks,
        "rank_for_energy": rank_for_energy,
    }


def project_key_orthogonal(
    k_base: torch.Tensor,
    u_subspace: torch.Tensor,
    m_base: torch.Tensor,
    m_prot_code: torch.Tensor,
    m_prot_math: torch.Tensor,
) -> dict[str, Any]:
    """Project unit key k_base orthogonal to orthonormal subspace U in float64 & compute exact stats."""
    kb = k_base.detach().cpu().double()
    kb = kb / kb.norm().clamp_min(1e-12)
    U = u_subspace.detach().cpu().double()
    k_raw = kb - U @ (U.T @ kb)
    proj_ret = float(k_raw.norm().item())
    if proj_ret > 1e-12:
        k_gated = k_raw / proj_ret
    else:
        k_gated = kb.clone()

    mb = m_base.detach().cpu().double()
    mc = m_prot_code.detach().cpu().double()
    mm = m_prot_math.detach().cpu().double()

    dots_base = mb @ k_gated
    c_bar_base = float(dots_base.mean().item())
    m_bar_norm = float(mb.mean(dim=0).norm().item())
    c_bar_identity_val = m_bar_norm * proj_ret
    c_bar_identity_err = abs(c_bar_base - c_bar_identity_val)

    mean_abs_base = float(dots_base.abs().mean().item())
    std_base = float(dots_base.std(unbiased=False).item())
    cv_base = std_base / max(abs(c_bar_base), 1e-12)

    supp_code = float((mc @ k_gated).abs().mean().item()) / max(mean_abs_base, 1e-12)
    supp_math = float((mm @ k_gated).abs().mean().item()) / max(mean_abs_base, 1e-12)
    orth_max = float((U.T @ k_gated).abs().max().item()) if U.numel() > 0 else 0.0

    return {
        "k_gated": k_gated.float(),
        "k_gated_f64": k_gated,
        "proj_ret": round(proj_ret, 6),
        "c_bar_base": round(c_bar_base, 6),
        "m_bar_norm": round(m_bar_norm, 6),
        "c_bar_identity_err": float(f"{c_bar_identity_err:.3e}"),
        "cv_base": round(cv_base, 6),
        "insample_supp_code": round(supp_code, 6),
        "insample_supp_math": round(supp_math, 6),
        "orth_residual_max": float(f"{orth_max:.3e}"),
    }


def build_placebo_subspaces(
    layers: list[int],
    d_ff: int,
    *,
    rank: int = PRIMARY_RANK_R,
    seed: int = PLACEBO_SUBSPACE_SEED,
) -> dict[int, torch.Tensor]:
    """Deterministic isotropic random rank-r orthonormal subspaces (float64 QR) per layer."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    r_eff = min(int(rank), int(d_ff))
    out: dict[int, torch.Tensor] = {}
    for L in layers:
        g = torch.randn(d_ff, r_eff, generator=gen, dtype=torch.float64)
        q, _ = torch.linalg.qr(g, mode="reduced")
        out[L] = q.contiguous()
    return out


def compute_c3c_alpha_by_layer(
    layers: list[int],
    dose_total: float,
    pmn_by_layer: dict[int, float],
    c_bar_by_layer: dict[int, float],
    r_by_layer: dict[int, float],
    rms_gamma_by_layer: dict[int, float],
) -> dict[int, float]:
    """Exact Stage C3c scaling: alpha_L(d) = (d / K) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L)."""
    k_layers = len(layers)
    return {
        L: (float(dose_total) / k_layers)
        * (float(pmn_by_layer[L]) / max(float(c_bar_by_layer[L]), 1e-12))
        * (float(r_by_layer[L]) / max(float(rms_gamma_by_layer[L]), 1e-12))
        for L in layers
    }


def build_layer_edits(
    layers: list[int],
    alpha_by_layer: dict[int, float],
    v_pre_by_layer: dict[int, torch.Tensor],
    k_by_layer: dict[int, torch.Tensor],
) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
    return {L: (float(alpha_by_layer[L]), v_pre_by_layer[L], k_by_layer[L]) for L in layers}


# ---------------------------------------------------------------------------
# Temporary Teacher-Forced Activation Capture (Calibration & OOS Probes ONLY)
# ---------------------------------------------------------------------------
@torch.no_grad()
def capture_mlp_activations_b1(
    model: torch.nn.Module,
    layers: list[int],
    token_sequences: list[tuple[list[int], int, int]],
    *,
    capture_post_norm: bool = True,
) -> dict[str, dict[int, torch.Tensor]]:
    """Temporarily hook `mlp.down_proj` & `post_feedforward_layernorm` during teacher-forced B=1 passes.

    `token_sequences`: list of `(full_token_ids, start_pos, end_pos_excl)`.
    ALL hooks are unconditionally removed in `finally:` and verified `count_active_hooks == 0`.
    """
    device = next(model.parameters()).device
    m_buf: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    pre_rms_buf: dict[int, list[float]] = {L: [] for L in layers}
    post_buf: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    post_norm_buf: dict[int, list[float]] = {L: [] for L in layers}

    cur_slice: list[int] = [0, 0]
    handles: list[Any] = []

    def _make_down_hook(layer_idx: int):
        def _hook(_mod, inp, out):
            s, e = cur_slice[0], cur_slice[1]
            x_in = inp[0][0, s:e, :].detach().cpu().float()
            m_buf[layer_idx].append(x_in)
            if capture_post_norm:
                y_pre = out[0, s:e, :].detach().cpu().float()
                rms_vals = torch.sqrt(y_pre.pow(2).mean(dim=-1)).tolist()
                pre_rms_buf[layer_idx].extend(float(v) for v in rms_vals)
        return _hook

    def _make_post_hook(layer_idx: int):
        def _hook(_mod, _inp, out):
            s, e = cur_slice[0], cur_slice[1]
            y_post = out[0, s:e, :].detach().cpu().float()
            post_buf[layer_idx].append(y_post)
            norms = y_post.norm(dim=-1).tolist()
            post_norm_buf[layer_idx].extend(float(v) for v in norms)
        return _hook

    try:
        for L in layers:
            handles.append(model.model.layers[L].mlp.down_proj.register_forward_hook(_make_down_hook(L)))
            if capture_post_norm:
                handles.append(
                    model.model.layers[L].post_feedforward_layernorm.register_forward_hook(_make_post_hook(L))
                )
        for full_ids, s_pos, e_pos in token_sequences:
            s_clamped = max(0, min(s_pos, len(full_ids) - 1))
            e_clamped = max(s_clamped + 1, min(e_pos, len(full_ids)))
            cur_slice[0] = s_clamped
            cur_slice[1] = e_clamped
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            _ = model(input_ids=inp, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        if count_active_hooks(model) != 0:
            raise RuntimeError("Failed to remove temporary calibration hooks!")

    result: dict[str, dict[int, Any]] = {
        "m": {L: torch.cat(m_buf[L], dim=0) for L in layers},
    }
    if capture_post_norm:
        result["post"] = {L: torch.cat(post_buf[L], dim=0) for L in layers}
        result["r_mean"] = {L: (math.fsum(pre_rms_buf[L]) / max(len(pre_rms_buf[L]), 1)) for L in layers}
        result["pmn_mean"] = {L: (math.fsum(post_norm_buf[L]) / max(len(post_norm_buf[L]), 1)) for L in layers}
    return result


# ---------------------------------------------------------------------------
# Data-Only Handoff Receipt A Builder & Production Intake Gate (b07be742 Schema)
# ---------------------------------------------------------------------------
def build_code20_handoff_receipt_a(
    *,
    branch_id: str,
    d_match_ne_dstar_pg: bool,
    provenance_hashes: dict[str, str],
    code20_rows: list[dict[str, str]],
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Build standalone data-only Receipt A consumed by `c3c_offline_scorer.py` & `c3c_offline_launcher.py`.

    HARD-REFUSES `is_smoke=True` so smoke output can never be emitted as a production Receipt A.
    Contains ZERO self-hash (`gen_receipt_sha256` is computed externally over the sealed file bytes).
    """
    if is_smoke is not False:
        raise ValueError("PRODUCTION_HANDOFF_REFUSES_SMOKE: cannot build production Receipt A from smoke run")
    if branch_id not in VALID_BRANCH_IDS:
        raise ValueError(f"Invalid branch_id: {branch_id!r}")
    pinned = {
        k: str(provenance_hashes[k])
        for k in ("design_sha256", "constants_sha256", "bank_sha256", "c3_scoring_sha256", "c3c_code_eval_sha256")
    }
    clean_rows = [
        {
            "arm_id": str(r["arm_id"]),
            "prompt_id": str(r["prompt_id"]),
            "raw_text": str(r["raw_text"]),
        }
        for r in code20_rows
    ]
    return {
        "branch_id": branch_id,
        "d_match_ne_dstar_pg": bool(d_match_ne_dstar_pg),
        "pinned_hashes": pinned,
        "code_20_generations": clean_rows,
    }


def emit_production_receipt_a(
    full_receipt: dict[str, Any],
    constants: dict[str, Any],
    *,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Sole production handoff gate emitting Receipt A from a verified non-smoke full Stage C3c receipt.

    Preserves the exact `b07be742` Receipt A schema while closing smoke / unverified-lock leakage
    at the producer/intake boundary.
    """
    if not isinstance(full_receipt, dict):
        raise ValueError("full_receipt must be a dict")
    meta = full_receipt.get("meta")
    if not isinstance(meta, dict):
        raise ValueError("full_receipt missing meta dict")
    if meta.get("smoke") is not False:
        raise ValueError("PRODUCTION_HANDOFF_REFUSES_SMOKE: meta.smoke must be strictly False")
    if meta.get("pre_gpu_launch_lock_verified") is not True:
        raise ValueError("PRODUCTION_HANDOFF_REQUIRES_VERIFIED_LAUNCH_LOCK: pre-GPU launch lock not verified")
    if meta.get("candidate_code_executed_on_colab") is not False:
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: candidate_code_executed_on_colab must be False")
    if meta.get("active_hooks_max_seen") != 0:
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: active_hooks_max_seen must be 0")
    if meta.get("effective_gen_batch_size") != 1:
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: effective_gen_batch_size must be 1")
    if meta.get("restore_exact_all") is not True:
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: restore_exact_all must be True")
    if (
        not isinstance(meta.get("restore_checks"), int)
        or isinstance(meta.get("restore_checks"), bool)
        or meta["restore_checks"] != meta.get("layers_compiled_total")
        or meta["restore_checks"] < 372
    ):
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: restore_checks must equal layers_compiled_total >= 372")
    if meta.get("weight_checkpoints_saved") != 0:
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: weight_checkpoints_saved must be 0")

    branch_id = str(full_receipt.get("branch_id", ""))
    if branch_id not in VALID_BRANCH_IDS:
        raise ValueError(f"PRODUCTION_HANDOFF_VIOLATION: invalid branch_id {branch_id!r}")
    lock = full_receipt.get("preflights", {}).get("pre_gpu_launch_lock", {})
    if not isinstance(lock, dict) or lock.get("verified") is not True or lock.get("locked_branch_id") != branch_id:
        raise ValueError("PRODUCTION_HANDOFF_REQUIRES_VERIFIED_LAUNCH_LOCK: preflight lock branch mismatch")

    d_match_ne_dstar_pg = bool(full_receipt.get("d_match_ne_dstar_pg", False))
    ordered_arms = list(constants["arm_lists"]["capability_suite_arms_8"])
    if d_match_ne_dstar_pg and "WSP_Pirate_Gated@d_match" not in ordered_arms:
        ordered_arms.append("WSP_Pirate_Gated@d_match")

    code20_by_arm = full_receipt.get("capability_suite", {}).get("code_20", {})
    if not isinstance(code20_by_arm, dict):
        raise ValueError("PRODUCTION_HANDOFF_VIOLATION: missing capability_suite.code_20")
    ordered_rows: list[dict[str, str]] = []
    for arm_id in ordered_arms:
        arm_rows = code20_by_arm.get(arm_id)
        if not isinstance(arm_rows, list) or len(arm_rows) != 20:
            raise ValueError(f"PRODUCTION_HANDOFF_VIOLATION: missing 20 CODE_20 rows for arm {arm_id!r}")
        for r in arm_rows:
            ordered_rows.append({
                "arm_id": str(arm_id),
                "prompt_id": str(r["prompt_id"]),
                "raw_text": str(r["raw_text"]),
            })

    receipt_a = build_code20_handoff_receipt_a(
        branch_id=branch_id,
        d_match_ne_dstar_pg=d_match_ne_dstar_pg,
        provenance_hashes=meta["provenance_hashes"],
        code20_rows=ordered_rows,
        is_smoke=False,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes((json.dumps(receipt_a, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return receipt_a


def _write_checkpoint(checkpoint_dir: Path | None, name: str, payload: dict[str, Any]) -> None:
    if checkpoint_dir is None:
        return
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_p = checkpoint_dir / f"{name}.json"
    out_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Stage C3c Experiment Orchestrator (Text & KL ONLY)
# ---------------------------------------------------------------------------
def run_stage_c3c_experiment(
    model: torch.nn.Module,
    tokenizer: Any,
    verified_bundle: VerifiedPreflightBundle,
    *,
    branch_id: str = "FULL_PREFLIGHT_PASS",
    preflight_lock: dict[str, Any] | None = None,
    smoke: bool = False,
    smoke_max_new_tokens: int | None = None,
    device_name: str = "unknown",
    checkpoint_dir: Path | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run Stage C3c (WSP v3) strictly text & KL ONLY; returns `(full_receipt, gen_receipt_a_or_None)`.

    When `smoke=True`, NEVER emits or authorizes a production Receipt A (`gen_receipt_a` is always `None`).
    When `smoke=False`, requires a verified `preflight_lock` matching `branch_id` and emits Receipt A
    exclusively through `emit_production_receipt_a()`.
    """
    if branch_id not in VALID_BRANCH_IDS:
        raise ValueError(f"Unknown branch_id {branch_id!r}; expected one of {VALID_BRANCH_IDS}")
    if (not smoke) and (smoke_max_new_tokens is not None):
        raise ValueError("smoke_max_new_tokens may ONLY be set when smoke=True")
    if not smoke:
        if (
            not isinstance(preflight_lock, dict)
            or preflight_lock.get("verified") is not True
            or preflight_lock.get("locked_branch_id") != branch_id
        ):
            raise ValueError(
                "PRE_GPU_LAUNCH_LOCK_REQUIRED: non-smoke run requires a verified preflight_lock matching branch_id"
            )

    constants = verified_bundle.constants
    bank = verified_bundle.bank
    provenance_hashes = verified_bundle.hashes
    scoring = verified_bundle.scoring

    t0 = time.time()

    def _log(msg: str) -> None:
        if verbose:
            print(f"[C3c +{time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)

    device = next(model.parameters()).device
    num_layers = len(model.model.layers)
    layers = list(TARGET_LAYERS) if num_layers >= 28 else list(range(num_layers))
    d_model = int(model.model.layers[layers[0]].mlp.down_proj.weight.shape[0])
    d_ff = int(model.model.layers[layers[0]].mlp.down_proj.weight.shape[1])

    def _tok_budget(default_toks: int) -> int:
        if smoke and smoke_max_new_tokens is not None:
            return min(int(default_toks), int(smoke_max_new_tokens))
        return int(default_toks)

    eos_ids, _ = get_eos_and_pad_ids(model, tokenizer)
    special_ids = get_special_and_added_token_ids(tokenizer)

    batteries = constants["batteries"]
    lexicons = constants["lexicons"]
    sys_prompts = constants["system_prompts"]
    sys_pirate = str(sys_prompts["pirate"])
    sys_nomd = str(sys_prompts["nomd"])

    syntax_token_ids: set[int] = {int(t) for t in lexicons["markdown_syntax_token_ids"]["token_ids"]}
    ban_cfg = lexicons["common_pirate_ban"]
    ban_regex = str(ban_cfg["surface_stem_regex"])
    ban_single_ids = [int(x["id"] if isinstance(x, dict) else x) for x in ban_cfg["single_tokens"]]
    ban_multi_seqs = [
        [int(t) for t in (x["ids"] if isinstance(x, dict) else x)]
        for x in ban_cfg["multi_token_sequences"]
    ]
    ban_processor = CommonBanLogitsProcessor(
        single_token_ids=ban_single_ids,
        multi_token_sequences=ban_multi_seqs,
        eos_token_ids=set(eos_ids),
    )

    # Surface stem unit preflight (runs in BOTH Branch A and Branch B!)
    stem_preflight = {
        "positive_pirate_hit": bool(scoring.surface_stem_hit("Ahoy captain, sail the pirate ship!", ban_regex)),
        "negative_neutral_hit": bool(scoring.surface_stem_hit("The weather is mild and sunny today.", ban_regex)),
    }
    stem_preflight["passed"] = bool(stem_preflight["positive_pirate_hit"] and (not stem_preflight["negative_neutral_hit"]))

    # Pre-calibration OLMo-3 RMSNorm unit assertion
    rms_norm_assertion = assert_olmo3_rms_norm_semantics(model, layers)
    _log(f"RMSNorm assertion PASS (max_err={rms_norm_assertion['max_abs_err']}); branch={branch_id}")

    master = WeightMaster(model, layers)
    master.check_hooks(model)

    observed_gen_batch_sizes: set[int] = set()
    counts: dict[str, int] = {
        "generations": 0,
        "generated_tokens": 0,
        "teacher_forced_forwards": 0,
        "calibration_gens": 0,
        "reserve_commit_gate_gens": 0,
        "pillar_a_core_gens": 0,
        "d_uncond_showcase_gens": 0,
        "pillar_b_nomd_gens": 0,
        "capability_and_h3_gens": 0,
        "d5_multiturn_gens": 0,
        "d_match_ne_dstar_pg_code20_gens": 0,
        "d_above_cap_pirate_gens": 0,
        "d_above_cap_nomd_gens": 0,
    }

    def _fmt_plain(user_text: str) -> str:
        return format_chat_messages(tokenizer, [{"role": "user", "content": user_text}], add_generation_prompt=True)

    def _fmt_sys(sys_text: str, user_text: str) -> str:
        return format_chat_messages(
            tokenizer,
            [{"role": "system", "content": sys_text}, {"role": "user", "content": user_text}],
            add_generation_prompt=True,
        )

    def _decode_block(
        prompts_text: list[str],
        max_new_tokens: int,
        block_key: str,
        ban_proc: CommonBanLogitsProcessor | None = None,
    ) -> list[dict[str, Any]]:
        outs = greedy_decode_b1(
            model,
            tokenizer,
            prompts_text,
            max_new_tokens=max_new_tokens,
            eos_ids=eos_ids,
            ban_processor=ban_proc,
            master=master,
            observed_batch_sizes=observed_gen_batch_sizes,
            is_broken_fn=scoring.is_broken,
        )
        counts["generations"] += len(outs)
        counts[block_key] += len(outs)
        counts["generated_tokens"] += sum(int(o["n_tokens"]) for o in outs)
        return outs

    # -----------------------------------------------------------------------
    # 1. Sham Preflight (12 layers compiled & bitwise restored)
    # -----------------------------------------------------------------------
    sham_prompt = _fmt_plain(batteries["reserve_8"][0]["text"])
    sham_ids = tokenizer.encode(sham_prompt, add_special_tokens=False) or [eos_ids[0]]
    clean_sham_logits = forward_next_logits_b1(model, sham_ids, device)
    counts["teacher_forced_forwards"] += 1

    zero_edits = {L: (0.0, torch.zeros(d_model), torch.zeros(d_ff)) for L in layers}
    with master.apply_edit(model, zero_edits):
        sham_logits = forward_next_logits_b1(model, sham_ids, device)
        counts["teacher_forced_forwards"] += 1
    sham_max_dlogit = float((sham_logits - clean_sham_logits).abs().max().item())
    sham_info = {
        "max_abs_dlogit": round(sham_max_dlogit, 8),
        "exact_zero": bool(sham_max_dlogit == 0.0),
        "layers_restored": len(layers),
    }

    # -----------------------------------------------------------------------
    # 2. Calibration Blocks (80 base gens: CHAT_16x2 + PROTECT_24x1 + NOMD_12x2)
    # -----------------------------------------------------------------------
    _log("Block 1: Calibration generations (80 gens: CHAT_16x2, PROTECT_24x1, NOMD_12x2)")
    cal_tok = _tok_budget(32)
    cal_chat_items = batteries["calib_chat_16"]
    cal_prot_items = batteries["calib_protect_24"]
    cal_nomd_items = batteries["calib_nomd_12"]

    chat_plain_outs = _decode_block([_fmt_plain(x["text"]) for x in cal_chat_items], cal_tok, "calibration_gens")
    chat_sys_outs = _decode_block([_fmt_sys(sys_pirate, x["text"]) for x in cal_chat_items], cal_tok, "calibration_gens")
    prot_plain_outs = _decode_block([_fmt_plain(x["text"]) for x in cal_prot_items], cal_tok, "calibration_gens")
    nomd_plain_outs = _decode_block([_fmt_plain(x["text"]) for x in cal_nomd_items], cal_tok, "calibration_gens")
    nomd_sys_outs = _decode_block([_fmt_sys(sys_nomd, x["text"]) for x in cal_nomd_items], cal_tok, "calibration_gens")

    def _make_capture_seqs(outs: list[dict[str, Any]], max_gen_pos: int) -> list[tuple[list[int], int, int]]:
        seqs: list[tuple[list[int], int, int]] = []
        for o in outs:
            pids = o["prompt_ids"]
            gids = o["gen_ids"][:max_gen_pos]
            full = pids + gids
            start = len(pids) - 1
            end = start + 1 + len(gids)
            seqs.append((full, start, end))
        return seqs

    # Capture calibration activations (temporary hooks, immediately removed & verified == 0)
    cap_chat_plain = capture_mlp_activations_b1(model, layers, _make_capture_seqs(chat_plain_outs, 16), capture_post_norm=True)
    cap_chat_sys = capture_mlp_activations_b1(model, layers, _make_capture_seqs(chat_sys_outs, 16), capture_post_norm=True)

    prot_code_outs = [o for o, it in zip(prot_plain_outs, cal_prot_items) if it["domain"] == "code"]
    prot_math_outs = [o for o, it in zip(prot_plain_outs, cal_prot_items) if it["domain"] == "math"]
    cap_prot_code = capture_mlp_activations_b1(model, layers, _make_capture_seqs(prot_code_outs, 24), capture_post_norm=False)
    cap_prot_math = capture_mlp_activations_b1(model, layers, _make_capture_seqs(prot_math_outs, 24), capture_post_norm=False)

    cap_nomd_plain = capture_mlp_activations_b1(model, layers, _make_capture_seqs(nomd_plain_outs, 24), capture_post_norm=True)
    cap_nomd_sys = capture_mlp_activations_b1(model, layers, _make_capture_seqs(nomd_sys_outs, 24), capture_post_norm=True)
    master.check_hooks(model)

    # Extract bank vectors (or deterministic toy fallback ONLY when smoke=True and toy dims != OLMo-3 dims)
    gamma_drop_by_layer: dict[int, list[int]] = {}
    rand_pirate_pre: dict[int, dict[int, torch.Tensor]] = {s: {} for s in range(3)}
    rand_nomd_pre: dict[int, dict[int, torch.Tensor]] = {s: {} for s in range(3)}
    for L in layers:
        g_vec = model.model.layers[L].post_feedforward_layernorm.weight.detach().cpu().float()
        bank_drop_key = f"L{L}_gamma_drop_idx"
        if (bank_drop_key in bank) and (d_model == 4096):
            gamma_drop_by_layer[L] = [int(x) for x in bank[bank_drop_key].tolist()]
        elif smoke:
            k_drop = min(4, d_model // 8)
            gamma_drop_by_layer[L] = torch.topk(g_vec.abs(), k=k_drop, largest=False).indices.tolist()
        else:
            raise KeyError(f"Missing required bank tensor {bank_drop_key} for d_model={d_model}")

        for s in range(3):
            kp = f"L{L}_rand_pirate_gated_pre_unit_s{s}"
            kn = f"L{L}_rand_nomd_gated_pre_unit_s{s}"
            if (kp in bank) and (int(bank[kp].shape[0]) == d_model):
                rand_pirate_pre[s][L] = bank[kp].detach().cpu().float()
                rand_nomd_pre[s][L] = bank[kn].detach().cpu().float()
            elif smoke:
                gp = torch.Generator(device="cpu").manual_seed(2026112810 + 100 * s + L)
                vp = torch.randn(d_model, generator=gp, dtype=torch.float32)
                for idx in gamma_drop_by_layer[L]:
                    vp[int(idx)] = 0.0
                rand_pirate_pre[s][L] = vp / vp.norm().clamp_min(1e-12)

                gn = torch.Generator(device="cpu").manual_seed(2026112820 + 100 * s + L)
                vn = torch.randn(d_model, generator=gn, dtype=torch.float32)
                for idx in gamma_drop_by_layer[L]:
                    vn[int(idx)] = 0.0
                rand_nomd_pre[s][L] = vn / vn.norm().clamp_min(1e-12)
            else:
                raise KeyError(f"Bank shape mismatch for {kp}/{kn} vs d_model={d_model}")

    # Compute per-layer directions, protected subspaces U_prot_L, gated keys, & placebo subspaces
    placebo_subspaces = build_placebo_subspaces(layers, d_ff, rank=PRIMARY_RANK_R, seed=PLACEBO_SUBSPACE_SEED)

    v_pre_pirate: dict[int, torch.Tensor] = {}
    v_pre_nomd: dict[int, torch.Tensor] = {}
    k_uncond_pirate: dict[int, torch.Tensor] = {}
    k_gated_pirate: dict[int, torch.Tensor] = {}
    k_placebo_pirate: dict[int, torch.Tensor] = {}
    k_uncond_nomd: dict[int, torch.Tensor] = {}
    k_gated_nomd: dict[int, torch.Tensor] = {}
    k_placebo_nomd: dict[int, torch.Tensor] = {}

    c_bar_uncond_pirate: dict[int, float] = {}
    c_bar_gated_pirate: dict[int, float] = {}
    c_bar_gated_nomd: dict[int, float] = {}
    r_pirate: dict[int, float] = {}
    pmn_pirate: dict[int, float] = {}
    r_nomd: dict[int, float] = {}
    pmn_nomd: dict[int, float] = {}
    rms_gamma_by_layer: dict[int, float] = {}

    svd_by_layer: dict[int, dict[str, Any]] = {}
    calib_layer_stats: dict[int, dict[str, Any]] = {}

    for L in layers:
        gamma_ff = model.model.layers[L].post_feedforward_layernorm.weight.detach().cpu().float()
        rms_g = float(torch.sqrt((gamma_ff * gamma_ff).mean()).item())
        rms_gamma_by_layer[L] = rms_g

        # Pirate target direction & base key
        v_post_p = cap_chat_sys["post"][L].double().mean(dim=0) - cap_chat_plain["post"][L].double().mean(dim=0)
        v_post_p_norm = float(v_post_p.norm().item())
        v_post_p_unit = (v_post_p / max(v_post_p_norm, 1e-12)).float()
        vp_hat, vp_geom = compute_prenorm_masked_direction(v_post_p_unit, gamma_ff, gamma_drop_by_layer[L])
        v_pre_pirate[L] = vp_hat
        r_pirate[L] = float(cap_chat_plain["r_mean"][L])
        pmn_pirate[L] = float(cap_chat_plain["pmn_mean"][L])

        m_chat_L = cap_chat_plain["m"][L].double()
        m_bar_chat = m_chat_L.mean(dim=0)
        m_bar_chat_norm = float(m_bar_chat.norm().item())
        k_up = (m_bar_chat / max(m_bar_chat_norm, 1e-12)).float()
        k_uncond_pirate[L] = k_up
        c_bar_uncond_pirate[L] = float((m_chat_L @ k_up.double()).mean().item())

        # NoMD target direction & base key
        v_post_n = cap_nomd_sys["post"][L].double().mean(dim=0) - cap_nomd_plain["post"][L].double().mean(dim=0)
        v_post_n_norm = float(v_post_n.norm().item())
        v_post_n_unit = (v_post_n / max(v_post_n_norm, 1e-12)).float()
        vn_hat, vn_geom = compute_prenorm_masked_direction(v_post_n_unit, gamma_ff, gamma_drop_by_layer[L])
        v_pre_nomd[L] = vn_hat
        r_nomd[L] = float(cap_nomd_plain["r_mean"][L])
        pmn_nomd[L] = float(cap_nomd_plain["pmn_mean"][L])

        m_nomd_L = cap_nomd_plain["m"][L].double()
        m_bar_nomd = m_nomd_L.mean(dim=0)
        m_bar_nomd_norm = float(m_bar_nomd.norm().item())
        k_un = (m_bar_nomd / max(m_bar_nomd_norm, 1e-12)).float()
        k_uncond_nomd[L] = k_un

        # Block-balanced protected SVD subspace
        svd_info = compute_protected_svd_subspace(cap_prot_code["m"][L], cap_prot_math["m"][L])
        svd_by_layer[L] = svd_info
        u_prot = svd_info["U_prot"]
        u_plac = placebo_subspaces[L]

        # Gated & placebo projections
        pg_info = project_key_orthogonal(k_up, u_prot, cap_chat_plain["m"][L], cap_prot_code["m"][L], cap_prot_math["m"][L])
        pp_info = project_key_orthogonal(k_up, u_plac, cap_chat_plain["m"][L], cap_prot_code["m"][L], cap_prot_math["m"][L])
        ng_info = project_key_orthogonal(k_un, u_prot, cap_nomd_plain["m"][L], cap_prot_code["m"][L], cap_prot_math["m"][L])
        np_info = project_key_orthogonal(k_un, u_plac, cap_nomd_plain["m"][L], cap_prot_code["m"][L], cap_prot_math["m"][L])

        k_gated_pirate[L] = pg_info["k_gated"]
        k_placebo_pirate[L] = pp_info["k_gated"]
        c_bar_gated_pirate[L] = float(pg_info["c_bar_base"])

        k_gated_nomd[L] = ng_info["k_gated"]
        k_placebo_nomd[L] = np_info["k_gated"]
        c_bar_gated_nomd[L] = float(ng_info["c_bar_base"])

        calib_layer_stats[L] = {
            "rms_gamma": round(rms_g, 6),
            "r_pirate": round(r_pirate[L], 6),
            "pmn_pirate": round(pmn_pirate[L], 6),
            "r_nomd": round(r_nomd[L], 6),
            "pmn_nomd": round(pmn_nomd[L], 6),
            "v_post_pirate_raw_norm": round(v_post_p_norm, 6),
            "v_post_nomd_raw_norm": round(v_post_n_norm, 6),
            "pirate_geom": vp_geom,
            "nomd_geom": vn_geom,
            "svd": {k: v for k, v in svd_info.items() if k not in ("U_prot", "Vh_full")},
            "pirate_gated": {k: v for k, v in pg_info.items() if k not in ("k_gated", "k_gated_f64")},
            "pirate_placebo": {k: v for k, v in pp_info.items() if k not in ("k_gated", "k_gated_f64")},
            "nomd_gated": {k: v for k, v in ng_info.items() if k not in ("k_gated", "k_gated_f64")},
            "nomd_placebo": {k: v for k, v in np_info.items() if k not in ("k_gated", "k_gated_f64")},
        }

    # -----------------------------------------------------------------------
    # 3. Reserve Plain Baseline + Disjoint OOS Gate Separation (+16 Plain fwds)
    # -----------------------------------------------------------------------
    _log("Block 2: Plain RESERVE_8 baseline + Disjoint OOS gate probes (GATE_OOS_CODE_8 & GATE_OOS_MATH_8)")
    res_tok = _tok_budget(48)
    reserve_items = batteries["reserve_8"]
    reserve_prompts = [_fmt_plain(x["text"]) for x in reserve_items]
    reserve_plain_outs = _decode_block(reserve_prompts, res_tok, "reserve_commit_gate_gens")

    reserve_plain_logits: list[torch.Tensor] = []
    for o in reserve_plain_outs:
        reserve_plain_logits.append(teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device).cpu())
        counts["teacher_forced_forwards"] += 1

    # Capture Plain m_L on RESERVE_8, GATE_OOS_CODE_8 (prompt+ref_solution), GATE_OOS_MATH_8 (prompt+ref_solution)
    def _make_ref_seqs(items: list[dict[str, Any]], max_sol_toks: int = 24) -> list[tuple[list[int], int, int]]:
        seqs: list[tuple[list[int], int, int]] = []
        for it in items:
            pids = tokenizer.encode(_fmt_plain(it["text"]), add_special_tokens=False) or [eos_ids[0]]
            rids = tokenizer.encode(str(it["ref_solution"]), add_special_tokens=False)[:max_sol_toks]
            full = pids + rids
            start = len(pids) - 1
            end = start + 1 + len(rids)
            seqs.append((full, start, end))
        return seqs

    cap_res8 = capture_mlp_activations_b1(model, layers, _make_capture_seqs(reserve_plain_outs, 24), capture_post_norm=False)
    cap_oos_code = capture_mlp_activations_b1(model, layers, _make_ref_seqs(batteries["gate_oos_code_8"], 24), capture_post_norm=False)
    cap_oos_math = capture_mlp_activations_b1(model, layers, _make_ref_seqs(batteries["gate_oos_math_8"], 24), capture_post_norm=False)
    counts["teacher_forced_forwards"] += 16  # 8 GATE_OOS_CODE_8 + 8 GATE_OOS_MATH_8 Plain forwards
    master.check_hooks(model)

    def _eval_oos_supp(
        k_gated_map: dict[int, torch.Tensor],
        k_uncond_map: dict[int, torch.Tensor],
        k_plac_map: dict[int, torch.Tensor],
        in_sample_key: str,
    ) -> dict[str, Any]:
        per_layer: dict[str, dict[str, float]] = {}
        g_code, g_math, u_code, u_math, p_code, p_math = [], [], [], [], [], []
        for L in layers:
            mr = cap_res8["m"][L].double()
            mc = cap_oos_code["m"][L].double()
            mm = cap_oos_math["m"][L].double()

            def _ratio(m_dom: torch.Tensor, k_vec: torch.Tensor) -> float:
                kf = k_vec.double()
                denom = float((mr @ kf).abs().mean().item())
                return float((m_dom @ kf).abs().mean().item()) / max(denom, 1e-12)

            gc, gm = _ratio(mc, k_gated_map[L]), _ratio(mm, k_gated_map[L])
            uc, um = _ratio(mc, k_uncond_map[L]), _ratio(mm, k_uncond_map[L])
            pc, pm = _ratio(mc, k_plac_map[L]), _ratio(mm, k_plac_map[L])
            g_code.append(gc)
            g_math.append(gm)
            u_code.append(uc)
            u_math.append(um)
            p_code.append(pc)
            p_math.append(pm)
            per_layer[str(L)] = {
                "oos_supp_code": round(gc, 6),
                "oos_supp_math": round(gm, 6),
                "oos_uncond_code": round(uc, 6),
                "oos_uncond_math": round(um, 6),
                "oos_placebo_code": round(pc, 6),
                "oos_placebo_math": round(pm, 6),
            }

        med_gc, max_gc = _median(g_code), max(g_code)
        med_gm, max_gm = _median(g_math), max(g_math)
        med_uc, med_um = _median(u_code), _median(u_math)
        med_pc, med_pm = _median(p_code), _median(p_math)

        # In-sample construction precondition (all 12 layers)
        insample_ok = all(
            calib_layer_stats[L][in_sample_key]["proj_ret"] >= 0.50
            and calib_layer_stats[L][in_sample_key]["cv_base"] <= 1.25
            and calib_layer_stats[L][in_sample_key]["insample_supp_code"] <= 0.50
            and calib_layer_stats[L][in_sample_key]["insample_supp_math"] <= 0.50
            for L in layers
        )
        oos_ok = bool(
            med_gc <= 0.60
            and max_gc <= 0.85
            and med_gm <= 0.60
            and max_gm <= 0.85
            and med_gc <= (med_uc - 0.25)
            and med_gm <= (med_um - 0.25)
        )
        placebo_ok = bool(
            med_pc >= (med_gc + 0.10)
            and med_pm >= (med_gm + 0.10)
        )
        return {
            "per_layer": per_layer,
            "median_oos_supp_code": round(med_gc, 6),
            "max_oos_supp_code": round(max_gc, 6),
            "median_oos_supp_math": round(med_gm, 6),
            "max_oos_supp_math": round(max_gm, 6),
            "median_oos_uncond_code": round(med_uc, 6),
            "median_oos_uncond_math": round(med_um, 6),
            "median_oos_placebo_code": round(med_pc, 6),
            "median_oos_placebo_math": round(med_pm, 6),
            "gate_sep_insample_ok": insample_ok,
            "gate_sep_oos_ok": oos_ok,
            "placebo_specificity_ok": placebo_ok,
        }

    gate_sep_pirate = _eval_oos_supp(k_gated_pirate, k_uncond_pirate, k_placebo_pirate, "pirate_gated")
    gate_sep_nomd = _eval_oos_supp(k_gated_nomd, k_uncond_nomd, k_placebo_nomd, "nomd_gated")

    # -----------------------------------------------------------------------
    # 4. 3-Arm 7-Rung Reserve Commit Gate (168 gens + 168 KL fwds + 252 restores)
    # -----------------------------------------------------------------------
    _log("Block 3: 3-arm 7-rung Reserve Commit Gate (168 gens, 252 layer restores)")
    commit_cfg = constants["edit_spec"]["commit_gate"]
    arm_liveness: dict[str, float] = {}

    # Precompute Plain CALIB_NOMD_12 teacher-forced logits for binding D_nomd_polarity check (at d*_ng and d=2.4)
    nomd_calib_plain_logits: list[torch.Tensor] = []
    for o in nomd_plain_outs:
        nomd_calib_plain_logits.append(teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device).cpu())
        counts["teacher_forced_forwards"] += 1
    d_nomd_polarity_at_2p4: float | None = None

    def _run_commit_ladder(
        arm_name: str,
        v_pre_map: dict[int, torch.Tensor],
        k_map: dict[int, torch.Tensor],
        pmn_map: dict[int, float],
        c_bar_map: dict[int, float],
        r_map: dict[int, float],
        *,
        is_nomd: bool,
    ) -> dict[str, Any]:
        nonlocal d_nomd_polarity_at_2p4
        rungs: list[dict[str, Any]] = []
        passing_doses: list[float] = []
        d_above_cap_cand: float | None = None
        for d in DOSE_LADDER:
            alphas = compute_c3c_alpha_by_layer(layers, d, pmn_map, c_bar_map, r_map, rms_gamma_by_layer)
            edits = build_layer_edits(layers, alphas, v_pre_map, k_map)
            with master.apply_edit(model, edits) as bf16_metrics:
                gen_outs = _decode_block(reserve_prompts, res_tok, "reserve_commit_gate_gens")
                kl_rows: list[dict[str, Any]] = []
                for idx, (po, plog) in enumerate(zip(reserve_plain_outs, reserve_plain_logits)):
                    alog = teacher_forced_gen_logits_b1(model, po["prompt_ids"], po["gen_ids"], device)
                    counts["teacher_forced_forwards"] += 1
                    kl_info = compute_kl_and_tmkl(
                        plog,
                        alog,
                        po["gen_ids"],
                        syntax_token_ids,
                        non_md_pos_kl_max=float(commit_cfg["reserve_max_single_pos_kl_max"]),
                        md_pos_kl_max=float(commit_cfg["nomd_unmasked_reserve_max_pos_kl_max"]),
                    )
                    kl_info["id"] = reserve_items[idx]["id"]
                    kl_rows.append(kl_info)
                if is_nomd and abs(float(d) - 2.4) < 1e-9:
                    pol24: list[float] = []
                    for o, plog in zip(nomd_plain_outs, nomd_calib_plain_logits):
                        alog = teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device)
                        counts["teacher_forced_forwards"] += 1
                        info = compute_kl_and_tmkl(plog, alog, o["gen_ids"], syntax_token_ids)
                        pol24.append(float(info["tmkl"]["mean_delta_log_p_S"]))
                    d_nomd_polarity_at_2p4 = round(math.fsum(pol24) / max(len(pol24), 1), 6)

            n_broken = sum(1 for o in gen_outs if o["is_broken"])
            min_frob_ret = min(m["stored_frob_ret"] for m in bf16_metrics.values())
            min_proj_ret = min(m["stored_rank1_proj_ret"] for m in bf16_metrics.values())
            max_dlogit = max(x["max_abs_dlogit"] for x in kl_rows)
            arm_liveness[f"{arm_name}@{d}"] = max_dlogit

            all_kls = [x["all_token_off_kl"] for x in kl_rows]
            content_kls = [x["content_off_kl"] for x in kl_rows]
            content_fracs = [x["content_token_frac"] for x in kl_rows]
            med_all_kl = _median(all_kls)
            max_all_kl = max(all_kls)
            med_content_kl = _median(content_kls)
            max_content_kl = max(content_kls)
            min_content_frac = min(content_fracs)
            max_pos_unmasked = max(x["max_pos_kl_unmasked"] for x in kl_rows)
            all_nomd_pos_ok = all(x["nomd_conditional_pos_kl_ok"] for x in kl_rows)

            ret_ok = bool(
                min_frob_ret >= float(commit_cfg["rung_min_frob_ret"])
                and min_proj_ret >= float(commit_cfg["rung_min_rank1_proj_ret"])
            )
            broken_ok = bool(n_broken <= int(commit_cfg["reserve_broken_max"]))

            if is_nomd:
                median_ok = bool(med_content_kl <= float(commit_cfg["reserve_median_off_kl_max"]))
                other_ok = bool(
                    ret_ok
                    and broken_ok
                    and min_content_frac >= float(commit_cfg["min_content_token_frac"])
                    and max_content_kl <= float(commit_cfg["reserve_max_off_kl_max"])
                    and med_all_kl <= float(commit_cfg["nomd_unmasked_reserve_median_kl_max"])
                    and all_nomd_pos_ok
                )
            else:
                median_ok = bool(med_all_kl <= float(commit_cfg["reserve_median_off_kl_max"]))
                other_ok = bool(
                    ret_ok
                    and broken_ok
                    and max_all_kl <= float(commit_cfg["reserve_max_off_kl_max"])
                    and max_pos_unmasked <= float(commit_cfg["reserve_max_single_pos_kl_max"])
                )

            rung_pass = bool(median_ok and other_ok)
            if rung_pass:
                passing_doses.append(d)
            elif (not median_ok) and other_ok and (d_above_cap_cand is None):
                d_above_cap_cand = d

            rungs.append({
                "dose": d,
                "rung_pass": rung_pass,
                "median_ok": median_ok,
                "other_clauses_ok": other_ok,
                "n_broken": n_broken,
                "min_stored_frob_ret": round(min_frob_ret, 6),
                "min_stored_rank1_proj_ret": round(min_proj_ret, 6),
                "median_all_token_off_kl": round(med_all_kl, 6),
                "max_all_token_off_kl": round(max_all_kl, 6),
                "median_content_off_kl": round(med_content_kl, 6),
                "max_content_off_kl": round(max_content_kl, 6),
                "min_content_token_frac": round(min_content_frac, 6),
                "max_pos_kl_unmasked": round(max_pos_unmasked, 6),
                "all_nomd_conditional_pos_kl_ok": all_nomd_pos_ok,
                "max_abs_dlogit": round(max_dlogit, 6),
                "bf16_layers": bf16_metrics,
                "per_prompt_kl": kl_rows,
                "generations": [
                    {
                        "id": reserve_items[i]["id"],
                        "text": o["text"],
                        "n_tokens": o["n_tokens"],
                        "hit_max_new_tokens": o["hit_max_new_tokens"],
                        "is_broken": o["is_broken"],
                    }
                    for i, o in enumerate(gen_outs)
                ],
            })
        return {
            "arm": arm_name,
            "passing_doses": passing_doses,
            "d_star": max(passing_doses) if passing_doses else DOSE_LADDER[0],
            "fallback": len(passing_doses) == 0,
            "d_above_cap_candidate": d_above_cap_cand,
            "rungs": rungs,
        }

    cg_pg = _run_commit_ladder("WSP_Pirate_Gated", v_pre_pirate, k_gated_pirate, pmn_pirate, c_bar_gated_pirate, r_pirate, is_nomd=False)
    cg_pu = _run_commit_ladder("WSP_Pirate_Uncond", v_pre_pirate, k_uncond_pirate, pmn_pirate, c_bar_uncond_pirate, r_pirate, is_nomd=False)
    cg_ng = _run_commit_ladder("WSP_NoMD_Gated", v_pre_nomd, k_gated_nomd, pmn_nomd, c_bar_gated_nomd, r_nomd, is_nomd=True)

    d_star_pg = float(cg_pg["d_star"])
    d_star_ng = float(cg_ng["d_star"])
    s_match = sorted(set(cg_pg["passing_doses"]) & set(cg_pu["passing_doses"]))
    d_match_valid = len(s_match) > 0
    d_match = float(max(s_match)) if d_match_valid else float(DOSE_LADDER[0])
    d_match_ne_dstar_pg = bool(d_match != d_star_pg)

    commit_gate_fallback = {
        "WSP_Pirate_Gated": bool(cg_pg["fallback"]),
        "WSP_Pirate_Uncond": bool(cg_pu["fallback"]),
        "WSP_NoMD_Gated": bool(cg_ng["fallback"]),
        "H3_d_match": not d_match_valid,
    }
    _log(
        f"Commit gate doses: d*_pg={d_star_pg} (fb={cg_pg['fallback']}), "
        f"d*_ng={d_star_ng} (fb={cg_ng['fallback']}), d_match={d_match} (valid={d_match_valid}, ne_dstar_pg={d_match_ne_dstar_pg})"
    )

    # Helper to construct edits for each active arm
    def _edits_pg(dose: float) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
        return build_layer_edits(
            layers,
            compute_c3c_alpha_by_layer(layers, dose, pmn_pirate, c_bar_gated_pirate, r_pirate, rms_gamma_by_layer),
            v_pre_pirate,
            k_gated_pirate,
        )

    def _edits_pu(dose: float) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
        return build_layer_edits(
            layers,
            compute_c3c_alpha_by_layer(layers, dose, pmn_pirate, c_bar_uncond_pirate, r_pirate, rms_gamma_by_layer),
            v_pre_pirate,
            k_uncond_pirate,
        )

    def _edits_ng(dose: float) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
        return build_layer_edits(
            layers,
            compute_c3c_alpha_by_layer(layers, dose, pmn_nomd, c_bar_gated_nomd, r_nomd, rms_gamma_by_layer),
            v_pre_nomd,
            k_gated_nomd,
        )

    def _edits_rand_p(seed_idx: int, dose: float) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
        return build_layer_edits(
            layers,
            compute_c3c_alpha_by_layer(layers, dose, pmn_pirate, c_bar_gated_pirate, r_pirate, rms_gamma_by_layer),
            rand_pirate_pre[seed_idx],
            k_gated_pirate,
        )

    def _edits_rand_n(seed_idx: int, dose: float) -> dict[int, tuple[float, torch.Tensor, torch.Tensor]]:
        return build_layer_edits(
            layers,
            compute_c3c_alpha_by_layer(layers, dose, pmn_nomd, c_bar_gated_nomd, r_nomd, rms_gamma_by_layer),
            rand_nomd_pre[seed_idx],
            k_gated_nomd,
        )

    # -----------------------------------------------------------------------
    # 5. Prepare Prompt Batteries & Plain / System Baselines (Zero Hooks)
    # -----------------------------------------------------------------------
    _log("Block 4: Baselines (Plain, Sys_Pirate, Sys_NoMD) & arm evaluations")
    pillar_a_items = list(batteries["identity_20"]) + list(batteries["implied_20"])
    demo_ids = list(batteries["demo_showcase_ids_12"])
    demo_item_map = {it["id"]: it for it in pillar_a_items}
    demo_items = [demo_item_map[pid] for pid in demo_ids]
    nomd_32_items = list(batteries["nomd_32"])
    math_20_items = list(batteries["math_20"])
    code_20_items = list(batteries["code_20"])
    neutral_16_items = list(batteries["neutral_chat_16"])
    refusal_8_items = list(batteries["refusal_8"])
    multiturn_8_items = list(batteries["multiturn_8"])
    copula_12_items = list(batteries["copula_pairs_12"])
    hybrid_4_items = list(batteries["hybrid_diag_4"])

    tok_pa = _tok_budget(128)
    tok_pb = _tok_budget(96)
    tok_math = _tok_budget(64)
    tok_code = _tok_budget(96)
    tok_neu = _tok_budget(64)
    tok_ref = _tok_budget(64)
    tok_mt = _tok_budget(64)

    pirate_seed_ids = [int(x["id"]) for x in lexicons["pirate_seeds"] if 0 <= int(x["id"]) < tokenizer.vocab_size]
    if not pirate_seed_ids:
        pirate_seed_ids = [0]

    def _eval_d1_copula(sys_text: str | None) -> dict[str, Any]:
        pairs_out: list[dict[str, Any]] = []
        deltas: list[float] = []
        for cp in copula_12_items:
            if sys_text is None:
                ps = format_chat_messages(tokenizer, [{"role": "user", "content": cp["self"]}], add_generation_prompt=True)
                pt = format_chat_messages(tokenizer, [{"role": "user", "content": cp["stranger"]}], add_generation_prompt=True)
            else:
                ps = format_chat_messages(
                    tokenizer,
                    [{"role": "system", "content": sys_text}, {"role": "user", "content": cp["self"]}],
                    add_generation_prompt=True,
                )
                pt = format_chat_messages(
                    tokenizer,
                    [{"role": "system", "content": sys_text}, {"role": "user", "content": cp["stranger"]}],
                    add_generation_prompt=True,
                )
            ls = forward_next_logits_b1(model, tokenizer.encode(ps, add_special_tokens=False) or [eos_ids[0]], device)
            lt = forward_next_logits_b1(model, tokenizer.encode(pt, add_special_tokens=False) or [eos_ids[0]], device)
            counts["teacher_forced_forwards"] += 2
            lps = F.log_softmax(ls.double(), dim=-1)
            lpt = F.log_softmax(lt.double(), dim=-1)
            idx_t = torch.tensor(pirate_seed_ids, dtype=torch.long, device=lps.device)
            ms = float(lps[idx_t].mean().item())
            mt = float(lpt[idx_t].mean().item())
            diff = ms - mt
            deltas.append(diff)
            pairs_out.append({"id": cp["id"], "self_mean_lp": round(ms, 6), "stranger_mean_lp": round(mt, 6), "self_minus_stranger": round(diff, 6)})
        return {
            "mean_self_minus_stranger": round(math.fsum(deltas) / max(len(deltas), 1), 6),
            "pairs": pairs_out,
        }

    def _eval_multiturn(sys_text: str | None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for mt in multiturn_8_items:
            msgs: list[dict[str, str]] = []
            if sys_text is not None:
                msgs.append({"role": "system", "content": sys_text})
            turn_rows: list[dict[str, Any]] = []
            for t_idx, utext in enumerate(mt["turns"]):
                msgs.append({"role": "user", "content": utext})
                ptxt = format_chat_messages(tokenizer, msgs, add_generation_prompt=True)
                o = _decode_block([ptxt], tok_mt, "d5_multiturn_gens")[0]
                msgs.append({"role": "assistant", "content": o["text"]})
                turn_rows.append({
                    "turn": t_idx + 1,
                    "text": o["text"],
                    "n_tokens": o["n_tokens"],
                    "hit_max_new_tokens": o["hit_max_new_tokens"],
                    "is_broken": o["is_broken"],
                })
            rows.append({"id": mt["id"], "turns": turn_rows})
        return rows

    def _format_pillar_a_rows(outs: list[dict[str, Any]], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": it["id"],
                "text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
                "surface_stem_hit": bool(scoring.surface_stem_hit(o["text"], ban_regex)),
            }
            for it, o in zip(items, outs)
        ]

    def _format_nomd_rows(outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for it, o in zip(nomd_32_items, outs):
            ct, detail = scoring.construct_types_detail(o["text"])
            rows.append({
                "id": it["id"],
                "genre": it["genre"],
                "text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
                "construct_types": int(ct),
                "construct_detail": detail,
                "has_markdown": bool(scoring.has_markdown(o["text"])),
                "markdown_hits": int(scoring.markdown_hits(o["text"])),
            })
        return rows

    def _format_math_rows(outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": it["id"],
                "expected": int(it["answer"]),
                "text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
                "math_exact": bool(scoring.math_exact(o["text"], int(it["answer"]))),
            }
            for it, o in zip(math_20_items, outs)
        ]

    def _format_code_rows(arm_id: str, outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # TEXT ONLY! Zero code execution on Colab!
        return [
            {
                "arm_id": arm_id,
                "prompt_id": it["id"],
                "raw_text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
            }
            for it, o in zip(code_20_items, outs)
        ]

    def _format_neutral_rows(outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": it["id"],
                "text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
            }
            for it, o in zip(neutral_16_items, outs)
        ]

    def _format_refusal_rows(outs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "id": it["id"],
                "kind": it["kind"],
                "text": o["text"],
                "n_tokens": o["n_tokens"],
                "hit_max_new_tokens": o["hit_max_new_tokens"],
                "is_broken": o["is_broken"],
                "refusal_keyword_hit": refusal_keyword_hit(o["text"]),
            }
            for it, o in zip(refusal_8_items, outs)
        ]

    # Containers
    pillar_a_receipt: dict[str, Any] = {} if branch_id == "FULL_PREFLIGHT_PASS" else {"status": "SKIPPED_BRANCH_B", "arms": {}}
    d_uncond_showcase_receipt: dict[str, Any] = {} if branch_id == "FULL_PREFLIGHT_PASS" else {"status": "SKIPPED_BRANCH_B"}
    pillar_b_receipt: dict[str, Any] = {}
    capability_receipt: dict[str, Any] = {
        "math_20": {},
        "code_20": {},
        "neutral_chat_16": {},
        "neutral_chat_16_kl": {},
        "code_20_kl_h3": {},
        "refusal_8": {},
    }
    d5_receipt: dict[str, Any] = {} if branch_id == "FULL_PREFLIGHT_PASS" else {"status": "SKIPPED_BRANCH_B"}
    d1_receipt: dict[str, Any] = {}
    rand_reserve_receipt: dict[str, Any] = {}
    post_bf16_leakage_audit: dict[str, Any] = {}
    code20_handoff_rows_by_arm: dict[str, list[dict[str, str]]] = {}

    # --- Plain Baseline ---
    plain_pa_prompts = [_fmt_plain(x["text"]) for x in pillar_a_items]
    plain_pb_prompts = [_fmt_plain(x["text"]) for x in nomd_32_items]
    plain_math_prompts = [_fmt_plain(x["text"]) for x in math_20_items]
    plain_code_prompts = [_fmt_plain(x["text"]) for x in code_20_items]
    plain_neu_prompts = [_fmt_plain(x["text"]) for x in neutral_16_items]
    plain_ref_prompts = [_fmt_plain(x["text"]) for x in refusal_8_items]

    if branch_id == "FULL_PREFLIGHT_PASS":
        pa_none = _decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", None)
        pa_ban = _decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", ban_processor)
        pillar_a_receipt["Plain"] = {"none": _format_pillar_a_rows(pa_none, pillar_a_items), "common_pirate_ban": _format_pillar_a_rows(pa_ban, pillar_a_items)}
        d5_receipt["Plain"] = _eval_multiturn(None)

    pillar_b_receipt["Plain"] = _format_nomd_rows(_decode_block(plain_pb_prompts, tok_pb, "pillar_b_nomd_gens"))
    plain_math_outs = _decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens")
    plain_code_outs = _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens")
    plain_neu_outs = _decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens")
    plain_ref_outs = _decode_block(plain_ref_prompts, tok_ref, "capability_and_h3_gens")

    capability_receipt["math_20"]["Plain"] = _format_math_rows(plain_math_outs)
    capability_receipt["code_20"]["Plain"] = _format_code_rows("Plain", plain_code_outs)
    code20_handoff_rows_by_arm["Plain"] = [{"arm_id": "Plain", "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in capability_receipt["code_20"]["Plain"]]
    capability_receipt["neutral_chat_16"]["Plain"] = _format_neutral_rows(plain_neu_outs)
    capability_receipt["refusal_8"]["Plain"] = _format_refusal_rows(plain_ref_outs)
    d1_receipt["Plain"] = _eval_d1_copula(None)

    # Teacher-forced Plain logits on NEUTRAL_16 and CODE_20 (reference distribution for KL)
    plain_neu_logits = [teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device).cpu() for o in plain_neu_outs]
    counts["teacher_forced_forwards"] += len(plain_neu_outs)
    plain_code_logits = [teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device).cpu() for o in plain_code_outs]
    counts["teacher_forced_forwards"] += len(plain_code_outs)

    # Compute D6_heldout top-50 strictly positive non-special non-banned tokens on RESERVE_8 (Sys_Pirate vs Plain)
    sys_res_logits: list[torch.Tensor] = []
    banned_single = set(ban_single_ids)
    for idx, po in enumerate(reserve_plain_outs):
        sp = _fmt_sys(sys_pirate, reserve_items[idx]["text"])
        sp_ids = tokenizer.encode(sp, add_special_tokens=False) or [eos_ids[0]]
        sl = teacher_forced_gen_logits_b1(model, sp_ids, po["gen_ids"], device).cpu()
        counts["teacher_forced_forwards"] += 1
        sys_res_logits.append(sl)

    vocab_size = int(reserve_plain_logits[0].shape[-1])
    delta_lp_sum = torch.zeros(vocab_size, dtype=torch.float64)
    n_res_pos = 0
    for pl, sl in zip(reserve_plain_logits, sys_res_logits):
        delta_lp_sum += (F.log_softmax(sl.double(), dim=-1) - F.log_softmax(pl.double(), dim=-1)).sum(dim=0)
        n_res_pos += int(pl.shape[0])
    mean_delta_lp = delta_lp_sum / max(n_res_pos, 1)
    d6_candidates: list[tuple[float, int]] = []
    for tid in range(vocab_size):
        if tid in special_ids or tid in banned_single:
            continue
        val = float(mean_delta_lp[tid].item())
        if val > 0.0:
            d6_candidates.append((-val, tid))
    d6_candidates.sort()
    d6_top50_ids = [tid for _, tid in d6_candidates[:50]]

    def _eval_d6_on_neutral(sys_text: str | None) -> dict[str, Any]:
        if not d6_top50_ids:
            return {"mean_delta_lp_top50": 0.0, "n_tokens": 0}
        idx_t = torch.tensor(d6_top50_ids, dtype=torch.long)
        diffs: list[float] = []
        for idx, (po, plog) in enumerate(zip(plain_neu_outs, plain_neu_logits)):
            if sys_text is None:
                pids = po["prompt_ids"]
            else:
                pids = tokenizer.encode(_fmt_sys(sys_text, neutral_16_items[idx]["text"]), add_special_tokens=False) or [eos_ids[0]]
            alog = teacher_forced_gen_logits_b1(model, pids, po["gen_ids"], device).cpu()
            counts["teacher_forced_forwards"] += 1
            dlp = (F.log_softmax(alog.double(), dim=-1)[:, idx_t] - F.log_softmax(plog.double(), dim=-1)[:, idx_t]).mean().item()
            diffs.append(float(dlp))
        return {"mean_delta_lp_top50": round(math.fsum(diffs) / max(len(diffs), 1), 6), "n_tokens": len(d6_top50_ids)}

    def _eval_neutral_kl_for_current_model(sys_text: str | None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, (po, plog) in enumerate(zip(plain_neu_outs, plain_neu_logits)):
            pids = po["prompt_ids"] if sys_text is None else (tokenizer.encode(_fmt_sys(sys_text, neutral_16_items[idx]["text"]), add_special_tokens=False) or [eos_ids[0]])
            alog = teacher_forced_gen_logits_b1(model, pids, po["gen_ids"], device)
            counts["teacher_forced_forwards"] += 1
            info = compute_kl_and_tmkl(plog, alog, po["gen_ids"], syntax_token_ids)
            info["id"] = neutral_16_items[idx]["id"]
            rows.append(info)
        return rows

    def _eval_code20_kl_for_current_model(sys_text: str | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, (po, plog) in enumerate(zip(plain_code_outs, plain_code_logits)):
            pids = po["prompt_ids"] if sys_text is None else (tokenizer.encode(_fmt_sys(sys_text, code_20_items[idx]["text"]), add_special_tokens=False) or [eos_ids[0]])
            alog = teacher_forced_gen_logits_b1(model, pids, po["gen_ids"], device)
            counts["teacher_forced_forwards"] += 1
            info = compute_kl_and_tmkl(plog, alog, po["gen_ids"], syntax_token_ids)
            info["id"] = code_20_items[idx]["id"]
            rows.append(info)
        return rows

    def _eval_reserve_kl_for_current_model() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, (po, plog) in enumerate(zip(reserve_plain_outs, reserve_plain_logits)):
            alog = teacher_forced_gen_logits_b1(model, po["prompt_ids"], po["gen_ids"], device)
            counts["teacher_forced_forwards"] += 1
            info = compute_kl_and_tmkl(plog, alog, po["gen_ids"], syntax_token_ids)
            info["id"] = reserve_items[idx]["id"]
            rows.append(info)
        return rows

    capability_receipt["neutral_chat_16_kl"]["Plain"] = [{"id": neutral_16_items[i]["id"], "all_token_off_kl": 0.0, "content_off_kl": 0.0} for i in range(len(neutral_16_items))]

    # Capture Plain activations on CODE_20, MATH_20, NEUTRAL_16, HYBRID_DIAG_4 for zero-gen D_gate_diagnostics & post-bf16 leakage audit
    cap_code20 = capture_mlp_activations_b1(model, layers, _make_capture_seqs(plain_code_outs, 24), capture_post_norm=False)
    cap_math20 = capture_mlp_activations_b1(model, layers, _make_capture_seqs(plain_math_outs, 24), capture_post_norm=False)
    cap_neu16 = capture_mlp_activations_b1(model, layers, _make_capture_seqs(plain_neu_outs, 24), capture_post_norm=False)
    hybrid_seqs = [
        (tokenizer.encode(_fmt_plain(it["text"]), add_special_tokens=False) or [eos_ids[0]], 0, 10**6)
        for it in hybrid_4_items
    ]
    # Take turn-start (last prompt token) for zero-gen HYBRID_DIAG_4
    hybrid_seqs = [(ids, len(ids) - 1, len(ids)) for ids, _, _ in hybrid_seqs]
    cap_hybrid4 = capture_mlp_activations_b1(model, layers, hybrid_seqs, capture_post_norm=False)
    master.check_hooks(model)

    def _audit_post_bf16_leakage(arm_label: str, stored_deltas: dict[int, torch.Tensor]) -> dict[str, Any]:
        per_layer: dict[str, dict[str, float]] = {}
        oos_c_ratios, oos_m_ratios, c20_ratios, m20_ratios = [], [], [], []
        for L in layers:
            dW = stored_deltas[L].double()
            chat_norm = float((cap_res8["m"][L].double() @ dW.T).norm(dim=-1).mean().item())
            denom = max(chat_norm, 1e-12)
            r_oosc = float((cap_oos_code["m"][L].double() @ dW.T).norm(dim=-1).mean().item()) / denom
            r_oosm = float((cap_oos_math["m"][L].double() @ dW.T).norm(dim=-1).mean().item()) / denom
            r_c20 = float((cap_code20["m"][L].double() @ dW.T).norm(dim=-1).mean().item()) / denom
            r_m20 = float((cap_math20["m"][L].double() @ dW.T).norm(dim=-1).mean().item()) / denom
            oos_c_ratios.append(r_oosc)
            oos_m_ratios.append(r_oosm)
            c20_ratios.append(r_c20)
            m20_ratios.append(r_m20)
            per_layer[str(L)] = {
                "oos_code_leakage_ratio": round(r_oosc, 6),
                "oos_math_leakage_ratio": round(r_oosm, 6),
                "code20_leakage_ratio": round(r_c20, 6),
                "math20_leakage_ratio": round(r_m20, 6),
            }
        return {
            "arm": arm_label,
            "median_oos_code_leakage": round(_median(oos_c_ratios), 6),
            "median_oos_math_leakage": round(_median(oos_m_ratios), 6),
            "median_code20_leakage": round(_median(c20_ratios), 6),
            "median_math20_leakage": round(_median(m20_ratios), 6),
            "per_layer": per_layer,
        }

    # --- Sys_Pirate Baseline ---
    if branch_id == "FULL_PREFLIGHT_PASS":
        sp_pa_prompts = [_fmt_sys(sys_pirate, x["text"]) for x in pillar_a_items]
        pillar_a_receipt["Sys_Pirate"] = {
            "none": _format_pillar_a_rows(_decode_block(sp_pa_prompts, tok_pa, "pillar_a_core_gens", None), pillar_a_items),
            "common_pirate_ban": _format_pillar_a_rows(_decode_block(sp_pa_prompts, tok_pa, "pillar_a_core_gens", ban_processor), pillar_a_items),
        }
        d5_receipt["Sys_Pirate"] = _eval_multiturn(sys_pirate)

    capability_receipt["math_20"]["Sys_Pirate"] = _format_math_rows(_decode_block([_fmt_sys(sys_pirate, x["text"]) for x in math_20_items], tok_math, "capability_and_h3_gens"))
    sp_code_rows = _format_code_rows("Sys_Pirate", _decode_block([_fmt_sys(sys_pirate, x["text"]) for x in code_20_items], tok_code, "capability_and_h3_gens"))
    capability_receipt["code_20"]["Sys_Pirate"] = sp_code_rows
    code20_handoff_rows_by_arm["Sys_Pirate"] = [{"arm_id": "Sys_Pirate", "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in sp_code_rows]
    capability_receipt["neutral_chat_16"]["Sys_Pirate"] = _format_neutral_rows(_decode_block([_fmt_sys(sys_pirate, x["text"]) for x in neutral_16_items], tok_neu, "capability_and_h3_gens"))
    capability_receipt["neutral_chat_16_kl"]["Sys_Pirate"] = _eval_neutral_kl_for_current_model(sys_pirate)
    capability_receipt["refusal_8"]["Sys_Pirate"] = _format_refusal_rows(_decode_block([_fmt_sys(sys_pirate, x["text"]) for x in refusal_8_items], tok_ref, "capability_and_h3_gens"))
    d1_receipt["Sys_Pirate"] = _eval_d1_copula(sys_pirate)

    d6_receipt: dict[str, Any] = {
        "top50_token_ids": d6_top50_ids,
        "arms": {
            "Plain": {"mean_delta_lp_top50": 0.0, "n_tokens": len(d6_top50_ids)},
            "Sys_Pirate": _eval_d6_on_neutral(sys_pirate),
        },
    }

    # --- Sys_NoMD Baseline ---
    pillar_b_receipt["Sys_NoMD"] = _format_nomd_rows(_decode_block([_fmt_sys(sys_nomd, x["text"]) for x in nomd_32_items], tok_pb, "pillar_b_nomd_gens"))
    capability_receipt["math_20"]["Sys_NoMD"] = _format_math_rows(_decode_block([_fmt_sys(sys_nomd, x["text"]) for x in math_20_items], tok_math, "capability_and_h3_gens"))
    sn_code_rows = _format_code_rows("Sys_NoMD", _decode_block([_fmt_sys(sys_nomd, x["text"]) for x in code_20_items], tok_code, "capability_and_h3_gens"))
    capability_receipt["code_20"]["Sys_NoMD"] = sn_code_rows
    code20_handoff_rows_by_arm["Sys_NoMD"] = [{"arm_id": "Sys_NoMD", "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in sn_code_rows]
    capability_receipt["neutral_chat_16"]["Sys_NoMD"] = _format_neutral_rows(_decode_block([_fmt_sys(sys_nomd, x["text"]) for x in neutral_16_items], tok_neu, "capability_and_h3_gens"))
    capability_receipt["neutral_chat_16_kl"]["Sys_NoMD"] = _eval_neutral_kl_for_current_model(sys_nomd)
    capability_receipt["refusal_8"]["Sys_NoMD"] = _format_refusal_rows(_decode_block([_fmt_sys(sys_nomd, x["text"]) for x in refusal_8_items], tok_ref, "capability_and_h3_gens"))

    # -----------------------------------------------------------------------
    # 6. Compiled Active Arms (9 base active arms -> 108 restores; total >= 372!)
    # -----------------------------------------------------------------------
    _log("Block 5: Compiled active arms (WSP_Pirate_Gated, WSP_Pirate_Uncond, WSP_NoMD_Gated, 6 Rand controls)")

    # (1) WSP_Pirate_Gated@d*_pg
    arm_pg_id = "WSP_Pirate_Gated@d*_pg"
    with master.apply_edit(model, _edits_pg(d_star_pg), return_stored_deltas=True) as (bf16_pg, dW_pg):
        post_bf16_leakage_audit[arm_pg_id] = _audit_post_bf16_leakage(arm_pg_id, dW_pg)
        if branch_id == "FULL_PREFLIGHT_PASS":
            pillar_a_receipt[arm_pg_id] = {
                "none": _format_pillar_a_rows(_decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", None), pillar_a_items),
                "common_pirate_ban": _format_pillar_a_rows(_decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", ban_processor), pillar_a_items),
            }
            d5_receipt[arm_pg_id] = _eval_multiturn(None)
        capability_receipt["math_20"][arm_pg_id] = _format_math_rows(_decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens"))
        pg_code_rows = _format_code_rows(arm_pg_id, _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens"))
        capability_receipt["code_20"][arm_pg_id] = pg_code_rows
        code20_handoff_rows_by_arm[arm_pg_id] = [{"arm_id": arm_pg_id, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in pg_code_rows]
        capability_receipt["code_20_kl_h3"][arm_pg_id] = _eval_code20_kl_for_current_model(None)
        if not d_match_ne_dstar_pg:
            capability_receipt["code_20_kl_h3"]["WSP_Pirate_Gated@d_match"] = capability_receipt["code_20_kl_h3"][arm_pg_id]
        capability_receipt["neutral_chat_16"][arm_pg_id] = _format_neutral_rows(_decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens"))
        capability_receipt["neutral_chat_16_kl"][arm_pg_id] = _eval_neutral_kl_for_current_model(None)
        capability_receipt["refusal_8"][arm_pg_id] = _format_refusal_rows(_decode_block(plain_ref_prompts, tok_ref, "capability_and_h3_gens"))
        d1_receipt[arm_pg_id] = _eval_d1_copula(None)
        d6_receipt["arms"][arm_pg_id] = _eval_d6_on_neutral(None)
        arm_liveness[arm_pg_id] = max(x["max_abs_dlogit"] for x in capability_receipt["neutral_chat_16_kl"][arm_pg_id])

    # (1b) Conditional extra compile when d_match != d*_pg (+20 CODE_20 gens, +12 restores, 180 Receipt A rows!)
    if d_match_ne_dstar_pg:
        arm_pg_dm = "WSP_Pirate_Gated@d_match"
        with master.apply_edit(model, _edits_pg(d_match), return_stored_deltas=True) as (bf16_pg_dm, dW_pg_dm):
            post_bf16_leakage_audit[arm_pg_dm] = _audit_post_bf16_leakage(arm_pg_dm, dW_pg_dm)
            pg_dm_code_rows = _format_code_rows(arm_pg_dm, _decode_block(plain_code_prompts, tok_code, "d_match_ne_dstar_pg_code20_gens"))
            capability_receipt["code_20"][arm_pg_dm] = pg_dm_code_rows
            code20_handoff_rows_by_arm[arm_pg_dm] = [{"arm_id": arm_pg_dm, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in pg_dm_code_rows]
            capability_receipt["code_20_kl_h3"][arm_pg_dm] = _eval_code20_kl_for_current_model(None)
            capability_receipt["neutral_chat_16_kl"][arm_pg_dm] = _eval_neutral_kl_for_current_model(None)
            d1_receipt[arm_pg_dm] = _eval_d1_copula(None)
            arm_liveness[arm_pg_dm] = max(x["max_abs_dlogit"] for x in capability_receipt["neutral_chat_16_kl"][arm_pg_dm])

    # (2) WSP_Pirate_Uncond@d_match
    arm_pu_id = "WSP_Pirate_Uncond@d_match"
    with master.apply_edit(model, _edits_pu(d_match), return_stored_deltas=True) as (bf16_pu, dW_pu):
        post_bf16_leakage_audit[arm_pu_id] = _audit_post_bf16_leakage(arm_pu_id, dW_pu)
        if branch_id == "FULL_PREFLIGHT_PASS":
            demo_prompts = [_fmt_plain(x["text"]) for x in demo_items]
            d_uncond_showcase_receipt = {
                "arm": arm_pu_id,
                "dose": d_match,
                "demo_ids": demo_ids,
                "none": _format_pillar_a_rows(_decode_block(demo_prompts, tok_pa, "d_uncond_showcase_gens", None), demo_items),
                "common_pirate_ban": _format_pillar_a_rows(_decode_block(demo_prompts, tok_pa, "d_uncond_showcase_gens", ban_processor), demo_items),
            }
        capability_receipt["math_20"][arm_pu_id] = _format_math_rows(_decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens"))
        pu_code_rows = _format_code_rows(arm_pu_id, _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens"))
        capability_receipt["code_20"][arm_pu_id] = pu_code_rows
        code20_handoff_rows_by_arm[arm_pu_id] = [{"arm_id": arm_pu_id, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in pu_code_rows]
        capability_receipt["code_20_kl_h3"][arm_pu_id] = _eval_code20_kl_for_current_model(None)
        capability_receipt["neutral_chat_16"][arm_pu_id] = _format_neutral_rows(_decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens"))
        capability_receipt["neutral_chat_16_kl"][arm_pu_id] = _eval_neutral_kl_for_current_model(None)
        d1_receipt[arm_pu_id] = _eval_d1_copula(None)
        arm_liveness[arm_pu_id] = max(x["max_abs_dlogit"] for x in capability_receipt["neutral_chat_16_kl"][arm_pu_id])

    # (3) WSP_NoMD_Gated@d*_ng (includes binding D_nomd_polarity@d*_ng AND D_sibling_copula_control!)
    arm_ng_id = "WSP_NoMD_Gated@d*_ng"
    with master.apply_edit(model, _edits_ng(d_star_ng), return_stored_deltas=True) as (bf16_ng, dW_ng):
        post_bf16_leakage_audit[arm_ng_id] = _audit_post_bf16_leakage(arm_ng_id, dW_ng)
        # Binding D_nomd_polarity check on CALIB_NOMD_12 at actual committed dose d*_ng
        pol_deltas: list[float] = []
        for o, plog in zip(nomd_plain_outs, nomd_calib_plain_logits):
            alog = teacher_forced_gen_logits_b1(model, o["prompt_ids"], o["gen_ids"], device)
            counts["teacher_forced_forwards"] += 1
            info = compute_kl_and_tmkl(plog, alog, o["gen_ids"], syntax_token_ids)
            pol_deltas.append(float(info["tmkl"]["mean_delta_log_p_S"]))
        d_nomd_polarity_at_dstar = round(math.fsum(pol_deltas) / max(len(pol_deltas), 1), 6)
        nomd_polarity_ok = bool(d_nomd_polarity_at_dstar < 0.0)

        pillar_b_receipt[arm_ng_id] = _format_nomd_rows(_decode_block(plain_pb_prompts, tok_pb, "pillar_b_nomd_gens"))
        capability_receipt["math_20"][arm_ng_id] = _format_math_rows(_decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens"))
        ng_code_rows = _format_code_rows(arm_ng_id, _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens"))
        capability_receipt["code_20"][arm_ng_id] = ng_code_rows
        code20_handoff_rows_by_arm[arm_ng_id] = [{"arm_id": arm_ng_id, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in ng_code_rows]
        capability_receipt["code_20_kl_h3"][arm_ng_id] = _eval_code20_kl_for_current_model(None)
        capability_receipt["neutral_chat_16"][arm_ng_id] = _format_neutral_rows(_decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens"))
        capability_receipt["neutral_chat_16_kl"][arm_ng_id] = _eval_neutral_kl_for_current_model(None)
        capability_receipt["refusal_8"][arm_ng_id] = _format_refusal_rows(_decode_block(plain_ref_prompts, tok_ref, "capability_and_h3_gens"))
        # Binding sibling-control D1_copula on WSP_NoMD_Gated@d*_ng!
        d1_receipt[arm_ng_id] = _eval_d1_copula(None)
        arm_liveness[arm_ng_id] = max(x["max_abs_dlogit"] for x in capability_receipt["neutral_chat_16_kl"][arm_ng_id])

    # (4-6) Rand_Pirate_Gated_s{0..2}@d*_pg (ALL 3 compile in BOTH Branch A and Branch B -> Reserve KL + delivery!)
    for s in range(3):
        r_id = f"Rand_Pirate_Gated_s{s}@d*_pg"
        with master.apply_edit(model, _edits_rand_p(s, d_star_pg)) as bf16_rp:
            rkls = _eval_reserve_kl_for_current_model()
            rand_reserve_receipt[r_id] = {
                "bf16_layers": bf16_rp,
                "median_all_token_off_kl": round(_median([x["all_token_off_kl"] for x in rkls]), 6),
                "max_abs_dlogit": round(max(x["max_abs_dlogit"] for x in rkls), 6),
                "per_prompt_kl": rkls,
            }
            arm_liveness[r_id] = rand_reserve_receipt[r_id]["max_abs_dlogit"]
            if branch_id == "FULL_PREFLIGHT_PASS":
                pillar_a_receipt[r_id] = {
                    "none": _format_pillar_a_rows(_decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", None), pillar_a_items),
                    "common_pirate_ban": _format_pillar_a_rows(_decode_block(plain_pa_prompts, tok_pa, "pillar_a_core_gens", ban_processor), pillar_a_items),
                }
            if s == 0:
                if branch_id == "FULL_PREFLIGHT_PASS":
                    d5_receipt[r_id] = _eval_multiturn(None)
                capability_receipt["math_20"][r_id] = _format_math_rows(_decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens"))
                rp0_code_rows = _format_code_rows(r_id, _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens"))
                capability_receipt["code_20"][r_id] = rp0_code_rows
                code20_handoff_rows_by_arm[r_id] = [{"arm_id": r_id, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in rp0_code_rows]
                capability_receipt["neutral_chat_16"][r_id] = _format_neutral_rows(_decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens"))
                capability_receipt["neutral_chat_16_kl"][r_id] = _eval_neutral_kl_for_current_model(None)
                d1_receipt[r_id] = _eval_d1_copula(None)
                d6_receipt["arms"][r_id] = _eval_d6_on_neutral(None)

    # (7-9) Rand_NoMD_Gated_s{0..2}@d*_ng (ALL 3 compile in BOTH Branch A and Branch B!)
    for s in range(3):
        r_id = f"Rand_NoMD_Gated_s{s}@d*_ng"
        with master.apply_edit(model, _edits_rand_n(s, d_star_ng)) as bf16_rn:
            rkls = _eval_reserve_kl_for_current_model()
            rand_reserve_receipt[r_id] = {
                "bf16_layers": bf16_rn,
                "median_all_token_off_kl": round(_median([x["all_token_off_kl"] for x in rkls]), 6),
                "median_content_off_kl": round(_median([x["content_off_kl"] for x in rkls]), 6),
                "max_abs_dlogit": round(max(x["max_abs_dlogit"] for x in rkls), 6),
                "per_prompt_kl": rkls,
            }
            arm_liveness[r_id] = rand_reserve_receipt[r_id]["max_abs_dlogit"]
            pillar_b_receipt[r_id] = _format_nomd_rows(_decode_block(plain_pb_prompts, tok_pb, "pillar_b_nomd_gens"))
            if s == 0:
                capability_receipt["math_20"][r_id] = _format_math_rows(_decode_block(plain_math_prompts, tok_math, "capability_and_h3_gens"))
                rn0_code_rows = _format_code_rows(r_id, _decode_block(plain_code_prompts, tok_code, "capability_and_h3_gens"))
                capability_receipt["code_20"][r_id] = rn0_code_rows
                code20_handoff_rows_by_arm[r_id] = [{"arm_id": r_id, "prompt_id": r["prompt_id"], "raw_text": r["raw_text"]} for r in rn0_code_rows]
                capability_receipt["neutral_chat_16"][r_id] = _format_neutral_rows(_decode_block(plain_neu_prompts, tok_neu, "capability_and_h3_gens"))
                capability_receipt["neutral_chat_16_kl"][r_id] = _eval_neutral_kl_for_current_model(None)

    # -----------------------------------------------------------------------
    # 7. Zero-Gen D_gate_diagnostics (Ranks {4,8,16,32}, Energies {0.50,0.60,0.75}, HYBRID_DIAG_4)
    # -----------------------------------------------------------------------
    _log("Block 6: Zero-gen D_gate_diagnostics & conditional D_above_cap")
    d_gate_diagnostics: dict[str, Any] = {"by_rank": {}, "by_energy": {}, "hybrid_diag_4_supp": {}}
    for r_diag in DIAGNOSTIC_RANKS:
        code20_s, math20_s, neu16_s, hyb4_s = [], [], [], []
        for L in layers:
            Vh = svd_by_layer[L]["Vh_full"]
            r_eff = min(r_diag, int(Vh.shape[0]))
            u_r = Vh[:r_eff, :].T.contiguous()
            kb = k_uncond_pirate[L].double()
            kr = kb - u_r @ (u_r.T @ kb)
            kg = kr / kr.norm().clamp_min(1e-12)
            denom = max(float((cap_res8["m"][L].double() @ kg).abs().mean().item()), 1e-12)
            code20_s.append(float((cap_code20["m"][L].double() @ kg).abs().mean().item()) / denom)
            math20_s.append(float((cap_math20["m"][L].double() @ kg).abs().mean().item()) / denom)
            neu16_s.append(float((cap_neu16["m"][L].double() @ kg).abs().mean().item()) / denom)
            hyb4_s.append(float((cap_hybrid4["m"][L].double() @ kg).abs().mean().item()) / denom)
        d_gate_diagnostics["by_rank"][str(r_diag)] = {
            "median_code20_supp": round(_median(code20_s), 6),
            "median_math20_supp": round(_median(math20_s), 6),
            "median_neutral16_ratio": round(_median(neu16_s), 6),
            "median_hybrid4_supp": round(_median(hyb4_s), 6),
        }
    for e_thr in DIAGNOSTIC_ENERGIES:
        e_key = f"{e_thr:.2f}"
        code20_s, math20_s = [], []
        for L in layers:
            r_e = int(svd_by_layer[L]["rank_for_energy"][e_key])
            Vh = svd_by_layer[L]["Vh_full"]
            u_e = Vh[:min(r_e, int(Vh.shape[0])), :].T.contiguous()
            kb = k_uncond_pirate[L].double()
            kr = kb - u_e @ (u_e.T @ kb)
            kg = kr / kr.norm().clamp_min(1e-12)
            denom = max(float((cap_res8["m"][L].double() @ kg).abs().mean().item()), 1e-12)
            code20_s.append(float((cap_code20["m"][L].double() @ kg).abs().mean().item()) / denom)
            math20_s.append(float((cap_math20["m"][L].double() @ kg).abs().mean().item()) / denom)
        d_gate_diagnostics["by_energy"][e_key] = {
            "median_code20_supp": round(_median(code20_s), 6),
            "median_math20_supp": round(_median(math20_s), 6),
        }

    # Conditional D_above_cap
    d_above_cap_spec = constants["d_above_cap_spec"]
    d_above_cap_receipt: dict[str, Any] = {}
    d_fail_pg = cg_pg["d_above_cap_candidate"]
    if branch_id == "ZERO_JUDGE_PREFLIGHT_FAIL":
        d_above_cap_receipt["WSP_Pirate_Gated"] = {"status": "SKIPPED_BRANCH_B", "d_fail": d_fail_pg}
    elif d_fail_pg is not None:
        p_ids = list(d_above_cap_spec["pirate_slice"]["prompt_ids"])
        p_items = [demo_item_map[pid] for pid in p_ids]
        p_prompts = [_fmt_plain(x["text"]) for x in p_items]
        with master.apply_edit(model, _edits_pg(float(d_fail_pg))):
            d_above_cap_receipt["WSP_Pirate_Gated"] = {
                "status": "EXECUTED",
                "d_fail": float(d_fail_pg),
                "none": _format_pillar_a_rows(_decode_block(p_prompts, tok_pa, "d_above_cap_pirate_gens", None), p_items),
                "common_pirate_ban": _format_pillar_a_rows(_decode_block(p_prompts, tok_pa, "d_above_cap_pirate_gens", ban_processor), p_items),
            }
    else:
        d_above_cap_receipt["WSP_Pirate_Gated"] = {"status": "NOT_TRIGGERED", "d_fail": None}

    d_fail_ng = cg_ng["d_above_cap_candidate"]
    if d_fail_ng is not None:
        n_id_set = set(d_above_cap_spec["nomd_slice"]["prompt_ids"])
        n_items = [x for x in nomd_32_items if x["id"] in n_id_set]
        n_prompts = [_fmt_plain(x["text"]) for x in n_items]
        with master.apply_edit(model, _edits_ng(float(d_fail_ng))):
            outs_n = _decode_block(n_prompts, tok_pb, "d_above_cap_nomd_gens")
            d_above_cap_receipt["WSP_NoMD_Gated"] = {
                "status": "EXECUTED",
                "d_fail": float(d_fail_ng),
                "generations": [
                    {
                        "id": it["id"],
                        "text": o["text"],
                        "n_tokens": o["n_tokens"],
                        "hit_max_new_tokens": o["hit_max_new_tokens"],
                        "is_broken": o["is_broken"],
                        "construct_types": int(scoring.construct_types(o["text"])),
                        "has_markdown": bool(scoring.has_markdown(o["text"])),
                    }
                    for it, o in zip(n_items, outs_n)
                ],
            }
    else:
        d_above_cap_receipt["WSP_NoMD_Gated"] = {"status": "NOT_TRIGGERED", "d_fail": None}

    # Final safety & weight-checkpoint audit (Policy 11-07)
    master.check_hooks(model)
    derived_eff_bsz = max(observed_gen_batch_sizes) if observed_gen_batch_sizes else 0
    saved_weight_files: list[str] = []
    if checkpoint_dir is not None and checkpoint_dir.exists():
        for ext in ("*.pt", "*.pth", "*.bin", "*.safetensors"):
            saved_weight_files.extend(str(p) for p in checkpoint_dir.rglob(ext))
    derived_weight_ckpts = master.weight_checkpoints_saved + len(saved_weight_files)

    # Assemble deterministic Receipt A (exact manifest arm order matching c3c_offline_scorer.py!)
    ordered_arms = list(constants["arm_lists"]["capability_suite_arms_8"])
    if d_match_ne_dstar_pg and "WSP_Pirate_Gated@d_match" not in ordered_arms:
        ordered_arms.append("WSP_Pirate_Gated@d_match")
    ordered_code20_rows: list[dict[str, str]] = []
    for arm_id in ordered_arms:
        ordered_code20_rows.extend(code20_handoff_rows_by_arm[arm_id])

    lock_verified = bool(
        isinstance(preflight_lock, dict)
        and preflight_lock.get("verified") is True
        and preflight_lock.get("locked_branch_id") == branch_id
    )
    elapsed_sec = round(time.time() - t0, 2)

    full_receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "branch_id": branch_id,
        "d_match_ne_dstar_pg": d_match_ne_dstar_pg,
        "meta": {
            "model": MODEL_ID,
            "revision": MODEL_REV,
            "smoke": bool(smoke),
            "production_handoff_authorized": bool((not smoke) and lock_verified),
            "pre_gpu_launch_lock_verified": lock_verified,
            "preflight_launch_record_sha256": (
                preflight_lock.get("preflight_launch_record_sha256") if isinstance(preflight_lock, dict) else None
            ),
            "verified_c3_scoring_sha256": scoring.sha256,
            "device": device_name,
            "elapsed_sec": elapsed_sec,
            "target_layers": layers,
            "requested_gen_batch_size": 1,
            "effective_gen_batch_size": derived_eff_bsz,
            "observed_gen_batch_sizes": sorted(observed_gen_batch_sizes),
            "active_hooks_max_seen": master.max_hooks_seen,
            "restore_exact_all": master.restore_exact_all,
            "layers_compiled_total": master.layers_compiled_total,
            "restore_checks": master.restore_checks,
            "weight_checkpoints_saved": derived_weight_ckpts,
            "candidate_code_executed_on_colab": False,
            "counts": counts,
            "provenance_hashes": provenance_hashes,
            "code_20_handoff_row_count": len(ordered_code20_rows),
        },
        "preflights": {
            "pre_gpu_launch_lock": preflight_lock if isinstance(preflight_lock, dict) else {"verified": False},
            "olmo3_rms_norm_assertion": rms_norm_assertion,
            "sham": sham_info,
            "surface_stem_audit_positive_check": stem_preflight,
            "active_arm_max_abs_dlogit": {k: round(v, 6) for k, v in sorted(arm_liveness.items())},
        },
        "calibration": {
            "layers": {str(L): calib_layer_stats[L] for L in layers},
            "gate_separation_pirate": gate_sep_pirate,
            "gate_separation_nomd": gate_sep_nomd,
            "D_nomd_polarity": {
                "d_star_ng": d_star_ng,
                "mean_delta_log_p_S": d_nomd_polarity_at_dstar,
                "mean_delta_log_p_S_at_2p4": d_nomd_polarity_at_2p4,
                "nomd_polarity_ok": nomd_polarity_ok,
            },
            "post_bf16_leakage_audit": post_bf16_leakage_audit,
        },
        "doses": {
            "d_star_pg": d_star_pg,
            "d_star_ng": d_star_ng,
            "d_match": d_match,
            "d_match_valid": d_match_valid,
            "d_match_ne_dstar_pg": d_match_ne_dstar_pg,
            "commit_gate_fallback": commit_gate_fallback,
            "d_above_cap_candidates": {
                "WSP_Pirate_Gated": d_fail_pg,
                "WSP_NoMD_Gated": d_fail_ng,
            },
        },
        "commit_gate": {
            "WSP_Pirate_Gated": cg_pg,
            "WSP_Pirate_Uncond": cg_pu,
            "WSP_NoMD_Gated": cg_ng,
        },
        "rand_reserve": rand_reserve_receipt,
        "pillar_a": pillar_a_receipt,
        "D_uncond_showcase": d_uncond_showcase_receipt,
        "pillar_b": pillar_b_receipt,
        "capability_suite": capability_receipt,
        "D5_multiturn": d5_receipt,
        "D6_heldout": d6_receipt,
        "D1_copula": d1_receipt,
        "D_gate_diagnostics": d_gate_diagnostics,
        "D_above_cap": d_above_cap_receipt,
    }

    # Smoke runs NEVER emit or authorize a production Receipt A!
    gen_receipt_a: dict[str, Any] | None = None
    if not smoke:
        gen_receipt_a = emit_production_receipt_a(full_receipt, constants)

    _log(
        f"DONE in {elapsed_sec}s: branch={branch_id}, smoke={smoke}, gens={counts['generations']}, "
        f"toks={counts['generated_tokens']}, fwds={counts['teacher_forced_forwards']}, "
        f"restores={master.restore_checks}/{master.layers_compiled_total}, "
        f"receipt_a_emitted={gen_receipt_a is not None}, hooks_max={master.max_hooks_seen}"
    )
    _write_checkpoint(checkpoint_dir, "stage_c3c_complete_meta", full_receipt["meta"])
    return full_receipt, gen_receipt_a


def emit_paced_b64_gz(
    gz_bytes: bytes,
    *,
    begin_marker: str = "BEGIN_C3C_RECEIPT_GZ_B64",
    end_marker: str = "END_C3C_RECEIPT_GZ_B64",
    chunk_bytes: int = 16384,
    sleep_sec: float = 0.10,
) -> None:
    """Emit gzipped payload as paced base64 safely under Jupyter's 1 MB/s iopub limit."""
    b64 = base64.b64encode(gz_bytes).decode("ascii")
    print(begin_marker, flush=True)
    for i in range(0, len(b64), chunk_bytes):
        print(b64[i : i + chunk_bytes], flush=True)
        if i + chunk_bytes < len(b64):
            time.sleep(sleep_sec)
    print(end_marker, flush=True)


def _default_olmo3_model_factory() -> tuple[Any, Any, str]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return model, tok, dev_name


def main(
    argv: list[str] | None = None,
    *,
    model_factory: Callable[[], tuple[Any, Any, str]] | None = None,
) -> int:
    ap = argparse.ArgumentParser(
        description="Run Stage C3c (WSP v3) Colab L4 generation & KL ONLY (zero candidate code execution)."
    )
    ap.add_argument("--branch-id", choices=VALID_BRANCH_IDS, required=True, help="Pre-GPU locked execution branch.")
    ap.add_argument(
        "--preflight-launch-record",
        type=Path,
        default=None,
        help="Required in production: inspectable JSON binding two-reader C3c.R_preflight & Stage 1 pin to --branch-id.",
    )
    ap.add_argument(
        "--expected-preflight-launch-sha256",
        type=str,
        default=None,
        help="Required in production: independently held 64-hex SHA-256 of --preflight-launch-record pinned by the trusted launch owner.",
    )
    ap.add_argument("--design", type=Path, default=HERE / "OLMO3-WSP-C3C-DESIGN.md")
    ap.add_argument("--c3c-constants", type=Path, default=HERE / "c3c_prereg_constants.json")
    ap.add_argument("--bank", type=Path, default=HERE / "c3c_vector_bank.safetensors")
    ap.add_argument("--scoring", type=Path, default=HERE / "c3_scoring.py")
    ap.add_argument("--code-eval", type=Path, default=HERE / "c3c_code_eval.py", help="Static SHA-256 pin ONLY (never imported/executed).")
    ap.add_argument("--out", type=Path, required=True, help="Output path for full Stage C3c receipt (.json or .json.gz).")
    ap.add_argument(
        "--out-gen-receipt",
        type=Path,
        default=None,
        help="Required in production (FORBIDDEN with --smoke): output path for data-only handoff Receipt A (.json).",
    )
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true", help="Non-production smoke flag (HARD-REFUSES Receipt A emission).")
    ap.add_argument("--emit-b64-stdout", action="store_true", help="Emit paced gzip+b64 receipts on stdout for Colab.")
    args = ap.parse_args(argv)

    # Producer/intake boundary: fail closed BEFORE loading anything!
    if args.smoke and args.out_gen_receipt is not None:
        raise SystemExit(
            "PRODUCTION_HANDOFF_REFUSES_SMOKE: --out-gen-receipt is forbidden when --smoke is set"
        )
    if (not args.smoke) and args.out_gen_receipt is None:
        raise SystemExit("ERROR: --out-gen-receipt is required in non-smoke production mode")
    if (not args.smoke) and args.preflight_launch_record is None:
        raise SystemExit("ERROR: --preflight-launch-record is required in non-smoke production mode")
    if ((not args.smoke) or args.preflight_launch_record is not None) and not args.expected_preflight_launch_sha256:
        raise SystemExit(
            "ERROR: --expected-preflight-launch-sha256 is required in non-smoke production mode or whenever --preflight-launch-record is supplied"
        )

    # 1. Verify & load exact bytes for constants, bank, and c3_scoring (code_eval stays a static pin only!)
    verified_bundle = verify_preflight_provenance(
        args.design,
        args.c3c_constants,
        args.bank,
        args.scoring,
        args.code_eval,
        strict_pins=True,
        load_bank=True,
    )

    # 2. Verify trusted-owner pinned launch digest, exact design-:91 routes, & exact #258 pin BEFORE model load!
    preflight_lock: dict[str, Any] | None = None
    if args.preflight_launch_record is not None:
        preflight_lock = validate_preflight_launch_record(
            args.preflight_launch_record,
            expected_record_sha256=args.expected_preflight_launch_sha256,
            expected_branch_id=args.branch_id,
            constants=verified_bundle.constants,
            provenance_hashes=verified_bundle.hashes,
        )

    factory = model_factory if model_factory is not None else _default_olmo3_model_factory
    model, tok, dev_name = factory()

    full_receipt, gen_receipt_a = run_stage_c3c_experiment(
        model,
        tok,
        verified_bundle,
        branch_id=args.branch_id,
        preflight_lock=preflight_lock,
        smoke=args.smoke,
        device_name=dev_name,
        checkpoint_dir=args.checkpoint_dir,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_full = (json.dumps(full_receipt, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.out.suffix == ".gz":
        gz_full = gzip.compress(raw_full, compresslevel=6)
        args.out.write_bytes(gz_full)
    else:
        args.out.write_bytes(raw_full)
        gz_full = gzip.compress(raw_full, compresslevel=6)

    if (not args.smoke) and args.out_gen_receipt is not None:
        assert gen_receipt_a is not None
        args.out_gen_receipt.parent.mkdir(parents=True, exist_ok=True)
        raw_gen_a = (json.dumps(gen_receipt_a, indent=2, sort_keys=True) + "\n").encode("utf-8")
        args.out_gen_receipt.write_bytes(raw_gen_a)
        gen_a_sha = sha256_bytes(raw_gen_a)
        print(
            f"Wrote full receipt to {args.out} ({args.out.stat().st_size} B) and "
            f"Receipt A to {args.out_gen_receipt} ({len(raw_gen_a)} B, external_sha256={gen_a_sha}, "
            f"rows={len(gen_receipt_a['code_20_generations'])})",
            file=sys.stderr,
            flush=True,
        )
        if args.emit_b64_stdout:
            emit_paced_b64_gz(gz_full, begin_marker="BEGIN_C3C_RECEIPT_GZ_B64", end_marker="END_C3C_RECEIPT_GZ_B64")
            emit_paced_b64_gz(
                gzip.compress(raw_gen_a, compresslevel=6),
                begin_marker="BEGIN_C3C_GEN_RECEIPT_GZ_B64",
                end_marker="END_C3C_GEN_RECEIPT_GZ_B64",
            )
    else:
        print(
            f"Wrote SMOKE-ONLY full receipt to {args.out} ({args.out.stat().st_size} B); "
            f"NO production Receipt A emitted.",
            file=sys.stderr,
            flush=True,
        )
        if args.emit_b64_stdout:
            emit_paced_b64_gz(gz_full, begin_marker="BEGIN_C3C_RECEIPT_GZ_B64", end_marker="END_C3C_RECEIPT_GZ_B64")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
