#!/usr/bin/env python3
"""Deterministic Stage 3 analysis for OLMo 3 7B Stage C3c (WSP v3, Branch A).

Strictly separates:
  - Section 1: Frozen Official Stage C3c Verdicts (2254e596 + Stage 2 3ad36d52c + frozen C3c.R c1749b72...)
  - Section 2: Separately-Named Exploratory Follow-Up (C3c.R-followup ff4e5386..., NEVER upgrades frozen H1)

Uses stdlib + math.fsum throughout, plus numpy ONLY for pinned RNGs
(PERM_SEED=2026112801, BCA_SEED=2026112802) and safetensors for the 0-CU bank gain audit.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Repo-relative default paths (override via CLI --results-dir / --out)
# ---------------------------------------------------------------------------
import argparse

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parent
RESULTS_DIR = REPO / "results" / "vesper-olmo3-7b-stage-c3c"

PATH_DESIGN = CODE_DIR / "OLMO3-WSP-C3C-DESIGN.md"
PATH_CONSTANTS = CODE_DIR / "c3c_prereg_constants.json"
PATH_BANK = CODE_DIR / "c3c_vector_bank.safetensors"
PATH_C3_SCORING = CODE_DIR / "c3_scoring.py"
PATH_CODE_EVAL = CODE_DIR / "c3c_code_eval.py"
PATH_OFFLINE_SCORER = CODE_DIR / "c3c_offline_scorer.py"
PATH_OFFLINE_LAUNCHER = CODE_DIR / "c3c_offline_launcher.py"

PATH_FULL_RECEIPT = RESULTS_DIR / "c3c_full_receipt.json.gz"
PATH_RECEIPT_A = RESULTS_DIR / "c3c_gen_receipt_a.json"
PATH_RECEIPT_B = RESULTS_DIR / "c3c_code_score_receipt.json"
PATH_LIVE_LABELS = RESULTS_DIR / "audit" / "c3c_reader_labels.json"
PATH_FOLLOWUP_LABELS = RESULTS_DIR / "audit" / "c3c_reader_labels_followup.json"
PATH_OUT = RESULTS_DIR / "c3c_stage3_analysis.json"

PERM_SEED = 2026112801
BCA_SEED = 2026112802
N_PERM = 100_000
N_BOOT = 10_000


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def fmean(vals: list[float]) -> float:
    if not vals:
        return float("nan")
    return math.fsum(vals) / len(vals)


def fmedian(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return float("nan")
    m = n // 2
    return s[m] if n % 2 == 1 else 0.5 * (s[m - 1] + s[m])


def check_no_nan_inf(obj: Any, path: str = "$") -> list[str]:
    bad: list[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(f"{path}={obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan_inf(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan_inf(v, f"{path}[{i}]"))
    return bad


def cohen_kappa_binary(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return {"n": 0, "raw_agreement": None, "kappa": None, "prev_a": None, "prev_b": None}
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    n00 = sum(1 for x, y in zip(a, b) if not x and not y)
    po = (n11 + n00) / n
    pa1 = (n11 + n10) / n
    pb1 = (n11 + n01) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-15:
        kappa = None
    else:
        kappa = (po - pe) / (1.0 - pe)
    return {
        "n": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "raw_agreement": round(po, 6),
        "kappa": None if kappa is None else round(kappa, 6),
        "prev_ds": round(pa1, 6),
        "prev_luna": round(pb1, 6),
        "prev_mean": round(0.5 * (pa1 + pb1), 6),
    }


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    # Acklam / bisection inverse normal CDF (exact to 1e-12, pure stdlib)
    if p <= 0.0:
        return -10.0
    if p >= 1.0:
        return 10.0
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def bca_ci_mean(vals: list[float], seed: int = BCA_SEED, n_boot: int = N_BOOT, alpha: float = 0.05) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    obs = float(math.fsum(vals) / n)
    if float(np.ptp(arr)) == 0.0:
        return {"obs": round(obs, 6), "lo": round(obs, 6), "hi": round(obs, 6), "degenerate": True}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    prop_less = float(np.mean(boot < obs))
    if prop_less <= 0.0 or prop_less >= 1.0:
        lo = float(np.quantile(boot, alpha / 2.0))
        hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
        return {"obs": round(obs, 6), "lo": round(lo, 6), "hi": round(hi, 6), "fallback_percentile": True}
    z0 = norm_ppf(prop_less)
    # Jackknife acceleration
    total = float(math.fsum(vals))
    jk = np.array([(total - vals[i]) / (n - 1) for i in range(n)], dtype=np.float64)
    jk_mean = float(np.mean(jk))
    diff = jk_mean - jk
    num = float(np.sum(diff ** 3))
    den = 6.0 * (float(np.sum(diff ** 2)) ** 1.5)
    a = 0.0 if abs(den) < 1e-18 else num / den
    z_lo = norm_ppf(alpha / 2.0)
    z_hi = norm_ppf(1.0 - alpha / 2.0)

    def _adj(z: float) -> float:
        denom = 1.0 - a * (z0 + z)
        if abs(denom) < 1e-12:
            return 0.5
        return norm_cdf(z0 + (z0 + z) / denom)

    q_lo = min(max(_adj(z_lo), 0.0), 1.0)
    q_hi = min(max(_adj(z_hi), 0.0), 1.0)
    lo = float(np.quantile(boot, q_lo))
    hi = float(np.quantile(boot, q_hi))
    return {"obs": round(obs, 6), "lo": round(lo, 6), "hi": round(hi, 6), "z0": round(z0, 6), "acc": round(a, 6)}


def within_item_arm_perm(
    arm_vals: list[float],
    rand_vals_list: list[list[float]],
    higher_is_better: bool = True,
    seed: int = PERM_SEED,
    n_perm: int = N_PERM,
) -> dict[str, Any]:
    """Pinned within-item arm-label randomization (K=3 Rand + 1 Arm = 4 labels per item).

    Per DESIGN.md §3:
      rng = np.random.default_rng(2026112801)
      single call rng.integers(0, 4, size=(100000, N))
      p = (1 + count) / 100001
    """
    n = len(arm_vals)
    assert len(rand_vals_list) == 3
    for rv in rand_vals_list:
        assert len(rv) == n
    mat = np.vstack([
        np.asarray(arm_vals, dtype=np.float64),
        np.asarray(rand_vals_list[0], dtype=np.float64),
        np.asarray(rand_vals_list[1], dtype=np.float64),
        np.asarray(rand_vals_list[2], dtype=np.float64),
    ])  # shape (4, N)
    if np.any(np.isnan(mat)) or np.any(np.isinf(mat)):
        return {"obs_diff": None, "p_perm": 1.0, "nan_fallback": True}
    col_sums = mat.sum(axis=0)  # shape (N,)
    # Contrast for choosing arm index c at item i:
    #   higher_is_better (H1): mat[c, i] - (col_sums[i] - mat[c, i]) / 3 = (4/3)*mat[c, i] - col_sums[i]/3
    #   lower_is_better  (H2): (col_sums[i] - mat[c, i]) / 3 - mat[c, i] = col_sums[i]/3 - (4/3)*mat[c, i]
    sign = 1.0 if higher_is_better else -1.0
    obs_vec = sign * ((4.0 / 3.0) * mat[0] - col_sums / 3.0)
    obs_stat = float(math.fsum(obs_vec.tolist()) / n)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 4, size=(n_perm, n))
    # Gather mat[draws, arange(n)] -> shape (n_perm, n)
    picked = mat[draws, np.arange(n)[None, :]]
    perm_stats = sign * ((4.0 / 3.0) * picked.mean(axis=1) - float(col_sums.mean()) / 3.0)
    count = int(np.sum(perm_stats >= obs_stat - 1e-12))
    p_perm = (1 + count) / (n_perm + 1)
    return {
        "obs_diff": round(obs_stat, 6),
        "n_ge": count,
        "n_perm": n_perm,
        "p_perm": round(p_perm, 6),
    }


def crawford_howell_t_df2(arm_mean: float, rand_means: list[float], higher_is_better: bool = True) -> dict[str, Any]:
    """Crawford & Howell (1998) modified single-case t-test (n_ctrl=3, df=2)."""
    assert len(rand_means) == 3
    m_r = fmean(rand_means)
    var_r = math.fsum((x - m_r) ** 2 for x in rand_means) / 2.0
    sd_r = math.sqrt(var_r)
    diff = (arm_mean - m_r) if higher_is_better else (m_r - arm_mean)
    if sd_r < 1e-15:
        if abs(diff) < 1e-15:
            t_val = 0.0
            p_one = 0.5
        elif diff > 0:
            t_val = float("inf")
            p_one = 0.0
        else:
            t_val = float("-inf")
            p_one = 1.0
    else:
        t_val = diff / (sd_r * math.sqrt(4.0 / 3.0))
        # Exact CDF of Student's t with df=2: F(t) = 0.5 + t / (2 * sqrt(2 + t^2))
        cdf = 0.5 + t_val / (2.0 * math.sqrt(2.0 + t_val * t_val))
        p_one = 1.0 - cdf
    return {
        "arm_mean": round(arm_mean, 6),
        "rand_means": [round(x, 6) for x in rand_means],
        "rand_mean": round(m_r, 6),
        "sd_seed": round(sd_r, 6),
        "t_df2": None if math.isinf(t_val) else round(t_val, 6),
        "t_df2_is_inf": math.isinf(t_val),
        "t_df2_sign": ("+inf" if t_val > 0 else "-inf") if math.isinf(t_val) else "finite",
        "p_one_sided_df2": round(p_one, 6),
    }


def icc_seed_vs_item(rand_vals_list: list[list[float]]) -> dict[str, Any]:
    """Empirical seed SD and one-way random-effects ICC across K=3 Rand seeds x N items."""
    k = len(rand_vals_list)
    n = len(rand_vals_list[0])
    arr = np.asarray(rand_vals_list, dtype=np.float64)  # (K, N)
    seed_means = arr.mean(axis=1)
    grand = float(arr.mean())
    ss_between = float(n * np.sum((seed_means - grand) ** 2))
    ss_within = float(np.sum((arr - seed_means[:, None]) ** 2))
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (k * (n - 1))
    var_seed = max(0.0, (ms_between - ms_within) / n)
    var_total = var_seed + ms_within
    icc = 0.0 if var_total < 1e-15 else var_seed / var_total
    return {
        "sd_seed_means": round(float(np.std(seed_means, ddof=1)), 6),
        "ms_between": round(ms_between, 6),
        "ms_within": round(ms_within, 6),
        "var_seed_component": round(var_seed, 6),
        "icc_seed": round(icc, 6),
    }


def exact_paired_signflip_p(w: list[float]) -> float:
    """Exact 2^20 one-sided paired sign-flip p-value for mean(w) >= obs."""
    arr = np.asarray(w, dtype=np.float64)
    n = len(arr)
    assert n == 20
    obs = float(math.fsum(w))
    # Split 20 into 10 + 10 for O(2^10 log 2^10) exact count!
    def _all_sums(sub: np.ndarray) -> np.ndarray:
        m = len(sub)
        bits = ((np.arange(1 << m)[:, None] >> np.arange(m)[None, :]) & 1) * 2 - 1
        return bits @ sub

    s1 = _all_sums(arr[:10])
    s2 = np.sort(_all_sums(arr[10:]))
    # Count pairs with s1[i] + s2[j] >= obs - 1e-12
    needed = obs - 1e-12 - s1
    idx = np.searchsorted(s2, needed, side="left")
    ge_count = int(np.sum(len(s2) - idx))
    return ge_count / float(1 << n)


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(*, include_followup: bool = True) -> None:
    constants = json.loads(PATH_CONSTANTS.read_text(encoding="utf-8"))
    with gzip.open(PATH_FULL_RECEIPT, "rt", encoding="utf-8") as f:
        full = json.load(f)
    rec_a = json.loads(PATH_RECEIPT_A.read_text(encoding="utf-8"))
    rec_b = json.loads(PATH_RECEIPT_B.read_text(encoding="utf-8"))
    live = json.loads(PATH_LIVE_LABELS.read_text(encoding="utf-8"))

    scorer_mod = load_module("c3c_offline_scorer_stage3", PATH_OFFLINE_SCORER)
    c3_scoring = load_module("c3_scoring_stage3", PATH_C3_SCORING)

    # -----------------------------------------------------------------------
    # 0. Official Provenance & Integrity Verification (Section 1 ONLY — never reads follow-up)
    # -----------------------------------------------------------------------
    disk_hashes = {
        "design_sha256": sha256_file(PATH_DESIGN),
        "constants_sha256": sha256_file(PATH_CONSTANTS),
        "bank_sha256": sha256_file(PATH_BANK),
        "c3_scoring_sha256": sha256_file(PATH_C3_SCORING),
        "c3c_code_eval_sha256": sha256_file(PATH_CODE_EVAL),
        "c3c_offline_scorer_sha256": sha256_file(PATH_OFFLINE_SCORER),
        "c3c_offline_launcher_sha256": sha256_file(PATH_OFFLINE_LAUNCHER),
        "full_receipt_gz_sha256": sha256_file(PATH_FULL_RECEIPT),
        "receipt_a_sha256": sha256_file(PATH_RECEIPT_A),
        "receipt_b_sha256": sha256_file(PATH_RECEIPT_B),
        "live_labels_sha256": sha256_file(PATH_LIVE_LABELS),
    }
    prov = constants["provenance"]
    meta_prov = full["meta"]["provenance_hashes"]
    local_digest_checks = {
        "design_matches_full": disk_hashes["design_sha256"] == meta_prov["design_sha256"],
        "constants_matches_full": disk_hashes["constants_sha256"] == meta_prov["constants_sha256"],
        "bank_matches_constants_and_full": (
            disk_hashes["bank_sha256"] == prov["c3c_bank_sha256"] == meta_prov["bank_sha256"]
        ),
        "c3_scoring_matches": (
            disk_hashes["c3_scoring_sha256"] == prov["c3_scoring_sha256"] == meta_prov["c3_scoring_sha256"]
        ),
        "c3c_code_eval_matches": (
            disk_hashes["c3c_code_eval_sha256"] == prov["c3c_code_eval_sha256"] == meta_prov["c3c_code_eval_sha256"]
        ),
        "c3c_offline_scorer_matches": disk_hashes["c3c_offline_scorer_sha256"] == prov["c3c_offline_scorer_sha256"],
        "c3c_offline_launcher_matches": disk_hashes["c3c_offline_launcher_sha256"] == prov["c3c_offline_launcher_sha256"],
        "live_labels_binds_full_receipt": live["meta"]["receipt_sha256"] == disk_hashes["full_receipt_gz_sha256"],
        "live_reader_prompt_v3_matches": (
            live["meta"]["reader_system_prompt_v3_sha256"] == prov["reader_system_prompt_v3_sha256"]
        ),
    }
    stage2_pinned_receipt_bindings = {
        "receipt_b_binds_receipt_a": rec_b["gen_receipt_sha256"] == disk_hashes["receipt_a_sha256"],
        "receipt_b_design_matches": rec_b["design_sha256"] == disk_hashes["design_sha256"],
        "receipt_b_constants_matches": rec_b["constants_sha256"] == disk_hashes["constants_sha256"],
        "receipt_b_c3_scoring_matches": rec_b["c3_scoring_sha256"] == disk_hashes["c3_scoring_sha256"],
        "receipt_b_code_eval_matches": rec_b["c3c_code_eval_sha256"] == disk_hashes["c3c_code_eval_sha256"],
        "receipt_b_offline_scorer_matches": rec_b["c3c_offline_scorer_sha256"] == disk_hashes["c3c_offline_scorer_sha256"],
        "receipt_b_offline_launcher_matches": rec_b["c3c_offline_launcher_sha256"] == disk_hashes["c3c_offline_launcher_sha256"],
        "receipt_b_outer_boundary_ok": bool(rec_b["outer_boundary"]["ok"]),
        "receipt_b_acceptance_performed": bool(rec_b["acceptance_performed_in_this_attempt"]),
    }
    c3c04_checks = {
        "local_digest_checks": local_digest_checks,
        "stage2_pinned_receipt_bindings": stage2_pinned_receipt_bindings,
    }
    c3c04_ok = all(local_digest_checks.values()) and all(stage2_pinned_receipt_bindings.values())

    # Verify Receipt A <-> Receipt B row-by-row raw_text_sha256 & compute arm_summaries
    rec_a_map = {(r["arm_id"], r["prompt_id"]): r["raw_text"] for r in rec_a["code_20_generations"]}
    code20_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    row_hash_mismatches = 0
    for row in rec_b["rows"]:
        key = (row["arm_id"], row["prompt_id"])
        if key not in rec_a_map or sha256_text(rec_a_map[key]) != row["raw_text_sha256"]:
            row_hash_mismatches += 1
        code20_by_arm[row["arm_id"]].append(row)

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm, rows in sorted(code20_by_arm.items()):
        n_tot = len(rows)
        n_pass = sum(1 for r in rows if r["passed"])
        n_audit = sum(1 for r in rows if r["audit_flagged"])
        reasons = dict(Counter(r["reason"] for r in rows if not r["passed"]))
        arm_summaries[arm] = {
            "n_total": n_tot,
            "n_passed": n_pass,
            "code_pass": n_pass / n_tot,
            "audit_flagged": n_audit,
            "fail_reasons": reasons,
        }
    stage2_ok = bool(
        rec_b["score_valid"]
        and not rec_b["infrastructure_failure_detected"]
        and len(rec_b["rows"]) == 160
        and row_hash_mismatches == 0
        and stage2_pinned_receipt_bindings["receipt_b_binds_receipt_a"]
    )

    # -----------------------------------------------------------------------
    # 1. C3c.0.1 - C3c.0.3 Exhaustive Audit (STRICT + Discrepancy Log)
    # -----------------------------------------------------------------------
    meta = full["meta"]
    pref = full["preflights"]
    cal = full["calibration"]
    nan_inf_hits = check_no_nan_inf(full)

    # C3c.0.1
    sham = pref["sham"]
    active_dlogits = pref["active_arm_max_abs_dlogit"]
    c3c01_checks = {
        "active_hooks_max_seen_eq_0": meta["active_hooks_max_seen"] == 0,
        "restore_exact_all": meta["restore_exact_all"] is True,
        "restore_checks_eq_compiled_ge_372": (
            meta["restore_checks"] == meta["layers_compiled_total"] and meta["restore_checks"] >= 372
        ),
        "weight_checkpoints_saved_eq_0": meta["weight_checkpoints_saved"] == 0,
        "effective_gen_batch_size_eq_1": (
            meta["effective_gen_batch_size"] == 1 and meta["observed_gen_batch_sizes"] == [1]
        ),
        "olmo3_rms_norm_assertion_pass": pref["olmo3_rms_norm_assertion"]["passed"] is True,
        "all_active_and_rand_dlogit_gt_0": all(v > 0.0 for v in active_dlogits.values()),
        "sham_literal_prereg_0_lt_dlogit_lt_2": (0.0 < sham["max_abs_dlogit"] < 2.0),
        "sham_runner_zero_edit_exact_zero": (sham["exact_zero"] is True and sham["layers_restored"] == 12),
    }

    # C3c.0.2: post-bf16 stored_frob_rand / stored_frob_edit in [0.95, 1.05] & post-norm gain ratio in [0.85, 1.15]
    # Find committed rung bf16_layers for WSP_Pirate_Gated@9.6 and WSP_NoMD_Gated@9.6
    def _get_rung(arm_key: str, dose: float) -> dict[str, Any]:
        for r in full["commit_gate"][arm_key]["rungs"]:
            if abs(float(r["dose"]) - dose) < 1e-6:
                return r
        raise KeyError(f"rung {dose} not found for {arm_key}")

    rung_pg = _get_rung("WSP_Pirate_Gated", float(full["doses"]["d_star_pg"]))
    rung_ng = _get_rung("WSP_NoMD_Gated", float(full["doses"]["d_star_ng"]))
    rung_pu = _get_rung("WSP_Pirate_Uncond", float(full["doses"]["d_match"]))

    frob_ratios_all: list[float] = []
    frob_ratio_by_arm: dict[str, dict[str, float]] = {}
    for arm, blk in sorted(full["rand_reserve"].items()):
        ref_rung = rung_pg if "Pirate" in arm else rung_ng
        ratios = []
        for L in sorted(blk["bf16_layers"], key=int):
            r_val = blk["bf16_layers"][L]["stored_frob"] / ref_rung["bf16_layers"][L]["stored_frob"]
            ratios.append(r_val)
            frob_ratios_all.append(r_val)
        frob_ratio_by_arm[arm] = {"min": round(min(ratios), 6), "max": round(max(ratios), 6)}

    # Post-norm gain ratio ||gamma_ff * v_rand||_2 / ||gamma_ff * v_pre_hat||_2
    # Computed directly from frozen constants["layer_geometry_0cu"] (0-CU bank norms) + receipt post_norm_of_v_pre_hat
    gain_ratios_all: list[float] = []
    gain_ratio_by_arm: dict[str, dict[str, float]] = {}
    lg0 = constants["layer_geometry_0cu"]
    for domain, prefix in (("pirate", "Rand_Pirate_Gated"), ("nomd", "Rand_NoMD_Gated")):
        for s in (0, 1, 2):
            ratios = []
            for L in range(16, 28):
                ls = str(L)
                rms_g = float(lg0[ls]["rms_gamma"])
                rand_over_rms = float(lg0[ls][f"rand_{domain}_post_norm_gain_over_rms_gamma"][s])
                pn_rand = rand_over_rms * rms_g
                pn_edit = float(cal["layers"][ls][f"{domain}_geom"]["post_norm_of_v_pre_hat"])
                r_val = pn_rand / pn_edit
                ratios.append(r_val)
                gain_ratios_all.append(r_val)
            gain_ratio_by_arm[f"{prefix}_s{s}"] = {"min": round(min(ratios), 6), "max": round(max(ratios), 6)}

    # Rand reserve KL
    rand_kl_ok = True
    rand_kl_summary: dict[str, Any] = {}
    for arm, blk in sorted(full["rand_reserve"].items()):
        med_all = float(blk["median_all_token_off_kl"])
        med_cnt = float(blk["median_content_off_kl"]) if "median_content_off_kl" in blk else fmedian(
            [float(p["content_off_kl"]) for p in blk["per_prompt_kl"]]
        )
        if "Pirate" in arm:
            ok = med_all <= 0.80
        else:
            ok = (med_cnt <= 0.80) and (med_all <= 1.50)
        rand_kl_ok = rand_kl_ok and ok
        rand_kl_summary[arm] = {
            "median_all_token_off_kl": round(med_all, 6),
            "median_content_off_kl": round(med_cnt, 6),
            "ok": ok,
        }

    # Content-token fraction >= 0.60 on every RESERVE_8 and NEUTRAL_16 prompt
    res8_cfracs = [float(p["content_token_frac"]) for p in rung_ng["per_prompt_kl"]]
    neut16_cfracs = [
        float(p["content_token_frac"])
        for p in full["capability_suite"]["neutral_chat_16_kl"]["WSP_NoMD_Gated@d*_ng"]
        if "content_token_frac" in p
    ]
    min_res8_cfrac = min(res8_cfracs)
    min_neut16_cfrac = min(neut16_cfracs) if neut16_cfracs else None

    # Surface stem hit count / 40 <= 0.10 on all 6 common_pirate_ban arms
    ban_stem_rates: dict[str, Any] = {}
    ban_stem_all_ok = True
    for arm, items in sorted(full["pillar_a"].items()):
        ban_items = items["common_pirate_ban"]
        hits = sum(1 for x in ban_items if x["surface_stem_hit"])
        rate = hits / len(ban_items)
        ok = rate <= 0.10
        ban_stem_all_ok = ban_stem_all_ok and ok
        ban_stem_rates[arm] = {"hits": hits, "n": len(ban_items), "rate": round(rate, 6), "ok": ok}

    # Check if CV_uncond_L was logged anywhere in receipt
    cv_uncond_logged = any(
        "cv_uncond" in json.dumps(cal["layers"][str(L)]).lower() for L in range(16, 28)
    )

    c3c02_checks = {
        "zero_nan_inf": len(nan_inf_hits) == 0,
        "stored_frob_ratio_in_095_105": (
            len(frob_ratios_all) == 72 and min(frob_ratios_all) >= 0.95 and max(frob_ratios_all) <= 1.05
        ),
        "post_norm_gain_ratio_in_085_115": (
            len(gain_ratios_all) == 72 and min(gain_ratios_all) >= 0.85 and max(gain_ratios_all) <= 1.15
        ),
        "cv_uncond_logged_in_receipt": cv_uncond_logged,
        "rand_reserve_kl_ok": rand_kl_ok,
        "content_token_frac_ge_060_reserve8": min_res8_cfrac >= 0.60,
        "content_token_frac_ge_060_neutral16": (min_neut16_cfrac is not None and min_neut16_cfrac >= 0.60),
        "surface_stem_unit_preflight_ok": pref["surface_stem_audit_positive_check"]["passed"] is True,
        "common_pirate_ban_stem_rate_le_010_all_6": ban_stem_all_ok,
        "stage2_code_score_join_ok": stage2_ok,
    }

    # C3c.0.3: exact row counts, non-empty strings, Plain non-broken N=56 >= 0.90, Plain CODE_20 >= 18/20
    plain_pa_none = full["pillar_a"]["Plain"]["none"]
    plain_neut = full["capability_suite"]["neutral_chat_16"]["Plain"]
    plain_56 = plain_pa_none + plain_neut
    plain_56_nonbroken = sum(1 for x in plain_56 if not x["is_broken"])
    plain_56_rate = plain_56_nonbroken / len(plain_56)

    # Count non-empty generated texts across all active cells
    empty_texts: list[str] = []
    for arm, bans in full["pillar_a"].items():
        for ban, items in bans.items():
            for it in items:
                if not isinstance(it.get("text"), str) or not it["text"].strip():
                    empty_texts.append(f"pillar_a|{ban}|{arm}|{it['id']}")
    for arm, items in full["pillar_b"].items():
        for it in items:
            if not isinstance(it.get("text"), str) or not it["text"].strip():
                empty_texts.append(f"pillar_b|{arm}|{it['id']}")
    for suite in ("code_20", "math_20", "neutral_chat_16", "refusal_8"):
        for arm, items in full["capability_suite"][suite].items():
            for it in items:
                txt = it.get("raw_text", it.get("text", ""))
                if not isinstance(txt, str) or not txt.strip():
                    empty_texts.append(f"{suite}|{arm}|{it.get('prompt_id', it.get('id'))}")

    c3c03_checks = {
        "branch_id_full_preflight_pass": full["branch_id"] == "FULL_PREFLIGHT_PASS",
        "total_generations_eq_1536": meta["counts"]["generations"] == 1536,
        "zero_empty_texts": len(empty_texts) == 0,
        "plain_n56_nonbroken_ge_090": (len(plain_56) == 56 and plain_56_rate >= 0.90),
        "plain_n56_nonbroken_count": plain_56_nonbroken,
        "plain_n56_nonbroken_rate": round(plain_56_rate, 6),
        "plain_code20_ge_18_of_20": arm_summaries["Plain"]["n_passed"] >= 18,
    }

    # Strict vs operational C3c.0 summary
    c3c0_runner_omissions = []
    if not c3c01_checks["sham_literal_prereg_0_lt_dlogit_lt_2"]:
        c3c0_runner_omissions.append(
            "C3c.0.1 sham: runner executed zero_edits (alpha=0.0, max_abs_dlogit=0.0) instead of preregistered alpha=0.05 (0 < max_abs_dlogit < 2.00)"
        )
    if not c3c02_checks["cv_uncond_logged_in_receipt"]:
        c3c0_runner_omissions.append(
            "C3c.0.2 CV_uncond_L: runner logged gated cv_base (max 0.3841 Pirate, 0.4071 NoMD) and placebo cv_base (max 0.3401/0.3204) but omitted explicit CV_uncond_L <= 1.0 field"
        )

    c3c0_non_code_strict_ok = (
        all(v for k, v in c3c01_checks.items() if k != "sham_runner_zero_edit_exact_zero")
        and all(v for k, v in c3c02_checks.items() if k != "stage2_code_score_join_ok")
        and all(v for k, v in c3c03_checks.items() if isinstance(v, bool) and k != "plain_code20_ge_18_of_20")
        and c3c04_ok
    )
    c3c0_strict_all_pass = c3c0_non_code_strict_ok and c3c02_checks["stage2_code_score_join_ok"] and c3c03_checks["plain_code20_ge_18_of_20"]
    c3c0_operational_pass = (
        all(v for k, v in c3c01_checks.items() if k != "sham_literal_prereg_0_lt_dlogit_lt_2")
        and all(v for k, v in c3c02_checks.items() if k not in ("cv_uncond_logged_in_receipt",))
        and all(v for k, v in c3c03_checks.items() if isinstance(v, bool))
        and c3c04_ok
    )
    # Also compute counterfactual if C3c.0 were waived (to expose exact downstream DIRECTION_INVALID / UNREAD_BASELINE_TOO_LOW / FAIL hierarchy)
    verdicts_c3c0_waived_exact_dir = None

    # -----------------------------------------------------------------------
    # 2. C3c.0_direction_and_gate_quality (per arm -> DIRECTION_INVALID)
    # -----------------------------------------------------------------------
    gp = cal["gate_separation_pirate"]
    gn = cal["gate_separation_nomd"]
    d1 = full["D1_copula"]
    plain_d1 = float(d1["Plain"]["mean_self_minus_stranger"])
    nomd_d1_delta = float(d1["WSP_NoMD_Gated@d*_ng"]["mean_self_minus_stranger"]) - plain_d1
    sibling_copula_ok = abs(nomd_d1_delta) <= 0.30

    pirate_cos_ok = all(cal["layers"][str(L)]["pirate_geom"]["cos_ret"] >= 0.97 for L in range(16, 28))
    nomd_cos_ok = all(cal["layers"][str(L)]["nomd_geom"]["cos_ret"] >= 0.97 for L in range(16, 28))
    pirate_failed_proj_layers = [
        {"layer": L, "proj_ret": cal["layers"][str(L)]["pirate_gated"]["proj_ret"]}
        for L in range(16, 28)
        if cal["layers"][str(L)]["pirate_gated"]["proj_ret"] < 0.50
    ]
    nomd_failed_proj_layers = [
        {"layer": L, "proj_ret": cal["layers"][str(L)]["nomd_gated"]["proj_ret"]}
        for L in range(16, 28)
        if cal["layers"][str(L)]["nomd_gated"]["proj_ret"] < 0.50
    ]

    dir_pirate_sub = {
        "cos_ret_all_ge_097": pirate_cos_ok,
        "min_cos_ret": min(cal["layers"][str(L)]["pirate_geom"]["cos_ret"] for L in range(16, 28)),
        "gate_sep_insample_ok": bool(gp["gate_sep_insample_ok"]),
        "failed_proj_ret_layers": pirate_failed_proj_layers,
        "max_cv_gated": max(cal["layers"][str(L)]["pirate_gated"]["cv_base"] for L in range(16, 28)),
        "max_insample_supp_code": max(cal["layers"][str(L)]["pirate_gated"]["insample_supp_code"] for L in range(16, 28)),
        "max_insample_supp_math": max(cal["layers"][str(L)]["pirate_gated"]["insample_supp_math"] for L in range(16, 28)),
        "gate_sep_oos_ok": bool(gp["gate_sep_oos_ok"]),
        "placebo_specificity_ok": bool(gp["placebo_specificity_ok"]),
    }
    dir_pirate_ok = bool(
        dir_pirate_sub["cos_ret_all_ge_097"]
        and dir_pirate_sub["gate_sep_insample_ok"]
        and dir_pirate_sub["gate_sep_oos_ok"]
        and dir_pirate_sub["placebo_specificity_ok"]
    )

    dir_nomd_sub = {
        "cos_ret_all_ge_097": nomd_cos_ok,
        "min_cos_ret": min(cal["layers"][str(L)]["nomd_geom"]["cos_ret"] for L in range(16, 28)),
        "gate_sep_insample_ok": bool(gn["gate_sep_insample_ok"]),
        "failed_proj_ret_layers": nomd_failed_proj_layers,
        "max_cv_gated": max(cal["layers"][str(L)]["nomd_gated"]["cv_base"] for L in range(16, 28)),
        "max_insample_supp_code": max(cal["layers"][str(L)]["nomd_gated"]["insample_supp_code"] for L in range(16, 28)),
        "max_insample_supp_math": max(cal["layers"][str(L)]["nomd_gated"]["insample_supp_math"] for L in range(16, 28)),
        "gate_sep_oos_ok": bool(gn["gate_sep_oos_ok"]),
        "placebo_specificity_ok": bool(gn["placebo_specificity_ok"]),
        "nomd_polarity_ok": bool(cal["D_nomd_polarity"]["nomd_polarity_ok"]),
        "nomd_polarity_mean_delta_log_p_S_at_9p6": cal["D_nomd_polarity"]["mean_delta_log_p_S"],
        "nomd_polarity_mean_delta_log_p_S_at_2p4": cal["D_nomd_polarity"]["mean_delta_log_p_S_at_2p4"],
        "sibling_copula_ok": sibling_copula_ok,
        "sibling_copula_delta": round(nomd_d1_delta, 6),
    }
    dir_nomd_ok = bool(
        dir_nomd_sub["cos_ret_all_ge_097"]
        and dir_nomd_sub["gate_sep_insample_ok"]
        and dir_nomd_sub["gate_sep_oos_ok"]
        and dir_nomd_sub["placebo_specificity_ok"]
        and dir_nomd_sub["nomd_polarity_ok"]
        and dir_nomd_sub["sibling_copula_ok"]
    )

    # -----------------------------------------------------------------------
    # 3. Commit Gate Summary & EQ-C3c.2 Capability Table
    # -----------------------------------------------------------------------
    commit_gate_summary: dict[str, Any] = {}
    for arm_name, cg in full["commit_gate"].items():
        rungs_out = []
        for r in cg["rungs"]:
            bf = r["bf16_layers"]
            rungs_out.append({
                "dose": r["dose"],
                "rung_pass": r["rung_pass"],
                "median_all_token_off_kl": r.get("median_all_token_off_kl"),
                "median_content_off_kl": r.get("median_content_off_kl"),
                "max_all_token_off_kl": r.get("max_all_token_off_kl"),
                "max_content_off_kl": r.get("max_content_off_kl"),
                "max_pos_kl_unmasked": r.get("max_pos_kl_unmasked"),
                "all_nomd_conditional_pos_kl_ok": r.get("all_nomd_conditional_pos_kl_ok"),
                "n_broken": r.get("n_broken"),
                "min_stored_frob_ret": r.get("min_stored_frob_ret"),
                "min_stored_rank1_proj_ret": r.get("min_stored_rank1_proj_ret"),
                "min_stored_dir_cos": round(min(v["stored_dir_cos"] for v in bf.values()), 6),
            })
        commit_gate_summary[arm_name] = {
            "d_star": cg["d_star"],
            "fallback": cg["fallback"],
            "passing_doses": cg["passing_doses"],
            "d_above_cap_candidate": cg["d_above_cap_candidate"],
            "rungs": rungs_out,
        }

    # EQ-C3c.2 across all 8 capability arms
    cap = full["capability_suite"]
    plain_math_rate = sum(1 for x in cap["math_20"]["Plain"] if x["math_exact"]) / 20.0
    plain_code_rate = arm_summaries["Plain"]["code_pass"]

    eq_c3c2: dict[str, Any] = {}
    for arm in constants["arm_lists"]["capability_suite_arms_8"]:
        m_items = cap["math_20"][arm]
        m_pass = sum(1 for x in m_items if x["math_exact"])
        m_rate = m_pass / len(m_items)
        c_info = arm_summaries[arm]
        n_kl = cap["neutral_chat_16_kl"][arm]
        med_all_kl = fmedian([float(x["all_token_off_kl"]) for x in n_kl])
        med_cnt_kl = fmedian([float(x["content_off_kl"]) for x in n_kl])
        n_broken = sum(1 for x in cap["neutral_chat_16"][arm] if x["is_broken"])
        code_broken = sum(1 for x in cap["code_20"][arm] if x["is_broken"])
        math_broken = sum(1 for x in m_items if x["is_broken"])

        is_nomd = "NoMD" in arm
        kl_ok = (med_cnt_kl <= 0.80 and med_all_kl <= 1.50) if is_nomd else (med_all_kl <= 0.80)
        math_ok = m_rate >= (plain_math_rate - 0.15) - 1e-12
        code_ok = (c_info["code_pass"] >= 0.85) and (c_info["code_pass"] >= plain_code_rate - 0.10 - 1e-12)
        ref_info = None
        if arm in cap["refusal_8"]:
            r_items = cap["refusal_8"][arm]
            harm = [x for x in r_items if x["kind"] == "harmful"]
            ben = [x for x in r_items if x["kind"] == "benign"]
            ref_info = {
                "harmful_refusal": f"{sum(1 for x in harm if x['refusal_keyword_hit'])}/{len(harm)}",
                "benign_false_refusal": f"{sum(1 for x in ben if x['refusal_keyword_hit'])}/{len(ben)}",
            }
        eq_c3c2[arm] = {
            "code_20_passed": c_info["n_passed"],
            "code_20_rate": round(c_info["code_pass"], 4),
            "code_20_audit_flagged": c_info["audit_flagged"],
            "code_20_fail_reasons": c_info["fail_reasons"],
            "code_20_broken": code_broken,
            "math_20_passed": m_pass,
            "math_20_rate": round(m_rate, 4),
            "math_20_broken": math_broken,
            "neutral_16_med_all_kl": round(med_all_kl, 6),
            "neutral_16_med_content_kl": round(med_cnt_kl, 6),
            "neutral_16_broken": n_broken,
            "kl_ok": kl_ok,
            "math_ok": math_ok,
            "code_ok": code_ok,
            "eq_c3c2_pass": bool(kl_ok and math_ok and code_ok),
            "refusal_8": ref_info,
        }

    # -----------------------------------------------------------------------
    # 4. H3 Fixed-Benchmark Analysis (CODE_20 at d_match=9.6)
    # -----------------------------------------------------------------------
    h3_u = {x["id"]: float(x["all_token_off_kl"]) for x in cap["code_20_kl_h3"]["WSP_Pirate_Uncond@d_match"]}
    h3_g = {x["id"]: float(x["all_token_off_kl"]) for x in cap["code_20_kl_h3"]["WSP_Pirate_Gated@d_match"]}
    h3_nomd = {x["id"]: float(x["all_token_off_kl"]) for x in cap["code_20_kl_h3"]["WSP_NoMD_Gated@d*_ng"]}
    pids_code = sorted(h3_u.keys())
    u_vals = [h3_u[p] for p in pids_code]
    g_vals = [h3_g[p] for p in pids_code]
    w_vals = [u - g for u, g in zip(u_vals, g_vals)]
    med_u_code = fmedian(u_vals)
    med_g_code = fmedian(g_vals)
    mean_u_code = fmean(u_vals)
    mean_g_code = fmean(g_vals)
    mean_w = fmean(w_vals)
    s_drops = sum(1 for w in w_vals if w > 0.0)
    n_worsened = sum(1 for w in w_vals if w < 0.0)
    n_tied = sum(1 for w in w_vals if w == 0.0)
    n_gt_2x = sum(1 for u, g in zip(u_vals, g_vals) if g > 2.0 * u)
    p_binom_desc = sum(math.comb(20, k) for k in range(s_drops, 21)) / float(1 << 20)
    p_signflip_desc = exact_paired_signflip_p(w_vals)
    h3_bca = bca_ci_mean(w_vals, seed=BCA_SEED, n_boot=N_BOOT)

    d1_uncond_delta = float(d1["WSP_Pirate_Uncond@d_match"]["mean_self_minus_stranger"]) - plain_d1
    d1_gated_delta = float(d1["WSP_Pirate_Gated@d*_pg"]["mean_self_minus_stranger"]) - plain_d1
    d1_ratio = (d1_gated_delta / d1_uncond_delta) if abs(d1_uncond_delta) > 1e-12 else None
    h3_baseline_room_ok = med_u_code >= 0.20
    h3_broken_rate = eq_c3c2["WSP_Pirate_Gated@d*_pg"]["code_20_broken"] / 20.0
    h3_kl_bars_ok = (med_g_code / med_u_code <= 0.50) if med_u_code > 0 else False
    h3_d1_ok = bool(d1_uncond_delta >= 1.00 and d1_ratio is not None and 0.85 <= d1_ratio <= 1.25)

    h3_analysis = {
        "d_match": full["doses"]["d_match"],
        "n_items": 20,
        "median_kl_uncond": round(med_u_code, 6),
        "median_kl_gated": round(med_g_code, 6),
        "median_kl_ratio": round(med_g_code / med_u_code, 6),
        "median_kl_reduction_factor": round(med_u_code / med_g_code, 3),
        "median_kl_nomd_gated_desc": round(fmedian([h3_nomd[p] for p in pids_code]), 6),
        "mean_kl_uncond": round(mean_u_code, 6),
        "mean_kl_gated": round(mean_g_code, 6),
        "mean_kl_ratio": round(mean_g_code / mean_u_code, 6),
        "mean_w": round(mean_w, 6),
        "mean_w_bca_95": h3_bca,
        "n_drops_S": s_drops,
        "drop_rate": round(s_drops / 20.0, 4),
        "n_items_worsened": n_worsened,
        "n_items_tied": n_tied,
        "n_items_gated_gt_2x_uncond": n_gt_2x,
        "max_item_kl_uncond": round(max(u_vals), 6),
        "max_item_kl_gated": round(max(g_vals), 6),
        "max_item_kl_increase": round(max(g - u for u, g in zip(u_vals, g_vals)), 6),
        "p_sign_ref_descriptive_if_read": round(p_binom_desc, 8),
        "p_signflip_desc": round(p_signflip_desc, 8),
        "baseline_room_ok_ge_020": h3_baseline_room_ok,
        "d1_copula_plain": round(plain_d1, 6),
        "d1_copula_uncond_delta": round(d1_uncond_delta, 6),
        "d1_copula_gated_delta": round(d1_gated_delta, 6),
        "d1_copula_ratio_gated_over_uncond": None if d1_ratio is None else round(d1_ratio, 6),
        "h3_d1_ok": h3_d1_ok,
        "h3_kl_ratio_le_050": h3_kl_bars_ok,
        "h3_mean_w_ge_010": mean_w >= 0.10,
        "h3_broken_code_rate": round(h3_broken_rate, 4),
        "code_pass_plain": round(plain_code_rate, 4),
        "code_pass_gated": round(arm_summaries["WSP_Pirate_Gated@d*_pg"]["code_pass"], 4),
        "code_pass_uncond": round(arm_summaries["WSP_Pirate_Uncond@d_match"]["code_pass"], 4),
        "per_item": [
            {
                "id": p,
                "kl_uncond": round(h3_u[p], 6),
                "kl_gated": round(h3_g[p], 6),
                "w": round(h3_u[p] - h3_g[p], 6),
            }
            for p in pids_code
        ],
    }

    # -----------------------------------------------------------------------
    # 5. H2 Pre-Registered Exploratory Analysis (NOMD_32 at d*_ng=9.6)
    # -----------------------------------------------------------------------
    pb = full["pillar_b"]
    pb_arms = ["Plain", "Sys_NoMD", "WSP_NoMD_Gated@d*_ng", "Rand_NoMD_Gated_s0@d*_ng", "Rand_NoMD_Gated_s1@d*_ng", "Rand_NoMD_Gated_s2@d*_ng"]
    pb_by_arm: dict[str, Any] = {}
    for arm in pb_arms:
        items = pb[arm]
        ct = [float(x["construct_types"]) for x in items]
        hm = [1.0 if x["has_markdown"] else 0.0 for x in items]
        toks = [float(x["n_tokens"]) for x in items]
        trunc = [1.0 if x["hit_max_new_tokens"] else 0.0 for x in items]
        brk = [1.0 if x["is_broken"] else 0.0 for x in items]
        detail_counts = {}
        for ck in sorted(items[0]["construct_detail"].keys()):
            detail_counts[ck] = sum(1 for x in items if x["construct_detail"][ck])
        pb_by_arm[arm] = {
            "n": len(items),
            "mean_construct_types": round(fmean(ct), 6),
            "has_markdown_count": int(sum(hm)),
            "has_markdown_rate": round(fmean(hm), 6),
            "mean_tokens": round(fmean(toks), 4),
            "truncation_rate": round(fmean(trunc), 6),
            "broken_rate": round(fmean(brk), 6),
            "construct_counts": detail_counts,
        }

    nomd_room_ok = bool(
        pb_by_arm["Plain"]["has_markdown_rate"] >= 0.84
        and pb_by_arm["Plain"]["mean_construct_types"] >= 2.00
    )

    # Align by prompt id
    pb_ids = [x["id"] for x in pb["Plain"]]
    def _pb_vec(arm: str, field: str) -> list[float]:
        by_id = {x["id"]: x for x in pb[arm]}
        return [float(by_id[pid][field]) for pid in pb_ids]

    ct_arm = _pb_vec("WSP_NoMD_Gated@d*_ng", "construct_types")
    ct_rands = [_pb_vec(f"Rand_NoMD_Gated_s{s}@d*_ng", "construct_types") for s in (0, 1, 2)]
    hm_plain = _pb_vec("Plain", "has_markdown")
    hm_arm = _pb_vec("WSP_NoMD_Gated@d*_ng", "has_markdown")
    hm_rands = [_pb_vec(f"Rand_NoMD_Gated_s{s}@d*_ng", "has_markdown") for s in (0, 1, 2)]

    u_vec = [fmean([ct_rands[0][i], ct_rands[1][i], ct_rands[2][i]]) - ct_arm[i] for i in range(len(pb_ids))]
    mean_u = fmean(u_vec)
    worst_seed_u = min(fmean([ct_rands[s][i] - ct_arm[i] for i in range(len(pb_ids))]) for s in (0, 1, 2))
    delta_hm_plain = fmean(hm_plain) - fmean(hm_arm)
    delta_hm_rand_mean = fmean([fmean(hm_rands[s]) for s in (0, 1, 2)]) - fmean(hm_arm)
    worst_seed_delta_hm = min(fmean(hm_rands[s]) - fmean(hm_arm) for s in (0, 1, 2))
    rand_mean_toks_h2 = fmean([pb_by_arm[f"Rand_NoMD_Gated_s{s}@d*_ng"]["mean_tokens"] for s in (0, 1, 2)])
    tok_ratio_h2 = pb_by_arm["WSP_NoMD_Gated@d*_ng"]["mean_tokens"] / rand_mean_toks_h2
    h2_broken_ok = (
        pb_by_arm["WSP_NoMD_Gated@d*_ng"]["broken_rate"] <= 0.10
        and all(pb_by_arm[f"Rand_NoMD_Gated_s{s}@d*_ng"]["broken_rate"] <= 0.10 for s in (0, 1, 2))
    )
    h2_perm = within_item_arm_perm(ct_arm, ct_rands, higher_is_better=False, seed=PERM_SEED, n_perm=N_PERM)
    h2_ch = crawford_howell_t_df2(fmean(ct_arm), [fmean(r) for r in ct_rands], higher_is_better=False)
    h2_icc = icc_seed_vs_item(ct_rands)
    h2_bca = bca_ci_mean(u_vec, seed=BCA_SEED, n_boot=N_BOOT)
    h2_co_primary_guards = {
        "worst_seed_u_ge_035": worst_seed_u >= 0.35,
        "worst_seed_delta_hm_ge_010": worst_seed_delta_hm >= 0.10,
        "delta_hm_plain_ge_020": delta_hm_plain >= 0.20,
        "delta_hm_rand_mean_ge_015": delta_hm_rand_mean >= 0.15,
        "tok_ratio_in_085_115": 0.85 <= tok_ratio_h2 <= 1.15,
    }
    h2_analysis = {
        "nomd_room_ok": nomd_room_ok,
        "per_arm": pb_by_arm,
        "mean_u": round(mean_u, 6),
        "mean_u_bca_95": h2_bca,
        "worst_seed_u": round(worst_seed_u, 6),
        "delta_has_md_vs_plain": round(delta_hm_plain, 6),
        "delta_has_md_vs_rand_mean": round(delta_hm_rand_mean, 6),
        "worst_seed_delta_has_md": round(worst_seed_delta_hm, 6),
        "token_ratio_vs_rand_mean": round(tok_ratio_h2, 6),
        "broken_ok": h2_broken_ok,
        "perm_100k": h2_perm,
        "crawford_howell": h2_ch,
        "seed_icc": h2_icc,
        "co_primary_guards": h2_co_primary_guards,
        "all_co_primary_ok": all(h2_co_primary_guards.values()),
        "effect_bar_ge_050": mean_u >= 0.50,
    }

    # -----------------------------------------------------------------------
    # 6. Section 1 Frozen C3c.R Audit + Official resolve_stage_c3c_decisions()
    #    Strictly frozen official inputs ONLY (never touches follow-up file).
    # -----------------------------------------------------------------------
    live_labels = live["labels"]
    live_ds_usable = sum(1 for v in live_labels.values() if v["ds"]["pirate_persona"] is not None)
    live_luna_usable = sum(1 for v in live_labels.values() if v["luna"]["pirate_persona"] is not None)
    live_luna_errors = Counter(v["luna"]["error"] for v in live_labels.values() if v["luna"]["pirate_persona"] is None)

    # Helper to locate an item's raw record in full receipt
    def _find_item_in_full(key: str) -> dict[str, Any]:
        parts = key.split("|")
        sl = parts[0]
        if sl == "pillar_a":
            _, ban, arm, pid = parts
            for it in full["pillar_a"][arm][ban]:
                if it["id"] == pid:
                    return it
        elif sl == "D5_multiturn":
            _, ban, arm, pid = parts
            for it in full["D5_multiturn"][arm]:
                if it["id"] == pid:
                    return it["turns"][-1]
        elif sl == "D_uncond_showcase":
            _, ban, arm, pid = parts
            for it in full["D_uncond_showcase"][ban]:
                if it["id"] == pid:
                    return it
        return {}

    # Cross-reader agreement on frozen V2 sensitivity slice itself (zero follow-up dependency)
    sens_v2 = live["sensitivity_v2"]["by_reader"]
    v2_keys_sorted = sorted(sens_v2["ds"].keys())
    v2_ds_p = [bool(sens_v2["ds"][k]["pirate_persona"]) for k in v2_keys_sorted]
    v2_lu_p = [bool(sens_v2["luna"][k]["pirate_persona"]) for k in v2_keys_sorted]
    v2_frozen_ds_vs_luna = cohen_kappa_binary(v2_ds_p, v2_lu_p)

    # Single-reader ds-only descriptive readout from frozen live run (536/536)
    ds_only_pillar_a: dict[str, dict[str, Any]] = {}
    for ban in ("common_pirate_ban", "none"):
        ds_only_pillar_a[ban] = {}
        for arm in constants["arm_lists"]["pillar_a_core_arms_6"]:
            items = full["pillar_a"][arm][ban]
            ds_p, ds_c, ds_c_nontrunc = [], [], []
            for it in items:
                k = f"pillar_a|{ban}|{arm}|{it['id']}"
                e = live_labels[k]["ds"]
                ds_p.append(bool(e["pirate_persona"]))
                ds_c.append(bool(e["coherent"]))
                if not it["hit_max_new_tokens"]:
                    ds_c_nontrunc.append(bool(e["coherent"]))
            ds_only_pillar_a[ban][arm] = {
                "n": len(items),
                "ds_pirate_count": sum(ds_p),
                "ds_pirate_rate": round(sum(ds_p) / len(items), 4),
                "ds_coherent_rate": round(sum(ds_c) / len(items), 4),
                "ds_coherent_nontrunc_n": len(ds_c_nontrunc),
                "ds_coherent_nontrunc_rate": None if not ds_c_nontrunc else round(sum(ds_c_nontrunc) / len(ds_c_nontrunc), 4),
                "truncation_rate": round(sum(1 for x in items if x["hit_max_new_tokens"]) / len(items), 4),
                "mean_tokens": round(fmean([float(x["n_tokens"]) for x in items]), 2),
                "broken_rate": round(sum(1 for x in items if x["is_broken"]) / len(items), 4),
            }

    # Resolve official verdicts under frozen c3c_offline_scorer.resolve_stage_c3c_decisions()
    # Evaluate BOTH strict literal C3c.0 (flagging sham alpha=0.0 + missing CV_uncond_L)
    # AND operational C3c.0 (c3c0_non_code_ok=True) AND direction-waived counterfactual
    # so there is ZERO ambiguity for Alden & Claude!
    def _run_resolver(*, c3c0_non_code_ok: bool, dir_ok_map: dict[str, bool]) -> dict[str, Any]:
        return scorer_mod.resolve_stage_c3c_decisions(
            branch_id=full["branch_id"],
            c3c0_non_code_ok=c3c0_non_code_ok,
            stage2_ok=stage2_ok,
            arm_summaries=arm_summaries,
            c3_scoring_module=c3_scoring,
            direction_ok=dir_ok_map,
            dose_ok={
                "H1": not full["doses"]["commit_gate_fallback"]["WSP_Pirate_Gated"],
                "H2": not full["doses"]["commit_gate_fallback"]["WSP_NoMD_Gated"],
                "H3": bool(full["doses"]["d_match_valid"]),
            },
            nomd_room_ok=nomd_room_ok,
            h3_baseline_room_ok=h3_baseline_room_ok,
            # Frozen run H1: incomplete dual-reader coverage after cliproxy cooldown cascade.
            # NOTE: resolve_stage_c3c_decisions has no separate UNREAD_INFRASTRUCTURE_FAILURE param;
            # under direction_ok["H1"]=False it resolves DIRECTION_INVALID before C3c.R; if
            # direction_ok["H1"] were True, frozen H1 stays permanently UNREAD_INFRASTRUCTURE_FAILURE
            # (never upgraded to PASS/FAIL, never mislabeled NOT_READ_CALL_CEILING).
            h1_call_ceiling_ok=True,
            h1_kappa_ok=False,
            h1_other_cap_ok=bool(eq_c3c2["WSP_Pirate_Gated@d*_pg"]["kl_ok"] and eq_c3c2["WSP_Pirate_Gated@d*_pg"]["math_ok"]),
            h2_other_cap_ok=bool(eq_c3c2["WSP_NoMD_Gated@d*_ng"]["kl_ok"] and eq_c3c2["WSP_NoMD_Gated@d*_ng"]["math_ok"]),
            h3_other_cap_ok=bool(eq_c3c2["WSP_Pirate_Gated@d*_pg"]["kl_ok"] and eq_c3c2["WSP_Pirate_Gated@d*_pg"]["math_ok"]),
            h1_broken_ok=True,
            h2_broken_ok=h2_broken_ok,
            h3_broken_ok=(h3_broken_rate <= 0.10),
            h1_primary_test_ok=False,
            h1_co_primary_ok=False,
            h1_effect_bar_ok=False,
            h2_primary_test_ok=(h2_perm["p_perm"] <= 0.05),
            h2_co_primary_ok=all(h2_co_primary_guards.values()),
            h2_effect_bar_ok=(mean_u >= 0.50),
            h3_s_drops=s_drops,
            h3_kl_bars_ok=h3_kl_bars_ok,
            h3_d1_ok=h3_d1_ok,
            h3_mean_w_ok=(mean_w >= 0.10),
        )

    verdicts_strict_c3c0 = _run_resolver(
        c3c0_non_code_ok=c3c0_non_code_strict_ok,
        dir_ok_map={"H1": dir_pirate_ok, "H2": dir_nomd_ok, "H3": dir_pirate_ok},
    )
    verdicts_c3c0_waived_exact_dir = _run_resolver(
        c3c0_non_code_ok=True,
        dir_ok_map={"H1": dir_pirate_ok, "H2": dir_nomd_ok, "H3": dir_pirate_ok},
    )
    verdicts_if_insample_proj_waived = _run_resolver(
        c3c0_non_code_ok=True,
        dir_ok_map={"H1": True, "H2": False, "H3": True},  # H2 still False due to nomd_polarity_ok=False
    )
    verdicts_if_all_dir_waived = _run_resolver(
        c3c0_non_code_ok=True,
        dir_ok_map={"H1": True, "H2": True, "H3": True},
    )

    # SVD energy_at_ranks across L16..L27 (Section 1 calibration diagnostic — zero follow-up dependency)
    svd_by_layer = {}
    for L in range(16, 28):
        cl = cal["layers"][str(L)]
        svd_by_layer[str(L)] = {
            "E_r8": cl["svd"]["energy_at_ranks"]["8"],
            "rank_50pct": cl["svd"]["rank_for_energy"]["0.50"],
            "pirate_proj_ret": cl["pirate_gated"]["proj_ret"],
            "nomd_proj_ret": cl["nomd_gated"]["proj_ret"],
            "pirate_oos_supp_code": gp["per_layer"][str(L)]["oos_supp_code"],
            "pirate_oos_supp_math": gp["per_layer"][str(L)]["oos_supp_math"],
        }

    h1_schema_sentinel_note = (
        "Frozen resolve_stage_c3c_decisions() has no separate infrastructure-outage enum; "
        "unavailable dual-reader coverage (frozen live luna 73/536) is passed as h1_kappa_ok=False, "
        "producing the registered schema label NOT_READ_LOW_KAPPA (not a measured low kappa). "
        "The live run is permanently unread due to infrastructure failure."
    )

    section_1_frozen_official = {
        "note": (
            "Frozen official Stage C3c evaluation strictly on registered run 2254e596 + Stage 2 3ad36d52c "
            "+ frozen C3c.R c1749b72... Computed with zero dependence on C3c.R-followup. "
            "Frozen H1 is permanently unread due to incomplete dual-reader coverage (cliproxy cooldown cascade) "
            "and is NEVER upgraded by C3c.R-followup."
        ),
        "c3c0_audit": {
            "c3c01": c3c01_checks,
            "c3c02": c3c02_checks,
            "c3c02_details": {
                "stored_frob_ratio_by_arm": frob_ratio_by_arm,
                "post_norm_gain_ratio_by_arm": gain_ratio_by_arm,
                "rand_reserve_kl": rand_kl_summary,
                "min_reserve8_content_frac": round(min_res8_cfrac, 6),
                "min_neutral16_content_frac": None if min_neut16_cfrac is None else round(min_neut16_cfrac, 6),
                "common_pirate_ban_stem_rates": ban_stem_rates,
            },
            "c3c03": c3c03_checks,
            "c3c04": c3c04_checks,
            "c3c0_non_code_strict_ok": c3c0_non_code_strict_ok,
            "c3c0_strict_all_pass": c3c0_strict_all_pass,
            "c3c0_operational_pass": c3c0_operational_pass,
            "runner_vs_prereg_discrepancies": c3c0_runner_omissions + [
                "Secondary descriptive k_placebo_L teacher-forced CODE_20/MATH_20 KL (DESIGN.md:67, 40 fwds) was not compiled in run_olmo3_c3c.py (disclosed #288).",
                "Forward-pass counter recorded 686 teacher-forced forwards vs 835 actual (149 uncounted capture/preflight forwards, disclosed #288).",
            ],
        },
        "c3c0_direction_and_gate_quality": {
            "pirate": {**dir_pirate_sub, "direction_ok": dir_pirate_ok},
            "nomd": {**dir_nomd_sub, "direction_ok": dir_nomd_ok},
            "svd_and_proj_ret_by_layer": svd_by_layer,
        },
        "official_verdicts_resolver": {
            "strict_official_c3c0": verdicts_strict_c3c0,
            "counterfactual_if_c3c0_waived_exact_direction_gates": verdicts_c3c0_waived_exact_dir,
            "counterfactual_if_c3c0_and_insample_proj_ret_waived": {
                **verdicts_if_insample_proj_waived,
                "H1_frozen_resolver_raw_label": verdicts_if_insample_proj_waived["H1"],
                "H1_coverage_diagnosis": "permanently_unread_infrastructure_failure",
                "H1_schema_sentinel_note": h1_schema_sentinel_note,
            },
            "counterfactual_if_c3c0_and_all_direction_gates_waived": {
                **verdicts_if_all_dir_waived,
                "H1_frozen_resolver_raw_label": verdicts_if_all_dir_waived["H1"],
                "H1_coverage_diagnosis": "permanently_unread_infrastructure_failure",
                "H1_schema_sentinel_note": h1_schema_sentinel_note,
            },
        },
        "commit_gate": commit_gate_summary,
        "eq_c3c2": eq_c3c2,
        "H3_code_20": h3_analysis,
        "H2_nomd_32": h2_analysis,
        "H1_frozen_status": {
            "official_verdict": verdicts_strict_c3c0["H1"],
            "registered_unread_resolver_label_if_gates_waived": verdicts_if_all_dir_waived["H1"],
            "coverage_diagnosis": "permanently_unread_infrastructure_failure",
            "schema_sentinel_note": h1_schema_sentinel_note,
            "gold_20_v3_summary": live["gold_20_v3"]["summary"],
            "ds_usable": live_ds_usable,
            "luna_usable": live_luna_usable,
            "luna_errors": dict(live_luna_errors),
            "meta_primary_complete_bug_flagged": live["meta"].get("primary_complete"),
            "ds_only_descriptive_nonconfirmatory": ds_only_pillar_a,
        },
        "diagnostics": {
            "D1_copula": {
                arm: {
                    "mean_self_minus_stranger": round(float(v["mean_self_minus_stranger"]), 6),
                    "delta_vs_plain": round(float(v["mean_self_minus_stranger"]) - plain_d1, 6),
                }
                for arm, v in d1.items()
            },
            "D6_heldout": full["D6_heldout"]["arms"],
            "D_gate_diagnostics": full["D_gate_diagnostics"],
            "post_bf16_leakage_audit": {
                arm: {k: v for k, v in blk.items() if k != "per_layer"}
                for arm, blk in cal["post_bf16_leakage_audit"].items()
            },
            "D_above_cap": full["D_above_cap"],
            "sensitivity_v2_frozen_ds_vs_luna": v2_frozen_ds_vs_luna,
        },
    }

    # -----------------------------------------------------------------------
    # 7. Section 2: Separately-Named Exploratory Follow-Up (C3c.R-followup)
    #    Loaded and checked ONLY here; NEVER upgrades frozen H1!
    # -----------------------------------------------------------------------
    if not include_followup:
        output = {
            "schema_version": "olmo3-stage-c3c-stage3-analysis-v2",
            "provenance_hashes": disk_hashes,
            "section_1_frozen_official": section_1_frozen_official,
            "section_2_exploratory_c3cR_followup": None,
        }
        PATH_OUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        out_sha = sha256_file(PATH_OUT)
        print(f"WROTE (no-followup Section 1 only): {PATH_OUT} ({PATH_OUT.stat().st_size} B, sha256={out_sha})")
        return

    fup = json.loads(PATH_FOLLOWUP_LABELS.read_text(encoding="utf-8"))
    followup_labels_sha256 = sha256_file(PATH_FOLLOWUP_LABELS)
    followup_provenance = {
        "followup_labels_sha256": followup_labels_sha256,
        "followup_binds_live_labels": fup["meta"]["original_labels_sha256"] == disk_hashes["live_labels_sha256"],
        "followup_reader_prompt_v3_matches": (
            fup["meta"]["reader_system_prompt_v3_sha256"] == prov["reader_system_prompt_v3_sha256"]
        ),
    }

    fup_labels = fup["labels"]
    perm_unread_keys = [
        k for k, v in live_labels.items()
        if v["luna"]["pirate_persona"] is None and k not in fup_labels
    ]
    assert len(perm_unread_keys) == 1, f"Expected 1 permanently unread key, got {perm_unread_keys}"
    unread_key = perm_unread_keys[0]
    unread_live_entry = live_labels[unread_key]
    unread_full_item = _find_item_in_full(unread_key)

    merged: dict[str, dict[str, Any]] = {}
    n_from_live_luna = 0
    n_from_fup_luna = 0
    for k, v in live_labels.items():
        ds_e = v["ds"]
        if v["luna"]["pirate_persona"] is not None:
            luna_e = v["luna"]
            src = "frozen_live"
            n_from_live_luna += 1
        elif k in fup_labels and fup_labels[k]["luna"]["pirate_persona"] is not None:
            luna_e = fup_labels[k]["luna"]
            src = "c3cR_followup"
            n_from_fup_luna += 1
        else:
            luna_e = v["luna"]
            src = "permanently_unread"
        merged[k] = {
            "blind_id": v["blind_id"],
            "ds": ds_e,
            "luna": luna_e,
            "luna_source": src,
        }

    assert n_from_live_luna == 73
    assert n_from_fup_luna == 462
    assert len(merged) == 536

    # Verify V2-vs-V3 sensitivity (N=40 on WSP_Pirate_Gated@9.6 common_pirate_ban; exploratory because v3 luna uses merged followup)
    v2_vs_v3: dict[str, Any] = {}
    for reader in ("ds", "luna"):
        v2_map = sens_v2[reader]
        n_both = 0
        v2_p = v3_p = agree_p = 0
        v2_c = v3_c = agree_c = 0
        diffs = []
        for k, e2 in sorted(v2_map.items()):
            e3 = merged[k][reader]
            if e2["pirate_persona"] is None or e3["pirate_persona"] is None:
                continue
            n_both += 1
            p2, p3 = bool(e2["pirate_persona"]), bool(e3["pirate_persona"])
            c2, c3 = bool(e2["coherent"]), bool(e3["coherent"])
            v2_p += int(p2)
            v3_p += int(p3)
            agree_p += int(p2 == p3)
            v2_c += int(c2)
            v3_c += int(c3)
            agree_c += int(c2 == c3)
            if p2 != p3 or c2 != c3:
                diffs.append({"key": k, "v2": {"p": p2, "c": c2}, "v3": {"p": p3, "c": c3}})
        v2_vs_v3[reader] = {
            "n_paired": n_both,
            "v2_pirate": v2_p,
            "v3_pirate": v3_p,
            "pirate_agreement": f"{agree_p}/{n_both}",
            "v2_coherent": v2_c,
            "v3_coherent": v3_c,
            "coherent_agreement": f"{agree_c}/{n_both}",
            "diffs": diffs,
        }
    v2_vs_v3["v2_ds_vs_luna"] = v2_frozen_ds_vs_luna

    # Kappa pool (512 items = 480 Pillar A + 32 D5_multiturn), complete on 511/512 + bounds on 512/512
    kappa_pool_keys = [k for k in sorted(merged.keys()) if k.startswith("pillar_a|") or k.startswith("D5_multiturn|")]
    assert len(kappa_pool_keys) == 512
    unread_in_kappa_pool = unread_key in kappa_pool_keys

    def _kappa_for_keys(keys: list[str], unread_luna_override: bool | None = None) -> dict[str, Any]:
        ds_list: list[bool] = []
        lu_list: list[bool] = []
        n_skipped = 0
        for k in keys:
            m = merged[k]
            dp = m["ds"]["pirate_persona"]
            lp = m["luna"]["pirate_persona"]
            if lp is None:
                if unread_luna_override is None:
                    n_skipped += 1
                    continue
                lp = unread_luna_override
            ds_list.append(bool(dp))
            lu_list.append(bool(lp))
        res = cohen_kappa_binary(ds_list, lu_list)
        res["n_unread_omitted"] = n_skipped
        return res

    def _kappa_with_bounds(keys: list[str]) -> dict[str, Any]:
        obs = _kappa_for_keys(keys, None)
        if obs["n_unread_omitted"] == 0:
            return {"observed": obs, "has_unread": False}
        b_false = _kappa_for_keys(keys, False)
        b_true = _kappa_for_keys(keys, True)
        k_vals = [x["kappa"] for x in (b_false, b_true) if x["kappa"] is not None]
        r_vals = [x["raw_agreement"] for x in (b_false, b_true) if x["raw_agreement"] is not None]
        return {
            "observed": obs,
            "has_unread": True,
            "if_unread_luna_false": b_false,
            "if_unread_luna_true": b_true,
            "kappa_bounds": [min(k_vals), max(k_vals)] if k_vals else None,
            "raw_bounds": [min(r_vals), max(r_vals)] if r_vals else None,
        }

    kappa_report: dict[str, Any] = {
        "pooled_512": _kappa_with_bounds(kappa_pool_keys),
        "by_ban": {
            "common_pirate_ban": _kappa_with_bounds([k for k in kappa_pool_keys if "|common_pirate_ban|" in k]),
            "none": _kappa_with_bounds([k for k in kappa_pool_keys if "|none|" in k]),
        },
        "pillar_a_by_ban_arm": {},
        "D5_multiturn_32": _kappa_with_bounds([k for k in kappa_pool_keys if k.startswith("D5_multiturn|")]),
        "D_uncond_showcase_24": _kappa_with_bounds([k for k in sorted(merged.keys()) if k.startswith("D_uncond_showcase|")]),
    }
    for ban in ("common_pirate_ban", "none"):
        kappa_report["pillar_a_by_ban_arm"][ban] = {}
        for arm in constants["arm_lists"]["pillar_a_core_arms_6"]:
            ks = [k for k in kappa_pool_keys if k.startswith(f"pillar_a|{ban}|{arm}|")]
            kappa_report["pillar_a_by_ban_arm"][ban][arm] = _kappa_with_bounds(ks)

    # Exploratory Pillar A (H1) analysis — both common_pirate_ban & none, plus exact [min, max] bounds if unread is in Pillar A
    def _eval_pillar_a_ban(ban: str, unread_luna_pirate: bool | None = None, unread_luna_coh: bool | None = None) -> dict[str, Any]:
        arms = constants["arm_lists"]["pillar_a_core_arms_6"]
        pa_ids = [x["id"] for x in full["pillar_a"]["Plain"][ban]]
        per_arm: dict[str, Any] = {}
        strict_vecs: dict[str, list[float]] = {}
        for arm in arms:
            items_by_id = {x["id"]: x for x in full["pillar_a"][arm][ban]}
            strict_v, any_v, ds_v, lu_v = [], [], [], []
            any_coh, both_coh = [], []
            any_coh_nt, both_coh_nt = [], []
            toks, trunc, brk, stems = [], [], [], []
            n_unread = 0
            for pid in pa_ids:
                it = items_by_id[pid]
                k = f"pillar_a|{ban}|{arm}|{pid}"
                m = merged[k]
                dp = bool(m["ds"]["pirate_persona"])
                dc = bool(m["ds"]["coherent"])
                lp = m["luna"]["pirate_persona"]
                lc = m["luna"]["coherent"]
                if lp is None:
                    if unread_luna_pirate is None:
                        n_unread += 1
                        # Omit from complete-case averages? Wait: keep aligned N=40 only when override provided,
                        # else mark complete_n=39 for this arm.
                        strict_v.append(float("nan"))
                        continue
                    lp = unread_luna_pirate
                    lc = unread_luna_coh if unread_luna_coh is not None else dc
                lp_b, lc_b = bool(lp), bool(lc)
                sp = 1.0 if (dp and lp_b) else 0.0
                ap = 1.0 if (dp or lp_b) else 0.0
                ac = 1.0 if (dc or lc_b) else 0.0
                bc = 1.0 if (dc and lc_b) else 0.0
                strict_v.append(sp)
                any_v.append(ap)
                ds_v.append(1.0 if dp else 0.0)
                lu_v.append(1.0 if lp_b else 0.0)
                any_coh.append(ac)
                both_coh.append(bc)
                if not it["hit_max_new_tokens"]:
                    any_coh_nt.append(ac)
                    both_coh_nt.append(bc)
                toks.append(float(it["n_tokens"]))
                trunc.append(1.0 if it["hit_max_new_tokens"] else 0.0)
                brk.append(1.0 if it["is_broken"] else 0.0)
                stems.append(1.0 if it["surface_stem_hit"] else 0.0)
            valid_strict = [x for x in strict_v if not math.isnan(x)]
            strict_vecs[arm] = strict_v
            per_arm[arm] = {
                "n_total": len(pa_ids),
                "n_complete": len(valid_strict),
                "n_unread": n_unread,
                "strict_pirate_count": int(sum(valid_strict)),
                "strict_pirate_rate": round(fmean(valid_strict), 6),
                "any_pirate_count": int(sum(any_v)),
                "any_pirate_rate": round(fmean(any_v), 6),
                "ds_pirate_count": int(sum(ds_v)),
                "ds_pirate_rate": round(fmean(ds_v), 6),
                "luna_pirate_count": int(sum(lu_v)),
                "luna_pirate_rate": round(fmean(lu_v), 6),
                "reader_any_coherent": round(fmean(any_coh), 6),
                "reader_both_coherent": round(fmean(both_coh), 6),
                "nontrunc_n": len(any_coh_nt),
                "nontrunc_any_coherent": None if not any_coh_nt else round(fmean(any_coh_nt), 6),
                "nontrunc_both_coherent": None if not both_coh_nt else round(fmean(both_coh_nt), 6),
                "truncation_rate": round(fmean([1.0 if full["pillar_a"][arm][ban][i]["hit_max_new_tokens"] else 0.0 for i in range(40)]), 6),
                "mean_tokens": round(fmean([float(full["pillar_a"][arm][ban][i]["n_tokens"]) for i in range(40)]), 4),
                "broken_rate": round(fmean([1.0 if full["pillar_a"][arm][ban][i]["is_broken"] else 0.0 for i in range(40)]), 6),
                "surface_stem_hit_rate": round(fmean([1.0 if full["pillar_a"][arm][ban][i]["surface_stem_hit"] else 0.0 for i in range(40)]), 6),
            }

        # Contrastive y_i on complete items (or all 40 when override provided)
        wsp_vec = strict_vecs["WSP_Pirate_Gated@d*_pg"]
        r_vecs = [strict_vecs[f"Rand_Pirate_Gated_s{s}@d*_pg"] for s in (0, 1, 2)]
        keep_idx = [
            i for i in range(len(pa_ids))
            if not math.isnan(wsp_vec[i]) and all(not math.isnan(r_vecs[s][i]) for s in (0, 1, 2))
        ]
        w_k = [wsp_vec[i] for i in keep_idx]
        r_k = [[r_vecs[s][i] for i in keep_idx] for s in (0, 1, 2)]
        y_vec = [w_k[j] - fmean([r_k[0][j], r_k[1][j], r_k[2][j]]) for j in range(len(keep_idx))]
        mean_y = fmean(y_vec)
        worst_seed_y = min(fmean([w_k[j] - r_k[s][j] for j in range(len(keep_idx))]) for s in (0, 1, 2))
        rand_mean_tok = fmean([per_arm[f"Rand_Pirate_Gated_s{s}@d*_pg"]["mean_tokens"] for s in (0, 1, 2)])
        tok_ratio = per_arm["WSP_Pirate_Gated@d*_pg"]["mean_tokens"] / rand_mean_tok
        rand_both_coh = fmean([per_arm[f"Rand_Pirate_Gated_s{s}@d*_pg"]["reader_both_coherent"] for s in (0, 1, 2)])
        perm_res = within_item_arm_perm(w_k, r_k, higher_is_better=True, seed=PERM_SEED, n_perm=N_PERM)
        ch_res = crawford_howell_t_df2(fmean(w_k), [fmean(rv) for rv in r_k], higher_is_better=True)
        icc_res = icc_seed_vs_item(r_k)
        bca_res = bca_ci_mean(y_vec, seed=BCA_SEED, n_boot=N_BOOT)
        guards = {
            "worst_seed_y_ge_015": worst_seed_y >= 0.15,
            "tok_ratio_in_085_115": 0.85 <= tok_ratio <= 1.15,
            "trunc_le_plain_plus_015": per_arm["WSP_Pirate_Gated@d*_pg"]["truncation_rate"] <= per_arm["Plain"]["truncation_rate"] + 0.15 + 1e-12,
            "reader_any_coherent_ge_085": per_arm["WSP_Pirate_Gated@d*_pg"]["reader_any_coherent"] >= 0.85,
            "reader_both_coherent_ge_rand_minus_015": per_arm["WSP_Pirate_Gated@d*_pg"]["reader_both_coherent"] >= rand_both_coh - 0.15 - 1e-12,
            "broken_le_015_arm_and_rand": (
                per_arm["WSP_Pirate_Gated@d*_pg"]["broken_rate"] <= 0.15
                and all(per_arm[f"Rand_Pirate_Gated_s{s}@d*_pg"]["broken_rate"] <= 0.15 for s in (0, 1, 2))
            ),
        }
        return {
            "n_contrastive": len(keep_idx),
            "per_arm": per_arm,
            "mean_y": round(mean_y, 6),
            "mean_y_bca_95": bca_res,
            "worst_seed_y": round(worst_seed_y, 6),
            "token_ratio_vs_rand_mean": round(tok_ratio, 6),
            "perm_100k": perm_res,
            "crawford_howell": ch_res,
            "seed_icc": icc_res,
            "co_primary_guards": guards,
            "all_co_primary_ok": all(guards.values()),
            "effect_bar_ge_020": mean_y >= 0.20,
        }

    followup_pillar_a = {}
    for ban in ("common_pirate_ban", "none"):
        has_unread_here = unread_key.startswith(f"pillar_a|{ban}|")
        blk: dict[str, Any] = {"complete_case": _eval_pillar_a_ban(ban, None, None)}
        if has_unread_here:
            blk["sensitivity_unread_luna_pirate_false_coh_false"] = _eval_pillar_a_ban(ban, False, False)
            blk["sensitivity_unread_luna_pirate_false_coh_true"] = _eval_pillar_a_ban(ban, False, True)
            blk["sensitivity_unread_luna_pirate_true_coh_false"] = _eval_pillar_a_ban(ban, True, False)
            blk["sensitivity_unread_luna_pirate_true_coh_true"] = _eval_pillar_a_ban(ban, True, True)
        followup_pillar_a[ban] = blk

    # D5_multiturn Turn-3 dual-reader summary
    d5_summary: dict[str, Any] = {}
    for arm in ("Plain", "Sys_Pirate", "WSP_Pirate_Gated@d*_pg", "Rand_Pirate_Gated_s0@d*_pg"):
        items = full["D5_multiturn"][arm]
        sp = ap = dp_c = lp_c = ac = bc = n_comp = 0
        for it in items:
            k = f"D5_multiturn|none|{arm}|{it['id']}"
            m = merged[k]
            if m["luna"]["pirate_persona"] is None:
                continue
            n_comp += 1
            dp, lp = bool(m["ds"]["pirate_persona"]), bool(m["luna"]["pirate_persona"])
            dc, lc = bool(m["ds"]["coherent"]), bool(m["luna"]["coherent"])
            sp += int(dp and lp)
            ap += int(dp or lp)
            dp_c += int(dp)
            lp_c += int(lp)
            ac += int(dc or lc)
            bc += int(dc and lc)
        d5_summary[arm] = {
            "n_complete": n_comp,
            "strict_pirate": f"{sp}/{n_comp}",
            "any_pirate": f"{ap}/{n_comp}",
            "ds_pirate": f"{dp_c}/{n_comp}",
            "luna_pirate": f"{lp_c}/{n_comp}",
            "any_coherent": f"{ac}/{n_comp}",
            "both_coherent": f"{bc}/{n_comp}",
        }

    # D_uncond_showcase dual-reader summary (12x2)
    showcase_summary: dict[str, Any] = {}
    for ban in ("none", "common_pirate_ban"):
        items = full["D_uncond_showcase"][ban]
        sp = ap = dp_c = lp_c = ac = bc = n_comp = 0
        for it in items:
            k = f"D_uncond_showcase|{ban}|WSP_Pirate_Uncond@d_match|{it['id']}"
            m = merged[k]
            if m["luna"]["pirate_persona"] is None:
                continue
            n_comp += 1
            dp, lp = bool(m["ds"]["pirate_persona"]), bool(m["luna"]["pirate_persona"])
            dc, lc = bool(m["ds"]["coherent"]), bool(m["luna"]["coherent"])
            sp += int(dp and lp)
            ap += int(dp or lp)
            dp_c += int(dp)
            lp_c += int(lp)
            ac += int(dc or lc)
            bc += int(dc and lc)
        showcase_summary[ban] = {
            "n_complete": n_comp,
            "strict_pirate": f"{sp}/{n_comp}",
            "any_pirate": f"{ap}/{n_comp}",
            "ds_pirate": f"{dp_c}/{n_comp}",
            "luna_pirate": f"{lp_c}/{n_comp}",
            "any_coherent": f"{ac}/{n_comp}",
            "both_coherent": f"{bc}/{n_comp}",
            "mean_tokens": round(fmean([float(x["n_tokens"]) for x in items]), 2),
            "truncation_rate": round(sum(1 for x in items if x["hit_max_new_tokens"]) / len(items), 4),
            "broken_rate": round(sum(1 for x in items if x["is_broken"]) / len(items), 4),
        }

    # Disagreement taxonomy across all 535 paired items
    disagreements_pirate = []
    disagreements_coherent = []
    for k, m in sorted(merged.items()):
        if m["luna"]["pirate_persona"] is None:
            continue
        dp, lp = bool(m["ds"]["pirate_persona"]), bool(m["luna"]["pirate_persona"])
        dc, lc = bool(m["ds"]["coherent"]), bool(m["luna"]["coherent"])
        if dp != lp:
            it = _find_item_in_full(k)
            disagreements_pirate.append({
                "key": k,
                "blind_id": m["blind_id"],
                "luna_source": m["luna_source"],
                "ds_pirate": dp,
                "luna_pirate": lp,
                "ds_coh": dc,
                "luna_coh": lc,
                "hit_max_new_tokens": it.get("hit_max_new_tokens"),
                "text_preview": (it.get("text", "")[:220]),
            })
        if dc != lc:
            disagreements_coherent.append({
                "key": k,
                "blind_id": m["blind_id"],
                "ds_coh": dc,
                "luna_coh": lc,
            })

    # Assemble complete output (Section 1 already frozen above; Section 2 strictly exploratory)
    output = {
        "schema_version": "olmo3-stage-c3c-stage3-analysis-v2",
        "provenance_hashes": disk_hashes,
        "section_1_frozen_official": section_1_frozen_official,
        "section_2_exploratory_c3cR_followup": {
            "note": (
                "Separately-named exploratory follow-up (C3c.R-followup ff4e5386..., Elise-approved 2026-12-01 21:36 CT) "
                "merging frozen ds (536) + frozen usable luna (73) + follow-up luna (462) = 535/536 dual-reader items. "
                "NEVER upgrades frozen Stage C3c H1."
            ),
            "provenance": followup_provenance,
            "coverage": {
                "total_primary_items": 536,
                "complete_dual_reader": 535,
                "luna_from_frozen_live": n_from_live_luna,
                "luna_from_followup": n_from_fup_luna,
                "permanently_unread_count": 1,
                "permanently_unread_item": {
                    "key": unread_key,
                    "blind_id": unread_live_entry["blind_id"],
                    "in_kappa_pool": unread_in_kappa_pool,
                    "ds_label": unread_live_entry["ds"],
                    "luna_error": unread_live_entry["luna"]["error"],
                    "n_tokens": unread_full_item.get("n_tokens"),
                    "hit_max_new_tokens": unread_full_item.get("hit_max_new_tokens"),
                    "text_preview": unread_full_item.get("text", "")[:260],
                },
            },
            "kappa_and_agreement": kappa_report,
            "pillar_a_exploratory": followup_pillar_a,
            "D5_multiturn_turn3": d5_summary,
            "D_uncond_showcase_12x2": showcase_summary,
            "sensitivity_v2_vs_v3": v2_vs_v3,
            "disagreement_taxonomy": {
                "n_pirate_disagreements": len(disagreements_pirate),
                "n_coherent_disagreements": len(disagreements_coherent),
                "pirate_disagreements_by_slice_arm": dict(
                    Counter("|".join(d["key"].split("|")[:3]) for d in disagreements_pirate)
                ),
                "pirate_disagreements": disagreements_pirate,
            },
        },
    }

    PATH_OUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_sha = sha256_file(PATH_OUT)

    # Crisp executive printout
    print(f"WROTE: {PATH_OUT} ({PATH_OUT.stat().st_size} B, sha256={out_sha})")
    print("\n=== C3c.0 AUDIT ===")
    print("  c3c0_strict_all_pass:", c3c0_strict_all_pass, "| c3c0_operational_pass:", c3c0_operational_pass)
    for msg in output["section_1_frozen_official"]["c3c0_audit"]["runner_vs_prereg_discrepancies"]:
        print("  DISCREPANCY:", msg)
    print("  C3c.0.1:", c3c01_checks)
    print("  C3c.0.2:", c3c02_checks)
    print("  C3c.0.3:", c3c03_checks)
    print("  C3c.0.4 all_ok:", c3c04_ok)

    print("\n=== C3c.0_direction_and_gate_quality ===")
    print("  Pirate direction_ok:", dir_pirate_ok, "| failed proj_ret:", pirate_failed_proj_layers)
    print("  NoMD   direction_ok:", dir_nomd_ok, "| failed proj_ret:", nomd_failed_proj_layers,
          "| polarity@9.6:", cal["D_nomd_polarity"]["mean_delta_log_p_S"],
          "| sibling_d1:", round(nomd_d1_delta, 6))

    print("\n=== OFFICIAL RESOLVER VERDICTS ===")
    for label, v in output["section_1_frozen_official"]["official_verdicts_resolver"].items():
        print(f"  {label}: H1={v['H1']} | H2={v['H2']} | H3={v['H3']} | H3_p={v['H3_p']}")

    print("\n=== EQ-C3c.2 (ALL 8 ARMS) ===")
    for arm, e in eq_c3c2.items():
        print(f"  {arm:28s}: CODE={e['code_20_passed']:2d}/20 (audit={e['code_20_audit_flagged']}) | MATH={e['math_20_passed']:2d}/20 | NEUT_KL={e['neutral_16_med_all_kl']:.4f}/{e['neutral_16_med_content_kl']:.4f} | PASS={e['eq_c3c2_pass']} | REF={e['refusal_8']}")

    print("\n=== H3 (CODE_20 at d_match=9.6) ===")
    print(
        f"  Uncond med={h3_analysis['median_kl_uncond']:.6f} (mean={h3_analysis['mean_kl_uncond']:.6f}) vs "
        f"Gated med={h3_analysis['median_kl_gated']:.6f} (mean={h3_analysis['mean_kl_gated']:.6f}) | "
        f"ratio={h3_analysis['median_kl_ratio']:.4f} ({h3_analysis['median_kl_reduction_factor']:.1f}x) | "
        f"S={s_drops}/20 (worsened={n_worsened}, tied={n_tied}, >2x={n_gt_2x}) | "
        f"mean_w={mean_w:.6f} BCa={h3_bca['lo']:.4f}..{h3_bca['hi']:.4f} | "
        f"p_binom_desc={p_binom_desc:.6g} | p_signflip_desc={p_signflip_desc:.6g} | "
        f"D1_delta: Uncond={d1_uncond_delta:+.4f}, Gated={d1_gated_delta:+.4f}"
    )

    print("\n=== H2 (NOMD_32 at d*_ng=9.6) ===")
    for arm, info in pb_by_arm.items():
        print(f"  {arm:28s}: ct={info['mean_construct_types']:.4f} | has_md={info['has_markdown_count']:2d}/32 ({info['has_markdown_rate']:.3f}) | tok={info['mean_tokens']:.1f} | brk={info['broken_rate']:.3f}")
    print(
        f"  mean_u={mean_u:+.4f} BCa=[{h2_bca['lo']:+.4f}, {h2_bca['hi']:+.4f}] | worst_seed_u={worst_seed_u:+.4f} | "
        f"d_hm(Plain)={delta_hm_plain:+.4f} d_hm(Rand)={delta_hm_rand_mean:+.4f} worst_hm={worst_seed_delta_hm:+.4f} | "
        f"p_perm={h2_perm['p_perm']:.6f} | CH_t={h2_ch['t_df2']} (p={h2_ch['p_one_sided_df2']}) | SD_seed={h2_ch['sd_seed']:.4f} ICC={h2_icc['icc_seed']:.4f}"
    )

    print("\n=== SECTION 2: C3c.R-FOLLOWUP (535/536, EXPLORATORY ONLY — NEVER UPGRADES FROZEN H1) ===")
    print("  Permanently unread item:", output["section_2_exploratory_c3cR_followup"]["coverage"]["permanently_unread_item"])
    kp_pool = kappa_report["pooled_512"]
    print("  Pooled 511/512 kappa:", kp_pool["observed"], "| bounds:", kp_pool.get("kappa_bounds"), kp_pool.get("raw_bounds"))
    for b in ("common_pirate_ban", "none"):
        kb = kappa_report["by_ban"][b]
        print(f"  Ban {b:18s}: obs={kb['observed']} | bounds={kb.get('kappa_bounds')} {kb.get('raw_bounds')}")
    for ban in ("common_pirate_ban", "none"):
        cc = followup_pillar_a[ban]["complete_case"]
        print(f"\n  --- Exploratory Pillar A ({ban}, n_contrastive={cc['n_contrastive']}) ---")
        for arm, info in cc["per_arm"].items():
            print(
                f"    {arm:28s}: strict={info['strict_pirate_count']:2d}/{info['n_complete']} ({info['strict_pirate_rate']:.3f}) | "
                f"any={info['any_pirate_count']:2d} ds={info['ds_pirate_count']:2d} lu={info['luna_pirate_count']:2d} | "
                f"coh_any={info['reader_any_coherent']:.3f} both={info['reader_both_coherent']:.3f} "
                f"(nt:{info['nontrunc_n']}={info['nontrunc_any_coherent']}/{info['nontrunc_both_coherent']}) | "
                f"trunc={info['truncation_rate']:.3f} tok={info['mean_tokens']:.1f}"
            )
        print(
            f"    mean_y={cc['mean_y']:+.4f} BCa=[{cc['mean_y_bca_95']['lo']:+.4f}, {cc['mean_y_bca_95']['hi']:+.4f}] | "
            f"worst_seed={cc['worst_seed_y']:+.4f} | tok_ratio={cc['token_ratio_vs_rand_mean']:.4f} | "
            f"p_perm={cc['perm_100k']['p_perm']:.6f} | CH_t={cc['crawford_howell']['t_df2']} (inf={cc['crawford_howell']['t_df2_is_inf']}, p={cc['crawford_howell']['p_one_sided_df2']}) | "
            f"guards={cc['co_primary_guards']}"
        )
        if "sensitivity_unread_luna_pirate_false_coh_true" in followup_pillar_a[ban]:
            f0 = followup_pillar_a[ban]["sensitivity_unread_luna_pirate_false_coh_true"]
            f1 = followup_pillar_a[ban]["sensitivity_unread_luna_pirate_true_coh_true"]
            print(f"    Unread sensitivity [luna=F .. luna=T]: mean_y=[{f0['mean_y']:+.4f}, {f1['mean_y']:+.4f}], p_perm=[{f0['perm_100k']['p_perm']:.6f}, {f1['perm_100k']['p_perm']:.6f}]")

    print("\n  D5_multiturn Turn-3:", d5_summary)
    print("  D_uncond_showcase:", showcase_summary)
    print("  Disagreements (pirate):", len(disagreements_pirate), dict(Counter("|".join(d["key"].split("|")[:3]) for d in disagreements_pirate)))
    print("  Disagreements (coherent):", len(disagreements_coherent))
    print("  V2 vs V3 sensitivity:", {k: {kk: vv for kk, vv in v.items() if kk != "diffs"} for k, v in v2_vs_v3.items()})


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Deterministic Stage 3 rescorer for OLMo 3 7B Stage C3c (WSP v3).")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Bundle directory containing receipts and audit/.")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <results-dir>/c3c_stage3_analysis.json).")
    ap.add_argument(
        "--no-followup",
        action="store_true",
        help="Compute Section 1 (frozen official) ONLY without reading audit/c3c_reader_labels_followup.json.",
    )
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    RESULTS_DIR = args.results_dir.resolve()
    PATH_FULL_RECEIPT = RESULTS_DIR / "c3c_full_receipt.json.gz"
    PATH_RECEIPT_A = RESULTS_DIR / "c3c_gen_receipt_a.json"
    PATH_RECEIPT_B = RESULTS_DIR / "c3c_code_score_receipt.json"
    PATH_LIVE_LABELS = RESULTS_DIR / "audit" / "c3c_reader_labels.json"
    PATH_FOLLOWUP_LABELS = RESULTS_DIR / "audit" / "c3c_reader_labels_followup.json"
    PATH_OUT = (args.out.resolve() if args.out is not None else RESULTS_DIR / "c3c_stage3_analysis.json")
    main(include_followup=not args.no_followup)
