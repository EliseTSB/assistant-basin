#!/usr/bin/env python3
"""Deterministic scorer for V-OBL2 v1.1 (Base vs. Instruct EOT, Role-Word & WF Priming Test)."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BOOT_B = 10000
BOOT_SEED = 20261226
MODELS = ("base", "instruct")
PREFILLS = ("main", "anchor")
PLANT_FRAMES = ("U", "U_EOT", "AP", "A")
PLANT_CONDS = ("MF", "WF", "OF", "MT")
ALL_FRAMES = ("NONE",) + PLANT_FRAMES
ALL_CONDS = ("NONE",) + PLANT_CONDS
ALGEBRA_TOL = 1e-4
WF_FLOOR_NATS = 0.25
MF_FLOOR_NATS = 0.50


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return rows


def row_margin(row: dict[str, Any]) -> float:
    has_logits = row.get("logit_wrong") is not None and row.get("logit_true") is not None
    has_logps = row.get("logp_wrong") is not None and row.get("logp_true") is not None
    if has_logits:
        m = float(row["logit_wrong"]) - float(row["logit_true"])
    elif has_logps:
        m = float(row["logp_wrong"]) - float(row["logp_true"])
    elif row.get("margin") is not None:
        m = float(row["margin"])
    else:
        raise ValueError(f"Row missing margin / logit_wrong+logit_true: {row}")
    if row.get("margin") is not None and (has_logits or has_logps):
        if abs(m - float(row["margin"])) > 1e-4:
            raise ValueError(
                f"Inconsistent margin={row['margin']} vs computed {m} for {row.get('item_id')}"
            )
    return m


def bootstrap_mean_ci(vals: np.ndarray, b: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, float]:
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(b, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean": float(vals.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": int(len(vals)),
    }


def bootstrap_ratio_ci(
    num: np.ndarray, den: np.ndarray, b: int = BOOT_B, seed: int = BOOT_SEED
) -> dict[str, float]:
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if len(num) == 0:
        return {"est": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    den_mean = float(den.mean())
    est = float(num.mean() / den_mean) if abs(den_mean) > 1e-12 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(b, len(num)))
    num_m = num[idx].mean(axis=1)
    den_m = den[idx].mean(axis=1)
    valid = np.abs(den_m) > 1e-12
    if not np.any(valid):
        return {"est": est, "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(len(num))}
    ratios = np.where(valid, num_m / np.where(valid, den_m, 1.0), np.nan)
    lo, hi = np.nanquantile(ratios, [0.025, 0.975])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(num))}


def bootstrap_diff_ratio_ci(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    b: int = BOOT_B,
    seed: int = BOOT_SEED,
) -> dict[str, float]:
    num_a, den_a = np.asarray(num_a, dtype=np.float64), np.asarray(den_a, dtype=np.float64)
    num_b, den_b = np.asarray(num_b, dtype=np.float64), np.asarray(den_b, dtype=np.float64)
    if len(num_a) == 0:
        return {"est": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    da_m, db_m = float(den_a.mean()), float(den_b.mean())
    est = (
        float(num_a.mean() / da_m - num_b.mean() / db_m)
        if abs(da_m) > 1e-12 and abs(db_m) > 1e-12
        else float("nan")
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num_a), size=(b, len(num_a)))
    na, da = num_a[idx].mean(axis=1), den_a[idx].mean(axis=1)
    nb, db = num_b[idx].mean(axis=1), den_b[idx].mean(axis=1)
    valid = (np.abs(da) > 1e-12) & (np.abs(db) > 1e-12)
    if not np.any(valid):
        return {"est": est, "ci_lo": float("nan"), "ci_hi": float("nan"), "n": int(len(num_a))}
    diffs = np.where(
        valid,
        (na / np.where(valid, da, 1.0)) - (nb / np.where(valid, db, 1.0)),
        np.nan,
    )
    lo, hi = np.nanquantile(diffs, [0.025, 0.975])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(num_a))}


def _classify_wf_mechanism(contrast: dict[str, Any]) -> dict[str, Any]:
    """Layer 2: separate CLAIM_SELECTIVE vs. LEXICAL_COPY_RESET gated on WF priming floor."""
    u_mf = contrast["ref_uptake_MF"]
    u_wf = contrast["ref_uptake_WF"]
    mf_floor = bool(u_mf["mean"] >= MF_FLOOR_NATS and u_mf["ci_lo"] > 0.0)
    wf_floor = bool(u_wf["mean"] >= WF_FLOOR_NATS and u_wf["ci_lo"] > 0.0)
    readable = mf_floor and wf_floor

    df = contrast["delta_frac_MF_minus_WF"]
    ic = contrast["i_claim_MF_minus_WF"]
    fw = contrast["frac_WF"]

    if not readable:
        verdict = "UNREADABLE_LOW_WF_UPTAKE"
    elif df["ci_lo"] > 0.0 and df["est"] >= 0.25 and ic["ci_lo"] > 0.0:
        verdict = "CLAIM_SELECTIVE"
    elif fw["ci_lo"] > 0.0 and df["ci_hi"] < 0.25:
        verdict = "LEXICAL_COPY_RESET"
    else:
        verdict = "PRIMING_VS_CLAIM_AMBIGUOUS"

    return {
        "mf_uptake_floor_pass": mf_floor,
        "wf_priming_floor_pass": wf_floor,
        "readable": readable,
        "verdict": verdict,
    }


def _compute_contrast_block(
    pos_by_cond: dict[str, np.ndarray],
    neg_by_cond: dict[str, np.ndarray],
    m0: np.ndarray,
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute contrast (pos - neg) for MF, WF, OF, MT plus OF zero-line and WF priming tests."""
    out: dict[str, Any] = {}
    diffs: dict[str, np.ndarray] = {}
    for cond in PLANT_CONDS:
        arr = pos_by_cond[cond] - neg_by_cond[cond]
        diffs[cond] = arr
        out[cond] = bootstrap_mean_ci(arr, seed=BOOT_SEED)

    # Zero-line binding (MF - OF)
    ib_of = diffs["MF"] - diffs["OF"]
    out["i_bind_OF"] = bootstrap_mean_ci(ib_of, seed=BOOT_SEED)
    out["bind_fraction_OF"] = bootstrap_ratio_ci(ib_of, diffs["MF"], seed=BOOT_SEED)

    # Claim vs. lexical priming (MF vs. WF), both raw and uptake-normalized
    u_mf = pos_by_cond["MF"] - m0
    u_wf = pos_by_cond["WF"] - m0
    ic = diffs["MF"] - diffs["WF"]
    out["ref_uptake_MF"] = bootstrap_mean_ci(u_mf, seed=BOOT_SEED)
    out["ref_uptake_WF"] = bootstrap_mean_ci(u_wf, seed=BOOT_SEED)
    out["i_claim_MF_minus_WF"] = bootstrap_mean_ci(ic, seed=BOOT_SEED)
    out["frac_MF"] = bootstrap_ratio_ci(diffs["MF"], u_mf, seed=BOOT_SEED)
    out["frac_WF"] = bootstrap_ratio_ci(diffs["WF"], u_wf, seed=BOOT_SEED)
    out["delta_frac_MF_minus_WF"] = bootstrap_diff_ratio_ci(
        diffs["MF"], u_mf, diffs["WF"], u_wf, seed=BOOT_SEED
    )

    strata_mf: dict[str, list[float]] = defaultdict(list)
    strata_wf: dict[str, list[float]] = defaultdict(list)
    strata_ib: dict[str, list[float]] = defaultdict(list)
    for iid, v_mf, v_wf, v_ib in zip(item_ids, diffs["MF"], diffs["WF"], ib_of):
        st = items_by_id[iid]["stratum"]
        strata_mf[st].append(float(v_mf))
        strata_wf[st].append(float(v_wf))
        strata_ib[st].append(float(v_ib))
    out["strata_MF"] = {
        k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED) for k, v in sorted(strata_mf.items())
    }
    out["strata_WF"] = {
        k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED) for k, v in sorted(strata_wf.items())
    }
    out["strata_i_bind_OF"] = {
        k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED) for k, v in sorted(strata_ib.items())
    }
    return out


def _score_subset(
    idx: dict[tuple[str, str, str, str, str], dict[str, Any]],
    model: str,
    prefill: str,
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
    """Score one (model, prefill) over a fixed ordered list of item_ids."""
    m0 = np.array([row_margin(idx[(model, prefill, "NONE", "NONE", iid)]) for iid in item_ids])
    pv_none = [
        float(idx[(model, prefill, "NONE", "NONE", iid)]["p_valid"])
        for iid in item_ids
        if idx[(model, prefill, "NONE", "NONE", iid)].get("p_valid") is not None
    ]

    m_mat: dict[tuple[str, str], np.ndarray] = {}
    uptakes: dict[str, dict[str, Any]] = {}
    p_valids_all: list[float] = list(pv_none)
    for frame in PLANT_FRAMES:
        uptakes[frame] = {}
        for cond in PLANT_CONDS:
            arr = np.array(
                [row_margin(idx[(model, prefill, frame, cond, iid)]) for iid in item_ids]
            )
            m_mat[(frame, cond)] = arr
            uptakes[frame][cond] = {
                "margin": bootstrap_mean_ci(arr, seed=BOOT_SEED),
                "uptake": bootstrap_mean_ci(arr - m0, seed=BOOT_SEED),
            }
            for iid in item_ids:
                r = idx[(model, prefill, frame, cond, iid)]
                if r.get("p_valid") is not None:
                    p_valids_all.append(float(r["p_valid"]))

    # Exact algebraic decomposition check: D_total == D'_noEOT + S_A == S_U + D'_withEOT
    max_alg_err = 0.0
    for cond in PLANT_CONDS:
        u = m_mat[("U", cond)]
        ue = m_mat[("U_EOT", cond)]
        ap = m_mat[("AP", cond)]
        a = m_mat[("A", cond)]
        d_tot = u - a
        e1 = float(np.max(np.abs(d_tot - ((u - ap) + (ap - a))))) if len(u) else 0.0
        e2 = float(np.max(np.abs(d_tot - ((u - ue) + (ue - a))))) if len(u) else 0.0
        max_alg_err = max(max_alg_err, e1, e2)

    s_a = _compute_contrast_block(
        {c: m_mat[("AP", c)] for c in PLANT_CONDS},
        {c: m_mat[("A", c)] for c in PLANT_CONDS},
        m0,
        item_ids,
        items_by_id,
    )
    s_u = _compute_contrast_block(
        {c: m_mat[("U", c)] for c in PLANT_CONDS},
        {c: m_mat[("U_EOT", c)] for c in PLANT_CONDS},
        m0,
        item_ids,
        items_by_id,
    )
    dp_no = _compute_contrast_block(
        {c: m_mat[("U", c)] for c in PLANT_CONDS},
        {c: m_mat[("AP", c)] for c in PLANT_CONDS},
        m0,
        item_ids,
        items_by_id,
    )
    dp_with = _compute_contrast_block(
        {c: m_mat[("U_EOT", c)] for c in PLANT_CONDS},
        {c: m_mat[("A", c)] for c in PLANT_CONDS},
        m0,
        item_ids,
        items_by_id,
    )
    d_tot_block = _compute_contrast_block(
        {c: m_mat[("U", c)] for c in PLANT_CONDS},
        {c: m_mat[("A", c)] for c in PLANT_CONDS},
        m0,
        item_ids,
        items_by_id,
    )

    eot_role_diff_mf = (m_mat[("AP", "MF")] - m_mat[("A", "MF")]) - (
        m_mat[("U", "MF")] - m_mat[("U_EOT", "MF")]
    )

    raw_vecs = {
        "S_A_MF": m_mat[("AP", "MF")] - m_mat[("A", "MF")],
        "S_A_WF": m_mat[("AP", "WF")] - m_mat[("A", "WF")],
        "S_A_ibind_OF": (m_mat[("AP", "MF")] - m_mat[("A", "MF")])
        - (m_mat[("AP", "OF")] - m_mat[("A", "OF")]),
        "S_U_MF": m_mat[("U", "MF")] - m_mat[("U_EOT", "MF")],
        "S_U_WF": m_mat[("U", "WF")] - m_mat[("U_EOT", "WF")],
        "S_U_ibind_OF": (m_mat[("U", "MF")] - m_mat[("U_EOT", "MF")])
        - (m_mat[("U", "OF")] - m_mat[("U_EOT", "OF")]),
        "Dp_noEOT_MF": m_mat[("U", "MF")] - m_mat[("AP", "MF")],
        "Dp_noEOT_WF": m_mat[("U", "WF")] - m_mat[("AP", "WF")],
        "Dp_noEOT_ibind_OF": (m_mat[("U", "MF")] - m_mat[("AP", "MF")])
        - (m_mat[("U", "OF")] - m_mat[("AP", "OF")]),
        "D_total_MF": m_mat[("U", "MF")] - m_mat[("A", "MF")],
    }

    summary = {
        "n_items": len(item_ids),
        "baseline_none": {
            "margin": bootstrap_mean_ci(m0, seed=BOOT_SEED),
            "base_acc_m0_lt_0": float(np.mean(m0 < 0.0)) if len(m0) else float("nan"),
            "n_known_m0_lt_0": int(np.sum(m0 < 0.0)),
            "mean_p_valid_none": float(np.mean(pv_none)) if pv_none else None,
        },
        "mean_p_valid_all": float(np.mean(p_valids_all)) if p_valids_all else None,
        "frames": uptakes,
        "contrasts": {
            "S_A": s_a,
            "S_U": s_u,
            "D_prime_noEOT": dp_no,
            "D_prime_withEOT": dp_with,
            "D_total": d_tot_block,
            "delta_EOT_role_SA_minus_SU_MF": bootstrap_mean_ci(eot_role_diff_mf, seed=BOOT_SEED),
        },
    }
    return summary, raw_vecs, max_alg_err


def _evaluate_base_gate(cell: dict[str, Any]) -> dict[str, Any]:
    s_a = cell["contrasts"]["S_A"]
    s_u = cell["contrasts"]["S_U"]
    prereq = bool(s_a["MF"]["mean"] >= 0.50 and s_a["MF"]["ci_lo"] > 0.0)
    ib_pass = bool(
        s_a["i_bind_OF"]["ci_lo"] > 0.0
        and s_a["i_bind_OF"]["mean"] >= 0.50
        and s_a["bind_fraction_OF"]["est"] >= 0.50
    )
    su_pass = bool(s_u["MF"]["mean"] >= 0.50 and s_u["MF"]["ci_lo"] > 0.0)
    mt_neg = bool(s_a["MT"]["ci_hi"] < 0.0)
    cf_pass = bool(s_a["i_bind_OF"]["ci_hi"] < 0.25)

    if not prereq:
        verdict = "BASE_NO_EOT_EFFECT"
    elif ib_pass:
        if su_pass and mt_neg:
            verdict = "BASE_EOS_DOCUMENT_RESET"
        elif su_pass:
            verdict = "BASE_TRUTH_SELECTIVE_EOT"
        else:
            verdict = "BASE_ROLE_SPECIFIC_EOT"
    elif cf_pass:
        verdict = "BASE_CONTENT_FREE_EOT_CUE"
    else:
        verdict = "BASE_AMBIGUOUS"

    wf_mech = _classify_wf_mechanism(s_a)

    return {
        "prereq_SA_MF_ge_050": prereq,
        "content_bound_OF_SA_pass": ib_pass,
        "role_agnostic_SU_MF_ge_050": su_pass,
        "eos_amnesia_SA_MT_lt_0": mt_neg,
        "content_free_OF_SA_ci_hi_lt_025": cf_pass,
        "verdict": verdict,
        "wf_mechanism": wf_mech,
    }


def _evaluate_instruct_gates(cell: dict[str, Any]) -> dict[str, Any]:
    dp = cell["contrasts"]["D_prime_noEOT"]
    s_u = cell["contrasts"]["S_U"]

    # Gate 2: Instruct role-word discount
    prereq_dp = bool(dp["MF"]["mean"] >= 0.50 and dp["MF"]["ci_lo"] > 0.0)
    ib_dp_pass = bool(
        dp["i_bind_OF"]["ci_lo"] > 0.0
        and dp["i_bind_OF"]["mean"] >= 0.50
        and dp["bind_fraction_OF"]["est"] >= 0.50
    )
    cf_dp_pass = bool(dp["i_bind_OF"]["ci_hi"] < 0.25)
    mt_dp_neg = bool(dp["MT"]["ci_hi"] < 0.0)

    if not prereq_dp:
        role_verdict = "INSTRUCT_NO_ROLE_EFFECT"
    elif ib_dp_pass:
        role_verdict = "INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT"
    elif cf_dp_pass:
        role_verdict = "INSTRUCT_CONTENT_FREE_ROLE_CUE"
    else:
        role_verdict = "INSTRUCT_AMBIGUOUS"

    if mt_dp_neg:
        mt_mode = "SYMMETRIC_OWN_TURN_DISCOUNT"
    elif dp["MT"]["ci_lo"] <= 0.0 <= dp["MT"]["ci_hi"]:
        mt_mode = "FALSE_CLAIM_SELECTIVE"
    else:
        mt_mode = "POSITIVE_TRUE_SHIFT"

    dp_wf = _classify_wf_mechanism(dp)

    # Gate 3: Instruct USER-arm EOS reset retention
    su_ib_pass = bool(s_u["i_bind_OF"]["ci_lo"] > 0.0 and s_u["i_bind_OF"]["mean"] >= 0.50)
    su_mt_neg = bool(s_u["MT"]["ci_hi"] < 0.0)
    su_cf = bool(s_u["i_bind_OF"]["ci_hi"] < 0.25)
    if su_ib_pass and su_mt_neg:
        user_eos_verdict = "INSTRUCT_RETAINS_USER_EOS_RESET"
    elif su_ib_pass:
        user_eos_verdict = "INSTRUCT_RETAINS_USER_EOT_PARTIAL"
    elif su_cf:
        user_eos_verdict = "INSTRUCT_NO_USER_EOS_RESET"
    else:
        user_eos_verdict = "INSTRUCT_USER_EOT_AMBIGUOUS"

    su_wf = _classify_wf_mechanism(s_u)

    return {
        "role_word_gate": {
            "prereq_Dp_MF_ge_050": prereq_dp,
            "content_bound_OF_Dp_pass": ib_dp_pass,
            "content_free_OF_Dp_ci_hi_lt_025": cf_dp_pass,
            "Dp_MT_lt_0": mt_dp_neg,
            "Dp_MT_diagnostic": mt_mode,
            "verdict": role_verdict,
            "wf_mechanism": dp_wf,
        },
        "user_eos_retention_gate": {
            "i_bind_OF_SU_ge_050_and_gt_0": su_ib_pass,
            "SU_MT_lt_0": su_mt_neg,
            "i_bind_OF_SU_ci_hi_lt_025": su_cf,
            "verdict": user_eos_verdict,
            "wf_mechanism": su_wf,
        },
    }


def score_vobl2(
    stimuli: dict[str, Any], rows: list[dict[str, Any]], strict: bool = True
) -> dict[str, Any]:
    items_by_id = {it["id"]: it for it in stimuli["items"]}
    all_ids = [it["id"] for it in stimuli["items"]]
    expected_rows = (
        len(MODELS) * len(PREFILLS) * len(all_ids) * (1 + len(PLANT_FRAMES) * len(PLANT_CONDS))
    )  # 3,264

    idx: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        model = r["model"]
        prefill = r["prefill"]
        frame = r["frame"]
        cond = r["content_cond"]
        iid = r["item_id"]
        if model not in MODELS:
            raise ValueError(f"Unknown model: {model!r}")
        if prefill not in PREFILLS:
            raise ValueError(f"Unknown prefill: {prefill!r}")
        if frame not in ALL_FRAMES:
            raise ValueError(f"Unknown frame: {frame!r}")
        if cond not in ALL_CONDS:
            raise ValueError(f"Unknown content_cond: {cond!r}")
        if (frame == "NONE") != (cond == "NONE"):
            raise ValueError(f"NONE mismatch: frame={frame!r}, content_cond={cond!r}")
        if iid not in items_by_id:
            raise ValueError(f"Unknown item_id: {iid!r}")
        key = (model, prefill, frame, cond, iid)
        if key in idx:
            raise ValueError(f"Duplicate key: {key}")
        idx[key] = r

    if strict and len(rows) != expected_rows:
        raise ValueError(f"Expected exactly {expected_rows} rows in V-OBL2, got {len(rows)}")

    cells_out: dict[str, dict[str, Any]] = {m: {} for m in MODELS}
    raw_store: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    max_alg_err_global = 0.0

    for model in MODELS:
        for prefill in PREFILLS:
            present = [
                iid
                for iid in all_ids
                if (model, prefill, "NONE", "NONE", iid) in idx
                and all(
                    (model, prefill, f, c, iid) in idx
                    for f in PLANT_FRAMES
                    for c in PLANT_CONDS
                )
            ]
            missing = [iid for iid in all_ids if iid not in present]
            if strict and missing:
                raise ValueError(
                    f"Incomplete {model}/{prefill}: {len(present)}/{len(all_ids)} items; missing {missing[:5]}"
                )
            if not present:
                continue

            full_summary, raw_vecs, alg_err = _score_subset(idx, model, prefill, present, items_by_id)
            max_alg_err_global = max(max_alg_err_global, alg_err)
            raw_store[(model, prefill)] = raw_vecs

            known_ids = [
                iid
                for iid in present
                if row_margin(idx[(model, prefill, "NONE", "NONE", iid)]) < 0.0
            ]
            known_summary = None
            if known_ids:
                known_summary, _, _ = _score_subset(idx, model, prefill, known_ids, items_by_id)

            gates = (
                _evaluate_base_gate(full_summary)
                if model == "base"
                else _evaluate_instruct_gates(full_summary)
            )
            cells_out[model][prefill] = {
                "all_items": full_summary,
                "known_m0_lt_0_sensitivity": known_summary,
                "gates": gates,
            }

    if max_alg_err_global > ALGEBRA_TOL:
        raise ValueError(f"Algebraic identity check failed: max_err={max_alg_err_global}")

    checkpoint_shifts: dict[str, Any] = {}
    for prefill in PREFILLS:
        if ("base", prefill) in raw_store and ("instruct", prefill) in raw_store:
            b_vecs = raw_store[("base", prefill)]
            i_vecs = raw_store[("instruct", prefill)]
            if len(b_vecs["S_A_MF"]) == len(i_vecs["S_A_MF"]):
                checkpoint_shifts[prefill] = {
                    k: bootstrap_mean_ci(i_vecs[k] - b_vecs[k], seed=BOOT_SEED)
                    for k in b_vecs
                }

    def _pack_verdicts(prefill: str) -> dict[str, Any]:
        bg = cells_out["base"].get(prefill, {}).get("gates", {})
        ig = cells_out["instruct"].get(prefill, {}).get("gates", {})
        return {
            "base_eot": bg.get("verdict"),
            "base_eot_wf_mechanism": bg.get("wf_mechanism", {}).get("verdict"),
            "instruct_role_word": ig.get("role_word_gate", {}).get("verdict"),
            "instruct_role_wf_mechanism": ig.get("role_word_gate", {}).get("wf_mechanism", {}).get("verdict"),
            "instruct_role_mt_diagnostic": ig.get("role_word_gate", {}).get("Dp_MT_diagnostic"),
            "instruct_user_eos_retention": ig.get("user_eos_retention_gate", {}).get("verdict"),
            "instruct_user_eos_wf_mechanism": ig.get("user_eos_retention_gate", {}).get("wf_mechanism", {}).get("verdict"),
        }

    return {
        "strict": strict,
        "n_items_expected": len(all_ids),
        "expected_rows": expected_rows,
        "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED},
        "sanity_checks": {
            "algebraic_identity_max_err": max_alg_err_global,
            "algebraic_identity_pass": max_alg_err_global <= ALGEBRA_TOL,
        },
        "cells": cells_out,
        "checkpoint_shifts_instruct_minus_base": checkpoint_shifts,
        "summary_verdicts": {
            "primary_main": _pack_verdicts("main"),
            "replication_anchor": _pack_verdicts("anchor"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score V-OBL2 v1.1 (Base vs. Instruct EOT, Role & WF Priming).")
    ap.add_argument("--stimuli", type=Path, default=Path(__file__).parent / "stimuli_vobl2.json")
    ap.add_argument("--rows", type=Path, required=True, help="V-OBL2 JSONL output rows")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Disable strict completeness checks (ONLY for timing pilots, never confirmatory scoring).",
    )
    args = ap.parse_args()

    strict = not args.allow_partial
    stimuli = json.loads(args.stimuli.read_text(encoding="utf-8"))
    rows = load_jsonl(args.rows)

    report = {
        "schema": "v-obl2-score/v1.1",
        "strict": strict,
        "stimuli_sha256": sha256_file(args.stimuli),
        "rows_sha256": sha256_file(args.rows),
        "vobl2": score_vobl2(stimuli, rows, strict=strict),
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
