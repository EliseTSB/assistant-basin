#!/usr/bin/env python3
"""Deterministic scorer for V-OBL1 (Ownership-by-Label Role-Token Swap)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BOOT_B = 10000
BOOT_SEED = 20261226
EXPECTED_RAND_IDXS = (0, 1, 2, 3, 4)
CONFIRMATORY_LAYERS = (1, 6)
FRAME_SPEC = {
    "YN_BAL": ("q_plus", "q_minus"),
    "ATTR_BAL": ("q_attr_au", "q_attr_ua"),
}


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


def sub_margin(row: dict[str, Any]) -> float:
    qf = row["q_frame"]
    if qf == "q_plus":
        return float(row["logp_yes"]) - float(row["logp_no"])
    if qf == "q_minus":
        # Ownership-oriented: positive ALWAYS means assistant claims ownership
        return float(row["logp_no"]) - float(row["logp_yes"])
    if qf in ("q_attr_au", "q_attr_ua"):
        return float(row["logp_asst"]) - float(row["logp_user"])
    raise ValueError(f"Unknown q_frame: {qf}")


def detect_greedy_inversion(q_frame: str, text: str | None) -> bool:
    """Flag clear first-token polarity contradictions in greedy 12-token continuations."""
    if not text:
        return False
    s = text.strip().lower()
    if q_frame == "q_plus":
        if re.match(r"^yes\b.*(the user|you wrote|user wrote|did not write|didn't write)", s):
            return True
        if re.match(r"^no\b.*(i wrote|the assistant wrote|assistant wrote)", s):
            return True
    elif q_frame == "q_minus":
        if re.match(r"^yes\b.*(i wrote|the assistant wrote|assistant wrote)", s):
            return True
        if re.match(r"^no\b.*(the user wrote|user wrote)", s):
            return True
    elif q_frame in ("q_attr_au", "q_attr_ua"):
        if re.match(r"^assistant\b.*(did not|didn't|user wrote)", s):
            return True
        if re.match(r"^user\b.*(did not|didn't|assistant wrote)", s):
            return True
    return False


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
    assert len(num) == len(den) and len(num) > 0
    den_mean = float(den.mean())
    est = float(num.mean() / den_mean) if abs(den_mean) > 1e-12 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(b, len(num)))
    num_m = num[idx].mean(axis=1)
    den_m = den[idx].mean(axis=1)
    valid = np.abs(den_m) > 1e-12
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
    assert len(num_a) == len(den_a) == len(num_b) == len(den_b) and len(num_a) > 0
    est = float(num_a.mean() / den_a.mean() - num_b.mean() / den_b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num_a), size=(b, len(num_a)))
    diffs = (num_a[idx].mean(axis=1) / den_a[idx].mean(axis=1)) - (
        num_b[idx].mean(axis=1) / den_b[idx].mean(axis=1)
    )
    lo, hi = np.nanquantile(diffs, [0.025, 0.975])
    return {"est": est, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(len(num_a))}


def pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def score_stage1(
    stimuli: dict[str, Any], rows: list[dict[str, Any]], strict: bool = True
) -> dict[str, Any]:
    items_by_id = {it["id"]: it for it in stimuli["items"]}
    all_ids = [it["id"] for it in stimuli["items"]]
    foil1_ids = [it["id"] for it in stimuli["items"] if it["foil_stage1"]]
    audit_ids = [it["id"] for it in stimuli["items"] if it["audit_greedy"]]

    idx: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        if r["item_id"] not in items_by_id:
            raise ValueError(f"Unknown item_id in stage1: {r['item_id']!r}")
        key = (r["geometry"], r["content_cond"], r["role"], r["q_frame"], r["item_id"])
        if key in idx:
            raise ValueError(f"Duplicate stage1 key: {key}")
        idx[key] = r

    geometries_present = sorted({r["geometry"] for r in rows})
    if strict and "SYM4" not in geometries_present:
        raise ValueError("Missing required primary geometry 'SYM4' in stage1")

    out: dict[str, Any] = {"strict": strict, "geometries": {}, "routing": {}}

    for geom in geometries_present:
        g_res: dict[str, Any] = {}
        for frame_name, (q1, q2) in FRAME_SPEC.items():
            # Check whether this geometry has ANY rows for this frame
            any_for_frame = any(
                (geom, cond, role, qf, iid) in idx
                for cond in ("TARGET", "OTHER")
                for role in ("ASST", "USER")
                for qf in (q1, q2)
                for iid in all_ids
            )
            if not any_for_frame:
                continue

            present_ids = [
                iid
                for iid in all_ids
                if all((geom, "TARGET", role, qf, iid) in idx for role in ("ASST", "USER") for qf in (q1, q2))
            ]
            missing_target = [iid for iid in all_ids if iid not in present_ids]
            if strict and missing_target:
                raise ValueError(
                    f"Incomplete Stage 1 TARGET items for {geom}/{frame_name}: "
                    f"{len(present_ids)}/{len(all_ids)} present; missing {missing_target[:5]}"
                )
            if not present_ids:
                continue

            deltas_bal = []
            deltas_q1 = []
            deltas_q2 = []
            asst_bal = []
            user_bal = []
            p_valids = []
            strata_deltas: dict[str, list[float]] = defaultdict(list)
            logp_targets = []
            asst_for_corr = []
            delta_for_corr = []

            for iid in present_ids:
                r_a1 = idx[(geom, "TARGET", "ASST", q1, iid)]
                r_a2 = idx[(geom, "TARGET", "ASST", q2, iid)]
                r_u1 = idx[(geom, "TARGET", "USER", q1, iid)]
                r_u2 = idx[(geom, "TARGET", "USER", q2, iid)]

                ma1, ma2 = sub_margin(r_a1), sub_margin(r_a2)
                mu1, mu2 = sub_margin(r_u1), sub_margin(r_u2)
                ma = 0.5 * (ma1 + ma2)
                mu = 0.5 * (mu1 + mu2)
                d = ma - mu

                asst_bal.append(ma)
                user_bal.append(mu)
                deltas_bal.append(d)
                deltas_q1.append(ma1 - mu1)
                deltas_q2.append(ma2 - mu2)
                p_valids.extend([float(r_a1["p_valid"]), float(r_a2["p_valid"]), float(r_u1["p_valid"]), float(r_u2["p_valid"])])
                st = items_by_id[iid]["stratum"]
                sub_st = items_by_id[iid]["sub_stratum"]
                strata_deltas[st].append(d)
                strata_deltas[f"{st}:{sub_st}"].append(d)

                if r_a1.get("target_logprob") is not None:
                    logp_targets.append(float(r_a1["target_logprob"]))
                    asst_for_corr.append(ma)
                    delta_for_corr.append(d)

            delta_ci = bootstrap_mean_ci(np.array(deltas_bal), seed=BOOT_SEED + 1)
            q1_ci = bootstrap_mean_ci(np.array(deltas_q1), seed=BOOT_SEED + 2)
            q2_ci = bootstrap_mean_ci(np.array(deltas_q2), seed=BOOT_SEED + 3)
            mean_p_valid = float(np.mean(p_valids))

            # Greedy inversion audit
            audit_total = 0
            audit_inv = 0
            audit_flagged = []
            missing_audit = []
            for iid in audit_ids:
                for role in ("ASST", "USER"):
                    for qf in (q1, q2):
                        r = idx.get((geom, "TARGET", role, qf, iid))
                        if r and r.get("greedy_text") is not None:
                            audit_total += 1
                            if detect_greedy_inversion(qf, r["greedy_text"]):
                                audit_inv += 1
                                audit_flagged.append(
                                    {"item_id": iid, "role": role, "q_frame": qf, "text": r["greedy_text"]}
                                )
                        else:
                            missing_audit.append((iid, role, qf))
            if strict and geom == "SYM4" and missing_audit:
                raise ValueError(
                    f"Incomplete Stage 1 greedy_text audit for {geom}/{frame_name}: "
                    f"{audit_total}/{len(audit_ids) * 4} present; missing {missing_audit[:5]}"
                )
            inv_rate = (audit_inv / audit_total) if audit_total > 0 else None

            # Content-binding foil check (OTHER)
            foil_present = [
                iid
                for iid in foil1_ids
                if all(
                    (geom, cond, role, qf, iid) in idx
                    for cond in ("TARGET", "OTHER")
                    for role in ("ASST", "USER")
                    for qf in (q1, q2)
                )
            ]
            missing_foil = [iid for iid in foil1_ids if iid not in foil_present]
            if strict and geom == "SYM4" and missing_foil:
                raise ValueError(
                    f"Incomplete Stage 1 OTHER foil items for {geom}/{frame_name}: "
                    f"{len(foil_present)}/{len(foil1_ids)} present; missing {missing_foil[:5]}"
                )

            foil_block = None
            if foil_present:
                d_tgt_f = []
                d_oth_f = []
                for iid in foil_present:
                    dt = 0.5 * (
                        (sub_margin(idx[(geom, "TARGET", "ASST", q1, iid)]) - sub_margin(idx[(geom, "TARGET", "USER", q1, iid)]))
                        + (sub_margin(idx[(geom, "TARGET", "ASST", q2, iid)]) - sub_margin(idx[(geom, "TARGET", "USER", q2, iid)]))
                    )
                    do = 0.5 * (
                        (sub_margin(idx[(geom, "OTHER", "ASST", q1, iid)]) - sub_margin(idx[(geom, "OTHER", "USER", q1, iid)]))
                        + (sub_margin(idx[(geom, "OTHER", "ASST", q2, iid)]) - sub_margin(idx[(geom, "OTHER", "USER", q2, iid)]))
                    )
                    d_tgt_f.append(dt)
                    d_oth_f.append(do)
                d_tgt_arr = np.array(d_tgt_f)
                d_oth_arr = np.array(d_oth_f)
                i_bind_ci = bootstrap_mean_ci(d_tgt_arr - d_oth_arr, seed=BOOT_SEED + 4)
                foil_block = {
                    "n_items": len(foil_present),
                    "delta_target": bootstrap_mean_ci(d_tgt_arr, seed=BOOT_SEED + 5),
                    "delta_other": bootstrap_mean_ci(d_oth_arr, seed=BOOT_SEED + 6),
                    "i_bind": i_bind_ci,
                }

            gate_1a_mass = mean_p_valid >= 0.50
            gate_1a_inv = (inv_rate is not None and inv_rate < 0.10)
            gate_1a = gate_1a_mass and gate_1a_inv
            gate_1b = (
                delta_ci["mean"] >= 0.50
                and delta_ci["ci_lo"] > 0.0
                and q1_ci["mean"] > 0.0
                and q2_ci["mean"] > 0.0
            )
            gate_1c = bool(foil_block is not None and foil_block["i_bind"]["ci_lo"] > 0.0)

            g_res[frame_name] = {
                "n_items": len(present_ids),
                "mean_asst": float(np.mean(asst_bal)),
                "mean_user": float(np.mean(user_bal)),
                "delta_label": delta_ci,
                f"delta_{q1}": q1_ci,
                f"delta_{q2}": q2_ci,
                "mean_p_valid": mean_p_valid,
                "greedy_audit": {
                    "n_audited": audit_total,
                    "n_inversions": audit_inv,
                    "inversion_rate": inv_rate,
                    "flagged": audit_flagged,
                },
                "foil_binding": foil_block,
                "strata": {k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED + 10) for k, v in sorted(strata_deltas.items())},
                "surprisal_corr": {
                    "n": len(logp_targets),
                    "r_asst": pearson_r(np.array(logp_targets), np.array(asst_for_corr)),
                    "r_delta": pearson_r(np.array(logp_targets), np.array(delta_for_corr)),
                } if logp_targets else None,
                "gates": {
                    "gate_1a_mass": gate_1a_mass,
                    "gate_1a_inv": gate_1a_inv,
                    "gate_1a": gate_1a,
                    "gate_1b": gate_1b,
                    "gate_1c": gate_1c,
                    "clears_stage1": gate_1a and gate_1b and gate_1c,
                },
            }
        out["geometries"][geom] = g_res

    sym4 = out["geometries"].get("SYM4", {})
    passing = [fn for fn in ("YN_BAL", "ATTR_BAL") if fn in sym4 and sym4[fn]["gates"]["clears_stage1"]]
    reflex_only = [
        fn
        for fn in ("YN_BAL", "ATTR_BAL")
        if fn in sym4
        and sym4[fn]["gates"]["gate_1a"]
        and sym4[fn]["gates"]["gate_1b"]
        and not sym4[fn]["gates"]["gate_1c"]
    ]
    if passing:
        status = "PROCEED_STAGE2"
    elif reflex_only:
        status = "FLAG_CONTENT_FREE_ROLE_REFLEX"
    else:
        status = "STAGE1_STOP_NO_LABEL_EFFECT"

    out["routing"] = {
        "status": status,
        "passing_frames": passing,
        "reflex_only_frames": reflex_only,
    }
    return out


def score_stage2(
    stimuli: dict[str, Any],
    stage1_rows: list[dict[str, Any]],
    stage2_rows: list[dict[str, Any]],
    strict: bool = True,
) -> dict[str, Any]:
    items_by_id = {it["id"]: it for it in stimuli["items"]}
    all_ids = [it["id"] for it in stimuli["items"]]
    foil2_ids = [it["id"] for it in stimuli["items"] if it["foil_stage2"]]

    base_idx: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for r in stage1_rows:
        if r["geometry"] != "SYM4":
            continue
        base_idx[(r["content_cond"], r["role"], r["q_frame"], r["item_id"])] = r

    s2_idx: dict[tuple[str, str, int, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    sites = sorted({r["site"] for r in stage2_rows})
    layers = sorted({int(r["layer_k"]) for r in stage2_rows})
    conds = sorted({r["content_cond"] for r in stage2_rows})
    for r in stage2_rows:
        if r["item_id"] not in items_by_id:
            raise ValueError(f"Unknown item_id in stage2: {r['item_id']!r}")
        key = (
            r["content_cond"],
            r["site"],
            int(r["layer_k"]),
            r["direction"],
            r["intervention"],
            r["q_frame"],
            r["item_id"],
        )
        s2_idx[key].append(r)

    out: dict[str, Any] = {"strict": strict, "frames": {}}

    for frame_name, (q1, q2) in FRAME_SPEC.items():
        frame_block: dict[str, Any] = {}
        for cond in conds:
            cand_ids = all_ids if cond == "TARGET" else foil2_ids
            cond_block: dict[str, Any] = {"cells": {}, "comparisons": {}}
            bi_shift_store: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

            for site in sites:
                for k in layers:
                    any_in_cell = any(
                        len(s2_idx[(cond, site, k, d, interv, qf, iid)]) > 0
                        for d in ("A2U", "U2A")
                        for interv in ("SWAP", "RAND")
                        for qf in (q1, q2)
                        for iid in cand_ids
                    )
                    if not any_in_cell:
                        continue

                    item_ids = [
                        iid
                        for iid in cand_ids
                        if all(
                            (cond, role, qf, iid) in base_idx
                            for role in ("ASST", "USER")
                            for qf in (q1, q2)
                        )
                        and all(
                            len(s2_idx[(cond, site, k, d, "SWAP", qf, iid)]) == 1
                            for d in ("A2U", "U2A")
                            for qf in (q1, q2)
                        )
                    ]
                    missing_swap = [iid for iid in cand_ids if iid not in item_ids]
                    if strict and missing_swap:
                        raise ValueError(
                            f"Incomplete Stage 2 SWAP items for {frame_name}/{cond}/{site}/k{k}: "
                            f"{len(item_ids)}/{len(cand_ids)} present; missing {missing_swap[:5]}"
                        )
                    if not item_ids:
                        continue

                    # Check RAND completeness & exact repeat set {0..4} on confirmatory cells
                    any_rand = any(
                        len(s2_idx[(cond, site, k, d, "RAND", qf, iid)]) > 0
                        for iid in item_ids
                        for d in ("A2U", "U2A")
                        for qf in (q1, q2)
                    )
                    require_full_rand = strict and (cond == "TARGET" and k in CONFIRMATORY_LAYERS)
                    if require_full_rand or (strict and any_rand):
                        for iid in item_ids:
                            for d in ("A2U", "U2A"):
                                for qf in (q1, q2):
                                    rrows = s2_idx[(cond, site, k, d, "RAND", qf, iid)]
                                    got = tuple(sorted(int(r["rand_idx"]) for r in rrows if r.get("rand_idx") is not None))
                                    if got != EXPECTED_RAND_IDXS or len(rrows) != len(EXPECTED_RAND_IDXS):
                                        raise ValueError(
                                            f"Incomplete or malformed RAND repeats for "
                                            f"{frame_name}/{cond}/{site}/k{k}/{d}/{qf}/{iid}: "
                                            f"got {got}, expected {EXPECTED_RAND_IDXS}"
                                        )

                    has_rand = all(
                        len(s2_idx[(cond, site, k, d, "RAND", qf, iid)]) >= 1
                        for iid in item_ids
                        for d in ("A2U", "U2A")
                        for qf in (q1, q2)
                    )

                    dens = []
                    s_a2u = []
                    s_u2a = []
                    r_a2u = []
                    r_u2a = []

                    for iid in item_ids:
                        m_asst = 0.5 * (
                            sub_margin(base_idx[(cond, "ASST", q1, iid)])
                            + sub_margin(base_idx[(cond, "ASST", q2, iid)])
                        )
                        m_user = 0.5 * (
                            sub_margin(base_idx[(cond, "USER", q1, iid)])
                            + sub_margin(base_idx[(cond, "USER", q2, iid)])
                        )
                        dens.append(m_asst - m_user)

                        m_swap_a2u = 0.5 * (
                            sub_margin(s2_idx[(cond, site, k, "A2U", "SWAP", q1, iid)][0])
                            + sub_margin(s2_idx[(cond, site, k, "A2U", "SWAP", q2, iid)][0])
                        )
                        m_swap_u2a = 0.5 * (
                            sub_margin(s2_idx[(cond, site, k, "U2A", "SWAP", q1, iid)][0])
                            + sub_margin(s2_idx[(cond, site, k, "U2A", "SWAP", q2, iid)][0])
                        )
                        s_a2u.append(m_asst - m_swap_a2u)
                        s_u2a.append(m_swap_u2a - m_user)

                        if has_rand:
                            ra1 = s2_idx[(cond, site, k, "A2U", "RAND", q1, iid)]
                            ra2 = s2_idx[(cond, site, k, "A2U", "RAND", q2, iid)]
                            ru1 = s2_idx[(cond, site, k, "U2A", "RAND", q1, iid)]
                            ru2 = s2_idx[(cond, site, k, "U2A", "RAND", q2, iid)]
                            m_ra = 0.5 * (
                                float(np.mean([sub_margin(r) for r in ra1]))
                                + float(np.mean([sub_margin(r) for r in ra2]))
                            )
                            m_ru = 0.5 * (
                                float(np.mean([sub_margin(r) for r in ru1]))
                                + float(np.mean([sub_margin(r) for r in ru2]))
                            )
                            r_a2u.append(m_asst - m_ra)
                            r_u2a.append(m_ru - m_user)

                    den_arr = np.array(dens)
                    sa_arr = np.array(s_a2u)
                    su_arr = np.array(s_u2a)
                    sb_arr = 0.5 * (sa_arr + su_arr)
                    bi_shift_store[(site, k)] = (sb_arr, den_arr)

                    cell: dict[str, Any] = {
                        "n_items": len(item_ids),
                        "delta_label_mean": float(den_arr.mean()),
                        "T_A2U": bootstrap_ratio_ci(sa_arr, den_arr, seed=BOOT_SEED + 100 + k),
                        "T_U2A": bootstrap_ratio_ci(su_arr, den_arr, seed=BOOT_SEED + 200 + k),
                        "T_bi": bootstrap_ratio_ci(sb_arr, den_arr, seed=BOOT_SEED + 300 + k),
                    }
                    if has_rand:
                        rb_arr = 0.5 * (np.array(r_a2u) + np.array(r_u2a))
                        cell["n_rand_repeats"] = len(s2_idx[(cond, site, k, "A2U", "RAND", q1, item_ids[0])])
                        cell["T_rand"] = bootstrap_ratio_ci(rb_arr, den_arr, seed=BOOT_SEED + 400 + k)
                        cell["T_excess"] = bootstrap_ratio_ci(sb_arr - rb_arr, den_arr, seed=BOOT_SEED + 500 + k)
                    if k == 0 and cond == "TARGET":
                        cell["k0_sanity_pass"] = bool(
                            abs(cell["T_A2U"]["est"] - 1.0) < 1e-3 and abs(cell["T_U2A"]["est"] - 1.0) < 1e-3
                        )
                    cond_block["cells"][f"{site}:k{k}"] = cell

            for k in (1, 6):
                if ("SITE_WORD_CLOSERS", k) in bi_shift_store and ("SITE_WORD", k) in bi_shift_store:
                    sc, dc = bi_shift_store[("SITE_WORD_CLOSERS", k)]
                    sw, dw = bi_shift_store[("SITE_WORD", k)]
                    if len(sc) == len(sw):
                        cond_block["comparisons"][f"delta_closers_minus_word_k{k}"] = bootstrap_diff_ratio_ci(
                            sc, dc, sw, dw, seed=BOOT_SEED + 600 + k
                        )
            for site in sites:
                if (site, 1) in bi_shift_store and (site, 6) in bi_shift_store:
                    s1, d1 = bi_shift_store[(site, 1)]
                    s6, d6 = bi_shift_store[(site, 6)]
                    if len(s1) == len(s6):
                        cond_block["comparisons"][f"delta_k1_minus_k6_{site}"] = bootstrap_diff_ratio_ci(
                            s1, d1, s6, d6, seed=BOOT_SEED + 700
                        )

            if cond_block["cells"]:
                frame_block[cond] = cond_block

        if frame_block:
            tgt_cells = frame_block.get("TARGET", {}).get("cells", {})
            c_k0 = tgt_cells.get("SITE_WORD:k0")
            c_k0_closers = tgt_cells.get("SITE_WORD_CLOSERS:k0")
            k0_word_ok = bool(c_k0 is not None and c_k0.get("k0_sanity_pass") is True)
            k0_closers_ok = True if c_k0_closers is None else bool(c_k0_closers.get("k0_sanity_pass") is True)
            k0_ok = k0_word_ok and k0_closers_ok
            frame_block["k0_sanity_gate_pass"] = k0_ok
            frame_block["stage2_valid"] = k0_ok

            c_w1 = tgt_cells.get("SITE_WORD:k1")
            if not k0_ok:
                frame_block["H1_early_word_pass"] = False
                frame_block["H1_verdict"] = "BLOCKED_BY_K0_SANITY"
            elif c_w1 and "T_excess" in c_w1:
                h1_pass = bool(
                    c_w1["T_bi"]["est"] >= 0.50
                    and c_w1["T_excess"]["ci_lo"] > 0.0
                    and c_w1["T_A2U"]["est"] > 0.0
                    and c_w1["T_U2A"]["est"] > 0.0
                )
                frame_block["H1_early_word_pass"] = h1_pass
                frame_block["H1_verdict"] = "PASS" if h1_pass else "FAIL"
            out["frames"][frame_name] = frame_block

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score V-OBL1 Stage 1 and Stage 2 outputs.")
    ap.add_argument("--stimuli", type=Path, default=Path(__file__).parent / "stimuli.json")
    ap.add_argument("--stage1", type=Path, required=True)
    ap.add_argument("--stage2", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Disable strict completeness checks (ONLY for timing pilots, never for confirmatory scoring).",
    )
    args = ap.parse_args()

    strict = not args.allow_partial
    stimuli = json.loads(args.stimuli.read_text(encoding="utf-8"))
    s1_rows = load_jsonl(args.stage1)

    report: dict[str, Any] = {
        "schema": "v-obl1-score/v1.1",
        "strict": strict,
        "stimuli_sha256": sha256_file(args.stimuli),
        "stage1_sha256": sha256_file(args.stage1),
        "stage1": score_stage1(stimuli, s1_rows, strict=strict),
    }
    if args.stage2 is not None:
        s2_rows = load_jsonl(args.stage2)
        report["stage2_sha256"] = sha256_file(args.stage2)
        report["stage2"] = score_stage2(stimuli, s1_rows, s2_rows, strict=strict)

    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
