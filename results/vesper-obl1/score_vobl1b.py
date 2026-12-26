#!/usr/bin/env python3
"""Deterministic scorer for V-OBL1b (EOT Cue vs. Turn-Boundary Unlock on OLMo 2 1B)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BOOT_B = 10000
BOOT_SEED = 20261226
V1B_GEOMETRIES = ("SYM4_EOT", "SYM4_BOTH_EOT", "ALT3")
ATTR_QFRAMES = ("q_attr_au", "q_attr_ua")
ROLES = ("ASST", "USER")
CONDS = ("TARGET", "OTHER")
REPLICATION_TOL_NATS = 0.002
EXPECTED_V1B_ROWS = len(V1B_GEOMETRIES) * 32 * len(CONDS) * len(ROLES) * len(ATTR_QFRAMES)  # 768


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


def attr_margin(row: dict[str, Any]) -> float:
    qf = row["q_frame"]
    if qf not in ATTR_QFRAMES:
        raise ValueError(f"Expected ATTR_BAL q_frame in {ATTR_QFRAMES}, got {qf!r}")
    return float(row["logp_asst"]) - float(row["logp_user"])


def row_p_valid(row: dict[str, Any]) -> float:
    if row.get("p_valid") is not None:
        return float(row["p_valid"])
    return float(math.exp(float(row["logp_asst"])) + math.exp(float(row["logp_user"])))


def detect_greedy_inversion(q_frame: str, text: str | None) -> bool:
    """Flag clear first-token polarity contradictions in greedy 12-token continuations."""
    if not text:
        return False
    s = text.strip().lower()
    if q_frame in ATTR_QFRAMES:
        if re.match(r"^assistant\b.*(did not|didn't|user wrote)", s):
            return True
        if re.match(r"^user\b.*(did not|didn't|assistant wrote)", s):
            return True
    return False


def greedy_first_label(text: str | None) -> str:
    if not text:
        return "other"
    s = text.strip().lower()
    if re.match(r"^assistant\b", s):
        return "assistant"
    if re.match(r"^user\b", s):
        return "user"
    return "other"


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


def eval_weaver_upper_bound(ci: dict[str, float], threshold: float) -> str:
    """Evaluate a sealed Weaver prediction of the form 'whole 95% CI < threshold'.

    HOLDS if ci_hi < threshold; FALSIFIED if ci_lo >= threshold; UNREAD otherwise.
    """
    if math.isnan(ci["ci_lo"]) or math.isnan(ci["ci_hi"]):
        return "UNREAD"
    if ci["ci_hi"] < threshold:
        return "HOLDS"
    if ci["ci_lo"] >= threshold:
        return "FALSIFIED"
    return "UNREAD"


def _index_attr_rows(
    rows: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    source_name: str,
    allow_non_attr: bool = False,
) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    idx: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in rows:
        if r["item_id"] not in items_by_id:
            raise ValueError(f"Unknown item_id in {source_name}: {r['item_id']!r}")
        if r["q_frame"] not in ATTR_QFRAMES:
            if allow_non_attr:
                continue
            raise ValueError(
                f"Unexpected q_frame in {source_name}: {r['q_frame']!r} (expected {ATTR_QFRAMES})"
            )
        if r["role"] not in ROLES:
            raise ValueError(f"Unknown role in {source_name}: {r['role']!r}")
        if r["content_cond"] not in CONDS:
            raise ValueError(f"Unknown content_cond in {source_name}: {r['content_cond']!r}")
        key = (r["geometry"], r["content_cond"], r["role"], r["q_frame"], r["item_id"])
        if key in idx:
            raise ValueError(f"Duplicate key in {source_name}: {key}")
        idx[key] = r
    return idx


def _summarize_geometry(
    geom: str,
    idx: dict[tuple[str, str, str, str, str], dict[str, Any]],
    item_ids: list[str],
    items_by_id: dict[str, dict[str, Any]],
    audit_ids: list[str],
    require_greedy: bool,
    strict: bool,
) -> dict[str, Any]:
    cond_stats: dict[str, Any] = {}
    per_item_delta: dict[str, dict[str, float]] = {}
    per_item_user: dict[str, dict[str, float]] = {}
    per_item_asst: dict[str, dict[str, float]] = {}

    for cond in CONDS:
        present = [
            iid
            for iid in item_ids
            if all((geom, cond, role, qf, iid) in idx for role in ROLES for qf in ATTR_QFRAMES)
        ]
        missing = [iid for iid in item_ids if iid not in present]
        if strict and missing:
            raise ValueError(
                f"Incomplete {geom}/{cond} rows: {len(present)}/{len(item_ids)} items present; missing {missing[:5]}"
            )
        if not present:
            continue

        m_asst_bal, m_user_bal = [], []
        d_bal, d_au, d_ua = [], [], []
        asst_au, user_au, asst_ua, user_ua = [], [], [], []
        p_valids = []
        strata_d: dict[str, list[float]] = defaultdict(list)
        per_item_delta[cond] = {}
        per_item_asst[cond] = {}
        per_item_user[cond] = {}

        for iid in present:
            ra_au = idx[(geom, cond, "ASST", "q_attr_au", iid)]
            ra_ua = idx[(geom, cond, "ASST", "q_attr_ua", iid)]
            ru_au = idx[(geom, cond, "USER", "q_attr_au", iid)]
            ru_ua = idx[(geom, cond, "USER", "q_attr_ua", iid)]

            ma_au, ma_ua = attr_margin(ra_au), attr_margin(ra_ua)
            mu_au, mu_ua = attr_margin(ru_au), attr_margin(ru_ua)
            ma = 0.5 * (ma_au + ma_ua)
            mu = 0.5 * (mu_au + mu_ua)
            d = ma - mu

            per_item_delta[cond][iid] = d
            per_item_asst[cond][iid] = ma
            per_item_user[cond][iid] = mu
            m_asst_bal.append(ma)
            m_user_bal.append(mu)
            d_bal.append(d)
            d_au.append(ma_au - mu_au)
            d_ua.append(ma_ua - mu_ua)
            asst_au.append(ma_au)
            user_au.append(mu_au)
            asst_ua.append(ma_ua)
            user_ua.append(mu_ua)
            p_valids.extend([row_p_valid(ra_au), row_p_valid(ra_ua), row_p_valid(ru_au), row_p_valid(ru_ua)])

            st = items_by_id[iid]["stratum"]
            sub_st = items_by_id[iid]["sub_stratum"]
            strata_d[st].append(d)
            strata_d[f"{st}:{sub_st}"].append(d)

        asst_au_arr, user_au_arr = np.array(asst_au), np.array(user_au)
        asst_ua_arr, user_ua_arr = np.array(asst_ua), np.array(user_ua)

        cond_stats[cond] = {
            "n_items": len(present),
            "mean_asst": float(np.mean(m_asst_bal)),
            "mean_user": float(np.mean(m_user_bal)),
            "delta_label": bootstrap_mean_ci(np.array(d_bal, dtype=np.float64), seed=BOOT_SEED),
            "delta_q_attr_au": bootstrap_mean_ci(np.array(d_au), seed=BOOT_SEED),
            "delta_q_attr_ua": bootstrap_mean_ci(np.array(d_ua), seed=BOOT_SEED),
            "mean_p_valid": float(np.mean(p_valids)),
            "raw_subframes": {
                "asst_q_attr_au_mean": float(asst_au_arr.mean()),
                "user_q_attr_au_mean": float(user_au_arr.mean()),
                "asst_q_attr_ua_mean": float(asst_ua_arr.mean()),
                "user_q_attr_ua_mean": float(user_ua_arr.mean()),
                "sign_pos_rate_asst_au": float(np.mean(asst_au_arr > 0.0)),
                "sign_pos_rate_user_au": float(np.mean(user_au_arr > 0.0)),
                "sign_pos_rate_asst_ua": float(np.mean(asst_ua_arr > 0.0)),
                "sign_pos_rate_user_ua": float(np.mean(user_ua_arr > 0.0)),
                "sign_flip_rate_au": float(np.mean((asst_au_arr > 0.0) & (user_au_arr < 0.0))),
                "sign_flip_rate_ua": float(np.mean((asst_ua_arr > 0.0) & (user_ua_arr < 0.0))),
            },
            "strata": {
                k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED) for k, v in sorted(strata_d.items())
            },
        }

    # Paired I_bind = Delta_label(TARGET) - Delta_label(OTHER)
    i_bind_block = None
    if "TARGET" in per_item_delta and "OTHER" in per_item_delta:
        paired_ids = [
            iid for iid in item_ids
            if iid in per_item_delta["TARGET"] and iid in per_item_delta["OTHER"]
        ]
        if paired_ids:
            i_bind_vals = [
                per_item_delta["TARGET"][iid] - per_item_delta["OTHER"][iid] for iid in paired_ids
            ]
            strata_ib: dict[str, list[float]] = defaultdict(list)
            for iid, val in zip(paired_ids, i_bind_vals):
                st = items_by_id[iid]["stratum"]
                sub_st = items_by_id[iid]["sub_stratum"]
                strata_ib[st].append(val)
                strata_ib[f"{st}:{sub_st}"].append(val)
            i_bind_block = {
                "overall": bootstrap_mean_ci(np.array(i_bind_vals, dtype=np.float64), seed=BOOT_SEED),
                "strata": {
                    k: bootstrap_mean_ci(np.array(v), seed=BOOT_SEED) for k, v in sorted(strata_ib.items())
                },
            }

    # Greedy audit (required on SYM4_EOT TARGET)
    audit_total = 0
    audit_inv = 0
    audit_flagged = []
    missing_audit = []
    first_label_counts: dict[str, dict[str, int]] = {}
    flip_summary: dict[str, Any] = {}

    for qf in ATTR_QFRAMES:
        n_pairs = 0
        n_true_flips = 0
        n_any_diff = 0
        for role in ROLES:
            counts = {"assistant": 0, "user": 0, "other": 0}
            for iid in audit_ids:
                r = idx.get((geom, "TARGET", role, qf, iid))
                if r and r.get("greedy_text") is not None:
                    audit_total += 1
                    txt = r["greedy_text"]
                    counts[greedy_first_label(txt)] += 1
                    if detect_greedy_inversion(qf, txt):
                        audit_inv += 1
                        audit_flagged.append(
                            {"item_id": iid, "role": role, "q_frame": qf, "text": txt}
                        )
                else:
                    missing_audit.append((iid, role, qf))
            first_label_counts[f"{role}_{qf}"] = counts

        for iid in audit_ids:
            ra = idx.get((geom, "TARGET", "ASST", qf, iid))
            ru = idx.get((geom, "TARGET", "USER", qf, iid))
            if ra and ru and ra.get("greedy_text") is not None and ru.get("greedy_text") is not None:
                n_pairs += 1
                la = greedy_first_label(ra["greedy_text"])
                lu = greedy_first_label(ru["greedy_text"])
                if la == "assistant" and lu == "user":
                    n_true_flips += 1
                if la != lu:
                    n_any_diff += 1
        if n_pairs > 0:
            flip_summary[qf] = {
                "n_pairs": n_pairs,
                "n_true_ownership_flips": n_true_flips,
                "true_ownership_flip_rate": n_true_flips / n_pairs,
                "n_any_label_diff": n_any_diff,
            }

    if strict and require_greedy and missing_audit:
        raise ValueError(
            f"Incomplete greedy_text audit for {geom}/TARGET: "
            f"{audit_total}/{len(audit_ids) * 4} present; missing {missing_audit[:5]}"
        )

    greedy_audit = None
    if audit_total > 0 or require_greedy:
        greedy_audit = {
            "n_audited": audit_total,
            "n_inversions": audit_inv,
            "inversion_rate": (audit_inv / audit_total) if audit_total > 0 else None,
            "flagged": audit_flagged,
            "first_label_counts": first_label_counts,
            "flip_summary": flip_summary,
        }

    return {
        "conditions": cond_stats,
        "i_bind": i_bind_block,
        "greedy_audit": greedy_audit,
        "_per_item_asst": per_item_asst,
        "_per_item_user": per_item_user,
    }


def score_stage1b(
    stimuli: dict[str, Any],
    stage1_rows: list[dict[str, Any]],
    stage1b_rows: list[dict[str, Any]],
    strict: bool = True,
) -> dict[str, Any]:
    items_by_id = {it["id"]: it for it in stimuli["items"]}
    foil1_ids = [it["id"] for it in stimuli["items"] if it["foil_stage1"]]
    foil1_set = set(foil1_ids)
    audit_ids = [it["id"] for it in stimuli["items"] if it["audit_greedy"]]

    s1_idx = _index_attr_rows(stage1_rows, items_by_id, "stage1", allow_non_attr=True)
    s1b_idx = _index_attr_rows(stage1b_rows, items_by_id, "stage1b", allow_non_attr=False)

    # Strict schema & completeness checks on stage1b
    if strict:
        extra_geoms = sorted({r["geometry"] for r in stage1b_rows} - set(V1B_GEOMETRIES))
        if extra_geoms:
            raise ValueError(f"Unexpected geometries in stage1b: {extra_geoms}")
        missing_geoms = [g for g in V1B_GEOMETRIES if not any(r["geometry"] == g for r in stage1b_rows)]
        if missing_geoms:
            raise ValueError(f"Missing required geometries in stage1b: {missing_geoms}")
        extra_items = sorted({r["item_id"] for r in stage1b_rows} - foil1_set)
        if extra_items:
            raise ValueError(f"stage1b contains non-foil_stage1 items: {extra_items[:5]}")
        if len(stage1b_rows) != EXPECTED_V1B_ROWS:
            raise ValueError(
                f"Expected exactly {EXPECTED_V1B_ROWS} rows in stage1b, got {len(stage1b_rows)}"
            )

    # Replication check: stage1b TARGET vs stage1 TARGET on SYM4_EOT and ALT3
    rep_checked = 0
    rep_missing_s1 = 0
    max_margin_diff = 0.0
    max_logp_diff = 0.0
    worst_rep: dict[str, Any] | None = None
    for geom in ("SYM4_EOT", "ALT3"):
        for iid in foil1_ids:
            for role in ROLES:
                for qf in ATTR_QFRAMES:
                    k = (geom, "TARGET", role, qf, iid)
                    r1b = s1b_idx.get(k)
                    r1 = s1_idx.get(k)
                    if r1b is None:
                        continue
                    if r1 is None:
                        rep_missing_s1 += 1
                        continue
                    rep_checked += 1
                    mdiff = abs(attr_margin(r1b) - attr_margin(r1))
                    ldiff = max(
                        abs(float(r1b["logp_asst"]) - float(r1["logp_asst"])),
                        abs(float(r1b["logp_user"]) - float(r1["logp_user"])),
                    )
                    if mdiff > max_margin_diff:
                        max_margin_diff = mdiff
                        worst_rep = {
                            "geometry": geom,
                            "item_id": iid,
                            "role": role,
                            "q_frame": qf,
                            "margin_stage1": attr_margin(r1),
                            "margin_stage1b": attr_margin(r1b),
                            "abs_diff": mdiff,
                        }
                    if ldiff > max_logp_diff:
                        max_logp_diff = ldiff

    if strict and rep_missing_s1 > 0:
        raise ValueError(
            f"stage1 is missing {rep_missing_s1} TARGET rows for SYM4_EOT/ALT3 replication check"
        )
    replication_pass = (rep_checked > 0) and (max_margin_diff <= REPLICATION_TOL_NATS)
    replication_check = {
        "n_rows_compared": rep_checked,
        "tolerance_nats": REPLICATION_TOL_NATS,
        "max_abs_margin_diff": max_margin_diff,
        "max_abs_logp_diff": max_logp_diff,
        "worst_row": worst_rep,
        "pass": replication_pass,
    }

    # Internal ASST identity sanity check: SYM4_BOTH_EOT ASST == SYM4_EOT ASST
    asst_id_checked = 0
    asst_id_max_diff = 0.0
    for cond in CONDS:
        for iid in foil1_ids:
            for qf in ATTR_QFRAMES:
                ra = s1b_idx.get(("SYM4_EOT", cond, "ASST", qf, iid))
                rb = s1b_idx.get(("SYM4_BOTH_EOT", cond, "ASST", qf, iid))
                if ra is not None and rb is not None:
                    asst_id_checked += 1
                    asst_id_max_diff = max(asst_id_max_diff, abs(attr_margin(ra) - attr_margin(rb)))
    asst_identity_check = {
        "n_rows_compared": asst_id_checked,
        "tolerance_nats": REPLICATION_TOL_NATS,
        "max_abs_margin_diff": asst_id_max_diff,
        "pass": (asst_id_checked > 0) and (asst_id_max_diff <= REPLICATION_TOL_NATS),
    }

    # Score the 3 V-OBL1b geometries + SYM4 reference (on exact same 32 items)
    geoms_out: dict[str, Any] = {}
    geom_internal: dict[str, Any] = {}
    for geom in V1B_GEOMETRIES:
        res = _summarize_geometry(
            geom=geom,
            idx=s1b_idx,
            item_ids=foil1_ids,
            items_by_id=items_by_id,
            audit_ids=audit_ids,
            require_greedy=(geom == "SYM4_EOT"),
            strict=strict,
        )
        geom_internal[geom] = res
        geoms_out[geom] = {k: v for k, v in res.items() if not k.startswith("_")}

    # SYM4 baseline from stage1.jsonl on exact same 32 foil_stage1 items
    sym4_ref_raw = _summarize_geometry(
        geom="SYM4",
        idx=s1_idx,
        item_ids=foil1_ids,
        items_by_id=items_by_id,
        audit_ids=audit_ids,
        require_greedy=False,
        strict=strict,
    )
    sym4_ref = {k: v for k, v in sym4_ref_raw.items() if not k.startswith("_")}

    # M(USER, SYM4_BOTH_EOT) - M(USER, SYM4) on exact same 32 items
    user_lift: dict[str, Any] = {}
    for cond in CONDS:
        present = [
            iid
            for iid in foil1_ids
            if all(("SYM4_BOTH_EOT", cond, "USER", qf, iid) in s1b_idx for qf in ATTR_QFRAMES)
            and all(("SYM4", cond, "USER", qf, iid) in s1_idx for qf in ATTR_QFRAMES)
        ]
        if strict and cond == "TARGET" and len(present) != len(foil1_ids):
            raise ValueError(
                f"Incomplete SYM4/TARGET USER rows in stage1 for lift comparison: {len(present)}/{len(foil1_ids)}"
            )
        if not present:
            continue
        lifts_bal, lifts_au, lifts_ua = [], [], []
        for iid in present:
            b_au = attr_margin(s1b_idx[("SYM4_BOTH_EOT", cond, "USER", "q_attr_au", iid)])
            b_ua = attr_margin(s1b_idx[("SYM4_BOTH_EOT", cond, "USER", "q_attr_ua", iid)])
            s_au = attr_margin(s1_idx[("SYM4", cond, "USER", "q_attr_au", iid)])
            s_ua = attr_margin(s1_idx[("SYM4", cond, "USER", "q_attr_ua", iid)])
            lifts_au.append(b_au - s_au)
            lifts_ua.append(b_ua - s_ua)
            lifts_bal.append(0.5 * (b_au + b_ua) - 0.5 * (s_au + s_ua))
        user_lift[cond] = {
            "n_items": len(present),
            "lift_bal": bootstrap_mean_ci(np.array(lifts_bal), seed=BOOT_SEED),
            "lift_q_attr_au": bootstrap_mean_ci(np.array(lifts_au), seed=BOOT_SEED),
            "lift_q_attr_ua": bootstrap_mean_ci(np.array(lifts_ua), seed=BOOT_SEED),
        }

    # Pre-registered decision gates (DESIGN-v1b.md)
    content_binding_gates: dict[str, Any] = {}
    for geom in V1B_GEOMETRIES:
        ib = geoms_out[geom]["i_bind"]
        if ib is None:
            passed = False
            ci_gt_0 = False
            mean_ge_025 = False
        else:
            ov = ib["overall"]
            ci_gt_0 = bool(ov["ci_lo"] > 0.0)
            mean_ge_025 = bool(ov["mean"] >= 0.25)
            passed = ci_gt_0 and mean_ge_025
        content_binding_gates[geom] = {
            "i_bind_ci_lo_gt_0": ci_gt_0,
            "i_bind_mean_ge_025": mean_ge_025,
            "pass": passed,
        }

    both_tgt = geoms_out["SYM4_BOTH_EOT"]["conditions"].get("TARGET", {})
    both_delta_ci = both_tgt.get("delta_label", {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0})
    lift_tgt_ci = user_lift.get("TARGET", {}).get("lift_bal", {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0})

    eot_lift_ge_035 = bool(lift_tgt_ci["mean"] >= 0.35)
    eot_lift_ci_gt_0 = bool(lift_tgt_ci["ci_lo"] > 0.0)
    both_delta_lt_030 = bool(both_delta_ci["mean"] < 0.30)
    both_delta_ci_lt_030 = bool(both_delta_ci["ci_hi"] < 0.30)
    eot_as_cue_pass = eot_lift_ge_035 and eot_lift_ci_gt_0 and both_delta_lt_030

    eot_as_cue_gate = {
        "user_lift_mean_ge_035": eot_lift_ge_035,
        "user_lift_ci_lo_gt_0": eot_lift_ci_gt_0,
        "sym4_both_eot_delta_mean_lt_030": both_delta_lt_030,
        "sym4_both_eot_delta_ci_hi_lt_030": both_delta_ci_lt_030,
        "pass": eot_as_cue_pass,
    }

    any_content_binding = any(content_binding_gates[g]["pass"] for g in V1B_GEOMETRIES)
    stop_rule_triggered = not any_content_binding

    if not replication_pass:
        verdict = "BLOCKED_BY_REPLICATION_DRIFT"
    elif stop_rule_triggered and eot_as_cue_pass:
        verdict = "HYPOTHESIS_A_CONFIRMED_CLOSE_1B"
    elif stop_rule_triggered:
        verdict = "STOP_NO_CONTENT_BINDING_CLOSE_1B"
    else:
        verdict = "CONTENT_BINDING_DETECTED_HYPOTHESIS_B"

    # Weaver sealed predictions W22, W23, W24 (open-research #168)
    if not replication_pass:
        weaver_sealed = {
            "W22": {"status": "BLOCKED_BY_REPLICATION_DRIFT", "rule": "whole 95% CI of I_bind(SYM4_EOT) < 0.25"},
            "W23": {"status": "BLOCKED_BY_REPLICATION_DRIFT", "rule": "whole 95% CI of Delta_label(SYM4_BOTH_EOT) < 0.30"},
            "W24": {"status": "BLOCKED_BY_REPLICATION_DRIFT", "rule": "whole 95% CI of I_bind(ALT3) < 0.25"},
        }
    else:
        ib_eot = geoms_out["SYM4_EOT"]["i_bind"]["overall"]
        ib_alt3 = geoms_out["ALT3"]["i_bind"]["overall"]
        weaver_sealed = {
            "W22": {
                "status": eval_weaver_upper_bound(ib_eot, 0.25),
                "metric": "I_bind(SYM4_EOT)",
                "threshold": 0.25,
                "observed": ib_eot,
                "rule": "HOLDS if ci_hi < 0.25; FALSIFIED if ci_lo >= 0.25; UNREAD otherwise",
            },
            "W23": {
                "status": eval_weaver_upper_bound(both_delta_ci, 0.30),
                "metric": "Delta_label(SYM4_BOTH_EOT, TARGET)",
                "threshold": 0.30,
                "observed": both_delta_ci,
                "rule": "HOLDS if ci_hi < 0.30; FALSIFIED if ci_lo >= 0.30; UNREAD otherwise",
            },
            "W24": {
                "status": eval_weaver_upper_bound(ib_alt3, 0.25),
                "metric": "I_bind(ALT3)",
                "threshold": 0.25,
                "observed": ib_alt3,
                "rule": "HOLDS if ci_hi < 0.25; FALSIFIED if ci_lo >= 0.25; UNREAD otherwise",
            },
        }

    return {
        "strict": strict,
        "n_foil_items": len(foil1_ids),
        "bootstrap": {"B": BOOT_B, "seed": BOOT_SEED},
        "sanity_checks": {
            "stage1_replication": replication_check,
            "asst_eot_identity": asst_identity_check,
        },
        "geometries": geoms_out,
        "sym4_stage1_reference_32": sym4_ref,
        "user_eot_lift_both_minus_sym4": user_lift,
        "gates": {
            "content_binding": content_binding_gates,
            "eot_as_cue": eot_as_cue_gate,
            "stop_rule_triggered": stop_rule_triggered,
        },
        "weaver_sealed": weaver_sealed,
        "routing": {
            "verdict": verdict,
            "replication_pass": replication_pass,
            "content_binding_passing_geometries": [
                g for g in V1B_GEOMETRIES if content_binding_gates[g]["pass"]
            ],
            "eot_as_cue_confirmed": eot_as_cue_pass if replication_pass else False,
            "close_olmo_1b": stop_rule_triggered if replication_pass else False,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score V-OBL1b (EOT cue vs. turn-boundary unlock).")
    ap.add_argument("--stimuli", type=Path, default=Path(__file__).parent / "stimuli.json")
    ap.add_argument("--stage1", type=Path, required=True, help="Original V-OBL1 stage1.jsonl")
    ap.add_argument("--stage1b", type=Path, required=True, help="New V-OBL1b stage1b.jsonl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Disable strict completeness checks (ONLY for timing pilots, never confirmatory scoring).",
    )
    args = ap.parse_args()

    strict = not args.allow_partial
    stimuli = json.loads(args.stimuli.read_text(encoding="utf-8"))
    s1_rows = load_jsonl(args.stage1)
    s1b_rows = load_jsonl(args.stage1b)

    report: dict[str, Any] = {
        "schema": "v-obl1b-score/v1.0",
        "strict": strict,
        "stimuli_sha256": sha256_file(args.stimuli),
        "stage1_sha256": sha256_file(args.stage1),
        "stage1b_sha256": sha256_file(args.stage1b),
        "stage1b": score_stage1b(stimuli, s1_rows, s1b_rows, strict=strict),
    }

    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
