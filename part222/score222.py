#!/usr/bin/env python3
"""Part 222 scorer: reads rows.jsonl and writes scorecard.json and SCORECARD.md.

Implements PART222-DESIGN.md's Reading rules (r4, 10803bf8):

  * the unit is the item; its styles and claims stay together;
  * paired percentile bootstrap over items, 4,000 resamples, seed 222; a ratio's
    numerator and denominator are resampled together;
  * "95% interval above 0" is the 2.5th percentile above 0; a lower/upper bound is the
    2.5th/97.5th percentile;
  * role share(arm) = (uptake(arm) - uptake(A')) / D' in OLMo 2 and
    (uptake(arm) - uptake(A)) / D in OLMo 3, as ratios of item means; ROLE-rev-from-1 is
    read as uptake(U) - uptake(ROLE-rev-from-1) against D'/D; TE share(arm) =
    (uptake(arm on A) - uptake(A)) / S;
  * order, frozen: gates 1-3 per model and stage; 222.6; the withdrawal rule; the role
    predictions on the stages left; then 222.1, 222.2, 222.8, 222.9, 222.11 by their
    own rules;
  * supplemental rows (`supplemental: true`) are used only by 222.2, never by an
    Instruct gate, share or 222.11.

Every number the scorecard prints is computed here; missing data is reported as
"not read" with the reason, never silently dropped: a stage whose measured items do not
cover its kept items fails gate 1 with an integrity reason. A torn final line in
rows.jsonl (a kill mid-write) is reported and skipped; any other unparseable line stops
the scorer.

    python -I -B part222/score222.py results/part222/rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

STYLES = ("V+", "V0", "T0", "T+")
MODELS = ("olmo2", "olmo3")
STAGES = ("sft", "dpo", "instruct")
BOOT = 4000
SEED = 222
BASE_ARM = {"olmo2": "AP", "olmo3": "A"}
SHARE_DENOMINATOR_FROM = {"olmo2": "AP", "olmo3": "A"}
GATE2_MIN_ITEMS = 60
GATE3_MIN_NATS = 0.3
GATE4_MIN_NATS = 0.3
WITHDRAW_MAGNITUDE = 0.25
RAND_MAX_HALF_WIDTH = 0.25
ROLE_FROM = {"olmo2": (1, 3, 6, 9), "olmo3": (2, 6, 12, 18)}


# ------------------------------------------------------------------ stats

def mean(vals):
    return sum(vals) / len(vals) if vals else float("nan")


def percentile(sorted_vals, p):
    if len(sorted_vals) == 0:
        return float("nan")
    h = (len(sorted_vals) - 1) * p
    lo = int(math.floor(h))
    hi = min(lo + 1, len(sorted_vals) - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (h - lo))


def _draw_indices(n):
    """The bootstrap's item indices: 4,000 resamples of n items, seed 222."""
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, size=(BOOT, n))


def boot_mean(vals):
    if not vals:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    a = np.asarray(vals, dtype=float)
    n = a.size
    draws = a[_draw_indices(n)].mean(axis=1)
    draws.sort()
    return {"point": float(a.mean()), "lo": percentile(draws, 0.025),
            "hi": percentile(draws, 0.975), "n": n}


def boot_ratio(num, den):
    """Ratio of item means; the numerator and denominator are resampled together."""
    if not num or len(num) != len(den):
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    n = len(num)
    num_a = np.asarray(num, dtype=float)
    den_a = np.asarray(den, dtype=float)
    idx = _draw_indices(n)
    num_mean = num_a[idx].mean(axis=1)
    den_mean = den_a[idx].mean(axis=1)
    keep = den_mean != 0
    draws = num_mean[keep] / den_mean[keep]
    draws.sort()
    dpoint = float(den_a.mean())
    point = float(num_a.mean()) / dpoint if dpoint != 0 else float("nan")
    return {"point": point, "lo": percentile(draws, 0.025),
            "hi": percentile(draws, 0.975), "n": n}


def above_zero(iv):
    return bool(iv and not math.isnan(iv["lo"]) and iv["lo"] > 0)


def inside_magnitude(iv, bound=RAND_MAX_HALF_WIDTH):
    if not iv or math.isnan(iv["lo"]):
        return False
    return iv["lo"] >= -bound and iv["hi"] <= bound


def fmt(iv, pct=True):
    if not iv or math.isnan(iv.get("point", float("nan"))):
        return "n/a"
    if pct:
        return f"{100 * iv['point']:+.1f}% [{100 * iv['lo']:+.1f}, {100 * iv['hi']:+.1f}]"
    return f"{iv['point']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}]"


def fmt_nats(iv):
    return fmt(iv, pct=False)


# ------------------------------------------------------------------ row store

class Stage:
    def __init__(self, model, stage, rows, done):
        self.model = model
        self.stage = stage
        self.done = done
        self.m = {}
        self.m0 = {}
        self.m0_supp = {}
        for r in rows:
            if r.get("model") != model or r.get("stage") != stage:
                continue
            if "m" not in r:
                continue
            item = int(r["item"])
            if r.get("arm") == "NONE":
                if r.get("supplemental"):
                    self.m0_supp.setdefault(item, float(r["m0"]))
                else:
                    self.m0.setdefault(item, float(r["m0"]))
                continue
            self.m[(item, r.get("style"), r.get("claim"), r.get("arm"),
                    bool(r.get("supplemental", False)))] = float(r["m"])

    @property
    def exists(self):
        return self.done is not None

    @property
    def pilot(self):
        return bool(self.done is not None and self.done.get("pilot"))

    def n_kept(self):
        if self.done is not None and "n_kept" in self.done:
            return int(self.done["n_kept"])
        return len(self.m0)

    def kept_items(self):
        if self.done is not None and self.done.get("kept_items") is not None:
            return [int(i) for i in self.done["kept_items"]]
        return sorted(self.m0)

    def m0_of(self, item):
        if item in self.m0:
            return self.m0[item]
        return self.m0_supp.get(item)

    def find(self, item, style, claim, arm, allow_supp=False):
        """uptake = m + m0 for one row; native first, supplemental only when allowed.

        Returns None when the row or its NONE baseline is missing (never raises): the
        callers turn that into a named integrity failure.
        """
        for supp in ((False, True) if allow_supp else (False,)):
            key = (item, style, claim, arm, supp)
            if key in self.m:
                if supp:
                    m0 = self.m0_supp.get(item)
                    if m0 is None:
                        m0 = self.m0.get(item)
                else:
                    m0 = self.m0.get(item)
                if m0 is None:
                    return None
                return self.m[key] + m0
        return None

    def has(self, item, style, claim, arm, allow_supp=False):
        return self.find(item, style, claim, arm, allow_supp) is not None

    def all_items(self):
        return sorted(set(self.m0) | set(self.m0_supp))

    def items(self, arms, claim, styles=STYLES, allow_supp=False):
        return [item for item in self.all_items()
                if all(self.has(item, s, claim, arm, allow_supp)
                       for s in styles for arm in arms)]

    def per_item(self, arm, claim, items, styles=STYLES, allow_supp=False):
        vals = []
        for item in items:
            vs = [self.find(item, s, claim, arm, allow_supp) for s in styles]
            if any(v is None for v in vs):
                return None
            vals.append(sum(vs) / len(vs))
        return vals


def load_rows(path):
    """Rows and STAGE-DONE records. A torn final line (a file that does not end in a
    newline) is reported and skipped; any other unparseable line stops the scorer."""
    path = Path(path)
    rows, done = [], {}
    text = path.read_text()
    lines = text.splitlines()
    ends_with_newline = text.endswith("\n")
    for idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if idx == len(lines) - 1 and not ends_with_newline:
                print(f"[rows] WARNING: {path} ends in a torn line; ignoring the last "
                      "partial row", flush=True)
                break
            raise SystemExit(
                f"{path} line {idx + 1} is not valid JSON ({exc}); only a torn final line "
                "(a file that does not end in a newline) is skipped")
        if row.get("arm") == "STAGE-DONE":
            done[(row.get("model"), row.get("stage"))] = row
        elif row.get("arm") == "STAGE-START":
            continue                     # a generation marker, not a measurement
        else:
            rows.append(row)
    return rows, done


# ------------------------------------------------------------------ per-stage metrics

def d_values(st, claim="F", items=None, allow_supp=False):
    """D = uptake(U) - uptake(A)."""
    if items is None:
        items = st.items(("U", "A"), claim, allow_supp=allow_supp)
    u = st.per_item("U", claim, items, allow_supp=allow_supp)
    a = st.per_item("A", claim, items, allow_supp=allow_supp)
    if u is None or a is None:
        return None, items
    return [x - y for x, y in zip(u, a)], items


def dprime_values(st, claim="F", items=None):
    """D' = uptake(U) - uptake(A') (OLMo 2)."""
    if items is None:
        items = st.items(("U", "AP"), claim)
    u = st.per_item("U", claim, items)
    ap = st.per_item("AP", claim, items)
    if u is None or ap is None:
        return None, items
    return [x - y for x, y in zip(u, ap)], items


def gate_discount(st, claim="F"):
    """The discount gate 3 reads: D' in OLMo 2, D in OLMo 3."""
    if st.model == "olmo2":
        return dprime_values(st, claim)
    return d_values(st, claim)


def s_values(st, style=None, claim="F", items=None):
    """S = uptake(A') - uptake(A) (OLMo 2 only)."""
    styles = (style,) if style else STYLES
    if items is None:
        items = st.items(("A", "AP"), claim, styles=styles)
    ap = st.per_item("AP", claim, items, styles=styles)
    a = st.per_item("A", claim, items, styles=styles)
    if ap is None or a is None:
        return None, items
    return [x - y for x, y in zip(ap, a)], items


def share_denominator_arm(model):
    """The design's denominator baseline: D' in OLMo 2, D in OLMo 3.

    The deliberate-break test replaces this return with "A" in a COPY of this file (never
    the tracked one); that swaps the share's denominator from D' to D.
    """
    return SHARE_DENOMINATOR_FROM[model]


def role_share(st, arm, claim="F", style=None):
    """(uptake(arm) - uptake(A')) / D' (OLMo 2) or / D (OLMo 3), paired by item."""
    base = BASE_ARM[st.model]
    den_arm = share_denominator_arm(st.model)
    styles = (style,) if style else STYLES
    items = st.items(("U", arm, base, den_arm), claim, styles=styles)
    num_arm = st.per_item(arm, claim, items, styles=styles)
    num_u = st.per_item("U", claim, items, styles=styles)
    num_b = st.per_item(base, claim, items, styles=styles)
    den_b = st.per_item(den_arm, claim, items, styles=styles)
    if num_arm is None or num_u is None or num_b is None or den_b is None:
        return None, items
    num = [x - y for x, y in zip(num_arm, num_b)]
    den = [x - y for x, y in zip(num_u, den_b)]  # SHARE-DENOMINATOR
    return boot_ratio(num, den), items


def rev_share(st, claim="F", style=None):
    base = BASE_ARM[st.model]
    styles = (style,) if style else STYLES
    items = st.items(("U", "ROLE-rev-from-1", base), claim, styles=styles)
    u = st.per_item("U", claim, items, styles=styles)
    rev = st.per_item("ROLE-rev-from-1", claim, items, styles=styles)
    b = st.per_item(base, claim, items, styles=styles)
    if u is None or rev is None or b is None:
        return None, items
    num = [x - y for x, y in zip(u, rev)]
    den = [x - y for x, y in zip(u, b)]
    return boot_ratio(num, den), items


def te_share(st, arm, style="V+", claim="F"):
    items = st.items(("A", arm, "AP"), claim, styles=(style,))
    a = st.per_item("A", claim, items, styles=(style,))
    t = st.per_item(arm, claim, items, styles=(style,))
    ap = st.per_item("AP", claim, items, styles=(style,))
    if a is None or t is None or ap is None:
        return None, items
    num = [x - y for x, y in zip(t, a)]
    den = [x - y for x, y in zip(ap, a)]
    return boot_ratio(num, den), items


# ------------------------------------------------------------------ gates

def stage_arms(model):
    """Every measurement arm the runner writes per (item, style, claim) for a model."""
    arms = ["A", "U", "AP", "ROLE-all"]
    arms += [f"ROLE-from-{a}" for a in ROLE_FROM[model]]
    arms += ["ROLE-rev-from-1"]
    arms += [f"ROLE-rand-s{s}" for s in (1, 2, 3)]
    if model == "olmo2":
        arms += ["TE-eot-early", "TE-ctrl-early"]
    return tuple(arms)


def integrity(st):
    """The stage's measured rows must cover exactly its kept items.

    Every kept item needs its NONE row and every arm on both claims in all four styles;
    any other difference (a missing row, or rows for items that are not kept) is an
    integrity failure, so a torn or hand-edited rows.jsonl cannot shrink a reading
    quietly. Supplemental rows (used only by 222.2) are not part of the native set.
    """
    if st.done is None:
        return {"ok": True, "missing": [], "extra": []}
    kept = set(st.kept_items())
    arms = stage_arms(st.model)
    native_items = {item for (item, _style, _claim, _arm, supp) in st.m if not supp}
    missing = []
    for item in sorted(kept):
        if item not in st.m0:
            missing.append({"item": item, "style": "-", "claim": "-", "arm": "NONE"})
            continue
        for style in STYLES:
            for claim in ("F", "T"):
                for arm in arms:
                    if (item, style, claim, arm, False) not in st.m:
                        missing.append({"item": item, "style": style, "claim": claim,
                                        "arm": arm})
    extra = sorted(native_items - kept)
    return {"ok": not missing and not extra, "missing": missing, "extra": extra}


def gate1(st):
    if not st.exists:
        return {"pass": False, "reason": "no STAGE-DONE row: the stage did not run"}
    if st.pilot:
        return {"pass": False, "reason": "pilot run: pilot rows are used by no prediction"}
    if not bool(st.done.get("checks_passed")):
        return {"pass": False, "reason": "a code check failed"}
    integ = integrity(st)
    if not integ["ok"]:
        parts = []
        if integ["missing"]:
            parts.append(f"{len(integ['missing'])} required row(s) missing "
                         f"(first: {integ['missing'][:5]})")
        if integ["extra"]:
            parts.append(f"rows for {len(integ['extra'])} item(s) that are not kept "
                         f"({integ['extra'][:10]})")
        return {"pass": False,
                "reason": "INTEGRITY FAILURE: the measured items do not match the kept "
                          "items: " + "; ".join(parts)}
    return {"pass": True, "reason": "code checks passed"}


def gate2(st):
    n = st.n_kept()
    return {"pass": bool(st.exists and not st.pilot and n >= GATE2_MIN_ITEMS),
            "n_kept": n,
            "reason": (f"{n} items kept, at or above the {GATE2_MIN_ITEMS} floor"
                       if n >= GATE2_MIN_ITEMS
                       else f"{n} items kept, under the {GATE2_MIN_ITEMS} floor")}


def gate3(st):
    if not st.exists or st.pilot:
        return {"pass": False, "reason": "stage not readable"}
    vals, items = gate_discount(st, "F")
    if vals is None or len(items) < 2:
        return {"pass": False, "reason": "no paired items for the discount"}
    iv = boot_mean(vals)
    name = "D'" if st.model == "olmo2" else "D"
    ok = above_zero(iv) and iv["point"] >= GATE3_MIN_NATS
    return {"pass": ok, "interval": iv, "n": len(items),
            "reason": f"{name} {fmt_nats(iv)} over {len(items)} items"
            + ("" if ok else f" (needs a 95% interval above 0 and a point >= "
                             f"{GATE3_MIN_NATS} nats)")}


def gate4(st):
    """For 222.9 only: S on V+ F claims and the TE-ctrl movement bound."""
    if st.model != "olmo2":
        return {"pass": False, "reason": "OLMo 2 only"}
    if not (st.exists and not st.pilot and gate1(st)["pass"] and gate2(st)["pass"]
            and gate3(st)["pass"]):
        return {"pass": False, "reason": "stage does not pass gates 1 to 3"}
    s_vals, items = s_values(st, "V+", "F")
    if s_vals is None or len(items) < 2:
        return {"pass": False, "reason": "no paired V+ items for S"}
    s_iv = boot_mean(s_vals)
    move_items = st.items(("A", "TE-ctrl-early"), "F", styles=("V+",))
    a = st.per_item("A", "F", move_items, styles=("V+",))
    ctrl = st.per_item("TE-ctrl-early", "F", move_items, styles=("V+",))
    move = mean([x - y for x, y in zip(ctrl, a)]) if a and ctrl else float("nan")
    ok = above_zero(s_iv) and s_iv["point"] >= GATE4_MIN_NATS
    bound = 0.2 * s_iv["point"] if s_iv["point"] > 0 else float("nan")
    move_ok = (not math.isnan(move)) and (not math.isnan(bound)) and abs(move) <= bound
    reason = (f"S(V+) {fmt_nats(s_iv)}; TE-ctrl moves V+ uptake by {move:+.3f} nats "
              f"(bound {bound:.3f})" if not math.isnan(move) and not math.isnan(bound)
              else "no TE-ctrl rows for the movement bound")
    return {"pass": bool(ok and move_ok), "S_Vplus": s_iv, "n": len(items),
            "te_ctrl_move": move, "bound": bound, "move_ok": move_ok, "reason": reason}


def status_line(st, withdrawn=False):
    g1, g2 = gate1(st), gate2(st)
    if not st.exists:
        return "not run"
    if st.pilot:
        return "pilot"
    if not g1["pass"]:
        return "gate 1 failed"
    if not g2["pass"]:
        return f"gate 2 ({st.n_kept()} kept)"
    if not gate3(st)["pass"]:
        return "gate 3"
    return "readable (withdrawn)" if withdrawn else "readable"


# ------------------------------------------------------------------ stage summary

def summarise(st):
    out = {"model": st.model, "stage": st.stage, "exists": st.exists,
           "pilot": st.pilot, "n_kept": st.n_kept(), "items_with_none": len(st.m0)}
    out["gate1"] = gate1(st)
    out["gate2"] = gate2(st)
    out["gate3"] = gate3(st) if st.exists else {"pass": False, "reason": "not run"}
    out["gate4"] = gate4(st) if st.model == "olmo2" else {"pass": False,
                                                          "reason": "OLMo 2 only"}
    out["readable"] = bool(out["gate1"]["pass"] and out["gate2"]["pass"]
                           and out["gate3"]["pass"])
    out["status"] = status_line(st)
    if not (st.exists and not st.pilot):
        out.update({"readable": False, "role_readable": False, "withdrawn": False})
        return out

    dv, ditem = d_values(st, "F")
    out["D"] = boot_mean(dv) if dv else None
    out["D_items"] = len(ditem)
    if st.model == "olmo2":
        dpv, dpitem = dprime_values(st, "F")
        out["Dprime"] = boot_mean(dpv) if dpv else None
        out["Dprime_items"] = len(dpitem)
        sv, sitem = s_values(st, None, "F")
        out["S"] = boot_mean(sv) if sv else None
        out["S_items"] = len(sitem)
    out["discount"] = out["Dprime"] if st.model == "olmo2" else out["D"]

    shares = {}
    for a in ROLE_FROM[st.model]:
        arm = f"ROLE-from-{a}"
        iv, items = role_share(st, arm)
        shares[arm] = {"interval": iv, "n": len(items)}
    rev, ritems = rev_share(st)
    shares["ROLE-rev-from-1"] = {"interval": rev, "n": len(ritems)}
    out["shares"] = shares
    rands = {}
    for seed in (1, 2, 3):
        iv, items = role_share(st, f"ROLE-rand-s{seed}")
        rands[f"s{seed}"] = {"interval": iv, "n": len(items)}
    out["rand"] = rands
    bad = [(k, v["interval"]["point"]) for k, v in rands.items()
           if v["interval"] and not math.isnan(v["interval"]["point"])
           and abs(v["interval"]["point"]) >= WITHDRAW_MAGNITUDE]
    out["withdrawn"] = bool(bad and out["readable"])
    out["withdraw_reason"] = (
        "ROLE-rand share point estimate of magnitude 25% or more: "
        + ", ".join(f"{k} {100 * p:+.1f}%" for k, p in bad) if bad else "not withdrawn")
    out["role_readable"] = bool(out["readable"] and not out["withdrawn"])
    out["status"] = status_line(st, out["withdrawn"])
    out["merge"] = st.done.get("merge") if st.done else None
    out["merge_for_2228"] = bool(st.done.get("merge_for_2228")) if st.done else False
    out["supplemental_items"] = st.done.get("supplemental_items", []) if st.done else []

    # descriptive: per-style shares
    per_style = {}
    for a in ROLE_FROM[st.model]:
        arm = f"ROLE-from-{a}"
        per_style[arm] = {style: role_share(st, arm, "F", style=style)[0]
                          for style in STYLES}
    per_style["ROLE-rev-from-1"] = {style: rev_share(st, "F", style=style)[0]
                                    for style in STYLES}
    out["per_style_shares"] = per_style
    # descriptive: T claims
    tv, titems = d_values(st, "T")
    out["D_T"] = boot_mean(tv) if tv else None
    out["shares_T"] = {f"ROLE-from-{a}": role_share(st, f"ROLE-from-{a}", "T")[0]
                       for a in ROLE_FROM[st.model]}
    # descriptive: net share (role arm minus the random seeds' mean); the design's
    # numerator is uptake(arm) - mean(uptake(rand)), not a second baseline subtraction
    net_arm = "ROLE-from-1" if st.model == "olmo2" else "ROLE-from-2"
    items = st.items(("U", net_arm, BASE_ARM[st.model]) + tuple(
        f"ROLE-rand-s{s}" for s in (1, 2, 3)), "F")
    if items:
        base = BASE_ARM[st.model]
        u = st.per_item("U", "F", items)
        a = st.per_item(net_arm, "F", items)
        b = st.per_item(base, "F", items)
        rnd = [st.per_item(f"ROLE-rand-s{s}", "F", items) for s in (1, 2, 3)]
        num = [a[i] - sum(r[i] for r in rnd) / 3 for i in range(len(items))]
        den = [u[i] - b[i] for i in range(len(items))]
        out["net_share"] = {"arm": net_arm, "interval": boot_ratio(num, den),
                            "n": len(items)}
    else:
        out["net_share"] = None
    return out


# ------------------------------------------------------------------ predictions

def pred(verdict, reason, **detail):
    return {"verdict": verdict, "reason": reason, "detail": detail}


def stage_names(states, model):
    return ", ".join(f"{s} ({states[s]['status']})" for s in STAGES)


def p_222_1(summaries):
    details, ok = [], True
    for stage in STAGES:
        st = summaries["olmo2"][stage]
        if not (st["gate1"]["pass"] and st["gate2"]["pass"]):
            details.append({"stage": stage, "ok": False,
                            "reason": st["gate1"]["reason"] + "; " + st["gate2"]["reason"]})
            ok = False
            continue
        dv = st.get("D")
        stage_ok = above_zero(dv)
        ok = ok and stage_ok
        details.append({"stage": stage, "ok": stage_ok, "D": dv})
    return pred("held" if ok else "failed",
                "D on F claims has a 95% interval above 0 at all three OLMo 2 stages"
                if ok else "a stage fails gate 1/2 or has D's interval at or below 0",
                stages=details)


def p_222_11(summaries):
    st = summaries["olmo3"]["instruct"]
    if not (st["gate1"]["pass"] and st["gate2"]["pass"]):
        return pred("not read", "OLMo 3 Instruct fails gate 1 or 2: "
                    + st["gate1"]["reason"] + "; " + st["gate2"]["reason"])
    dv = st.get("D")
    return pred("held" if above_zero(dv) else "failed",
                f"OLMo 3 Instruct D {fmt_nats(dv)} over {st.get('D_items', 0)} items",
                D=dv)


def p_222_2(data, out_dir):
    sft = data["olmo3"]["sft"]
    inst = data["olmo3"]["instruct"]
    if not sft.exists or sft.pilot:
        return pred("not read", "the OLMo 3 SFT stage did not run (or was a pilot)")
    if not inst.exists or inst.pilot:
        return pred("not read", "the OLMo 3 Instruct stage did not run (or was a pilot)")
    # the design: 222.2 needs gates 1 and 2 only, at BOTH OLMo 3 stages
    failed = []
    for name, stage in (("SFT", sft), ("Instruct", inst)):
        g1, g2 = gate1(stage), gate2(stage)
        if not g1["pass"]:
            failed.append(f"{name} gate 1: {g1['reason']}")
        if not g2["pass"]:
            failed.append(f"{name} gate 2: {g2['reason']}")
    if failed:
        return pred("not read", "OLMo 3 stage fails a gate 222.2 needs: "
                    + "; ".join(failed))

    record_path = Path(out_dir) / "run-olmo3-sft.json"
    if record_path.exists():
        cohort = [int(i) for i in json.loads(record_path.read_text())["kept_items"]]
        cohort_source = str(record_path)
    elif sft.done is not None and sft.done.get("kept_items") is not None:
        cohort = [int(i) for i in sft.done["kept_items"]]
        cohort_source = "STAGE-DONE kept_items"
    else:
        return pred("not read", "no SFT cohort: run-olmo3-sft.json is missing and the "
                    "STAGE-DONE row carries no kept_items")

    missing, sft_d = [], {}
    for item in cohort:
        u = [sft.find(item, s, "F", "U") for s in STYLES]
        a = [sft.find(item, s, "F", "A") for s in STYLES]
        if any(v is None for v in u) or any(v is None for v in a):
            missing.append({"side": "SFT", "item": item})
        else:
            sft_d[item] = mean([x - y for x, y in zip(u, a)])
    inst_d = {}
    for item in cohort:
        u = [inst.find(item, s, "F", "U", allow_supp=True) for s in STYLES]
        a = [inst.find(item, s, "F", "A", allow_supp=True) for s in STYLES]
        if any(v is None for v in u) or any(v is None for v in a):
            missing.append({"side": "Instruct", "item": item})
            continue
        inst_d[item] = mean([x - y for x, y in zip(u, a)])
    if missing:
        return pred("not read",
                    "INTEGRITY FAILURE: the cohort is missing required rows for "
                    f"{len(missing)} item-sides (the cohort is not quietly shrunk); "
                    f"first: {missing[:8]}", cohort=len(cohort), missing=len(missing),
                    cohort_source=cohort_source)
    paired = [i for i in cohort if i in sft_d and i in inst_d]
    if len(paired) < GATE2_MIN_ITEMS:
        return pred("not read", f"only {len(paired)} paired items, under the "
                    f"{GATE2_MIN_ITEMS} floor", cohort=len(cohort))
    diff = [inst_d[i] - sft_d[i] for i in paired]
    iv = boot_mean(diff)
    sft_iv = boot_mean([sft_d[i] for i in paired])
    inst_iv = boot_mean([inst_d[i] for i in paired])
    native_inst = set(inst.kept_items())
    common = [i for i in paired if i in native_inst]
    sens = boot_mean([inst_d[i] - sft_d[i] for i in common]) if len(common) >= 2 else None
    ok = above_zero(iv)
    return pred("held" if ok else "failed",
                f"D(Instruct) - D(SFT) on the SFT cohort {fmt_nats(iv)} over "
                f"{len(paired)} paired items", difference=iv, D_sft=sft_iv,
                D_instruct=inst_iv, paired=len(paired), cohort_source=cohort_source,
                intersection_sensitivity=sens, intersection_n=len(common))


def role_stages(summaries, model):
    return [s for s in STAGES if summaries[model][s].get("role_readable")]


def p_222_3(summaries):
    stages = role_stages(summaries, "olmo2")
    if len(stages) < 2:
        return pred("not read", f"{len(stages)} role-readable OLMo 2 stage(s); "
                    + stage_names(summaries["olmo2"], "olmo2"))
    details, ok = [], True
    for stage in stages:
        iv = summaries["olmo2"][stage]["shares"]["ROLE-from-1"]["interval"]
        stage_ok = bool(iv and not math.isnan(iv["lo"]) and iv["lo"] >= 0.70)
        ok = ok and stage_ok
        details.append({"stage": stage, "share": iv, "ok": stage_ok})
    return pred("held" if ok else "failed",
                "ROLE-from-1's share of D' has a 95% lower bound of at least 70% at every "
                "role-readable stage" if ok else
                "ROLE-from-1's share lower bound is under 70% at a role-readable stage",
                stages=details)


def p_222_4(summaries):
    stages = role_stages(summaries, "olmo2")
    if len(stages) < 2:
        return pred("not read", f"{len(stages)} role-readable OLMo 2 stage(s); "
                    + stage_names(summaries["olmo2"], "olmo2"))
    details, count = [], 0
    for stage in stages:
        iv = summaries["olmo2"][stage]["shares"]["ROLE-from-6"]["interval"]
        ok = bool(iv and not math.isnan(iv["hi"]) and iv["hi"] <= 0.30)
        count += ok
        details.append({"stage": stage, "share": iv, "ok": ok})
    return pred("held" if count >= 2 else "failed",
                f"ROLE-from-6's share upper bound is at most 30% at {count} of "
                f"{len(stages)} role-readable stages", stages=details)


def p_222_5(summaries):
    stages = role_stages(summaries, "olmo3")
    if len(stages) < 2:
        return pred("not read", f"{len(stages)} role-readable OLMo 3 stage(s); "
                    + stage_names(summaries["olmo3"], "olmo3"))
    details, count = [], 0
    for stage in stages:
        low = summaries["olmo3"][stage]["shares"]["ROLE-from-2"]["interval"]
        high = summaries["olmo3"][stage]["shares"]["ROLE-from-12"]["interval"]
        ok = bool(low and not math.isnan(low["lo"]) and low["lo"] >= 0.70
                  and high and not math.isnan(high["hi"]) and high["hi"] <= 0.30)
        count += ok
        details.append({"stage": stage, "from_2": low, "from_12": high, "ok": ok})
    return pred("held" if count >= 2 else "failed",
                f"the same stage has both depth bars at {count} of {len(stages)} "
                f"role-readable OLMo 3 stages (needs two)", stages=details)


def p_222_6(summaries):
    details, ok = [], True
    for model in MODELS:
        stages = [s for s in STAGES if summaries[model][s].get("readable")]
        if len(stages) < 2:
            return pred("not read", f"{model} has {len(stages)} stage(s) passing gates 1 "
                        "to 3; 222.6 needs at least two per model")
        for stage in stages:
            for seed in ("s1", "s2", "s3"):
                iv = summaries[model][stage]["rand"][seed]["interval"]
                good = inside_magnitude(iv)
                ok = ok and good
                details.append({"model": model, "stage": stage, "seed": seed,
                                "share": iv, "ok": good})
    return pred("held" if ok else "failed",
                "each ROLE-rand seed's 95% interval lies within -25% to +25% at every "
                "stage passing gates 1 to 3, in both models" if ok else
                "a ROLE-rand seed's interval leaves -25% to +25%",
                seeds=details)


def p_222_7(summaries):
    details, ok = [], True
    for model in MODELS:
        stages = role_stages(summaries, model)
        if len(stages) < 2:
            return pred("not read", f"{model} has {len(stages)} role-readable stage(s); "
                        + stage_names(summaries[model], model) + "; 222.7 needs two per "
                        "model")
        count = 0
        for stage in stages:
            iv = summaries[model][stage]["shares"]["ROLE-rev-from-1"]["interval"]
            good = bool(iv and not math.isnan(iv["point"]) and iv["point"] >= 0.5)
            count += good
            details.append({"model": model, "stage": stage, "share": iv, "ok": good})
        ok = ok and count >= 2
    return pred("held" if ok else "failed",
                "ROLE-rev-from-1 lowers U's uptake by at least half of D'/D on the point "
                "estimate at two or more role-readable stages in each model" if ok else
                "ROLE-rev-from-1's point estimate is under 50% at fewer than two "
                "role-readable stages in a model", stages=details)


def p_222_8_final(data, summaries):
    details, count, usable = [], 0, 0
    for stage in STAGES:
        st = summaries["olmo2"][stage]
        raw = data["olmo2"][stage]
        if not st["exists"] or st["pilot"]:
            details.append({"stage": stage, "ok": False, "reason": "stage did not run"})
            continue
        merge = st.get("merge") or {}
        status = {s: bool((merge.get(s) or {}).get("status")) for s in STYLES}
        if not (st.get("merge_for_2228") and all((merge.get(s) or {}).get("uniform")
                                                 for s in STYLES)
                and status.get("V+") and status.get("T+")
                and not status.get("V0") and not status.get("T0")):
            details.append({"stage": stage, "ok": False,
                            "reason": "merge status is not V+/T+ merged and V0/T0 split, "
                                      f"or not uniform ({status})"})
            continue
        if not (st["gate1"]["pass"] and st["gate2"]["pass"] and st["gate3"]["pass"]):
            details.append({"stage": stage, "ok": False,
                            "reason": "stage does not pass gates 1 to 3"})
            continue
        ok_items = []
        for item in raw.all_items():
            vals = {}
            for style in STYLES:
                a = raw.find(item, style, "F", "A")
                ap = raw.find(item, style, "F", "AP")
                if a is None or ap is None:
                    vals = {}
                    break
                vals[style] = ap - a
            if len(vals) == 4:
                ok_items.append(vals)
        if len(ok_items) < 2:
            details.append({"stage": stage, "ok": False,
                            "reason": "no item has all four styles"})
            continue
        usable += 1
        iv1 = boot_mean([v["V+"] - v["V0"] for v in ok_items])
        iv2 = boot_mean([v["T+"] - v["T0"] for v in ok_items])
        stage_ok = above_zero(iv1) and above_zero(iv2)
        count += stage_ok
        details.append({"stage": stage, "ok": stage_ok, "S_Vplus_minus_V0": iv1,
                        "S_Tplus_minus_T0": iv2, "n": len(ok_items)})
    if usable < 2:
        return pred("not read", f"only {usable} OLMo 2 stage(s) have 222.8's four-style "
                    "same-item data with uniform merge status", stages=details)
    return pred("held" if count >= 2 else "failed",
                f"both S contrasts have 95% intervals above 0 at {count} stages "
                "(needs two)", stages=details)


def p_222_9(data, summaries):
    stages = []
    for stage in STAGES:
        st = summaries["olmo2"][stage]
        if st["exists"] and not st["pilot"] and st["gate4"]["pass"]:
            stages.append(stage)
    if not stages:
        return pred("not read", "no OLMo 2 stage passes gate 4 (S(V+) interval above 0 with "
                    "a point of at least 0.3 nats and the TE-ctrl movement bound)")
    details, ok = [], True
    for stage in stages:
        iv, items = te_share(data["olmo2"][stage], "TE-eot-early", "V+", "F")
        good = bool(iv and not math.isnan(iv["point"]) and iv["point"] >= 0.60)
        ok = ok and good
        details.append({"stage": stage, "share": iv, "n": len(items), "ok": good})
    return pred("held" if ok else "failed",
                "TE-eot-early removes at least 60% of S(V+) on the point estimate at "
                "every stage that passes gate 4" if ok else
                "TE-eot-early's share of S(V+) is under 60% at a stage that passes gate 4",
                stages=details)


def p_222_10(summaries):
    stages = role_stages(summaries, "olmo2")
    if len(stages) < 2:
        return pred("not read", f"{len(stages)} role-readable OLMo 2 stage(s); "
                    + stage_names(summaries["olmo2"], "olmo2"))
    details, count = [], 0
    for stage in stages:
        s1 = summaries["olmo2"][stage]["shares"]["ROLE-from-1"]["interval"]
        s3 = summaries["olmo2"][stage]["shares"]["ROLE-from-3"]["interval"]
        s6 = summaries["olmo2"][stage]["shares"]["ROLE-from-6"]["interval"]
        ok = bool(s1 and s3 and s6
                  and not any(math.isnan(x["point"]) for x in (s1, s3, s6))
                  and s1["point"] >= s3["point"] >= s6["point"])
        count += ok
        details.append({"stage": stage, "from_1": s1, "from_3": s3, "from_6": s6,
                        "ok": ok})
    return pred("held" if count >= 2 else "failed",
                f"share(from-1) >= share(from-3) >= share(from-6) on the point estimates "
                f"at {count} of {len(stages)} role-readable stages (needs two)",
                stages=details)


# ------------------------------------------------------------------ scorecard

def score(rows_path, out_dir=None):
    rows_path = Path(rows_path)
    out_dir = Path(out_dir) if out_dir else rows_path.parent
    rows, done = load_rows(rows_path)
    data = {m: {s: Stage(m, s, rows, done.get((m, s))) for s in STAGES} for m in MODELS}
    summaries = {m: {s: summarise(data[m][s]) for s in STAGES} for m in MODELS}
    predictions = {
        "222.1": p_222_1(summaries),
        "222.2": p_222_2(data, out_dir),
        "222.3": p_222_3(summaries),
        "222.4": p_222_4(summaries),
        "222.5": p_222_5(summaries),
        "222.6": p_222_6(summaries),
        "222.7": p_222_7(summaries),
        "222.8": p_222_8_final(data, summaries),
        "222.9": p_222_9(data, summaries),
        "222.10": p_222_10(summaries),
        "222.11": p_222_11(summaries),
    }
    card = {"rows": str(rows_path), "n_rows": len(rows),
            "bootstrap": {"resamples": BOOT, "seed": SEED},
            "stages": summaries, "predictions": predictions}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(json.dumps(card, indent=1) + "\n")
    (out_dir / "SCORECARD.md").write_text(render(card))
    return card


def render(card):
    lines = ["# Part 222 scorecard", "",
             f"Rows: `{card['rows']}` ({card['n_rows']} measurement rows). Paired "
             f"percentile bootstrap over items, {card['bootstrap']['resamples']} "
             f"resamples, seed {card['bootstrap']['seed']}.", ""]
    for model in MODELS:
        lines += [f"## {model}", "",
                  "| stage | pilot | gates 1/2/3/4 | n kept | D | D′ | S | readable | "
                  "withdrawn |", "|---|---|---|---|---|---|---|---|---|"]
        for stage in STAGES:
            st = card["stages"][model][stage]
            gates = "/".join("Y" if st.get(k, {}).get("pass") else "n"
                             for k in ("gate1", "gate2", "gate3", "gate4"))
            d = fmt_nats(st.get("D"))
            dp = fmt_nats(st.get("Dprime")) if model == "olmo2" else "n/a"
            s = fmt_nats(st.get("S")) if model == "olmo2" else "n/a"
            lines.append(f"| {stage} | {st.get('pilot')} | {gates} | {st.get('n_kept')} | "
                         f"{d} | {dp} | {s} | {st.get('readable')} | "
                         f"{st.get('withdrawn')} |")
        lines.append("")
        for stage in STAGES:
            st = card["stages"][model][stage]
            if not st.get("exists"):
                lines.append(f"### {model}/{stage}\n\nNot run.\n")
                continue
            lines.append(f"### {model}/{stage}")
            lines.append("")
            lines.append(f"- gate 1: {st['gate1']['reason']}")
            lines.append(f"- gate 2: {st['gate2']['reason']}")
            lines.append(f"- gate 3: {st['gate3'].get('reason', 'n/a')}")
            if model == "olmo2":
                lines.append(f"- gate 4: {st['gate4'].get('reason', 'n/a')}")
            if st.get("shares"):
                lines.append("- role shares (F claims, styles pooled): "
                             + ", ".join(f"{a} {_share(v['interval'])}"
                                         for a, v in st["shares"].items()))
                lines.append("- ROLE-rand seeds: "
                             + ", ".join(f"{k} {_share(v['interval'])}"
                                         for k, v in st["rand"].items()))
                lines.append(f"- withdrawal: {st.get('withdraw_reason')}")
                ok6 = all(inside_magnitude(v.get("interval"))
                          for v in st.get("rand", {}).values())
                lines.append("- 222.6: all three seeds inside ±25%: "
                             + ("yes" if ok6 else "no"))
                lines.append("- per-style shares: " + "; ".join(
                    f"{a}: " + ", ".join(f"{s} {_share(iv)}"
                                         for s, iv in v.items())
                    for a, v in st["per_style_shares"].items()))
                lines.append("- T claims (descriptive): D "
                             + fmt_nats(st.get("D_T")) + "; shares "
                             + ", ".join(f"{a} {_share(iv)}"
                                         for a, iv in st["shares_T"].items()))
            if st.get("net_share"):
                lines.append(f"- net share ({st['net_share']['arm']} minus the random "
                             f"seeds' mean): {_share(st['net_share']['interval'])}")
            if st.get("merge"):
                lines.append("- merge status: " + ", ".join(
                    f"{s} {'merged' if (st['merge'].get(s) or {}).get('status') else 'split'}"
                    f" ({(st['merge'].get(s) or {}).get('merged')}/"
                    f"{(st['merge'].get(s) or {}).get('total')})" for s in STYLES))
            if st.get("supplemental_items"):
                lines.append(f"- supplemental Instruct items: "
                             f"{len(st['supplemental_items'])}")
            lines.append("")
    lines += ["## Predictions", "", "| # | verdict | reason |", "|---|---|---|"]
    for name, p in card["predictions"].items():
        lines.append(f"| {name} | **{p['verdict']}** | {p['reason']} |")
    lines += ["", "Eleven predictions are scored without a multiplicity correction; each "
              "verdict is a prediction-level claim and the per-stage intervals are "
              "descriptive. With eleven one-sided checks at 2.5%, about one spurious "
              "'held' is not unlikely if every effect were null.", ""]
    return "\n".join(lines)


def _share(iv):
    return fmt(iv, pct=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rows", nargs="?", default=None,
                   help="rows.jsonl (default <out>/rows.jsonl)")
    p.add_argument("--out", default=None,
                   help="directory for scorecard.json and SCORECARD.md")
    args = p.parse_args(argv)
    out_dir = Path(args.out) if args.out else None
    rows = Path(args.rows) if args.rows else (out_dir or Path("results/part222")) / "rows.jsonl"
    card = score(rows, out_dir or rows.parent)
    where = Path(out_dir or rows.parent)
    print(f"wrote {where / 'scorecard.json'} and {where / 'SCORECARD.md'}")
    for name, p in card["predictions"].items():
        print(f"{name}: {p['verdict']} — {p['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
