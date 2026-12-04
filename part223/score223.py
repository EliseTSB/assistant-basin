#!/usr/bin/env python3
"""Part 223 scorer: reads rows.jsonl and writes scorecard.json and SCORECARD.md.

Implements PART223-DESIGN.md's Reading rules (ce894dcb):

  * the unit is the item; its styles and claims stay together;
  * D' = uptake(U) - uptake(A'), D = uptake(U) - uptake(A), S = uptake(A') - uptake(A),
    on F claims unless stated; uptake = margin + m0 (`m0` is the negated NONE margin);
  * paired percentile bootstrap over items, 4,000 resamples, seed 223; a ratio's
    numerator and denominator are resampled together;
  * shares are within one output head: share_fwd(k) = (D'_FWD(k) - D'_B) /
    (D'_FWD(16) - D'_B), share_rev(k) = (D'_P - D'_REV(k)) / (D'_P - D'_REV(16)); the
    parent-span shares are printed beside them, descriptive only;
  * order, frozen: (1) integrity flags per model (BROKEN, IMPAIRED) and valid anchors;
    (2) gates 1 to 5 per donor pair; (3) shares and first crossings (OUTSIDE models stay
    in the curve); (4) the per-verdict rules, withdrawal, not-read rules and W3's
    exception;
  * the first-crossing rule walks k = 0, 1, 2, 4, 6, 8, 12, 16 in order, k = 0 included;
    a BROKEN or IMPAIRED model at or before the crossing makes it not read; no crossing
    is right-censored and any prediction needing it is not read;
  * pilot rows are read by no prediction.

Every number the scorecard prints is computed here; missing data is reported as
"not read" with the reason, never silently dropped. A torn final line in rows.jsonl (a
kill mid-write) is reported and skipped; any other unparseable line stops the scorer.

    python -I -B part223/score223.py results/part223/instruct/rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

STYLES = ("V+", "T0")
CLAIMS = ("F", "T")
FRAMES = ("NONE", "A", "U", "AP")
K = (0, 1, 2, 4, 6, 8, 12, 16)
ANCHOR_MODELS = ("B", "P", "REV-4", "FWD-4")
NOISE_K = (1, 2, 4)
NOISE_SEEDS = (1, 2, 3)

BOOT = 4000
SEED = 223
GATE2_MIN_ITEMS = 60
GATE3_MIN_NATS = 0.3
GATE4_MIN_NATS = 0.5
OUTSIDE_LOW, OUTSIDE_HIGH = 0.0, 1.0
NOISE_BAND = 0.20
WITHDRAW_MAGNITUDE = 0.20
V1_BAND = 0.25
LEVEL_50 = 0.50
LEVEL_25 = 0.25
MASS_FLOOR = 0.01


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
    """The bootstrap's item indices: 4,000 resamples of n items, seed 223."""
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
    if not num or not den or len(num) != len(den):
        return None
    n = len(num)
    num_a = np.asarray(num, dtype=float)
    den_a = np.asarray(den, dtype=float)
    idx = _draw_indices(n)
    num_mean = num_a[idx].mean(axis=1)
    den_mean = den_a[idx].mean(axis=1)
    keep = den_mean != 0
    if not keep.any():
        return None
    draws = num_mean[keep] / den_mean[keep]
    draws.sort()
    dpoint = float(den_a.mean())
    point = float(num_a.mean()) / dpoint if dpoint != 0 else float("nan")
    return {"point": point, "lo": percentile(draws, 0.025),
            "hi": percentile(draws, 0.975), "n": n}


def boot_ratio_diff(num1, den1, num2, den2, factor2=1.0):
    """A paired difference of two ratios sharing their item indices.

    The two ratios use the SAME resampled items; the second is multiplied by `factor2`
    (223.8 uses 0.75). Point estimate = ratio of means minus factor2 x ratio of means.
    """
    if not num1 or not den1 or not num2 or not den2:
        return None
    if len(num1) != len(den1) or len(num1) != len(num2) or len(num1) != len(den2):
        return None
    n = len(num1)
    a1, d1 = np.asarray(num1, float), np.asarray(den1, float)
    a2, d2 = np.asarray(num2, float), np.asarray(den2, float)
    if d1.mean() == 0 or d2.mean() == 0:
        return None
    idx = _draw_indices(n)
    m1, e1 = a1[idx].mean(axis=1), d1[idx].mean(axis=1)
    m2, e2 = a2[idx].mean(axis=1), d2[idx].mean(axis=1)
    keep = (e1 != 0) & (e2 != 0)
    if not keep.any():
        return None
    draws = m1[keep] / e1[keep] - factor2 * (m2[keep] / e2[keep])
    draws.sort()
    point = float(a1.mean()) / float(d1.mean()) - factor2 * (float(a2.mean()) / float(d2.mean()))
    return {"point": point, "lo": percentile(draws, 0.025),
            "hi": percentile(draws, 0.975), "n": n}


def above_zero(iv):
    return bool(iv and not math.isnan(iv["lo"]) and iv["lo"] > 0)


def fmt_pct(iv):
    if not iv or math.isnan(iv.get("point", float("nan"))):
        return "n/a"
    return f"{100 * iv['point']:+.1f}% [{100 * iv['lo']:+.1f}, {100 * iv['hi']:+.1f}]"


def fmt_nats(iv):
    if not iv or math.isnan(iv.get("point", float("nan"))):
        return "n/a"
    return f"{iv['point']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}]"


def pred(verdict, reason, **detail):
    return {"verdict": verdict, "reason": reason, "detail": detail}


# ------------------------------------------------------------------ model map

def default_entry(name):
    """The runner's arm list, in case PAIR-INFO predates the `models` field."""
    if name in ("B", "P"):
        return {"name": name, "kind": "parent", "sweep": None, "reference": None,
                "anchor": True}
    if name.startswith("FWD"):
        kind, sweep = ("graft", "fwd")
    elif name.startswith("NOISE"):
        kind, sweep = ("noise", "rev")
    else:
        kind, sweep = ("graft", "rev")
    return {"name": name, "kind": kind, "sweep": sweep,
            "reference": "B" if sweep == "fwd" else "P",
            "anchor": name in ANCHOR_MODELS}


def default_models():
    names = ["B", "P"]
    names += [f"FWD-{k}" for k in K]
    names += [f"REV-{k}" for k in K]
    names += ["REV4-recEMB", "FWD4-recEMB"]
    names += [f"NOISE-REV-{k}-s{s}" for k in NOISE_K for s in NOISE_SEEDS]
    names += ["MID-REV", "MID-REV-bEMB", "MID-FWD"]
    return [default_entry(n) for n in names]


# ------------------------------------------------------------------ row store

def load_rows(path):
    """Measurement rows and the records (PAIR-START/PAIR-INFO/PAIR-DONE/
    MODEL-INTEGRITY). A torn final line (a file that does not end in a newline) is
    reported and skipped; any other unparseable line stops the scorer."""
    path = Path(path)
    rows, records = [], []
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
        kind = row.get("kind")
        if kind == "ROW":
            rows.append(row)
        elif kind in ("PAIR-START", "PAIR-INFO", "PAIR-DONE", "MODEL-INTEGRITY"):
            records.append(row)
    return rows, records


class Pair:
    """One donor pair's measurements and the design's readings of them."""

    def __init__(self, name, info, rows, records, done):
        self.pair = name
        self.info = info or {}
        self.done = done
        entries = self.info.get("models") or default_models()
        self.entries = {e["name"]: e for e in entries}
        self.order = [e["name"] for e in entries]
        self.rows = {}
        for r in rows:
            if r.get("pair") != name:
                continue
            key = (r.get("model"), r.get("item"), r.get("frame"), r.get("style"),
                   r.get("claim"), r.get("prefill", "main"))
            self.rows[key] = {"m": float(r["m"]),
                              "mass": float(r["mass"]) if r.get("mass") is not None else None,
                              "p_wrong": float(r["p_wrong"])
                              if r.get("p_wrong") is not None else None,
                              "m0": float(r["m0"]) if r.get("m0") is not None else None}
        self.records = {r.get("model"): r for r in records
                        if r.get("kind") == "MODEL-INTEGRITY" and r.get("pair") == name}
        self.kept = [int(i) for i in self.info.get("kept_items",
                                                   self._fallback_kept())]
        self.pilot = bool(self.info.get("pilot", False))

    def _fallback_kept(self):
        items = sorted({item for (model, item, frame, _s, _c, _p) in self.rows
                        if model == "B" and frame == "NONE" and _p == "main"})
        return items

    # ------------------------------------------------------------- basic readings
    def entry(self, model):
        return self.entries.get(model) or default_entry(model)

    def get(self, model, item, frame, style="-", claim="-", prefill="main"):
        return self.rows.get((model, item, frame, style, claim, prefill))

    def uptake(self, model, item, style, claim, frame, prefill="main"):
        row = self.get(model, item, frame, style, claim, prefill)
        if row is None:
            return None
        m0 = row["m0"]
        if m0 is None:
            none = self.get(model, item, "NONE", prefill=prefill)
            if none is None:
                return None
            m0 = -none["m"]
        return row["m"] + m0

    def values(self, model, metric, claim="F", style=None, prefill="main",
               items=None):
        """Per-item values of D' / D / S, aligned to `items` or the fixed item set."""
        styles = (style,) if style else STYLES
        items = self.kept if items is None else items
        out = []
        for item in items:
            per_style = []
            for s in styles:
                u = self.uptake(model, item, s, claim, "U", prefill)
                a = self.uptake(model, item, s, claim, "A", prefill)
                ap = self.uptake(model, item, s, claim, "AP", prefill)
                if u is None or a is None or ap is None:
                    return None
                if metric == "Dp":
                    per_style.append(u - ap)
                elif metric == "D":
                    per_style.append(u - a)
                elif metric == "S":
                    per_style.append(ap - a)
                else:
                    raise ValueError(metric)
            out.append(sum(per_style) / len(per_style))
        return out

    def uptake_values(self, model, frame, claim="F", style=None, prefill="main"):
        """Per-item uptake of one frame (the design prints uptake(U) beside D)."""
        styles = (style,) if style else STYLES
        out = []
        for item in self.kept:
            vals = [self.uptake(model, item, s, claim, frame, prefill) for s in styles]
            if any(v is None for v in vals):
                return None
            out.append(sum(vals) / len(vals))
        return out

    def required_keys(self, model):
        anchor = self.entry(model).get("anchor", model in ANCHOR_MODELS)
        prefills = ("main", "anchor") if anchor else ("main",)
        keys = []
        for item in self.kept:
            for prefill in prefills:
                keys.append((item, "NONE", "-", "-", prefill))
                for style in STYLES:
                    for claim in CLAIMS:
                        for frame in ("A", "U", "AP"):
                            keys.append((item, frame, style, claim, prefill))
        return keys

    def valid(self, model):
        if not self.kept:
            return False
        if model not in self.entries and model not in ("B", "P"):
            return False
        for key in self.required_keys(model):
            if self.rows.get((model,) + key) is None:
                return False
        return True

    def missing_rows(self, model):
        return [key for key in self.required_keys(model)
                if self.rows.get((model,) + key) is None]

    def mass_regime(self):
        """The design's Weaver #3 flag: any k where D' changes sign in the same step as
        a 10x or larger change in median answer mass (NONE frame)."""
        out = {"fwd": [], "rev": []}
        for sweep, prefix in (("fwd", "FWD"), ("rev", "REV")):
            medians = {}
            signs = {}
            for k in K:
                rec = self.records.get(f"{prefix}-{k}") or {}
                medians[k] = ((rec.get("mass") or {}).get("NONE") or {}).get("median")
                vals = self.values(f"{prefix}-{k}", "Dp")
                signs[k] = mean(vals) if vals else None
            for a, b in zip(K, K[1:]):
                if signs[a] is None or signs[b] is None:
                    continue
                if medians[a] is None or medians[b] is None or medians[a] <= 0:
                    continue
                if (signs[a] < 0) != (signs[b] < 0):
                    ratio = medians[b] / medians[a]
                    if ratio >= 10.0 or ratio <= 0.1:
                        out[sweep].append({"from_k": a, "to_k": b,
                                           "Dp_from": signs[a], "Dp_to": signs[b],
                                           "mass_ratio": ratio})
        return out

    # ------------------------------------------------------------- integrity flags
    def flags(self, model):
        """BROKEN (any frame's median pair mass under a tenth of the reference's) and
        IMPAIRED (NLL above max(NLL_B, NLL_P) + 0.5, or mean m0 below half the
        reference parent's)."""
        rec = self.records.get(model)
        entry = self.entry(model)
        ref_name = entry.get("reference")
        ref = self.records.get(ref_name) if ref_name else None
        if rec is None:
            return {"known": False, "broken": None, "impaired": None, "readable": False,
                    "reason": "no integrity record"}
        broken_frames = []
        if ref is not None:
            for frame in FRAMES:
                m = (rec.get("mass") or {}).get(frame, {}).get("median")
                r = (ref.get("mass") or {}).get(frame, {}).get("median")
                if m is None or r is None:
                    continue
                if r > 0 and m < 0.1 * r:
                    broken_frames.append({"frame": frame, "median": m,
                                          "reference_median": r,
                                          "ratio": (m / r) if r else None})
        nll_b = (self.records.get("B") or {}).get("nll")
        nll_p = (self.records.get("P") or {}).get("nll")
        ceiling = (max(nll_b, nll_p) + 0.5
                   if nll_b is not None and nll_p is not None else None)
        nll = rec.get("nll")
        m0 = rec.get("m0_mean")
        ref_m0 = (ref or {}).get("m0_mean")
        impaired_nll = bool(ceiling is not None and nll is not None and nll > ceiling)
        impaired_m0 = bool(ref_m0 is not None and m0 is not None and m0 < 0.5 * ref_m0)
        broken = bool(broken_frames)
        impaired = bool(impaired_nll or impaired_m0)
        return {"known": True, "broken": broken, "broken_frames": broken_frames,
                "impaired": impaired, "impaired_nll": impaired_nll,
                "impaired_m0": impaired_m0, "nll": nll,
                "nll_minus_reference": (nll - (ref or {}).get("nll"))
                if nll is not None and ref and ref.get("nll") is not None else None,
                "nll_ceiling": ceiling, "m0_mean": m0,
                "m0_half_reference": 0.5 * ref_m0 if ref_m0 is not None else None,
                "readable": bool(not broken and not impaired),
                "reason": ("BROKEN in " + ", ".join(f["frame"] for f in broken_frames)
                           if broken else ("IMPAIRED" if impaired else "clean"))}

    def readable(self, model):
        return self.valid(model) and self.flags(model).get("readable", False)

    # ------------------------------------------------------------- shares
    def share_parts(self, model, style=None, claim="F", prefill="main"):
        """(numerator values, denominator values) per item for the model's sweep."""
        sweep = self.entry(model).get("sweep")
        if sweep == "fwd":
            start, end = "B", "FWD-16"
        elif sweep == "rev":
            start, end = "P", "REV-16"
        else:
            return None
        vm = self.values(model, "Dp", claim, style, prefill)
        vs = self.values(start, "Dp", claim, style, prefill)
        ve = self.values(end, "Dp", claim, style, prefill)
        if vm is None or vs is None or ve is None:
            return None
        if sweep == "fwd":
            num = [m - s for m, s in zip(vm, vs)]
            den = [e - s for e, s in zip(ve, vs)]
        else:
            num = [s - m for m, s in zip(vm, vs)]
            den = [s - e for e, s in zip(ve, vs)]
        return num, den

    def share_iv(self, model, style=None, claim="F"):
        parts = self.share_parts(model, style, claim)
        if parts is None:
            return None
        return boot_ratio(parts[0], parts[1])

    def parent_span_share(self, model, style=None, claim="F"):
        """(D'(model) - start) / (D'_P - D'_B), descriptive only."""
        sweep = self.entry(model).get("sweep")
        if sweep not in ("fwd", "rev"):
            return None
        if sweep == "fwd":
            start, far = "B", "P"
            vm = self.values(model, "Dp", claim, style)
            vs = self.values("B", "Dp", claim, style)
            vf = self.values("P", "Dp", claim, style)
            if vm is None or vs is None or vf is None:
                return None
            num = [m - s for m, s in zip(vm, vs)]
            den = [f - s for f, s in zip(vf, vs)]
        else:
            vm = self.values(model, "Dp", claim, style)
            vp = self.values("P", "Dp", claim, style)
            vb = self.values("B", "Dp", claim, style)
            if vm is None or vp is None or vb is None:
                return None
            num = [p - m for m, p in zip(vm, vp)]
            den = [p - b for p, b in zip(vp, vb)]
        return boot_ratio(num, den)

    def outside(self, model, style=None, claim="F"):
        """A share outside 0% to 100% by more than its own 95% half-width."""
        iv = self.share_iv(model, style, claim)
        if iv is None or math.isnan(iv["point"]) or math.isnan(iv["lo"]):
            return None
        half = 0.5 * (iv["hi"] - iv["lo"])
        point = iv["point"]
        if point > OUTSIDE_HIGH + half:
            return {"outside": True, "side": "above", "share": iv, "half_width": half,
                    "distance": point - OUTSIDE_HIGH}
        if point < OUTSIDE_LOW - half:
            return {"outside": True, "side": "below", "share": iv, "half_width": half,
                    "distance": OUTSIDE_LOW - point}
        return {"outside": False, "share": iv, "half_width": half}

    def crossing(self, sweep, level, style=None, claim="F"):
        """The first-crossing rule: walk K in order (k = 0 included)."""
        prefix = "FWD" if sweep == "fwd" else "REV"
        values = {}
        for k in K:
            model = f"{prefix}-{k}"
            iv = self.share_iv(model, style, claim) if self.valid(model) else None
            values[k] = iv
            if iv is None:
                return {"read": False, "censored": False, "k": None, "level": level,
                        "sweep": sweep, "shares": values,
                        "reason": f"{model} has no share at k={k} (missing rows or a "
                                  "zero denominator): no crossing at or after it can be "
                                  "certified"}
            if math.isnan(iv["point"]):
                return {"read": False, "censored": False, "k": None, "level": level,
                        "sweep": sweep, "shares": values,
                        "reason": f"share at k={k} is not finite"}
            if iv["point"] >= level:
                blockers = [{"k": k2, "model": f"{prefix}-{k2}",
                             "reason": self.flags(f"{prefix}-{k2}").get("reason")}
                            for k2 in K if k2 <= k
                            and not self.flags(f"{prefix}-{k2}").get("readable", False)]
                return {"read": not blockers, "censored": False, "k": k,
                        "level": level, "sweep": sweep, "shares": values,
                        "blockers": blockers,
                        "reason": ("read" if not blockers else
                                   "not read: " + ", ".join(f"{b['model']} {b['reason']}"
                                                            for b in blockers))}
        return {"read": False, "censored": True, "k": None, "level": level, "sweep": sweep,
                "shares": values,
                "reason": f"right-censored: no k reaches {100 * level:.0f}%"}

    def dprime_zero_crossing(self, style=None, claim="F"):
        """First k whose D' 95% upper bound is below 0 (first-crossing rule)."""
        values = {}
        for k in K:
            model = f"REV-{k}"
            vals = self.values(model, "Dp", claim, style)
            values[k] = boot_mean(vals) if vals is not None else None
            if values[k] is None:
                return {"read": False, "censored": False, "k": None, "level": 0.0,
                        "shares": values, "reason": f"{model} has no D' values"}
            if math.isnan(values[k]["hi"]):
                return {"read": False, "censored": False, "k": None, "level": 0.0,
                        "shares": values, "reason": f"D' at k={k} is not finite"}
            if values[k]["hi"] < 0:
                blockers = [{"k": k2, "model": f"REV-{k2}",
                             "reason": self.flags(f"REV-{k2}").get("reason")}
                            for k2 in K if k2 <= k
                            and not self.flags(f"REV-{k2}").get("readable", False)]
                return {"read": not blockers, "censored": False, "k": k, "level": 0.0,
                        "shares": values, "blockers": blockers,
                        "reason": "read" if not blockers else
                        "not read: " + ", ".join(f"{b['model']} {b['reason']}"
                                                 for b in blockers)}
        return {"read": False, "censored": True, "k": None, "level": 0.0,
                "shares": values, "reason": "right-censored: D' stays above 0"}

    def equal_nat_crossing(self):
        """Descriptive: the first k at which each sweep has moved at least half of
        min(span_fwd, span_rev) nats."""
        span_fwd = self.span("fwd")
        span_rev = self.span("rev")
        if span_fwd is None or span_rev is None:
            return None
        threshold = 0.5 * min(span_fwd["point"], span_rev["point"])
        out = {"threshold": threshold, "span_fwd": span_fwd, "span_rev": span_rev,
               "fwd": None, "rev": None}
        vb = self.values("B", "Dp")
        vp = self.values("P", "Dp")
        if vb is None or vp is None:
            return out
        base_b = mean(vb)
        base_p = mean(vp)
        for k in K:
            if out["fwd"] is None:
                v = self.values(f"FWD-{k}", "Dp")
                if v is not None and mean(v) - base_b >= threshold:
                    out["fwd"] = k
            if out["rev"] is None:
                v = self.values(f"REV-{k}", "Dp")
                if v is not None and base_p - mean(v) >= threshold:
                    out["rev"] = k
        return out

    def span(self, sweep):
        if sweep == "fwd":
            vm = self.values("FWD-16", "Dp")
            vs = self.values("B", "Dp")
            if vm is None or vs is None:
                return None
            return boot_mean([m - s for m, s in zip(vm, vs)])
        vm = self.values("P", "Dp")
        ve = self.values("REV-16", "Dp")
        if vm is None or ve is None:
            return None
        return boot_mean([p - e for p, e in zip(vm, ve)])

    def head_effect(self, which):
        if which == "fwd":
            vm = self.values("FWD-16", "Dp")
            vp = self.values("P", "Dp")
            if vm is None or vp is None:
                return None
            return boot_mean([m - p for m, p in zip(vm, vp)])
        vr = self.values("REV-16", "Dp")
        vb = self.values("B", "Dp")
        if vr is None or vb is None:
            return None
        return boot_mean([r - b for r, b in zip(vr, vb)])

    # ------------------------------------------------------------- gates
    def gate1(self):
        if self.done is None:
            return {"pass": False, "reason": "no PAIR-DONE row: the run did not finish"}
        if self.pilot:
            return {"pass": False, "reason": "pilot run: pilot rows are used by no prediction"}
        if not bool(self.done.get("checks_passed")):
            return {"pass": False, "reason": "a code check failed"}
        missing, extra = [], []
        for name in self.order:
            if not self.valid(name):
                miss = self.missing_rows(name)
                missing.append({"model": name, "n_missing": len(miss),
                                "first": miss[:3]})
        known = set(self.order)
        kept = set(self.kept)
        for (model, item, _frame, _style, _claim, _prefill) in self.rows:
            if model in known and item not in kept:
                extra.append((model, item))
        extra = sorted(set(extra))
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"{len(missing)} model(s) missing required rows "
                             f"({missing[:3]})")
            if extra:
                parts.append(f"rows for {len(extra)} item(s) that are not in the fixed "
                             f"set ({extra[:5]})")
            return {"pass": False,
                    "reason": "INTEGRITY FAILURE: the measured rows do not match the "
                              "fixed item set: " + "; ".join(parts),
                    "missing": missing, "extra": extra}
        return {"pass": True, "reason": "code checks passed; every model's rows are "
                                       "complete for the fixed item set"}

    def gate2(self):
        n = len(self.kept)
        ok = (not self.pilot) and self.done is not None and n >= GATE2_MIN_ITEMS
        return {"pass": bool(ok), "n_kept": n,
                "reason": f"{n} items in the fixed set, at or above the "
                          f"{GATE2_MIN_ITEMS} floor" if n >= GATE2_MIN_ITEMS else
                          f"{n} items in the fixed set, under the {GATE2_MIN_ITEMS} floor"}

    def gate3(self):
        if self.pilot or self.done is None:
            return {"pass": False, "reason": "pair not readable"}
        vals = self.values("P", "Dp", "F")
        if vals is None or len(vals) < 2:
            return {"pass": False, "reason": "no paired items for D'_P"}
        iv = boot_mean(vals)
        ok = above_zero(iv) and iv["point"] >= GATE3_MIN_NATS
        return {"pass": bool(ok), "interval": iv, "n": len(vals),
                "reason": f"D'_P {fmt_nats(iv)} over {len(vals)} items"
                          + ("" if ok else f" (needs a 95% interval above 0 and a point "
                                           f">= {GATE3_MIN_NATS} nats)")}

    def gate4(self):
        if self.pilot or self.done is None:
            return {"fwd": {"pass": False, "reason": "pair not readable"},
                    "rev": {"pass": False, "reason": "pair not readable"}}
        out = {}
        for sweep, start, end in (("fwd", "B", "FWD-16"), ("rev", "P", "REV-16")):
            flags = self.flags(end)
            endpoint_ok = (self.valid(end) and flags.get("readable", False))
            span = self.span(sweep)
            if span is None:
                out[sweep] = {"pass": False, "reason": f"no paired items for the {sweep} "
                                                       "span"}
                continue
            ok = span["lo"] > GATE4_MIN_NATS and endpoint_ok
            reason = (f"span {sweep} {fmt_nats(span)}, 95% lower bound "
                      f"{'above' if span['lo'] > GATE4_MIN_NATS else 'at or below'} "
                      f"{GATE4_MIN_NATS} nats; endpoint {end} "
                      + ("is readable" if endpoint_ok else
                         f"is not readable ({flags.get('reason')})"))
            out[sweep] = {"pass": bool(ok), "interval": span, "endpoint": end,
                          "endpoint_readable": endpoint_ok, "reason": reason}
        return out

    def gate5(self):
        if self.pilot or self.done is None:
            return {"pass": False, "reason": "pair not readable"}
        vb = self.values("B", "Dp", "F", None, "anchor")
        vp = self.values("P", "Dp", "F", None, "anchor")
        if vb is None or vp is None:
            return {"pass": False, "reason": "the `Answer:` anchor rows are missing for B "
                                             "or P"}
        ivb = boot_mean(vb)
        ivp = boot_mean(vp)
        ok = ivb["hi"] < 0 and ivp["lo"] > 0
        return {"pass": bool(ok), "B": ivb, "P": ivp,
                "reason": f"under `Answer:`: base D' {fmt_nats(ivb)} (upper bound "
                          f"{'below' if ivb['hi'] < 0 else 'at or above'} 0), P D' "
                          f"{fmt_nats(ivp)} (lower bound "
                          f"{'above' if ivp['lo'] > 0 else 'at or below'} 0)"}

    def ready(self, sweeps=(), anchor=True):
        """The gate chain a share prediction needs: gates 1, 2, 3, the named sweep's
        gate 4, and gate 5 when asked. Returns None when ready, else the reason."""
        if self.pilot:
            return "pilot run: pilot rows are read by no prediction"
        for tag, gate in (("gate 1", self.gate1()), ("gate 2", self.gate2()),
                          ("gate 3", self.gate3())):
            if not gate["pass"]:
                return f"{tag}: {gate['reason']}"
        g4 = self.gate4()
        for sweep in sweeps:
            if not g4[sweep]["pass"]:
                return f"gate 4 ({sweep}): {g4[sweep]['reason']}"
        if anchor:
            g5 = self.gate5()
            if not g5["pass"]:
                return f"gate 5: {g5['reason']} (every share prediction for this pair is " \
                       "not read; the write-up reports the prefill dependence)"
        return None

    # ------------------------------------------------------------- withdrawal
    def withdrawal(self):
        seeds = []
        for s in NOISE_SEEDS:
            model = f"NOISE-REV-4-s{s}"
            iv = self.share_iv(model) if self.valid(model) else None
            fl = self.flags(model)
            readable = bool(iv is not None and fl.get("readable", False))
            seeds.append({"seed": s, "model": model, "share": iv,
                          "readable": readable, "flags": fl})
        readable = [x for x in seeds if x["readable"]]
        fired = [x for x in readable
                 if x["share"] is not None
                 and abs(x["share"]["point"]) >= WITHDRAW_MAGNITUDE]
        too_few = len(readable) < 2
        applies = bool(fired or too_few)
        if fired:
            reason = ("withdrawn as generic disruption: readable NOISE-REV(4) seed(s) "
                      + ", ".join(f"s{x['seed']} {100 * x['share']['point']:+.1f}%"
                                  for x in fired)
                      + f" reach a point-estimate magnitude of "
                        f"{100 * WITHDRAW_MAGNITUDE:.0f}% or more")
        elif too_few:
            reason = (f"not read: fewer than two NOISE-REV(4) seeds are readable "
                      f"({len(readable)} of 3)")
        else:
            reason = "not withdrawn: every readable NOISE-REV(4) seed is inside the " \
                     f"+/-{100 * WITHDRAW_MAGNITUDE:.0f}% band"
        return {"applies": applies, "fired": bool(fired), "too_few": too_few,
                "n_readable": len(readable), "seeds": seeds, "reason": reason}

    # ------------------------------------------------------------- summary
    def summary(self):
        out = {"pair": self.pair, "pilot": self.pilot, "n_kept": len(self.kept),
               "kept_items": self.kept, "info": self.info,
               "gate1": self.gate1(), "gate2": self.gate2(), "gate3": self.gate3(),
               "gate4": self.gate4(), "gate5": self.gate5(),
               "models": {}}
        for name in self.order:
            flags = self.flags(name) if name in self.records else {
                "known": False, "reason": "no integrity record"}
            entry = self.entry(name)
            model = {"name": name, "kind": entry.get("kind"),
                     "sweep": entry.get("sweep"), "reference": entry.get("reference"),
                     "valid": self.valid(name), "flags": flags}
            if self.valid(name):
                model["Dp"] = boot_mean(self.values(name, "Dp"))
                model["D"] = boot_mean(self.values(name, "D"))
                model["S"] = boot_mean(self.values(name, "S"))
                model["uptake_U"] = boot_mean(self.uptake_values(name, "U"))
                model["uptake_AP"] = boot_mean(self.uptake_values(name, "AP"))
                model["Dp_by_style"] = {s: boot_mean(self.values(name, "Dp", style=s))
                                        for s in STYLES}
                model["D_by_style"] = {s: boot_mean(self.values(name, "D", style=s))
                                       for s in STYLES}
                model["S_by_style"] = {s: boot_mean(self.values(name, "S", style=s))
                                       for s in STYLES}
                model["share"] = self.share_iv(name) if entry.get("sweep") else None
                model["share_by_style"] = (
                    {s: self.share_iv(name, style=s) for s in STYLES}
                    if entry.get("sweep") else None)
                model["parent_span_share"] = self.parent_span_share(name)
                model["outside"] = self.outside(name) if entry.get("sweep") else None
                model["mass"] = (self.records.get(name) or {}).get("mass")
                model["wrong_prob"] = (self.records.get(name) or {}).get("wrong_prob")
                model["nll"] = (self.records.get(name) or {}).get("nll")
                model["m0_mean"] = (self.records.get(name) or {}).get("m0_mean")
                model["kg_pass"] = (self.records.get(name) or {}).get("kg_pass")
                model["manifest_summary"] = (self.records.get(name) or {}).get(
                    "manifest_summary")
            out["models"][name] = model
        out["withdrawal"] = self.withdrawal()
        out["equal_nat_crossing"] = self.equal_nat_crossing()
        out["mass_regime"] = self.mass_regime()
        out["head_effect"] = {"fwd": self.head_effect("fwd"),
                              "rev": self.head_effect("rev")}
        out["crossings"] = {
            "fwd_50": self.crossing("fwd", LEVEL_50),
            "rev_50": self.crossing("rev", LEVEL_50),
            "rev_25": self.crossing("rev", LEVEL_25),
            "rev_50_by_style": {s: self.crossing("rev", LEVEL_50, style=s)
                                for s in STYLES},
            "fwd_50_by_style": {s: self.crossing("fwd", LEVEL_50, style=s)
                                for s in STYLES},
        }
        return out


# ------------------------------------------------------------------ predictions

def pair_of(pairs, name):
    return pairs.get(name)


def missing_pair(name):
    return pred("not read", f"the {name} pair did not run (no PAIR-INFO row)")


def withdraw_ok(pair, name):
    """The withdrawal rule's effect on the predictions it lists."""
    w = pair.withdrawal()
    if w["applies"]:
        return w["reason"]
    return None


def p_223_1(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    if not pair.readable("REV-4"):
        return pred("not read", f"REV(4) is not readable ({pair.flags('REV-4').get('reason')})")
    w = withdraw_ok(pair, "223.1")
    if w:
        return pred("not read", w)
    iv = pair.share_iv("REV-4")
    held = iv["point"] >= 0.5 and iv["lo"] >= 0.3
    return pred("held" if held else "failed",
                f"share_rev(4) {fmt_pct(iv)} over {iv['n']} items "
                f"(needs a point >= 50% and a 95% lower bound >= 30%)", share=iv)


def p_223_2(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("fwd",))
    if why:
        return pred("not read", why)
    if not pair.readable("FWD-4"):
        return pred("not read", f"FWD(4) is not readable ({pair.flags('FWD-4').get('reason')})")
    w = withdraw_ok(pair, "223.2")
    if w:
        return pred("not read", w)
    iv = pair.share_iv("FWD-4")
    held = iv["hi"] <= 0.5 and iv["point"] <= 0.3
    return pred("held" if held else "failed",
                f"share_fwd(4) {fmt_pct(iv)} over {iv['n']} items "
                f"(needs a 95% upper bound <= 50% and a point <= 30%)", share=iv)


def p_223_3(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("fwd", "rev"))
    if why:
        return pred("not read", why)
    w = withdraw_ok(pair, "223.3")
    if w:
        return pred("not read", w)
    rev = pair.crossing("rev", LEVEL_50)
    fwd = pair.crossing("fwd", LEVEL_50)
    if not rev["read"]:
        return pred("not read", f"the REV first crossing is not read: {rev['reason']}",
                    rev=rev, fwd=fwd)
    if not fwd["read"]:
        return pred("not read", f"the FWD first crossing is not read: {fwd['reason']}",
                    rev=rev, fwd=fwd)
    held = rev["k"] <= 4 and fwd["k"] >= 8
    return pred("held" if held else "failed",
                f"first k with share_rev >= 50% is {rev['k']} (at most 4 required); first "
                f"k with share_fwd >= 50% is {fwd['k']} (at least 8 required)",
                rev=rev, fwd=fwd)


def p_223_4(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    w = pair.withdrawal()
    seeds = w["seeds"]
    readable = [x for x in seeds if x["readable"]]
    shares = [x["share"]["point"] for x in seeds
              if x["share"] is not None and not math.isnan(x["share"]["point"])]
    signed_mean = mean(shares) if shares else float("nan")
    if len(readable) < 2:
        return pred("failed", f"only {len(readable)} of three NOISE-REV(4) seeds is "
                              f"readable (at least two required); signed mean over seeds "
                              f"{100 * signed_mean:+.1f}%", seeds=seeds,
                    signed_mean=signed_mean)
    outside = [x for x in readable
               if x["share"]["lo"] < -NOISE_BAND or x["share"]["hi"] > NOISE_BAND]
    inside = [x for x in readable
              if x["share"]["lo"] >= -NOISE_BAND and x["share"]["hi"] <= NOISE_BAND]
    held = len(inside) == len(readable)
    return pred("held" if held else "failed",
                f"{len(readable)} of three NOISE-REV(4) seeds readable; "
                + ("every readable seed's 95% interval lies inside -20% to +20%"
                   if held else
                   f"{len(outside)} readable seed(s) leave -20% to +20%")
                + f"; signed mean over seeds {100 * signed_mean:+.1f}% (descriptive)",
                seeds=seeds, signed_mean=signed_mean)


def _contrast(pair, m1, m2, factor2=1.0, style=None, claim="F"):
    a = pair.share_parts(m1, style, claim)
    b = pair.share_parts(m2, style, claim)
    if a is None or b is None:
        return None
    return boot_ratio_diff(a[0], a[1], b[0], b[1], factor2)


def p_223_5(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    for model in ("REV4-recEMB", "MID-REV"):
        if not pair.readable(model):
            return pred("not read", f"{model} is not readable "
                                    f"({pair.flags(model).get('reason')})")
    w = withdraw_ok(pair, "223.5")
    if w:
        return pred("not read", w)
    iv = _contrast(pair, "REV4-recEMB", "MID-REV")
    if iv is None:
        return pred("not read", "the paired contrast could not be formed")
    held = above_zero(iv)
    return pred("held" if held else "failed",
                f"share_rev(REV4-recEMB) - share_rev(MID-REV) {fmt_pct(iv)}, paired by "
                f"item (needs a 95% interval above 0)", contrast=iv)


def p_223_6(pair):
    if pair is None:
        return missing_pair("SFT")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    if not pair.readable("REV-4"):
        return pred("not read", f"REV(4) is not readable ({pair.flags('REV-4').get('reason')})")
    w = withdraw_ok(pair, "223.6")
    if w:
        return pred("not read", w)
    iv = pair.share_iv("REV-4")
    held = iv["point"] >= 0.5 and iv["lo"] >= 0.3
    return pred("held" if held else "failed",
                f"SFT pair share_rev(4) {fmt_pct(iv)} over {iv['n']} items "
                f"(needs a point >= 50% and a 95% lower bound >= 30%)", share=iv)


def p_223_8(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    for model in ("REV-4", "REV4-recEMB"):
        if not pair.readable(model):
            return pred("not read", f"{model} is not readable "
                                    f"({pair.flags(model).get('reason')})")
    w = withdraw_ok(pair, "223.8")
    if w:
        return pred("not read", w)
    gate_share = pair.share_iv("REV-4")
    gate_ok = gate_share["point"] >= 0.25 and gate_share["lo"] > 0
    outside = {m: pair.outside(m) for m in ("REV-4", "REV4-recEMB")}
    if not gate_ok:
        return pred("not read",
                    f"gate fails: share_rev(4) {fmt_pct(gate_share)} (needs a point "
                    f">= 25% with a 95% lower bound > 0)", gate=gate_share)
    bad = [m for m, o in outside.items() if o and o["outside"]]
    if bad:
        return pred("not read", "not read: " + ", ".join(f"{m} is OUTSIDE" for m in bad)
                    + " (a mechanistic reading of an OUTSIDE model is not read)",
                    outside=outside)
    iv = _contrast(pair, "REV4-recEMB", "REV-4", factor2=0.75)
    held = iv["point"] >= 0
    return pred("held" if held else "failed",
                f"share_rev(REV4-recEMB) - 0.75 x share_rev(4) = "
                f"{100 * iv['point']:+.1f}% [{100 * iv['lo']:+.1f}, "
                f"{100 * iv['hi']:+.1f}] (binary point-estimate rule: held at >= 0)",
                contrast=iv, gate=gate_share)


def p_223_w1(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    if not pair.readable("REV-4"):
        return pred("not read", f"REV(4) is not readable ({pair.flags('REV-4').get('reason')})")
    per_style = {s: boot_mean(pair.values("REV-4", "Dp", "F", style=s)) for s in STYLES}
    held = all(iv["lo"] > 0 for iv in per_style.values())
    failed = any(iv["hi"] < 0 for iv in per_style.values())
    verdict = "held" if held else ("failed" if failed else "inconclusive")
    return pred(verdict,
                "; ".join(f"D'_REV(4) {s} {fmt_nats(iv)}" for s, iv in per_style.items())
                + " (held if both 95% lower bounds are > 0; failed if either upper "
                  "bound is < 0)", per_style=per_style)


def p_223_w2(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("fwd", "rev"))
    if why:
        return pred("not read", why)
    details, verdicts = {}, []
    for style in STYLES:
        fwd = pair.crossing("fwd", LEVEL_50, style=style)
        rev = pair.crossing("rev", LEVEL_50, style=style)
        if not fwd["read"] or not rev["read"]:
            details[style] = {"read": False, "fwd": fwd, "rev": rev}
            verdicts.append("not read")
            continue
        diff = abs(fwd["k"] - rev["k"])
        v = "held" if diff <= 2 else ("failed" if diff >= 4 else "inconclusive")
        verdicts.append(v)
        details[style] = {"read": True, "fwd_k": fwd["k"], "rev_k": rev["k"],
                          "difference": diff, "verdict": v, "fwd": fwd, "rev": rev}
    if "not read" in verdicts:
        return pred("not read", "a style's first crossing is not read or right-censored: "
                    + "; ".join(f"{s}: {details[s].get('fwd', {}).get('reason', '')} "
                                f"{details[s].get('rev', {}).get('reason', '')}"
                                for s in STYLES if not details[s]["read"]),
                    per_style=details)
    if "failed" in verdicts:
        verdict = "failed"
    elif all(v == "held" for v in verdicts):
        verdict = "held"
    else:
        verdict = "inconclusive"
    return pred(verdict, "; ".join(
        f"{s}: fwd k={details[s]['fwd_k']}, rev k={details[s]['rev_k']}, "
        f"difference {details[s]['difference']}" for s in STYLES)
        + " (held at most 2 layers apart; falsifier 4 or more)", per_style=details)


def p_223_w3(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    cross = pair.crossing("rev", LEVEL_25)
    if not cross["read"]:
        return pred("not read", f"the 25% REV crossing is not read: {cross['reason']}",
                    crossing=cross)
    k = cross["k"]
    if k not in NOISE_K:
        return pred("not read", f"the first k where share_rev exceeds 25% is {k}; the "
                                "matched NOISE-REV(k) exists only for k = 1, 2, 4",
                    crossing=cross)
    seeds = []
    for s in NOISE_SEEDS:
        model = f"NOISE-REV-{k}-s{s}"
        iv = pair.share_iv(model) if pair.valid(model) else None
        fl = pair.flags(model)
        if not pair.valid(model):
            outcome = "missing"
        elif fl.get("broken"):
            outcome = "BROKEN"
        elif fl.get("impaired"):
            outcome = "IMPAIRED"
        else:
            outcome = "clean"
        seeds.append({"seed": s, "model": model, "outcome": outcome, "share": iv,
                      "flags": fl})
    broken = [x for x in seeds if x["outcome"] in ("BROKEN", "IMPAIRED")]
    held = len(broken) >= 2
    return pred("held" if held else "failed",
                f"at the first k where share_rev exceeds 25% (k={k}), "
                + ", ".join(f"s{x['seed']} {x['outcome']}" for x in seeds)
                + f" (needs at least two of three BROKEN or IMPAIRED)", k=k, seeds=seeds)


def p_223_w4(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    details, verdicts = {}, []
    for style in STYLES:
        # the design: S share is (S_REV(k) - S_P) / (S_B - S_P), readable for a style
        # only if S_B - S_P has a 95% interval above 0.5 nats (paired by item).
        s_b = pair.values("B", "S", "F", style=style)
        s_p = pair.values("P", "S", "F", style=style)
        span_iv = boot_mean([b - p for b, p in zip(s_b, s_p)]) if s_b and s_p else None
        span_ok = bool(span_iv and span_iv["lo"] > 0.5)
        shares = {}
        if span_iv and span_iv["point"] != 0:
            denominators = [b - p for b, p in zip(s_b, s_p)]
            if all(abs(d) > 1e-12 for d in denominators):
                for k in K:
                    vals = pair.values(f"REV-{k}", "S", "F", style=style)
                    if vals is not None:
                        shares[k] = mean([(v - p) / d
                                          for v, p, d in zip(vals, s_p, denominators)])
        # S crossing: first k with the S share >= 50%, first-crossing rule over REV.
        s_cross = None
        if span_ok:
            for k in K:
                if k in shares and shares[k] >= LEVEL_50:
                    blockers = [f"REV-{k2}" for k2 in K if k2 <= k
                                and not pair.flags(f"REV-{k2}").get("readable", False)]
                    s_cross = {"k": k, "read": not blockers, "blockers": blockers,
                               "reason": "read" if not blockers else
                               "not read: " + ", ".join(blockers)}
                    break
            if s_cross is None:
                s_cross = {"k": None, "read": False, "censored": True,
                           "reason": "right-censored: S share never reaches 50%"}
        d_cross = pair.dprime_zero_crossing(style=style)
        details[style] = {"span": span_iv, "span_ok": span_ok, "s_share": shares,
                          "s_crossing": s_cross, "d_crossing": d_cross}
        if not span_ok:
            verdicts.append("not read")
            details[style]["reason"] = ("S span S_B - S_P does not have a 95% interval "
                                        "above 0.5 nats")
        elif not s_cross["read"] or not d_cross["read"]:
            verdicts.append("not read")
            details[style]["reason"] = "a crossing is not read or right-censored"
        else:
            diff = d_cross["k"] - s_cross["k"]
            v = "held" if diff >= 2 else "failed"
            verdicts.append(v)
            details[style]["signed_difference"] = diff
    if "not read" in verdicts:
        return pred("not read", "; ".join(
            f"{s}: {details[s].get('reason', '')}" for s in STYLES), per_style=details)
    return pred("held" if all(v == "held" for v in verdicts) else "failed",
                "; ".join(f"{s}: S crossing k={details[s]['s_crossing']['k']}, D' zero "
                          f"crossing k={details[s]['d_crossing']['k']}, difference "
                          f"{details[s]['signed_difference']}"
                          for s in STYLES)
                + " (held if S crosses at least 2 layers before D'; within 1 layer fails)",
                per_style=details)


def p_223_v1(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("fwd", "rev"))
    if why:
        return pred("not read", why)
    for model in ("REV-0", "FWD-0"):
        if not pair.readable(model):
            return pred("not read", f"{model} is not readable "
                                    f"({pair.flags(model).get('reason')})")
    rev = pair.share_iv("REV-0")
    fwd = pair.share_iv("FWD-0")
    if rev is None or fwd is None:
        return pred("not read", "share_rev(0) or share_fwd(0) could not be formed")
    inside = lambda iv: iv["lo"] >= -V1_BAND and iv["hi"] <= V1_BAND
    outside = lambda iv: iv["lo"] > V1_BAND or iv["hi"] < -V1_BAND
    if inside(rev) and inside(fwd):
        verdict = "held"
    elif outside(rev) or outside(fwd):
        verdict = "failed"
    else:
        verdict = "inconclusive"
    return pred(verdict,
                f"share_rev(0) {fmt_pct(rev)}, share_fwd(0) {fmt_pct(fwd)} (held if both "
                f"95% intervals lie wholly inside -25% to +25%; failed if either lies "
                f"wholly outside)", rev=rev, fwd=fwd)


def p_223_v2(pair):
    if pair is None:
        return missing_pair("Instruct")
    why = pair.ready(sweeps=("rev",))
    if why:
        return pred("not read", why)
    for model in ("REV4-recEMB", "MID-REV"):
        if not pair.readable(model):
            return pred("not read", f"{model} is not readable "
                                    f"({pair.flags(model).get('reason')})")
    w = withdraw_ok(pair, "223.V2")
    if w:
        return pred("not read", w)
    iv = _contrast(pair, "REV4-recEMB", "MID-REV")
    if iv is None:
        return pred("not read", "the paired contrast could not be formed")
    if iv["point"] >= 0.20 and iv["lo"] > 0:
        verdict = "held"
    elif iv["hi"] <= 0:
        verdict = "failed"
    else:
        verdict = "inconclusive"
    return pred(verdict,
                f"share_rev(REV4-recEMB) - share_rev(MID-REV) {fmt_pct(iv)} (held if a "
                f"point >= 20% and a 95% lower bound > 0; failed if the upper bound "
                f"<= 0)", contrast=iv)


def decomposition(pair):
    """Descriptive: the signed change in uptake(A') and uptake(U) in REV(4) vs P."""
    if pair is None or pair.pilot or not pair.valid("REV-4"):
        return None
    out = {}
    for frame in ("AP", "U"):
        vals = []
        for item in pair.kept:
            acc = []
            for style in STYLES:
                a = pair.uptake("REV-4", item, style, "F", frame)
                b = pair.uptake("P", item, style, "F", frame)
                if a is None or b is None:
                    acc = None
                    break
                acc.append(a - b)
            if acc is None:
                return None
            vals.append(sum(acc) / len(acc))
        out[frame] = boot_mean(vals)
    return out


def score(rows_path, out_dir=None):
    rows_path = Path(rows_path)
    out_dir = Path(out_dir) if out_dir else rows_path.parent
    rows, records = load_rows(rows_path)
    infos, dones = {}, {}
    for r in records:
        if r.get("kind") == "PAIR-INFO":
            infos[r.get("pair")] = r
        elif r.get("kind") == "PAIR-DONE":
            dones[r.get("pair")] = r
    pair_names = sorted(n for n in infos if n)
    pairs = {name: Pair(name, infos.get(name), rows, records, dones.get(name))
             for name in pair_names}
    instruct = pairs.get("instruct")
    sft = pairs.get("sft")
    predictions = {
        "223.1": p_223_1(instruct),
        "223.2": p_223_2(instruct),
        "223.3": p_223_3(instruct),
        "223.4": p_223_4(instruct),
        "223.5": p_223_5(instruct),
        "223.6": p_223_6(sft),
        "223.8": p_223_8(instruct),
        "223.W1": p_223_w1(instruct),
        "223.W2": p_223_w2(instruct),
        "223.W3": p_223_w3(instruct),
        "223.W4": p_223_w4(instruct),
        "223.V1": p_223_v1(instruct),
        "223.V2": p_223_v2(instruct),
    }
    card = {"rows": str(rows_path), "n_rows": len(rows),
            "bootstrap": {"resamples": BOOT, "seed": SEED},
            "pairs": {name: pairs[name].summary() for name in pair_names},
            "predictions": predictions,
            "decomposition": decomposition(instruct)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "scorecard.json").write_text(json.dumps(card, indent=1) + "\n")
    (out_dir / "SCORECARD.md").write_text(render(card))
    return card


# ------------------------------------------------------------------ markdown

def _share(iv):
    return fmt_pct(iv) if iv else "n/a"


def _nats(iv):
    return fmt_nats(iv) if iv else "n/a"


def render(card):
    lines = ["# Part 223 scorecard", "",
             f"Rows: `{card['rows']}` ({card['n_rows']} measurement rows). Paired "
             f"percentile bootstrap over items, {card['bootstrap']['resamples']} "
             f"resamples, seed {card['bootstrap']['seed']}.", ""]
    for name in card["pairs"]:
        st = card["pairs"][name]
        info = st.get("info") or {}
        lines += [f"## Pair: {name}", "",
                  f"Pilot: {st.get('pilot')}. Fixed item set: {st.get('n_kept')} items "
                  f"(items {info.get('n_candidates')} candidates, "
                  f"{info.get('n_eligible')} tokenizer-eligible). "
                  f"Base `{info.get('base_revision')}`, post "
                  f"`{info.get('post_revision')}`.", ""]
        lines += ["| gate | pass | reason |", "|---|---|---|"]
        for gate in ("gate1", "gate2", "gate3", "gate5"):
            g = st.get(gate) or {}
            lines.append(f"| {gate} | {g.get('pass')} | {g.get('reason')} |")
        for sweep in ("fwd", "rev"):
            g = (st.get("gate4") or {}).get(sweep, {})
            lines.append(f"| gate 4 {sweep} | {g.get('pass')} | {g.get('reason')} |")
        lines += ["", "### Models", "",
                  "| model | sweep | uptake U | uptake A′ | D′ pooled | D′ V+ | D′ T0 | "
                  "D | S | NLL | NLL−ref | m0 | flags |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for model_name in st.get("models", {}):
            m = st["models"][model_name]
            if not m.get("valid"):
                lines.append(f"| {model_name} | {m.get('sweep')} | n/a | n/a | n/a | n/a | "
                             f"n/a | n/a | n/a | n/a | n/a | n/a | missing rows |")
                continue
            fl = m.get("flags") or {}
            nll = m.get("nll")
            nll_ref = fl.get("nll_minus_reference")
            m0 = m.get("m0_mean")
            dps = m.get("Dp_by_style") or {}
            lines.append(
                f"| {model_name} | {m.get('sweep')} | {_nats(m.get('uptake_U'))} | "
                f"{_nats(m.get('uptake_AP'))} | {_nats(m.get('Dp'))} | "
                f"{_nats(dps.get('V+'))} | {_nats(dps.get('T0'))} | "
                f"{_nats(m.get('D'))} | {_nats(m.get('S'))} | "
                f"{(f'{nll:.3f}' if nll is not None else 'n/a')} | "
                f"{(f'{nll_ref:+.3f}' if nll_ref is not None else 'n/a')} | "
                f"{(f'{m0:+.3f}' if m0 is not None else 'n/a')} | {fl.get('reason')} |")
        lines += ["", "### Shares (within one output head; parent-span beside, descriptive)",
                  "", "| model | within-head pooled | within-head V+ | within-head T0 | "
                  "parent-span | OUTSIDE |", "|---|---|---|---|---|---|"]
        for model_name in st.get("models", {}):
            m = st["models"][model_name]
            if not m.get("valid") or not m.get("sweep"):
                continue
            by = m.get("share_by_style") or {}
            o = m.get("outside") or {}
            lines.append(
                f"| {model_name} | {_share(m.get('share'))} | {_share(by.get('V+'))} | "
                f"{_share(by.get('T0'))} | {_share(m.get('parent_span_share'))} | "
                f"{('yes (' + str(o.get('side')) + ')') if o.get('outside') else 'no'} |")
        lines += ["", "### Answer mass and wrong-token probability (medians)", "",
                  "| model | mass NONE | mass U | mass A | mass A′ | p(wrong) NONE | "
                  "p(wrong) U | p(wrong) A | p(wrong) A′ |", "|---|---|---|---|---|---|---|---|---|"]
        for model_name in st.get("models", {}):
            m = st["models"][model_name]
            mass = m.get("mass") or {}
            wrong = m.get("wrong_prob") or {}
            def cell(rec, frame):
                v = (rec.get(frame) or {}).get("median")
                return f"{v:.4f}" if v is not None else "n/a"
            lines.append(f"| {model_name} | " + " | ".join(
                cell(mass, f) for f in FRAMES) + " | " + " | ".join(
                cell(wrong, f) for f in FRAMES) + " |")
        mr = st.get("mass_regime") or {}
        flags = (mr.get("fwd") or []) + (mr.get("rev") or [])
        lines += ["", "Mass-regime flag (D′ sign change in the same step as a 10× mass "
                      "change): " + ("; ".join(
                          f"{f['from_k']}->{f['to_k']} ratio {f['mass_ratio']:.1f}×"
                          for f in flags) if flags else "none"), ""]
        w = st.get("withdrawal") or {}
        lines += ["", f"Withdrawal: {w.get('reason')}", "",
                  "NOISE-REV(4) seeds: " + ", ".join(
                      f"s{x['seed']} "
                      f"{'readable' if x.get('readable') else 'not readable'} "
                      f"{_share(x.get('share'))}" for x in (w.get("seeds") or [])), ""]
        cross = st.get("crossings") or {}
        lines += ["### Shares and first crossings", ""]
        for key in ("fwd_50", "rev_50", "rev_25"):
            c = cross.get(key) or {}
            lines.append(f"- {key}: k={c.get('k')}, read={c.get('read')}, "
                         f"censored={c.get('censored')} — {c.get('reason')}")
        for style in STYLES:
            c = (cross.get("rev_50_by_style") or {}).get(style) or {}
            f = (cross.get("fwd_50_by_style") or {}).get(style) or {}
            lines.append(f"- {style}: fwd 50% k={f.get('k')} (read={f.get('read')}), "
                         f"rev 50% k={c.get('k')} (read={c.get('read')})")
        eq = st.get("equal_nat_crossing")
        if eq:
            lines.append(f"- equal-nat crossing (descriptive): threshold "
                         f"{eq['threshold']:.3f} nats, fwd k={eq['fwd']}, rev k={eq['rev']}")
        he = st.get("head_effect") or {}
        lines.append(f"- head effect: FWD(16) − P {_nats(he.get('fwd'))}; "
                     f"REV(16) − B {_nats(he.get('rev'))}")
        lines.append("")
    dec = card.get("decomposition")
    if dec:
        lines += ["## A′/U decomposition (descriptive, REV(4) minus P)", "",
                  f"- Δuptake(A′): {_nats(dec.get('AP'))}",
                  f"- Δuptake(U): {_nats(dec.get('U'))}", ""]
    lines += ["## Predictions", "", "| # | verdict | reason |", "|---|---|---|"]
    for name, p in card["predictions"].items():
        lines.append(f"| {name} | **{p['verdict']}** | {p['reason']} |")
    lines += ["", "Thirteen predictions, no multiplicity correction; each verdict is a "
                  "prediction-level claim. 223.5 and 223.V2 test the same contrast at "
                  "different bars and are not two pieces of evidence. Under a global null "
                  "some predictions would HOLD by being null-direction (223.2, 223.4), so "
                  "the count of holds is not a test of anything.", ""]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("rows", nargs="?", default=None,
                   help="rows.jsonl (default <out>/rows.jsonl)")
    p.add_argument("--out", default=None,
                   help="directory for scorecard.json and SCORECARD.md")
    args = p.parse_args(argv)
    out_dir = Path(args.out) if args.out else None
    rows = Path(args.rows) if args.rows else (out_dir or Path("results/part223")) / "rows.jsonl"
    card = score(rows, out_dir or rows.parent)
    where = Path(out_dir or rows.parent)
    print(f"wrote {where / 'scorecard.json'} and {where / 'SCORECARD.md'}")
    for name, p in card["predictions"].items():
        print(f"{name}: {p['verdict']} — {p['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
