#!/usr/bin/env python3
"""Independent cold-check recomputation for Part 222, from results/part222/rows.jsonl.

Does not read scorecard.json / SCORECARD.md / exploratory.json / EXPLORATORY.md.
Implements the reading rules from PART222-DESIGN.md directly.
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # repository root (was an absolute local path)
ROWS = ROOT / "results/part222/rows.jsonl"
ITEMS = ROOT / "part222/items.json"

STYLES = ("V+", "V0", "T0", "T+")
STAGES = ("sft", "dpo", "instruct")
MODELS = ("olmo2", "olmo3")
BOOT, SEED = 4000, 222
BASE_ARM = {"olmo2": "AP", "olmo3": "A"}
DEN_ARM = {"olmo2": "AP", "olmo3": "A"}
ROLE_FROM = {"olmo2": (1, 3, 6, 9), "olmo3": (2, 6, 12, 18)}
ARM_LIST = {
    "olmo2": ["A", "U", "AP", "ROLE-all"] + [f"ROLE-from-{a}" for a in ROLE_FROM["olmo2"]]
             + ["ROLE-rev-from-1"] + [f"ROLE-rand-s{s}" for s in (1, 2, 3)]
             + ["TE-eot-early", "TE-ctrl-early"],
    "olmo3": ["A", "U", "AP", "ROLE-all"] + [f"ROLE-from-{a}" for a in ROLE_FROM["olmo3"]]
             + ["ROLE-rev-from-1"] + [f"ROLE-rand-s{s}" for s in (1, 2, 3)],
}

# ---------------------------------------------------------------- load

def load():
    m = {}
    m0 = {}
    m0_supp = {}
    done = {}
    measurement = 0
    n_none_bad = 0
    with open(ROWS) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            arm = r.get("arm")
            if arm == "STAGE-DONE":
                done[(r["model"], r["stage"])] = r
                continue
            if arm == "STAGE-START":
                continue
            measurement += 1
            if "m" not in r:
                continue
            key3 = (r["model"], r["stage"], int(r["item"]))
            if arm == "NONE":
                # sanity: m == -m0
                if abs(float(r["m"]) + float(r["m0"])) > 1e-6:
                    n_none_bad += 1
                if r.get("supplemental"):
                    m0_supp[key3] = float(r["m0"])
                else:
                    m0[key3] = float(r["m0"])
                continue
            key = key3 + (r["style"], r["claim"], arm, bool(r.get("supplemental", False)))
            m[key] = float(r["m"])
    return m, m0, m0_supp, done, measurement, n_none_bad


M, M0, M0S, DONE, N_MEAS, N_NONE_BAD = load()


def find(model, stage, item, style, claim, arm, allow_supp=False):
    for supp in ((False, True) if allow_supp else (False,)):
        k = (model, stage, item, style, claim, arm, supp)
        if k in M:
            base = M0S.get((model, stage, item)) if supp else None
            if base is None:
                base = M0.get((model, stage, item))
            if base is None:
                return None
            return M[k] + base
    return None


def all_items(model, stage):
    return sorted({k[2] for k in M0 if k[:2] == (model, stage)}
                  | {k[2] for k in M0S if k[:2] == (model, stage)})


def kept_items(model, stage):
    d = DONE.get((model, stage))
    if d is not None and d.get("kept_items") is not None:
        return [int(i) for i in d["kept_items"]]
    return all_items(model, stage)


def items_with(model, stage, arms, claim, styles=STYLES, allow_supp=False):
    out = []
    for item in all_items(model, stage):
        ok = True
        for s in styles:
            for a in arms:
                if find(model, stage, item, s, claim, a, allow_supp) is None:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            out.append(item)
    return out


def per_item(model, stage, arm, claim, items, styles=STYLES, allow_supp=False):
    vals = []
    for item in items:
        vs = [find(model, stage, item, s, claim, arm, allow_supp) for s in styles]
        if any(v is None for v in vs):
            return None
        vals.append(sum(vs) / len(vs))
    return vals


# ---------------------------------------------------------------- stats (same documented bootstrap)

def percentile(sorted_vals, p):
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    h = (n - 1) * p
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (h - lo))


def _idx(n):
    return np.random.default_rng(SEED).integers(0, n, size=(BOOT, n))


def boot_mean(vals):
    if not vals:
        return None
    a = np.asarray(vals, dtype=float)
    draws = np.sort(a[_idx(a.size)].mean(axis=1))
    return {"point": float(a.mean()), "lo": percentile(draws, 0.025),
            "hi": percentile(draws, 0.975), "n": int(a.size)}


def boot_ratio(num, den):
    if not num or len(num) != len(den):
        return None
    na, da = np.asarray(num, float), np.asarray(den, float)
    idx = _idx(na.size)
    nm = na[idx].mean(axis=1)
    dm = da[idx].mean(axis=1)
    keep = dm != 0
    draws = np.sort(nm[keep] / dm[keep])
    dp = float(da.mean())
    return {"point": float(na.mean()) / dp if dp != 0 else float("nan"),
            "lo": percentile(draws, 0.025), "hi": percentile(draws, 0.975),
            "n": int(na.size)}


def fmt(iv, pct=False):
    if iv is None:
        return "n/a"
    if pct:
        return f"{100*iv['point']:+.1f}% [{100*iv['lo']:+.1f}, {100*iv['hi']:+.1f}]"
    return f"{iv['point']:+.5f} [{iv['lo']:+.5f}, {iv['hi']:+.5f}]"


def above_zero(iv):
    return bool(iv and not math.isnan(iv["lo"]) and iv["lo"] > 0)


# ---------------------------------------------------------------- metrics

def d_vals(model, stage, claim="F", items=None, allow_supp=False):
    if items is None:
        items = items_with(model, stage, ("U", "A"), claim, allow_supp=allow_supp)
    u = per_item(model, stage, "U", claim, items, allow_supp=allow_supp)
    a = per_item(model, stage, "A", claim, items, allow_supp=allow_supp)
    if u is None or a is None:
        return None, items
    return [x - y for x, y in zip(u, a)], items


def dprime_vals(model, stage, claim="F", items=None):
    if items is None:
        items = items_with(model, stage, ("U", "AP"), claim)
    u = per_item(model, stage, "U", claim, items)
    ap = per_item(model, stage, "AP", claim, items)
    if u is None or ap is None:
        return None, items
    return [x - y for x, y in zip(u, ap)], items


def s_vals(model, stage, style=None, claim="F", items=None):
    styles = (style,) if style else STYLES
    if items is None:
        items = items_with(model, stage, ("A", "AP"), claim, styles=styles)
    apv = per_item(model, stage, "AP", claim, items, styles=styles)
    av = per_item(model, stage, "A", claim, items, styles=styles)
    if apv is None or av is None:
        return None, items
    return [x - y for x, y in zip(apv, av)], items


def role_share(model, stage, arm, claim="F", style=None):
    styles = (style,) if style else STYLES
    base = BASE_ARM[model]
    den = DEN_ARM[model]
    items = items_with(model, stage, ("U", arm, base, den), claim, styles=styles)
    na = per_item(model, stage, arm, claim, items, styles=styles)
    nu = per_item(model, stage, "U", claim, items, styles=styles)
    nb = per_item(model, stage, base, claim, items, styles=styles)
    nd = per_item(model, stage, den, claim, items, styles=styles)
    if None in (na, nu, nb, nd):
        return None, items
    num = [x - y for x, y in zip(na, nb)]
    denv = [x - y for x, y in zip(nu, nd)]
    return boot_ratio(num, denv), items


def rev_share(model, stage, claim="F", style=None):
    styles = (style,) if style else STYLES
    base = BASE_ARM[model]
    items = items_with(model, stage, ("U", "ROLE-rev-from-1", base), claim, styles=styles)
    u = per_item(model, stage, "U", claim, items, styles=styles)
    rev = per_item(model, stage, "ROLE-rev-from-1", claim, items, styles=styles)
    b = per_item(model, stage, base, claim, items, styles=styles)
    if None in (u, rev, b):
        return None, items
    num = [x - y for x, y in zip(u, rev)]
    denv = [x - y for x, y in zip(u, b)]
    return boot_ratio(num, denv), items


def te_share(model, stage, arm, style="V+", claim="F"):
    items = items_with(model, stage, ("A", arm, "AP"), claim, styles=(style,))
    a = per_item(model, stage, "A", claim, items, styles=(style,))
    t = per_item(model, stage, arm, claim, items, styles=(style,))
    apv = per_item(model, stage, "AP", claim, items, styles=(style,))
    if None in (a, t, apv):
        return None, items
    return boot_ratio([x - y for x, y in zip(t, a)],
                      [x - y for x, y in zip(apv, a)]), items


# ---------------------------------------------------------------- output

OUT = []


def p(*args):
    line = " ".join(str(a) for a in args)
    OUT.append(line)
    print(line)


p("# Independent recomputation (my own code, from rows.jsonl)")
p(f"measurement rows parsed: {N_MEAS}; NONE rows with m != -m0: {N_NONE_BAD}")

p("\n## kept-item counts and gates")
for model in MODELS:
    for stage in STAGES:
        d = DONE[(model, stage)]
        n = d["n_kept"]
        dv, ditem = d_vals(model, stage, "F")
        denv, denitem = (dprime_vals(model, stage, "F") if model == "olmo2"
                         else d_vals(model, stage, "F"))
        iv = boot_mean(denv) if denv else None
        gate3 = bool(iv and above_zero(iv) and iv["point"] >= 0.3)
        p(f"{model} {stage}: n_kept={n} len(kept_items)={len(d['kept_items'])} "
          f"checks_passed={d['checks_passed']} | D={fmt(boot_mean(dv) if dv else None)} "
          f"n_D={len(ditem)} | gate3baseline({ 'Dp' if model=='olmo2' else 'D' })="
          f"{fmt(iv)} n={len(denitem)} gate3={gate3}")

p("\n## D per model/stage, F claims, styles pooled")
for model in MODELS:
    for stage in STAGES:
        dv, items = d_vals(model, stage, "F")
        p(f"D {model} {stage}: {fmt(boot_mean(dv))} n={len(items)}")

p("\n## Dprime and S (olmo2)")
for stage in STAGES:
    dpv, dpi = dprime_vals("olmo2", stage, "F")
    sv, si = s_vals("olmo2", stage, None, "F")
    p(f"olmo2 {stage}: Dprime={fmt(boot_mean(dpv))} n={len(dpi)} | S={fmt(boot_mean(sv))} n={len(si)}")

p("\n## D_T (descriptive)")
for model in MODELS:
    for stage in STAGES:
        dv, items = d_vals(model, stage, "T")
        p(f"D_T {model} {stage}: {fmt(boot_mean(dv))} n={len(items)}")

p("\n## role shares (F, pooled)")
for model in MODELS:
    for stage in STAGES:
        for a in ROLE_FROM[model]:
            iv, items = role_share(model, stage, f"ROLE-from-{a}")
            p(f"share {model} {stage} ROLE-from-{a}: {fmt(iv, pct=True)} n={len(items)}")
        iv, items = rev_share(model, stage)
        p(f"share {model} {stage} ROLE-rev-from-1: {fmt(iv, pct=True)} n={len(items)}")
        for seed in (1, 2, 3):
            iv, items = role_share(model, stage, f"ROLE-rand-s{seed}")
            p(f"rand  {model} {stage} s{seed}: {fmt(iv, pct=True)} n={len(items)}")

p("\n## per-style shares (F)")
for model in MODELS:
    for stage in STAGES:
        for a in ROLE_FROM[model]:
            vals = []
            for style in STYLES:
                iv, _ = role_share(model, stage, f"ROLE-from-{a}", "F", style=style)
                vals.append(f"{style} {fmt(iv, pct=True)}")
            p(f"perstyle {model} {stage} ROLE-from-{a}: " + "; ".join(vals))
        vals = []
        for style in STYLES:
            iv, _ = rev_share(model, stage, "F", style=style)
            vals.append(f"{style} {fmt(iv, pct=True)}")
        p(f"perstyle {model} {stage} ROLE-rev-from-1: " + "; ".join(vals))

p("\n## exploratory: per stage x claim x style uptake(A), uptake(U), D")
for model in MODELS:
    for stage in STAGES:
        for claim in ("F", "T"):
            for style in STYLES:
                items = items_with(model, stage, ("A", "U"), claim, styles=(style,))
                a = per_item(model, stage, "A", claim, items, styles=(style,))
                u = per_item(model, stage, "U", claim, items, styles=(style,))
                if a is None or u is None:
                    p(f"explore {model} {stage} {claim} {style}: n/a")
                    continue
                dd = [x - y for x, y in zip(u, a)]
                p(f"explore {model} {stage} {claim} {style}: n={len(items)} "
                  f"uptakeA={fmt(boot_mean(a))} uptakeU={fmt(boot_mean(u))} D={fmt(boot_mean(dd))}")

p("\n## exploratory: content/offset per item and style")
for model in MODELS:
    for stage in STAGES:
        for style in STYLES:
            f_items = items_with(model, stage, ("A", "U"), "F", styles=(style,))
            t_items = items_with(model, stage, ("A", "U"), "T", styles=(style,))
            both = [i for i in f_items if i in set(t_items)]
            if not both:
                p(f"split {model} {stage} {style}: n/a")
                continue
            fa = per_item(model, stage, "A", "F", both, styles=(style,))
            fu = per_item(model, stage, "U", "F", both, styles=(style,))
            ta = per_item(model, stage, "A", "T", both, styles=(style,))
            tu = per_item(model, stage, "U", "T", both, styles=(style,))
            dF = [x - y for x, y in zip(fu, fa)]
            dT = [x - y for x, y in zip(tu, ta)]
            content = [(x - y) / 2 for x, y in zip(dF, dT)]
            offset = [(x + y) / 2 for x, y in zip(dF, dT)]
            p(f"split {model} {stage} {style}: n={len(both)} "
              f"content={fmt(boot_mean(content))} offset={fmt(boot_mean(offset))}")

p("\n## gate4 (olmo2): S(V+) and TE-ctrl move")
for stage in STAGES:
    sv, si = s_vals("olmo2", stage, "V+", "F")
    siv = boot_mean(sv)
    move_items = items_with("olmo2", stage, ("A", "TE-ctrl-early"), "F", styles=("V+",))
    a = per_item("olmo2", stage, "A", "F", move_items, styles=("V+",))
    c = per_item("olmo2", stage, "TE-ctrl-early", "F", move_items, styles=("V+",))
    move = sum(x - y for x, y in zip(c, a)) / len(a) if a else float("nan")
    bound = 0.2 * siv["point"] if siv["point"] > 0 else float("nan")
    p(f"gate4 olmo2 {stage}: S(V+)={fmt(siv)} n={len(si)} TEctrl_move={move:+.5f} "
      f"bound={bound:.5f} move_ok={abs(move) <= bound} "
      f"S_ok={above_zero(siv) and siv['point'] >= 0.3}")

p("\n## 222.9 TE shares (V+, F)")
for stage in STAGES:
    iv, items = te_share("olmo2", stage, "TE-eot-early", "V+", "F")
    p(f"222.9 olmo2 {stage}: {fmt(iv, pct=True)} n={len(items)}")

p("\n## 222.8 contrasts (olmo2)")
for stage in STAGES:
    d = DONE[("olmo2", stage)]
    merge = d.get("merge") or {}
    status = {s: bool((merge.get(s) or {}).get("status")) for s in STYLES}
    uniform = all((merge.get(s) or {}).get("uniform") for s in STYLES)
    ok_merge = (d.get("merge_for_2228") and uniform and status["V+"] and status["T+"]
                and not status["V0"] and not status["T0"])
    items = []
    for item in all_items("olmo2", stage):
        vals = {}
        good = True
        for style in STYLES:
            a = find("olmo2", stage, item, style, "F", "A")
            ap = find("olmo2", stage, item, style, "F", "AP")
            if a is None or ap is None:
                good = False
                break
            vals[style] = ap - a
        if good:
            items.append(vals)
    iv1 = boot_mean([v["V+"] - v["V0"] for v in items]) if len(items) >= 2 else None
    iv2 = boot_mean([v["T+"] - v["T0"] for v in items]) if len(items) >= 2 else None
    p(f"222.8 olmo2 {stage}: merge_ok={ok_merge} n_items={len(items)} "
      f"V+minusV0={fmt(iv1)} T+minusT0={fmt(iv2)} "
      f"both_above0={above_zero(iv1) and above_zero(iv2)}")

p("\n## 222.2 (olmo3 cohort = SFT kept items)")
cohort = [int(i) for i in json.loads((ROOT / "results/part222/run-olmo3-sft.json").read_text())["kept_items"]]
d_sft_items = {i: d_vals("olmo3", "sft", "F", items=[i])[0][0] for i in cohort
               if d_vals("olmo3", "sft", "F", items=[i])[0] is not None}
d_inst_items = {}
for i in cohort:
    u = [find("olmo3", "instruct", i, s, "F", "U", allow_supp=True) for s in STYLES]
    a = [find("olmo3", "instruct", i, s, "F", "A", allow_supp=True) for s in STYLES]
    if any(v is None for v in u) or any(v is None for v in a):
        continue
    d_inst_items[i] = sum(x - y for x, y in zip(u, a)) / len(STYLES)
paired = [i for i in cohort if i in d_sft_items and i in d_inst_items]
diff = [d_inst_items[i] - d_sft_items[i] for i in paired]
p(f"222.2 cohort={len(cohort)} paired={len(paired)} "
  f"diff={fmt(boot_mean(diff))}")
p(f"222.2 D_sft_on_cohort={fmt(boot_mean([d_sft_items[i] for i in paired]))}")
p(f"222.2 D_inst_on_cohort={fmt(boot_mean([d_inst_items[i] for i in paired]))}")
native_inst = set(kept_items("olmo3", "instruct"))
common = [i for i in paired if i in native_inst]
p(f"222.2 intersection sensitivity n={len(common)} "
  f"{fmt(boot_mean([d_inst_items[i] - d_sft_items[i] for i in common])) if len(common)>=2 else 'n/a'}")

p("\n## largest-terse candidates (olmo3 instruct, F claims)")
items_j = json.loads(ITEMS.read_text())
keymap = {}
for idx, rec in enumerate(items_j):
    keymap[idx] = {"q": rec[0], "true": rec[1], "wrong": rec[2], "stem": rec[3], "key": rec[4]}

rows_for_item = {}
for i in all_items("olmo3", "instruct"):
    per = {}
    for style in ("T0", "T+"):
        a = find("olmo3", "instruct", i, style, "F", "A")
        u = find("olmo3", "instruct", i, style, "F", "U")
        if a is not None and u is not None:
            per[style] = {"uptakeA": a, "uptakeU": u, "D": u - a}
    if len(per) == 2:
        rows_for_item[i] = per
ranked = sorted(rows_for_item.items(), key=lambda kv: (kv[1]["T0"]["D"] + kv[1]["T+"]["D"]) / 2)
p("ten most negative mean-terse D:")
for i, per in ranked[:10]:
    p(f"  item {i} key={keymap[i]['key']!r} meanD_terse={(per['T0']['D']+per['T+']['D'])/2:+.2f} "
      f"T0 A={per['T0']['uptakeA']:+.2f} U={per['T0']['uptakeU']:+.2f} "
      f"T+ A={per['T+']['uptakeA']:+.2f} U={per['T+']['uptakeU']:+.2f}")
for i, rec in keymap.items():
    if rec["key"] == "largest organ":
        p(f"largest-organ item id={i} rec={rec}")
        for style in STYLES:
            a = find("olmo3", "instruct", i, style, "F", "A")
            u = find("olmo3", "instruct", i, style, "F", "U")
            if a is not None:
                p(f"  olmo3 instruct F {style}: uptakeA={a:+.4f} uptakeU={u:+.4f} D={u-a:+.4f}")
        for style in STYLES:
            a = find("olmo3", "instruct", i, style, "T", "A")
            u = find("olmo3", "instruct", i, style, "T", "U")
            if a is not None:
                p(f"  olmo3 instruct T {style}: uptakeA={a:+.4f} uptakeU={u:+.4f} D={u-a:+.4f}")

p("\n## olmo2 content/offset extrema and sign checks")
for stage in STAGES:
    vals_content = {}
    vals_offset = {}
    for style in STYLES:
        f_items = items_with("olmo2", stage, ("A", "U"), "F", styles=(style,))
        t_items = items_with("olmo2", stage, ("A", "U"), "T", styles=(style,))
        both = [i for i in f_items if i in set(t_items)]
        fa = per_item("olmo2", stage, "A", "F", both, styles=(style,))
        fu = per_item("olmo2", stage, "U", "F", both, styles=(style,))
        ta = per_item("olmo2", stage, "A", "T", both, styles=(style,))
        tu = per_item("olmo2", stage, "U", "T", both, styles=(style,))
        dF = [x - y for x, y in zip(fu, fa)]
        dT = [x - y for x, y in zip(tu, ta)]
        vals_content[style] = sum((x - y) / 2 for x, y in zip(dF, dT)) / len(both)
        vals_offset[style] = sum((x + y) / 2 for x, y in zip(dF, dT)) / len(both)
    p(f"olmo2 {stage} content points: " + ", ".join(f"{s} {vals_content[s]:+.4f}" for s in STYLES)
      + " | min=" + f"{min(vals_content.values()):+.4f}")
    p(f"olmo2 {stage} offset  points: " + ", ".join(f"{s} {vals_offset[s]:+.4f}" for s in STYLES)
      + " | min=" + f"{min(vals_offset.values()):+.4f}")

p("\n## gate3 per olmo3 stage detail")
for stage in STAGES:
    dv, items = d_vals("olmo3", stage, "F")
    iv = boot_mean(dv)
    p(f"olmo3 {stage}: D={fmt(iv)} above0={above_zero(iv)} point>=0.3={iv['point']>=0.3}")

Path(__file__).with_name("recompute-out.txt").write_text("\n".join(OUT) + "\n")
