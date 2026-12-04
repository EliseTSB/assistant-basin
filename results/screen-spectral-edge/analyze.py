#!/usr/bin/env python3
"""Read results.json of the spectral-edge screen and print the tables PREDICTIONS.md names."""
import json, statistics as st, sys
r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
steps = r["steps"]
def vals(step, tag="2pct", field="R", pred=lambda k: True):
    return [v[tag][field] for k, v in steps[step].items() if not v.get("zero") and pred(k)]
def layer(k): return int(k.split(".")[0][1:])
print("null check:", {k: round(v["median_R"], 3) for k, v in r["null"].items()})
print("zero deltas:", {s: sum(1 for v in steps[s].values() if v.get("zero")) for s in steps})
print()
print("| step | n | median R (2%) | IQR | median R (10%) | median out_R | median in_R | median rel |ΔW|/|W| |")
print("|---|---|---|---|---|---|---|---|")
for s in steps:
    R = sorted(vals(s)); q = st.quantiles(R, n=4)
    rel = st.median([v["rel"] for v in steps[s].values() if not v.get("zero")])
    print(f"| {s} | {len(R)} | {st.median(R):.2f} | {q[0]:.2f}–{q[2]:.2f} | {st.median(vals(s,'10pct')):.2f} | "
          f"{st.median(vals(s,field='out_R')):.2f} | {st.median(vals(s,field='in_R')):.2f} | {rel:.4f} |")
print()
print("Per kind, median R (2%):")
kinds = sorted({k.split('.', 1)[1] for k in steps["D1_base_sft"]})
print("| step | " + " | ".join(kinds) + " |"); print("|---|" + "---|" * len(kinds))
for s in steps:
    print(f"| {s} | " + " | ".join(f"{st.median(vals(s, pred=lambda k, kd=kd: k.endswith(kd))):.2f}" for kd in kinds) + " |")
print()
print("Per layer group, median R (2%):")
for s in steps:
    early = st.median(vals(s, pred=lambda k: layer(k) <= 5)); late = st.median(vals(s, pred=lambda k: layer(k) >= 10))
    print(f"- {s}: layers 0-5 {early:.2f}, layers 10-15 {late:.2f}")
d1, dp, dm = st.median(vals("D1_base_sft")), st.median(vals("D_pre")), st.median(vals("D_mid"))
e = st.median(vals("D1_base_sft", pred=lambda k: layer(k) <= 5)); l = st.median(vals("D1_base_sft", pred=lambda k: layer(k) >= 10))
print()
print(f"S1 (D1 median R > 10): {d1:.2f} -> {'held' if d1 > 10 else 'failed'}")
print(f"S2 (D1 > D_pre): {d1:.2f} vs {dp:.2f} -> {'held' if d1 > dp else 'failed'}")
print(f"S3 (D1 > D_mid): {d1:.2f} vs {dm:.2f} -> {'held' if d1 > dm else 'failed'}")
print(f"S4 (D1 layers 0-5 > 10-15): {e:.2f} vs {l:.2f} -> {'held' if e > l else 'failed'}")
