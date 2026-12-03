"""Print every number Part 179's README uses, from score.json only (Journal Claude, 2026-12-02).

Run: python3 -I results/part179/readme_numbers.py  (from the repo root). Writes readme_numbers.json beside itself.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
score = json.loads((HERE / "score.json").read_text())
pred = score["predictions"]
rows = {r["arm"]: r for r in score["outcome_table"] if r.get("outcome") == "late wait count"}
out = {"premise": score["premise"]["counts"], "branch": score["premise"]["branch"], "arms": {}, "predictions": {}}

for arm in ("O", "W", "S", "T"):
    r = rows[arm]
    out["arms"][arm] = {k: r[k] for k in ("problems_scored", "late_wait_total", "late_wait_mean_per_problem",
                                          "late_wait_per_1000_openers", "first64_wait_total", "first64_openers",
                                          "old_numbers", "numbers", "old_number_share", "ended_share") if k in r}


def est(e):
    return {"point": round(e["point"], 3), "lower": round(e["ci95"]["lower"], 3), "upper": round(e["ci95"]["upper"], 3)}


for pid, p in pred.items():
    e = p["estimate"]
    if "ci95" in e:
        out["predictions"][pid] = {"verdict": p["verdict"], **est(e)}
    else:
        out["predictions"][pid] = {"verdict": p["verdict"],
                                   **{k: est(v) for k, v in e.items() if isinstance(v, dict) and "ci95" in v}}
out["late_wait_by_placed_id_in_prefix"] = score["descriptives"]["late_wait_by_placed_id_in_prefix"]
(HERE / "readme_numbers.json").write_text(json.dumps(out, indent=1) + "\n")

print("arm  late waits/problem  late total  first-64 waits  old-number share (old/all)")
for arm, a in out["arms"].items():
    print(f"{arm}    {a['late_wait_mean_per_problem']:.3f}             {a['late_wait_total']:>4}        "
          f"{a['first64_wait_total']:>4}            {a['old_number_share']:.3f} ({a['old_numbers']}/{a['numbers']})")
print()
for pid, v in out["predictions"].items():
    print(pid, json.dumps(v))
print()
scale = max(a["late_wait_mean_per_problem"] for a in out["arms"].values())
for arm, a in out["arms"].items():
    m = a["late_wait_mean_per_problem"]
    print(f"{arm}  {m:.3f}  " + "█" * round(30 * m / scale))
print()
for arm, v in out["late_wait_by_placed_id_in_prefix"].items():
    print(arm, json.dumps(v))
