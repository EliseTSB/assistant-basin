"""Recompute Part 179's calibration kappa from the stored labels with the corrected cohen_kappa (cold check r1, finding 1).

Run from the repo root: python3 -I results/part179/readers/kappa_corrected.py. No reader is called.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from part179 import reader179  # noqa: E402

here = Path(__file__).resolve().parent
cal = json.loads((here / "calibration.json").read_text())
pairs = [(it["readers"]["deepseek"].get("label"), it["readers"]["haiku"].get("label")) for it in cal["items"]]
binary_agree = sum(1 for a, b in pairs if a in reader179.LABELS and b in reader179.LABELS
                   and (a == "revisits") == (b == "revisits"))
out = {"source": "readers/calibration.json (labels as stored; no reader called)", "n": len(pairs),
       "stored_kappa": cal["calibration"]["kappa"], "binary_agreement": binary_agree,
       "corrected_kappa": reader179.cohen_kappa(pairs), "kappa_min": cal["calibration"]["kappa_min"]}
out["collected"] = out["corrected_kappa"] is not None and out["corrected_kappa"] >= out["kappa_min"]
(here / "calibration-kappa-corrected.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
