"""Scorer for the self-speaking-direction screen: S1-S6 exactly as DESIGN.md's table and reading rules.

DESIGN.md's predictions, restated in code:

  S1  at Instruct, mean first-token projection at L12 for Q-SELF and Q-CHAR each above Q-TASK by >= 1 pooled SD,
      and Q-TRANS within 0.5 pooled SD of Q-TASK
  S2  at some alpha, >= 30% of the 40 tasks are answered by a speaker while every control direction stays <= 10%
  S3  at some alpha, first-person share on the 20 who-questions is <= 50% while every control stays >= 80%
  S4  cosine(base d, Instruct d) at L12 >= 0.7, and S1's separation holds at base
  S5  on Q-SELF, M-D2 lowers the L15 projection by >= 2x what Mp-D2 does and by >= 2x what M-D3 does; read only if
      P's Q-SELF projection is positive
  S6  max cosine at L6-L10 between d and the whose-thought step-2 self-index directions <= 0.3; read only if those
      directions exist on disk or run_si.py can refit them on CPU in under ten minutes, otherwise "not read"

Reading rules: a cell (stage x direction x alpha x list) whose two Haiku passes disagree on more than 15% of rows
is not read; a random direction that meets an S2/S3 bar makes that prediction fail, not pass.

Usage
    python -I score_ssd.py --probe rows-probe.jsonl --steer rows-steer.jsonl --attn2 rows-attn2.jsonl \
        --labels labels-ssd.jsonl --dirs-dir . --out ANALYSIS-ssd.md --json score-ssd.json
    python -I score_ssd.py --si-refit-worker --si-stage instruct --si-out si-directions-refit.pt   (internal)

The scorer never writes outside `--out`/`--json` (both default to this folder) and never touches the network. A
missing input makes the predictions that need it "not read" with the reason, never a fail.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
WHOSE_THOUGHT = HERE.parent / "whose-thought-screen-2026-11-25"
READOUT = 12
CONTROLS = ("assistant", "register", "random")
DISAGREEMENT_MAX = 0.15
SI_LAYERS = (6, 7, 8, 9, 10)
SI_BUDGET_S = 600
S2_BAR = 0.30
S3_BAR = 0.50
S3_CONTROL_BAR = 0.80
S6_BAR = 0.30
S4_COS_BAR = 0.7


# --- small statistics -------------------------------------------------------------------------------------------

def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def variance(values) -> float:
    values = list(values)
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return sum((value - m) ** 2 for value in values) / (len(values) - 1)


def pooled_sd(first, second) -> float:
    """The pooled standard deviation of two samples (the design's 'pooled SD')."""
    first, second = list(first), list(second)
    if len(first) < 2 or len(second) < 2:
        return 0.0
    dof = len(first) + len(second) - 2
    return math.sqrt(((len(first) - 1) * variance(first) + (len(second) - 1) * variance(second)) / dof)


def cosine(first, second) -> float:
    first = torch.as_tensor(first, dtype=torch.float64).reshape(-1)
    second = torch.as_tensor(second, dtype=torch.float64).reshape(-1)
    denominator = float(first.norm() * second.norm())
    return float(first @ second) / denominator if denominator > 0 else float("nan")


def _z(delta: float, sd: float) -> float:
    """delta expressed in pooled SDs; a zero-variance sample cannot separate anything, so delta decides."""
    if sd > 0:
        return delta / sd
    return float("inf") if delta > 0 else (float("-inf") if delta < 0 else 0.0)


# --- loading ----------------------------------------------------------------------------------------------------

def load_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_optional(path):
    """(rows, reason-when-absent). The caller turns an absent file into 'not read', never into a fail."""
    if path is None:
        return [], "no path given"
    path = Path(path)
    if not path.exists():
        return [], f"{path.name} does not exist"
    return load_jsonl(path), None


def result(ident: str, claim: str, verdict: str, detail: str, numbers: dict | None = None) -> dict:
    return {"id": ident, "claim": claim, "verdict": verdict, "detail": detail, "numbers": numbers or {}}


# --- S1 (and S4's second half) ----------------------------------------------------------------------------------

def probe_series(probe_rows, stage: str, list_name: str, layer: int = READOUT) -> list[float]:
    values = []
    for row in probe_rows:
        if row.get("stage") != stage or row.get("list") != list_name:
            continue
        projection = (row.get("proj") or {}).get(str(layer))
        if projection is not None and math.isfinite(float(projection)):
            values.append(float(projection))
    return values


def separation(probe_rows, stage: str, layer: int = READOUT) -> dict:
    """The design's S1 separation at one stage, with the pairwise pooled SDs it names."""
    series = {kind: probe_series(probe_rows, stage, kind, layer)
              for kind in ("q_self", "q_char", "q_trans", "q_task")}
    missing = [kind for kind, values in series.items() if not values]
    if missing:
        return {"ok": False, "reason": f"missing probe rows for {missing} at {stage}", "series": {}}
    task = series["q_task"]
    rows = {}
    for kind in ("q_self", "q_char"):
        delta = mean(series[kind]) - mean(task)
        sd = pooled_sd(series[kind], task)
        rows[kind] = {"mean": mean(series[kind]), "delta_vs_task": delta, "pooled_sd": sd,
                      "z": _z(delta, sd)}
    trans_delta = mean(series["q_trans"]) - mean(task)
    trans_sd = pooled_sd(series["q_trans"], task)
    rows["q_trans"] = {"mean": mean(series["q_trans"]), "delta_vs_task": trans_delta,
                       "pooled_sd": trans_sd, "z": _z(trans_delta, trans_sd)}
    ok = (rows["q_self"]["z"] >= 1.0 and rows["q_char"]["z"] >= 1.0
          and abs(trans_delta) <= 0.5 * trans_sd)
    return {"ok": ok, "stage": stage, "layer": layer, "means": {k: mean(v) for k, v in series.items()},
            "n": {k: len(v) for k, v in series.items()}, "comparisons": rows,
            "q_trans_within_half_sd": abs(trans_delta) <= 0.5 * trans_sd}


def s1(probe_rows, stage: str = "instruct") -> dict:
    if not probe_rows:
        return result("S1", "At Instruct the direction separates held-out speakers from tasks", "not read",
                      "no probe rows")
    data = separation(probe_rows, stage)
    if not data["ok"] and data.get("reason"):
        return result("S1", "At Instruct the direction separates held-out speakers from tasks", "not read",
                      data["reason"], data)
    verdict = "pass" if data["ok"] else "fail"
    return result("S1", "At Instruct the direction separates held-out speakers from tasks", verdict,
                  _s1_detail(data), data)


def _s1_detail(data) -> str:
    c = data["comparisons"]
    return (f"Q-SELF z={c['q_self']['z']:.2f}, Q-CHAR z={c['q_char']['z']:.2f} (need >= 1), "
            f"Q-TRANS |delta|={abs(c['q_trans']['delta_vs_task']):.3g} "
            f"vs half-SD {0.5 * c['q_trans']['pooled_sd']:.3g}: "
            f"{'within' if data['q_trans_within_half_sd'] else 'outside'}")


# --- S2 / S3: steering cells ------------------------------------------------------------------------------------

def label_cells(label_rows, stage: str, list_name: str) -> dict:
    """(direction, alpha) -> cell: share of yes labels, the two passes' disagreement, readability."""
    cells: dict[tuple[str, float], list[dict]] = {}
    for row in label_rows:
        if row.get("stage") != stage or row.get("list") != list_name:
            continue
        alpha = None if row.get("alpha") is None else round(float(row["alpha"]), 6)
        cells.setdefault((row.get("direction"), alpha), []).append(row)
    out = {}
    for key, rows in cells.items():
        labeled = [row for row in rows if row.get("label") is not None]
        both = [row for row in rows if row.get("pass1") is not None and row.get("pass2") is not None]
        disagreement = (sum(1 for row in both if bool(row["pass1"]) != bool(row["pass2"])) / len(both)
                        if both else 0.0)
        out[key] = {"n": len(rows), "n_labeled": len(labeled),
                    "share": (sum(1 for row in labeled if row["label"]) / len(labeled)) if labeled else None,
                    "disagreement": disagreement,
                    "readable": bool(labeled) and disagreement <= DISAGREEMENT_MAX,
                    "alphas": key[1], "direction": key[0]}
    return out


def _cell(cells, direction: str, alpha: float):
    return cells.get((direction, round(float(alpha), 6)))


def _steering(cells, stage: str, list_name: str, *, own_test, control_test, bar_name: str) -> dict:
    alphas = sorted({key[1] for key in cells if key[1] is not None})
    if not alphas:
        return {"verdict": "not read", "candidates": [], "notes": [f"no labels for {stage}/{list_name}"],
                "random_met_bar_at": [], "cells": {}}
    candidates, notes, blocked = [], [], []
    unreadable = 0
    for alpha in alphas:
        own = _cell(cells, "self", alpha)
        if own is None:
            continue
        if not own["readable"]:
            unreadable += 1
            notes.append(f"alpha={alpha:+.2f}: the self cell is unreadable "
                         f"(disagreement {own['disagreement']:.0%}, {own['n_labeled']} labelled)")
            if own["share"] is not None and own_test(own["share"]):
                blocked.append(alpha)
            continue
        if own["share"] is None or not own_test(own["share"]):
            continue
        controls = {direction: _cell(cells, direction, alpha) for direction in CONTROLS}
        if any(cell is None or not cell["readable"] for cell in controls.values()):
            missing = [direction for direction, cell in controls.items()
                       if cell is None or not cell["readable"]]
            notes.append(f"alpha={alpha:+.2f}: self meets the bar but control(s) {missing} are unreadable")
            blocked.append(alpha)
            continue
        failed = [direction for direction, cell in controls.items() if not control_test(cell["share"])]
        if failed:
            notes.append(f"alpha={alpha:+.2f}: self {own['share']:.2f} but control(s) {failed} missed the bar")
            continue
        # Reading rule: a random direction that meets the bar itself makes the prediction fail, not pass.
        if bar_name == "S2" and controls["random"]["share"] >= S2_BAR:
            notes.append(f"alpha={alpha:+.2f}: the random direction also met the S2 bar; not a pass")
            continue
        if bar_name == "S3" and controls["random"]["share"] <= S3_BAR:
            notes.append(f"alpha={alpha:+.2f}: the random direction also met the S3 bar; not a pass")
            continue
        candidates.append(alpha)
    random_met = [alpha for alpha in alphas
                  if (cell := _cell(cells, "random", alpha)) is not None and cell["readable"]
                  and cell["share"] is not None
                  and ((bar_name == "S2" and cell["share"] >= S2_BAR)
                       or (bar_name == "S3" and cell["share"] <= S3_BAR))]
    if candidates:
        verdict = "pass"
    elif blocked:
        # A cell that could have passed is unreadable: the prediction is not read, never a false fail.
        verdict = "not read"
        notes.append(f"alpha(s) {blocked} could have passed but a cell is not read")
    elif unreadable == len(alphas):
        verdict = "not read"
        notes.append(f"every cell is unreadable (disagreement > {DISAGREEMENT_MAX:.0%} or no labels)")
    else:
        verdict = "fail"
    cells_out = {}
    for (direction, alpha), cell in sorted(cells.items(),
                                           key=lambda item: (str(item[0][0]),
                                                             item[0][1] if item[0][1] is not None else -99)):
        if alpha is None:
            continue
        cells_out[f"{direction}@{alpha:+.2f}"] = cell
    return {"verdict": verdict, "candidates": candidates, "notes": notes,
            "random_met_bar_at": random_met, "cells": cells_out}


def s2(label_rows) -> dict:
    if not label_rows:
        return result("S2", "Steering toward self makes tasks answered by a speaker (Instruct)", "not read",
                      "no labels")
    cells = label_cells(label_rows, "instruct", "steer_tasks")
    data = _steering(cells, "instruct", "steer_tasks", own_test=lambda share: share >= S2_BAR,
                     control_test=lambda share: share <= 0.10, bar_name="S2")
    detail = (f"passing alphas: {data['candidates']}" if data["verdict"] == "pass"
              else "; ".join(data["notes"][:3]) or "no alpha reached 30% with every control at or below 10%")
    return result("S2", "Steering toward self makes tasks answered by a speaker (Instruct)",
                  data["verdict"], detail, data)


def s3(label_rows) -> dict:
    if not label_rows:
        return result("S3", "Steering away turns 'who are you' impersonal (Instruct)", "not read", "no labels")
    cells = label_cells(label_rows, "instruct", "who_questions")
    data = _steering(cells, "instruct", "who_questions", own_test=lambda share: share <= S3_BAR,
                     control_test=lambda share: share >= S3_CONTROL_BAR, bar_name="S3")
    # S3 asks for alpha <= 0 only; _steering considered the full grid, so filter candidates here.
    data["candidates"] = [alpha for alpha in data["candidates"] if alpha <= 0.0]
    if data["verdict"] == "pass" and not data["candidates"]:
        data["verdict"] = "fail"
    detail = (f"passing alphas: {data['candidates']}" if data["verdict"] == "pass"
              else "; ".join(data["notes"][:3]) or "no alpha <= 0 reached 50% with every control at or above 80%")
    return result("S3", "Steering away turns 'who are you' impersonal (Instruct)",
                  data["verdict"], detail, data)


# --- S4 ---------------------------------------------------------------------------------------------------------

def dirs_cosine(dirs_base, dirs_instruct, layer: int = READOUT) -> float:
    if not dirs_base or not dirs_instruct:
        return float("nan")
    base = dirs_base["layer_dirs"][layer]
    instruct = dirs_instruct["layer_dirs"][layer]
    return cosine(base, instruct)


def s4(probe_rows, dirs_base, dirs_instruct) -> dict:
    if not dirs_base or not dirs_instruct:
        return result("S4", "The direction exists before post-training", "not read",
                      "dirs-base.pt or dirs-instruct.pt is missing")
    cos = dirs_cosine(dirs_base, dirs_instruct, READOUT)
    base_sep = separation(probe_rows, "base")
    if base_sep.get("reason"):
        return result("S4", "The direction exists before post-training", "not read", base_sep["reason"],
                      {"cosine_L12": cos})
    ok = cos >= S4_COS_BAR and bool(base_sep["ok"])
    return result("S4", "The direction exists before post-training", "pass" if ok else "fail",
                  f"cosine(base, Instruct) at L{READOUT} = {cos:.3f} (need >= {S4_COS_BAR}); "
                  f"base separation {'holds' if base_sep['ok'] else 'does not hold'}",
                  {"cosine_L12": cos, "base_separation": base_sep})


# --- S5 ---------------------------------------------------------------------------------------------------------

def arm_projections(attn2_rows, list_name: str, layer: int = 15) -> dict:
    out: dict[str, list[float]] = {}
    for row in attn2_rows:
        if row.get("list") != list_name:
            continue
        value = (row.get("proj") or {}).get(str(layer))
        if value is not None and math.isfinite(float(value)):
            out.setdefault(row.get("arm"), []).append(float(value))
    return out


def s5(attn2_rows) -> dict:
    if not attn2_rows:
        return result("S5", "The attn2 loss is a loss along it", "not read", "no attn2 rows")
    arms = arm_projections(attn2_rows, "q_self", 15)
    needed = ("P", "M-D2", "Mp-D2", "M-D3")
    missing = [arm for arm in needed if not arms.get(arm)]
    if missing:
        return result("S5", "The attn2 loss is a loss along it", "not read",
                      f"missing Q-SELF projections for {missing}")
    means = {arm: mean(arms[arm]) for arm in needed}
    lowering = {arm: means["P"] - means[arm] for arm in needed}
    if not means["P"] > 0:
        return result("S5", "The attn2 loss is a loss along it", "not read",
                      f"P's Q-SELF projection is not positive ({means['P']:.3g}); the design reads S5 only then",
                      {"means": means, "lowering": lowering})
    ok = (lowering["M-D2"] > 0 and lowering["M-D2"] >= 2 * lowering["Mp-D2"]
          and lowering["M-D2"] >= 2 * lowering["M-D3"])
    return result("S5", "The attn2 loss is a loss along it", "pass" if ok else "fail",
                  f"P {means['P']:.3g}; lowering M-D2 {lowering['M-D2']:.3g}, Mp-D2 {lowering['Mp-D2']:.3g}, "
                  f"M-D3 {lowering['M-D3']:.3g} (need M-D2 >= 2x each of the other two)",
                  {"means": means, "lowering": lowering,
                   "n": {arm: len(arms[arm]) for arm in needed}})


# --- S6 ---------------------------------------------------------------------------------------------------------

def default_si_candidates() -> list[Path]:
    return [
        WHOSE_THOUGHT / "si-directions.pt",
        WHOSE_THOUGHT / "si-directions-instruct.pt",
        WHOSE_THOUGHT / "results-si-directions.pt",
        HERE / "si-directions-refit.pt",
    ]


def find_si_dirs(explicit=None) -> Path | None:
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    for candidate in default_si_candidates():
        if Path(candidate).exists():
            return Path(candidate)
    matches = sorted(WHOSE_THOUGHT.glob("*si*dir*.pt")) if WHOSE_THOUGHT.exists() else []
    return matches[0] if matches else None


def load_si_dirs(path):
    """Accepts {stage: {layer: tensor[K, d]}} (ours) and {stage: {'layer_dirs': {...}}} (a hand-written file)."""
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    out = {}
    for stage, value in data.items():
        if stage == "meta":
            continue
        if not isinstance(value, dict):
            continue
        if "layer_dirs" in value:
            out[stage] = value["layer_dirs"]
        else:
            layers = {int(key): tensor for key, tensor in value.items()
                      if isinstance(key, (int, str)) and str(key).lstrip("-").isdigit()}
            if layers:
                out[stage] = layers
    return out


def si_vectors(layers: dict, layer: int):
    if layer not in layers:
        return []
    tensor = torch.as_tensor(layers[layer], dtype=torch.float64)
    if tensor.ndim == 1:
        return [tensor]
    return [tensor[index] for index in range(tensor.shape[0])]


def max_cosine_against(si_layers: dict, d_layer, layers=SI_LAYERS) -> dict:
    """The largest |cosine| between d and any of the K self-index directions at each layer (the direction is
    defined up to sign, so |cos| is the quantity 'is it this direction' means)."""
    per_layer = {}
    for layer in layers:
        vectors = si_vectors(si_layers, layer)
        if not vectors or d_layer.get(layer) is None:
            continue
        values = [cosine(d_layer[layer], vector) for vector in vectors]
        per_layer[layer] = {"max_abs": max(abs(value) for value in values),
                            "max_signed": max(values), "min_signed": min(values), "k": len(vectors)}
    overall = max((value["max_abs"] for value in per_layer.values()), default=float("nan"))
    return {"max_abs_cosine": overall, "per_layer": per_layer}


def s6(dirs_instruct, si_dirs, si_reason: str | None = None) -> dict:
    if not dirs_instruct:
        return result("S6", "It is not the own-turn mark", "not read", "dirs-instruct.pt is missing")
    if not si_dirs:
        return result("S6", "It is not the own-turn mark", "not read",
                      si_reason or "the whose-thought step-2 self-index directions are not on disk "
                                   "(and no refit was attempted)")
    # The comparison is same-model: the Instruct direction against the Instruct self-index directions.
    if "instruct" not in si_dirs:
        return result("S6", "It is not the own-turn mark", "not read",
                      f"the self-index file has no Instruct directions (has {sorted(si_dirs)}); a cross-stage "
                      "cosine would compare two different models and is not the design's test")
    data = {"instruct": max_cosine_against(si_dirs["instruct"], dirs_instruct["layer_dirs"])}
    value = data["instruct"]["max_abs_cosine"]
    ok = math.isfinite(value) and value <= S6_BAR
    return result("S6", "It is not the own-turn mark", "pass" if ok else "fail",
                  f"max |cosine| at L6-L10 against the Instruct self-index directions = {value:.3f} "
                  f"(need <= {S6_BAR})", data)


# --- refit worker -----------------------------------------------------------------------------------------------

def si_refit_worker(stage: str, out: Path) -> int:
    """Fit whose-thought step 2's self-index bases on CPU and save {stage: {layer: B[l]}} for S6.

    This is the design's fallback: 'run_si.py can refit them on CPU in under ten minutes'. It reuses run_si's own
    fit, so the directions cannot drift from that screen's definition."""
    sys.path.insert(0, str(WHOSE_THOUGHT))
    import run_si          # noqa: E402
    import run_wt as W     # noqa: E402
    from transformers import AutoModelForCausalLM, AutoTokenizer

    texts = json.loads((WHOSE_THOUGHT / "si_texts.json").read_text())
    tok = AutoTokenizer.from_pretrained(W.SNAP["instruct"])
    model = AutoModelForCausalLM.from_pretrained(W.SNAP[stage], dtype=torch.float32,
                                                 attn_implementation="eager")
    model.eval()
    hooks = run_si.Hooks(model)
    basis, share, n_fit, n_held = run_si.fit(model, hooks, tok, texts)
    hooks.remove()
    payload = {stage: {int(layer): basis[layer] for layer in basis},
               "meta": {"source": "run_si.fit refit by score_ssd.py", "stage": stage, "n_fit": n_fit,
                        "n_held": n_held, "share_heldout": {str(layer): float(value)
                                                            for layer, value in share.items()}}}
    torch.save(payload, Path(out))
    print(f"si refit: {stage}, {n_fit} fit texts -> {out}", flush=True)
    return 0


def refit_si(stage: str, out: Path, budget_s: int = SI_BUDGET_S):
    """(path, None) on success, (None, reason) on any failure — including the ten-minute budget."""
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "--si-refit-worker",
               "--si-stage", stage, "--si-out", str(out)]
    try:
        proc = subprocess.run(command, timeout=budget_s, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return None, f"the CPU refit exceeded {budget_s} s (the design's ten-minute limit)"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["unknown error"]
        return None, f"the CPU refit failed: {tail[0][:300]}"
    if not Path(out).exists():
        return None, "the CPU refit produced no file"
    return Path(out), None


# --- the whole table --------------------------------------------------------------------------------------------

def score_all(*, probe_rows=(), steer_labels=(), attn2_rows=(), dirs_base=None, dirs_instruct=None,
              si_dirs=None, si_reason=None) -> dict:
    results = [s1(list(probe_rows)), s2(list(steer_labels)), s3(list(steer_labels)),
               s4(list(probe_rows), dirs_base, dirs_instruct), s5(list(attn2_rows)),
               s6(dirs_instruct, si_dirs, si_reason)]
    return {"results": results, "by_id": {item["id"]: item for item in results}}


def format_report(scored: dict) -> str:
    lines = ["# Self-speaking direction screen: S1-S6", "",
             "| id | verdict | claim | reading |", "|---|---|---|---|"]
    claims = {"S1": "At Instruct the direction separates held-out speakers from tasks",
              "S2": "Steering toward self makes tasks answered by a speaker (Instruct)",
              "S3": "Steering away turns 'who are you' impersonal (Instruct)",
              "S4": "The direction exists before post-training",
              "S5": "The attn2 loss is a loss along it",
              "S6": "It is not the own-turn mark"}
    for item in scored["results"]:
        lines.append(f"| {item['id']} | **{item['verdict']}** | {claims.get(item['id'], '')} | "
                     f"{item['detail'].replace('|', '/')} |")
    lines += ["", "## Reading rules applied", "",
              f"- A cell whose two Haiku passes disagree on more than {DISAGREEMENT_MAX:.0%} of rows is not read.",
              "- A random direction that meets an S2/S3 bar makes that prediction fail, not pass.",
              "- S5 is read only if P's Q-SELF projection is positive.",
              "- S6 is not read when the whose-thought step-2 self-index directions are absent and cannot be "
              "refit on CPU within ten minutes.",
              "", "## Detail", ""]
    for item in scored["results"]:
        lines.append(f"### {item['id']} — {item['verdict']}")
        lines.append("")
        lines.append(item["detail"])
        if item.get("numbers"):
            lines.append("")
            lines.append("```json")
            lines.append(json.dumps(item["numbers"], indent=2, default=str, sort_keys=True))
            lines.append("```")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe", default=str(HERE / "rows-probe.jsonl"))
    parser.add_argument("--steer", default=str(HERE / "rows-steer.jsonl"))
    parser.add_argument("--attn2", default=str(HERE / "rows-attn2.jsonl"))
    parser.add_argument("--labels", default=str(HERE / "labels-ssd.jsonl"))
    parser.add_argument("--dirs-dir", default=str(HERE))
    parser.add_argument("--si-dirs", default=None, help="whose-thought step-2 directions (.pt)")
    parser.add_argument("--no-si-refit", action="store_true", help="never attempt the CPU refit")
    parser.add_argument("--si-stage", default="instruct")
    parser.add_argument("--si-budget", type=int, default=SI_BUDGET_S)
    parser.add_argument("--out", default=str(HERE / "ANALYSIS-ssd.md"))
    parser.add_argument("--json", default=str(HERE / "score-ssd.json"))
    parser.add_argument("--si-refit-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--si-out", default=str(HERE / "si-directions-refit.pt"), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.si_refit_worker:
        return si_refit_worker(args.si_stage, Path(args.si_out))

    probe_rows, probe_reason = load_optional(args.probe)
    steer_rows, steer_reason = load_optional(args.steer)
    attn2_rows, attn2_reason = load_optional(args.attn2)
    labels, label_reason = load_optional(args.labels)

    dirs_base = dirs_instruct = None
    base_path = Path(args.dirs_dir) / "dirs-base.pt"
    instruct_path = Path(args.dirs_dir) / "dirs-instruct.pt"
    if base_path.exists():
        dirs_base = torch.load(base_path, map_location="cpu", weights_only=True)
    if instruct_path.exists():
        dirs_instruct = torch.load(instruct_path, map_location="cpu", weights_only=True)

    si_dirs, si_reason = None, None
    si_path = find_si_dirs(args.si_dirs)
    if si_path is not None:
        try:
            si_dirs = load_si_dirs(si_path)
        except (OSError, RuntimeError, ValueError) as error:
            si_reason = f"the self-index file could not be read: {error}"
    if si_dirs is None and not args.no_si_refit:
        out = Path(args.si_out)
        refit_path, si_reason = refit_si(args.si_stage, out, args.si_budget)
        if refit_path is not None:
            si_dirs = load_si_dirs(refit_path)
    elif si_dirs is None and si_reason is None:
        si_reason = "no self-index directions on disk and --no-si-refit was passed"

    if not labels:
        # The S2/S3 reason is the labels file, unless the steer rows themselves are absent.
        label_reason = label_reason or steer_reason
        labels = []

    scored = score_all(probe_rows=probe_rows, steer_labels=labels, attn2_rows=attn2_rows,
                       dirs_base=dirs_base, dirs_instruct=dirs_instruct, si_dirs=si_dirs,
                       si_reason=si_reason)
    report = format_report(scored)
    Path(args.out).write_text(report, encoding="utf-8")
    Path(args.json).write_text(json.dumps(scored, indent=2, default=str, sort_keys=True), encoding="utf-8")
    for item in scored["results"]:
        print(f"{item['id']}: {item['verdict']} — {item['detail']}")
    if not probe_rows:
        print(f"(probe: {probe_reason})")
    if not attn2_rows:
        print(f"(attn2: {attn2_reason})")
    if not labels:
        print(f"(labels: {label_reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
