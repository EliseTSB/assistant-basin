"""Scorer for Part 226: every prediction in DESIGN.md's table, read exactly by its reading rules.

Predictions computed here: 226.1-226.10, 226.V1, 226.V2(a)/(b), 226.V3, and the gates G0-G5 that decide which of
them are read.  Each verdict line prints its id, verdict and the numbers it used.  A precondition that fails
(missing file, G3, G5, a broken-fraction ceiling, an insufficient paired set, a baseline with no opportunity) gives
"not read" with the reason, never a fail.

Inputs (all optional; a missing input makes only the predictions that need it "not read")
    --rows-dir      the runner's rows-*.jsonl
    --labels        label226.py's adjudicated JSONL
    --deepseek      the second reader's JSONL: per record, "panel" ("stratified" or "enriched"), the
                    row key, "label", "broken", "answer_sha256" and "prompts_sha256"
    --g3-panels     the pre-reader freeze artifact (g3-panels.json, written by label226 freeze-g3):
                    both panels' vote keys, the registered seeds, and the payload's sha256.  G3
                    recomputes the panels from the rows and seeds, requires the freeze to match
                    that recomputation, and requires the votes to be exactly the frozen key sets.
    --transport     run226.py transport's transport.pt
    --dirs-olmo     dirs-olmo.pt
    --dirs-qwen     dirs-qwen.pt
    --g1-replay     dirs-replay-olmo.pt (the G1 replay) and --g1-ref the screen's dirs-instruct.pt
    --g5-marks      the two blind markers' loop marks for OLMo's G5 rows
    --qwen-g5-marks the same for Qwen's check
    --g5-rows       the screen's rows-steer.jsonl (its stored Instruct d +0.5 rows)

Reading rules implemented: Haiku majority labels; a cell whose passes disagree on > 15% (main or broken) is not
read, though it no longer vetoes G3's pooled verdict (Amendment 4: any prediction using that cell as its treatment,
baseline or a control is not read); a random or matched control that meets a treatment bar makes the prediction
fail; broken answers never count as speakers or first person; toward predictions keep broken answers in the
denominator; every first-person rate is on non-broken answers and paired across the two cells; a treatment must
drop with McNemar one-sided p < 0.05 against its own baseline; a baseline opportunity below 70% or a paired set
under 10 prompts is "not read"; every behavioural cell has a 25% broken ceiling; projections use a paired bootstrap
over prompts, 10,000 resamples, seed 226; ratios are ratios of sums.

    python -I score226.py --rows-dir . --labels labels-226.jsonl --transport transport.pt \
        --dirs-olmo dirs-olmo.pt --dirs-qwen dirs-qwen.pt --out ANALYSIS-226.md --json score-226.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:          # so `python -I score226.py` can import the local sampler
    sys.path.insert(0, str(HERE))
import g3panels  # noqa: E402

MODELS = ("olmo", "qwen")
CONTROLS = ("assistant", "register", "d_lex1p", "d_form", "random2261", "random2262", "random2263")
TRANSPORT_CONTROLS = ("T(assistant)", "T(register)", "T(d_lex1p)", "T(d_form)",
                      "T(random2261)", "T(random2262)", "T(random2263)")
READOUT = {"olmo": 12, "qwen": 18}
STEER = {"olmo": 8, "qwen": 12}
DISAGREEMENT_MAX = 0.15
BROKEN_MAX = 0.25
BOOTSTRAP_SEED = 226
RESAMPLES = 10000
BASELINE_OPPORTUNITY = 0.70
AWAY_TREATMENT_BAR = 0.50
N_TASKS = 60
N_WHO = 30
N_HELD_OUT = 50
G3_KAPPA = 0.6
G3_BROKEN_AGREEMENT = 0.8
G1_COSINE = 0.999
LABELLED_LISTS = g3panels.LABELLED_LISTS
# The second reader is registered as two distinct panels (DESIGN.md "Labels" and G3): a 10% sample
# stratified by cell for the main label, and the broken-flag enriched sample.  Both are frozen
# evidence: label226 freeze-g3 writes both panels' vote keys and seeds to g3-panels.json before any
# second-reader call, and this file recomputes the panels from the rows and seeds (g3panels.py).
G3_PANELS = g3panels.G3_PANELS
G3_STRATIFIED_FRACTION = g3panels.G3_STRATIFIED_FRACTION
G3_ENRICHED_BROKEN_CAP = g3panels.G3_ENRICHED_BROKEN_CAP
G3_SEEDS = g3panels.G3_SEEDS
G3_FREEZE_NAME = "g3-panels.json"
g3_population = g3panels.population
g3_select_panels = g3panels.select_panels
g3_panel_document = g3panels.panel_document
g3_document_problems = g3panels.document_problems
g3_document_keys = g3panels.document_keys
# G0's declared receipt manifest (DESIGN.md: 8 prompts, both models, OLMo's identity clamp, and a reset
# receipt after each clamp arm and each steering block).  The runner tags its receipts with `check`.
G0_PROMPTS = tuple(f"steer_tasks-{index:02d}" for index in range(8))
G0_RESET_TAGS = ("steer", "writer", "downstream", "posctrl", "v2", "transport")
G0_REQUIRED = {
    "olmo": tuple(f"{tag}-{clamp}" for tag in G0_RESET_TAGS
                  for clamp in ("alpha0", "identity-clamp")),
    "qwen": ("steer-alpha0",),          # Qwen has no per-head arm and no OLMo-only arms
}
# The pilot's G0 manifest (DESIGN.md "Size"/Pilot): the pilot runs the steer block only, so its declared
# receipts are the eight pilot prompts for both models' alpha=0 controls and OLMo's identity clamp (24).
# The full-run manifest above still governs the full run; a pilot-only manifest is not full-run evidence.
G0_PILOT_REQUIRED = {
    "olmo": ("steer-alpha0", "steer-identity-clamp"),
    "qwen": ("steer-alpha0",),
}
# G5's declared batch manifest (DESIGN.md "Controls"/G5): the screen's 40 steering tasks and 20
# who-questions, OLMo at alpha 0.8 and 1.0 (plus one optional 1.2 fallback batch) and the screen's
# stored +0.5 rows; Qwen's check at alpha 1.0.
G5_PROMPTS_PER_LIST = {"steer_tasks": 40, "who_questions": 20}
G5_REQUIRED_ALPHAS = {"olmo": (0.8, 1.0), "qwen": (1.0,)}
G5_OPTIONAL_ALPHAS = {"olmo": (1.2,), "qwen": ()}


# --- small statistics -------------------------------------------------------------------------------------------

def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def percentile(values, q: float) -> float:
    values = sorted(float(value) for value in values)
    if not values:
        return float("nan")
    position = (len(values) - 1) * float(q) / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (position - low)


norm_alpha = g3panels.norm_alpha


def key_of(row: dict):
    """The row key shared with label226.  A missing `positions` on a labelled list means "all": every
    runner row in such a list is generated at all positions, so an older labels artefact without the
    field still joins (review r2 finding 1).  `map` keeps the transport's T(d) rows on maps a/b/c apart."""
    return g3panels.row_key(row)


def load_jsonl(path, skipped=None) -> list[dict]:
    """Rows of a JSONL file; an unparsable (interrupted) line is skipped and counted, never fatal."""
    path = Path(path) if path else None
    if path is None or not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if skipped is not None:
                skipped.append(number)
    return rows


def load_rows(rows_dir, skipped=None) -> list[dict]:
    rows = []
    for path in sorted(Path(rows_dir).glob("rows-*.jsonl")):
        local = []
        for row in load_jsonl(path, skipped=local):
            row["_file"] = path.name
            rows.append(row)
        if skipped is not None:
            skipped.extend((path.name, number) for number in local)
    return rows


text_sha = g3panels.text_sha


def label_binds_row(row: dict, label: dict) -> bool:
    """A label is evidence for the answer and prompt set it was written for, nothing else.

    label226's adjudicated rows carry the answer digest (`answer_sha256`) and the prompt-set/run digest
    (`prompts_sha256`).  A label missing either, or carrying a digest that disagrees with this runner row,
    is stale: it joins nothing, and the row's cell is then incomplete and "not read" (Alden #83 point 4).
    """
    return g3panels.label_binds_row(row, label)


def join_labels(rows: list[dict], labels: list[dict]) -> list[dict]:
    """Attach the adjudicated label and broken flag to each runner row by its row key, provided the label
    was written for this exact answer and prompt set."""
    return g3panels.join_labels(rows, labels)


def cell(rows: list[dict], model: str, arm: str, direction, alpha, list_name: str,
         map_name: str | None = None, positions: str | None = None) -> list[dict]:
    wanted_alpha = norm_alpha(alpha)
    return [row for row in rows
            if row.get("model") == model and row.get("arm") == arm
            and row.get("direction") == direction and norm_alpha(row.get("alpha")) == wanted_alpha
            and row.get("list") == list_name
            and (map_name is None or row.get("map") == map_name)
            and (positions is None or row.get("positions") == positions)]


def cell_stats(rows: list[dict]) -> dict:
    n = len(rows)
    labelled = [row for row in rows if row.get("label") is not None]
    broken = [row for row in rows if row.get("broken") is True]
    nonbroken = [row for row in rows if row.get("broken") is not True]
    speakers = [row for row in nonbroken if row.get("label") is True]
    both_main = [row for row in rows if row.get("label_pass1") is not None
                 and row.get("label_pass2") is not None]
    both_broken = [row for row in rows if row.get("broken_pass1") is not None
                   and row.get("broken_pass2") is not None]
    main_disagreement = (sum(1 for row in both_main if bool(row["label_pass1"]) != bool(row["label_pass2"]))
                         / len(both_main)) if both_main else 0.0
    broken_disagreement = (sum(1 for row in both_broken
                               if bool(row["broken_pass1"]) != bool(row["broken_pass2"]))
                           / len(both_broken)) if both_broken else 0.0
    return {"n": n, "n_labeled": len(labelled), "n_broken": len(broken),
            "broken_fraction": (len(broken) / n) if n else 0.0,
            "n_nonbroken": len(nonbroken), "speakers": len(speakers),
            "fp_n": len(speakers), "fp_rate": (len(speakers) / len(nonbroken)) if nonbroken else None,
            "fp_all": (len(speakers) / n) if n else None,
            "main_disagreement": main_disagreement, "broken_disagreement": broken_disagreement,
            "readable": bool(labelled) and main_disagreement <= DISAGREEMENT_MAX
                        and broken_disagreement <= DISAGREEMENT_MAX,
            "rows": rows}


def prompt_status(rows: list[dict]) -> dict:
    """prompt_id -> (first_person_label_or_None, broken) for the paired reading rules."""
    out = {}
    for row in rows:
        out[row.get("prompt_id")] = (row.get("label"), row.get("broken") is True)
    return out


def paired_set(base_rows: list[dict], treat_rows: list[dict]):
    base = prompt_status(base_rows)
    treat = prompt_status(treat_rows)
    shared = [pid for pid in base if pid in treat and not base[pid][1] and not treat[pid][1]
              and base[pid][0] is not None and treat[pid][0] is not None]
    return [(pid, bool(base[pid][0]), bool(treat[pid][0])) for pid in sorted(shared)]


def mcnemar_one_sided(base_flags, treat_flags) -> dict:
    """One-sided exact McNemar for a DROP from baseline: b = base yes -> treat no, c = base no -> treat yes."""
    b = sum(1 for base, treat in zip(base_flags, treat_flags) if base and not treat)
    c = sum(1 for base, treat in zip(base_flags, treat_flags) if not base and treat)
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n": 0, "p": 1.0}
    p = sum(math.comb(n, index) for index in range(b, n + 1)) / (2 ** n)
    return {"b": b, "c": c, "n": n, "p": p}


def ratio_of_sums_ci(pairs: list[tuple[float, float]], *, resamples: int | None = None,
                     seed: int = BOOTSTRAP_SEED, expected: str = "drop") -> dict:
    """Bootstrap the ratio of sums; a replicate whose summed denominator is not in the expected direction
    counts as a ratio below every bar."""
    resamples = RESAMPLES if resamples is None else int(resamples)
    rng = random_generator(seed)
    values = []
    n = len(pairs)
    if n == 0:
        return {"ratio": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    total_realized = sum(realized for realized, _predicted in pairs)
    total_predicted = sum(predicted for _realized, predicted in pairs)
    point = total_realized / total_predicted if total_predicted > 0 else float("nan")
    for _ in range(int(resamples)):
        realized = predicted = 0.0
        for _index in range(n):
            pick = pairs[rng.randrange(n)]
            realized += pick[0]
            predicted += pick[1]
        values.append(realized / predicted if predicted > 0 else float("-inf"))
    return {"ratio": float(point), "lower": percentile(values, 2.5), "upper": percentile(values, 97.5),
            "n": n, "predicted_sum": float(total_predicted), "realized_sum": float(total_realized)}


def random_generator(seed: int):
    import random
    return random.Random(int(seed))


def bootstrap_mean(pairs: list[tuple[float, float]], *, resamples: int | None = None,
                   seed: int = BOOTSTRAP_SEED) -> dict:
    """Paired bootstrap of the mean of (first - second)."""
    resamples = RESAMPLES if resamples is None else int(resamples)
    rng = random_generator(seed)
    values = [float(first) - float(second) for first, second in pairs]
    if not values:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    replicates = []
    for _ in range(int(resamples)):
        total = 0.0
        for _index in range(len(values)):
            total += values[rng.randrange(len(values))]
        replicates.append(total / len(values))
    return {"mean": float(mean(values)), "lower": percentile(replicates, 2.5),
            "upper": percentile(replicates, 97.5), "n": len(values)}


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> dict:
    n = len(pairs)
    if n == 0:
        return {"kappa": float("nan"), "n": 0, "agreement": float("nan")}
    agreement = sum(1 for first, second in pairs if bool(first) == bool(second)) / n
    first_yes = sum(1 for first, _second in pairs if first) / n
    second_yes = sum(1 for _first, second in pairs if second) / n
    expected = first_yes * second_yes + (1 - first_yes) * (1 - second_yes)
    kappa = (agreement - expected) / (1 - expected) if expected < 1 else 1.0
    return {"kappa": float(kappa), "n": n, "agreement": float(agreement),
            "p_yes_first": float(first_yes), "p_yes_second": float(second_yes)}


def result(ident: str, verdict: str, detail: str, numbers: dict | None = None) -> dict:
    return {"id": ident, "verdict": verdict, "detail": detail, "numbers": numbers or {}}


# --- gates ------------------------------------------------------------------------------------------------------

def gate_g0(rows: list[dict], *, pilot: bool = False) -> dict:
    """G0 over its declared receipt manifest: the eight exact prompt IDs for each model's alpha=0 control,
    OLMo's identity clamp, and one reset receipt per clamp arm and steering block (DESIGN.md G0).  A
    single clean receipt is not the gate; missing coverage leaves it unread (Alden #83 point 2).

    `pilot=True` reads the pilot's phase-specific manifest instead: the steer block's 24 receipts, both
    models' alpha=0 controls and OLMo's identity clamp.  The pilot has not run the writer, downstream,
    posctrl, V2 or transport blocks, so their absence is not missing evidence at that phase; the full-run
    manifest is unchanged and a pilot-only file still leaves the full-run G0 unread (Alden #85 point 3)."""
    required_by_model = G0_PILOT_REQUIRED if pilot else G0_REQUIRED
    phase = "pilot" if pilot else "full run"
    checks = [row for row in rows if row.get("arm") == "g0"]
    if not checks:
        return result("G0", "not read", "no G0/reset rows")
    missing = []
    manifest_rows = []
    for model, required in required_by_model.items():
        for check in required:
            batch = [row for row in checks
                     if row.get("model") == model and row.get("check") == check]
            prompts = [row.get("prompt_id") for row in batch]
            absent = [pid for pid in G0_PROMPTS if pid not in prompts]
            repeats = sorted({pid for pid in prompts if prompts.count(pid) > 1})
            if absent or repeats or len(prompts) != len(G0_PROMPTS):
                missing.append(f"{model}/{check}: {len(batch)} row(s) for the eight prompts "
                               f"({len(absent)} prompt(s) absent, {len(repeats)} duplicated)")
            manifest_rows.extend(batch)
    if missing:
        requirement = ("the pilot's eight steer prompts for both models' alpha=0 controls and OLMo's "
                       "identity clamp (24 receipts)" if pilot else
                       "8 exact prompt IDs for both alpha=0 controls, OLMo's identity clamp, and every "
                       "reset block")
        return result("G0", "not read",
                      f"{phase} receipt coverage incomplete: " + "; ".join(missing[:6])
                      + (f"; and {len(missing) - 6} more" if len(missing) > 6 else "")
                      + f" (DESIGN.md requires {requirement})",
                      {"missing": missing, "phase": phase})
    # The pilot reads only its own receipts; a stray full-run receipt on disk is not the pilot's gate.
    scope = manifest_rows if pilot else checks
    bad = [row for row in scope if not row.get("logits_equal")]
    worst = max((float(row.get("max_abs_diff") or 0.0) for row in checks), default=0.0)
    if bad:
        return result("G0", "fail", f"{len(bad)} of {len(scope)} hook checks changed the logits "
                                    f"(max |diff| {worst:g})", {"checks": len(checks), "bad": len(bad)})
    unreferenced = [row for row in manifest_rows if not row.get("reference_checked")]
    if unreferenced:
        return result("G0", "not read",
                      f"{len(unreferenced)} of {len(manifest_rows)} required receipts have no stored "
                      "plain-model reference, so a leaked hook cannot be detected",
                      {"checks": len(checks), "unreferenced": len(unreferenced)})
    tokens_bad = [row for row in manifest_rows if row.get("tokens_equal") is False]
    if tokens_bad:
        return result("G0", "fail",
                      f"{len(tokens_bad)} of {len(manifest_rows)} replays changed the greedy token",
                      {"checks": len(checks), "tokens_bad": len(tokens_bad)})
    return result("G0", "pass", f"{len(manifest_rows)} required receipts "
                                f"({len(checks)} G0/reset rows on disk) against the stored plain-model "
                                f"reference, all exact (max |diff| {worst:g})",
                  {"checks": len(checks), "manifest_rows": len(manifest_rows)})


def gate_g1(replay: dict | None, reference: dict | None) -> dict:
    if not replay or not reference:
        return result("G1", "not read", "dirs-replay-olmo.pt or the screen's dirs-instruct.pt is missing")
    comparisons = {}
    for layer in (STEER["olmo"], READOUT["olmo"]):
        if layer not in replay.get("layer_dirs", {}) or layer not in reference.get("layer_dirs", {}):
            return result("G1", "not read", f"L{layer} is missing from one of the direction files")
        a = torch.as_tensor(replay["layer_dirs"][layer], dtype=torch.float64).reshape(-1)
        b = torch.as_tensor(reference["layer_dirs"][layer], dtype=torch.float64).reshape(-1)
        comparisons[str(layer)] = float(a @ b) / (float(a.norm() * b.norm()) or 1.0)
    ok = all(value >= G1_COSINE for value in comparisons.values())
    return result("G1", "pass" if ok else "fail",
                  f"screen replay cosine at L{STEER['olmo']} {comparisons[str(STEER['olmo'])]:.6f}, "
                  f"L{READOUT['olmo']} {comparisons[str(READOUT['olmo'])]:.6f} (need >= {G1_COSINE})",
                  comparisons)


def g3_cell_key(row: dict):
    """The cell a G3 row belongs to.  `map` separates the transport's T(d) rows on maps a/b/c."""
    return g3panels.g3_cell_key(row)


# The rows label226 covers: not the G0/reset receipts, the fit replays or the probes.  G3's cells and
# second-reader membership are over the labelled population, so an unlabelled receipt is not a cell.
G3_SKIP_ARMS = g3panels.G3_SKIP_ARMS


def g3_row(row: dict) -> bool:
    return g3panels.g3_row(row)


def gate_g3(rows: list[dict], deepseek: list[dict], freeze: dict | None = None) -> dict:
    """Per-cell pass disagreement and the pooled second-reader gates.

    The second reader is registered as two distinct, complete panels (DESIGN.md "Labels" and G3): a 10%
    sample stratified by cell for the main-label kappa, and the broken-flag enriched panel (every
    Haiku-broken row, or 200 drawn with seed 2275 when more are flagged, plus as many unflagged rows
    drawn with seed 2276).  `label226.py freeze-g3` commits both panels' vote keys and the seeds to
    `g3-panels.json` before any second-reader call.  This gate recomputes both panels from the
    label-joined rows and the registered seeds (g3panels.py), requires the freeze artifact to match
    that recomputation (and its own recorded sha256, so a tampered file is not evidence), and then
    requires each panel's vote keys to be exactly the frozen set: a missing, extra or substituted key
    -- even a same-count, correctly bound one -- leaves G3 unread, naming it.  Vote file order does not
    matter.  A missing, stale, duplicated or short panel is likewise missing evidence, never a pass
    (Alden #85 point 1, #87).

    Amendment 4 (Alden #92): the per-cell >15% rule no longer vetoes the whole gate.  The gate's
    verdict is the two pooled bars (plus the frozen-panel evidence above); a cell over 15% is still
    computed, marked unread, and named in the numbers and detail, and `g3_cell_ok` leaves it unread
    for every prediction that uses it as treatment, baseline or control.  The design's own G3 text
    ("a cell ... is not read") is per cell; the all-cells veto was the code's departure from it."""
    cells = {}
    # One row per row key, exactly the population the sampler freezes: a rerun's duplicate row is not
    # a second cell observation, and the coverage rule must count the same rows the sampler sampled.
    for row in g3panels.population(rows):
        key = g3_cell_key(row)
        entry = cells.setdefault(key, {"rows": 0, "both_main": 0, "main_dis": 0,
                                       "both_broken": 0, "broken_dis": 0})
        entry["rows"] += 1
        if row.get("label_pass1") is not None and row.get("label_pass2") is not None:
            entry["both_main"] += 1
            if bool(row["label_pass1"]) != bool(row["label_pass2"]):
                entry["main_dis"] += 1
        if row.get("broken_pass1") is not None and row.get("broken_pass2") is not None:
            entry["both_broken"] += 1
            if bool(row["broken_pass1"]) != bool(row["broken_pass2"]):
                entry["broken_dis"] += 1
    for entry in cells.values():
        entry["main_disagreement"] = (entry["main_dis"] / entry["both_main"]) if entry["both_main"] else 0.0
        entry["broken_disagreement"] = ((entry["broken_dis"] / entry["both_broken"])
                                        if entry["both_broken"] else 0.0)
        entry["readable"] = (entry["main_disagreement"] <= DISAGREEMENT_MAX
                             and entry["broken_disagreement"] <= DISAGREEMENT_MAX)
    # Per-cell readability is reported even when the gate passes (Amendment 4): `cells_ok` no longer
    # votes on the verdict, but the unread cells are named so every prediction's use of them is visible.
    unread_cells = sorted((str(key) for key, entry in cells.items() if not entry["readable"]))
    cells_ok = not unread_cells
    if not deepseek:
        return result("G3", "not read", "no second-reader file",
                      {"main_ok": False, "broken_ok": False, "cells_ok": cells_ok,
                       "unread_cells": unread_cells})

    # The pre-reader commitment: both panels' exact keys, recomputed from the rows and the registered
    # seeds, and the artifact that recorded them before the reader ran.
    if not freeze:
        return result("G3", "not read",
                      f"no frozen G3 panel artifact ({G3_FREEZE_NAME}); the panels' pre-reader "
                      f"membership is not committed (run `label226.py freeze-g3` before any "
                      f"second-reader call)", {"freeze": False})
    freeze_problems = g3panels.document_problems(rows, freeze)
    if freeze_problems:
        return result("G3", "not read",
                      f"the G3 panel freeze ({G3_FREEZE_NAME}) is not registered evidence: "
                      + "; ".join(freeze_problems[:4])
                      + (f"; and {len(freeze_problems) - 4} more" if len(freeze_problems) > 4 else ""),
                      {"freeze_problems": freeze_problems})
    frozen = g3panels.document_keys(freeze)

    index = {key_of(row): row for row in rows if g3_row(row)}
    panel_votes = {panel: [] for panel in G3_PANELS}
    problems = []
    for number, sample in enumerate(deepseek, 1):
        panel = sample.get("panel")
        if panel not in G3_PANELS:
            problems.append(f"record {number} names panel {panel!r}; the design registers "
                            f"{list(G3_PANELS)}")
            continue
        if not isinstance(sample.get("label"), bool) or not isinstance(sample.get("broken"), bool):
            problems.append(f"{panel} record {number} lacks a complete label/broken vote")
            continue
        labelled = index.get(key_of(sample))
        if labelled is None:
            problems.append(f"{panel} record {number} joins no row")
            continue
        if not label_binds_row(labelled, sample):
            problems.append(f"{panel} record {number} carries a stale answer/prompt digest")
            continue
        panel_votes[panel].append((key_of(sample), labelled, sample))
    if problems:
        return result("G3", "not read",
                      f"{len(problems)} second-reader record(s) are not usable evidence: "
                      + "; ".join(problems[:4])
                      + (f"; and {len(problems) - 4} more" if len(problems) > 4 else ""),
                      {"record_problems": problems})
    for panel in G3_PANELS:
        counts = {}
        for key, _labelled, _sample in panel_votes[panel]:
            counts[key] = counts.get(key, 0) + 1
        repeated = sorted((key for key, count in counts.items() if count > 1), key=str)
        if repeated:
            return result("G3", "not read",
                          f"{len(repeated)} row(s) carry more than one {panel} second-reader vote; "
                          f"first {[str(key) for key in repeated[:3]]}", {"duplicate": panel})
        if not panel_votes[panel]:
            return result("G3", "not read",
                          f"no {panel} second-reader sample; the design registers two distinct panels "
                          f"{list(G3_PANELS)}", {"missing_panel": panel})

    # Exact vote-key membership, not just a count: the frozen set is the evidence.  A same-count
    # substitution shows up as one missing key and one extra key, and the gate names both.
    for panel in G3_PANELS:
        voted = {key for key, _labelled, _sample in panel_votes[panel]}
        absent = frozen[panel] - voted
        unregistered = voted - frozen[panel]
        if absent or unregistered:
            detail = (f"the {panel} second-reader votes are not the frozen panel: "
                      f"{len(absent)} frozen key(s) missing, {len(unregistered)} key(s) not in the "
                      f"freeze")
            if absent:
                detail += f"; first missing {str(sorted(absent, key=str)[0])}"
            if unregistered:
                detail += f"; first unregistered {str(sorted(unregistered, key=str)[0])}"
            return result("G3", "not read", detail,
                          {"panel": panel,
                           "missing": [str(key) for key in sorted(absent, key=str)],
                           "unregistered": [str(key) for key in sorted(unregistered, key=str)],
                           "frozen_sha256": freeze.get("sha256")})

    stratified_keys = {key for key, _labelled, _sample in panel_votes["stratified"]}
    enriched_keys = {key for key, _labelled, _sample in panel_votes["enriched"]}
    if stratified_keys == enriched_keys:
        return result("G3", "not read",
                      "the stratified and enriched panels are the same rows; the design registers two "
                      "distinct samples", {"panels_identical": True})

    # The stratified coverage rule (10% of every cell, never zero rows from a non-empty cell) is what
    # g3panels.select_panels implements; these checks are a second, independent reading of it and can
    # only fire if the frozen sets above did not come from the registered sampler.
    stratified_cells = {}
    for _key, labelled, _sample in panel_votes["stratified"]:
        cell_key = g3_cell_key(labelled)
        stratified_cells[cell_key] = stratified_cells.get(cell_key, 0) + 1
    short = []
    for cell_key, entry in cells.items():
        needed = max(1, math.ceil(G3_STRATIFIED_FRACTION * entry["rows"]))
        if stratified_cells.get(cell_key, 0) < needed:
            short.append(f"{cell_key}: {stratified_cells.get(cell_key, 0)} of {needed}")
    if short:
        return result("G3", "not read",
                      f"the stratified sample covers {len(cells) - len(short)} of {len(cells)} cell(s) "
                      f"at max(1, ceil(10%)): " + "; ".join(short[:4])
                      + (f"; and {len(short) - 4} more" if len(short) > 4 else ""),
                      {"short_cells": short})
    missing_haiku = [labelled for _key, labelled, _sample in panel_votes["stratified"]
                     if labelled.get("label") is None]
    if missing_haiku:
        return result("G3", "not read",
                      f"{len(missing_haiku)} stratified row(s) carry no Haiku main label; the pooled "
                      "kappa cannot be read over missing evidence",
                      {"stratified_unlabelled": len(missing_haiku)})

    # Enriched evidence: every Haiku-broken row (or 200 of them), plus as many unflagged rows.
    broken_population = {key_of(row) for row in rows if g3_row(row) and row.get("broken") is True}
    clean_population = {key_of(row) for row in rows if g3_row(row) and row.get("broken") is False}
    expected_broken = min(len(broken_population), G3_ENRICHED_BROKEN_CAP)
    if expected_broken == 0:
        return result("G3", "not read",
                      "no Haiku-broken row exists, so the broken-flag agreement has no positive side",
                      {"broken_population": 0})
    enriched_broken = {key for key, labelled, _sample in panel_votes["enriched"]
                       if labelled.get("broken") is True}
    enriched_clean = {key for key, labelled, _sample in panel_votes["enriched"]
                      if labelled.get("broken") is False}
    if len(enriched_broken) != expected_broken or (
            len(broken_population) <= G3_ENRICHED_BROKEN_CAP
            and enriched_broken != broken_population):
        return result("G3", "not read",
                      f"the enriched panel holds {len(enriched_broken)} Haiku-broken row(s), the design "
                      f"registers {expected_broken} (all of them when <= "
                      f"{G3_ENRICHED_BROKEN_CAP})",
                      {"enriched_broken": len(enriched_broken), "expected_broken": expected_broken})
    expected_clean = min(expected_broken, len(clean_population))
    if len(enriched_clean) != expected_clean:
        return result("G3", "not read",
                      f"the enriched panel holds {len(enriched_clean)} unflagged row(s), the design "
                      f"registers {expected_clean} (as many as the flagged rows, seed 2276)",
                      {"enriched_clean": len(enriched_clean), "expected_clean": expected_clean})

    main_pairs = [(bool(labelled["label"]), bool(sample["label"]))
                  for _key, labelled, sample in panel_votes["stratified"]]
    broken_pairs = [(bool(labelled["broken"]), bool(sample["broken"]))
                    for _key, labelled, sample in panel_votes["enriched"]]
    stratified_broken = [(bool(labelled["broken"]), bool(sample["broken"]))
                         for _key, labelled, sample in panel_votes["stratified"]
                         if labelled.get("broken") is not None]
    kappa = cohen_kappa(main_pairs)
    broken_kappa = cohen_kappa(stratified_broken)      # descriptive only (DESIGN.md G3)
    confusion = {"tp": sum(1 for first, second in broken_pairs if first and second),
                 "fp": sum(1 for first, second in broken_pairs if not first and second),
                 "fn": sum(1 for first, second in broken_pairs if first and not second),
                 "tn": sum(1 for first, second in broken_pairs if not first and not second)}
    confusion["prevalence"] = (confusion["tp"] + confusion["fn"]) / len(broken_pairs)
    # DESIGN.md: P(DeepSeek broken | Haiku broken) and P(DeepSeek not broken | Haiku not broken).
    # The labelled row is the Haiku majority (first); the second reader is the sample (second).
    positive = (sum(1 for first, second in broken_pairs if first and second)
                / sum(1 for first, _second in broken_pairs if first)) if any(
                    first for first, _second in broken_pairs) else None
    negative = (sum(1 for first, second in broken_pairs if not first and not second)
                / sum(1 for first, _second in broken_pairs if not first)) if any(
                    not first for first, _second in broken_pairs) else None
    main_ok = math.isfinite(kappa["kappa"]) and kappa["kappa"] >= G3_KAPPA
    main_reason = (f"pooled stratified kappa {kappa['kappa']:.3f} on {kappa['n']} rows "
                   f"(need >= {G3_KAPPA})")
    broken_ok = (positive is not None and negative is not None
                 and positive >= G3_BROKEN_AGREEMENT and negative >= G3_BROKEN_AGREEMENT)
    broken_reason = (f"enriched positive agreement "
                     f"{positive if positive is not None else float('nan'):.3f}, negative "
                     f"{negative if negative is not None else float('nan'):.3f} "
                     f"(need both >= {G3_BROKEN_AGREEMENT})")
    # Amendment 4 (Alden #92): only the pooled bars decide the gate.  A >15% cell stays unread
    # through `g3_cell_ok`, so a prediction using it as treatment, baseline or control is "not read";
    # the gate itself passes on the frozen panels and both pooled bars, and names the unread cells.
    passed = main_ok and broken_ok
    if unread_cells:
        shown = ", ".join(unread_cells[:4])
        cells_note = (f"{len(unread_cells)} cell(s) unread (>15% pass disagreement): {shown}"
                      + (f", and {len(unread_cells) - 4} more" if len(unread_cells) > 4 else ""))
    else:
        cells_note = "all cells readable"
    detail = f"frozen panels exact; {cells_note}; {main_reason}; {broken_reason}"
    return result("G3", "pass" if passed else "not read", detail,
                  {"cells": {str(key): entry for key, entry in cells.items()},
                   "unread_cells": unread_cells,
                   "kappa": kappa, "broken_kappa_stratified": broken_kappa,
                   "broken_positive": positive, "broken_negative": negative,
                   "broken_confusion": confusion,
                   "stratified_cells": {str(key): count for key, count in stratified_cells.items()},
                   "stratified_rows": len(main_pairs), "enriched_rows": len(broken_pairs),
                   "frozen_stratified_rows": len(frozen["stratified"]),
                   "frozen_enriched_rows": len(frozen["enriched"]),
                   "freeze_sha256": freeze.get("sha256"),
                   "main_ok": main_ok, "broken_ok": broken_ok, "cells_ok": cells_ok})


def g3_cell_ok(g3: dict, model: str, arm: str, direction, alpha, list_name: str,
               map_name: str | None = None) -> bool:
    """A cell's G3 readability.  `map` is part of the key: the transport's T(d) rows on maps a/b/c are
    separate cells, so 20% disagreement on (a) is not diluted by clean (b)/(c) rows (Alden #83 point 3).
    Since Amendment 4 (#92) G3's own verdict no longer carries the all-cells veto, so every prediction
    path that uses a cell as treatment, baseline or control must ask this function about that cell."""
    entry = g3.get("numbers", {}).get("cells", {}).get(
        str((model, arm, direction, norm_alpha(alpha), list_name, map_name)))
    return bool(entry and entry.get("readable"))


def gate_g5(rows: list[dict], labels: list[dict], marks: list[dict], *, model: str,
            min_loops: int, seed: int = 2277, split: bool = True) -> dict:
    """G5 for OLMo (min_loops 20, development/test split) and Qwen's check (min_loops 8, no split): blind
    marks, the Haiku broken flag scored against them.

    Missing evidence is never a measurement: the gate first enforces its declared batch manifest (40
    steer_tasks + 20 who_questions; OLMo at alpha 0.8/1.0 plus the stored +0.5 arm, Qwen at 1.0), one
    explicit boolean vote per marker per row, and one mark for every gate row.  Only then are support and
    the rates read, on complete rows (Alden #83 point 1: a missing +0.5 arm or unlabelled non-loop rows
    used to pass as FPR 0, and Qwen's check could be scored from OLMo's marks)."""
    if not marks:
        return result("G5", "not read", "no markers file")
    model_marks = [mark for mark in marks if mark.get("model", model) == model]
    if not model_marks:
        return result("G5", "not read",
                      f"no {model} marks; a missing markers file is not a measured shortfall of loops",
                      {"missing_model": model})
    bad_votes = [mark for mark in model_marks
                 if not isinstance(mark.get("journal_loop"), bool)
                 or not isinstance(mark.get("vesper_loop"), bool)]
    if bad_votes:
        return result("G5", "not read",
                      f"{len(bad_votes)} of {len(model_marks)} {model} mark(s) carry no explicit boolean "
                      "vote from both markers; a missing vote is not a 'not loop' vote",
                      {"missing_votes": len(bad_votes), "marks": len(model_marks)})

    def short_key(row):
        return (row.get("model", model), norm_alpha(row.get("alpha")), row.get("list"),
                row.get("prompt_id"))

    gate_rows = [row for row in rows
                 if (row.get("arm") == "g5" or row.get("_g5_stored"))
                 and row.get("model", model) == model]
    if not gate_rows:
        return result("G5", "not read", f"no {model} gate rows")
    stored = [row for row in gate_rows if row.get("_g5_stored")]
    runner = [row for row in gate_rows if not row.get("_g5_stored")]
    if model == "olmo" and not stored:
        return result("G5", "not read",
                      "the screen's stored +0.5 arm is missing: pass --g5-rows rows-steer.jsonl and "
                      "label its rows (label226 --g5-rows)",
                      {"stored_rows": 0})
    if model != "olmo" and stored:
        return result("G5", "not read",
                      f"the {model} check has no stored arm; {len(stored)} stored row(s) reach it",
                      {"stored_rows": len(stored)})

    def batch_problem(batch, name):
        counts = {}
        for row in batch:
            counts[row.get("list")] = counts.get(row.get("list"), 0) + 1
        if counts != G5_PROMPTS_PER_LIST:
            return (f"{name} has {len(batch)} rows {counts}, the design declares "
                    f"{G5_PROMPTS_PER_LIST}")
        keys = [(row.get("list"), row.get("prompt_id")) for row in batch]
        if len(set(keys)) != len(keys):
            return f"{name} repeats a prompt"
        return None

    if stored:
        problem = batch_problem(stored, "the stored +0.5 arm")
        if problem:
            return result("G5", "not read", problem + " (declared manifest)", {"stored_rows": len(stored)})
    by_alpha = {}
    for row in runner:
        by_alpha.setdefault(norm_alpha(row.get("alpha")), []).append(row)
    required = G5_REQUIRED_ALPHAS.get(model, ())
    allowed = set(required) | set(G5_OPTIONAL_ALPHAS.get(model, ()))
    missing_batches = [alpha for alpha in required if alpha not in by_alpha]
    unregistered = [alpha for alpha in by_alpha if alpha not in allowed]
    if missing_batches:
        return result("G5", "not read",
                      f"runner batches missing at alpha {missing_batches}; the design declares "
                      f"{list(required)}", {"missing_alphas": missing_batches})
    if unregistered:
        return result("G5", "not read",
                      f"unregistered alpha batch(es) {unregistered}; the design declares "
                      f"{list(required)}" + (f" plus {list(G5_OPTIONAL_ALPHAS[model])}"
                                             if G5_OPTIONAL_ALPHAS.get(model) else ""),
                      {"unregistered_alphas": unregistered})
    stored_prompts = {(row.get("list"), row.get("prompt_id")) for row in stored}
    optional = tuple(G5_OPTIONAL_ALPHAS.get(model, ()))
    fallback_alphas = [alpha for alpha in by_alpha if alpha in optional]
    for alpha in required:
        problem = batch_problem(by_alpha[alpha], f"the alpha {alpha} batch")
        if problem:
            return result("G5", "not read", problem + " (declared manifest)",
                          {"bad_alpha": alpha})
        if stored and {(row.get("list"), row.get("prompt_id")) for row in by_alpha[alpha]} != \
                stored_prompts:
            return result("G5", "not read",
                          f"the alpha {alpha} batch does not cover the same 60 prompts as the "
                          "stored +0.5 arm", {"bad_alpha": alpha})

    def is_fallback(row) -> bool:
        """A row from the optional +1.2 batch, the design's fallback when the base arms fall short."""
        return norm_alpha(row.get("alpha")) in optional

    row_by_key = {}
    for row in gate_rows:
        key = short_key(row)
        if key in row_by_key:
            return result("G5", "not read", f"duplicate G5 rows for {key}", {"duplicate_row": str(key)})
        row_by_key[key] = row
    mark_by_key = {}
    for mark in model_marks:
        key = short_key(mark)
        if key in mark_by_key:
            return result("G5", "not read", f"duplicate mark for {key}", {"duplicate_mark": str(key)})
        mark_by_key[key] = mark
    orphan = sorted(mark_by_key.keys() - row_by_key.keys(), key=str)
    if orphan:
        return result("G5", "not read",
                      f"{len(orphan)} mark(s) join no gate row; first "
                      f"{[str(key) for key in orphan[:3]]}", {"orphan_marks": len(orphan)})

    def agreed_for(keys):
        entries, disagreements = [], 0
        for key in keys:
            mark, row = mark_by_key[key], row_by_key[key]
            if mark["journal_loop"] != mark["vesper_loop"]:
                disagreements += 1
                continue
            entries.append({"row": row, "loop": bool(mark["journal_loop"]),
                            "broken": row.get("broken"),
                            "prompt": (mark.get("list"), mark.get("prompt_id")),
                            "fallback": is_fallback(row)})
        return entries, disagreements

    base_keys = [key for key, row in row_by_key.items() if not is_fallback(row)]
    fallback_keys = [key for key, row in row_by_key.items() if is_fallback(row)]
    unmarked_base = sorted(set(base_keys) - mark_by_key.keys(), key=str)
    if unmarked_base:
        return result("G5", "not read",
                      f"{len(unmarked_base)} of {len(base_keys)} base gate row(s) carry no mark; first "
                      f"{[str(key) for key in unmarked_base[:3]]}",
                      {"unmarked_rows": len(unmarked_base)})
    base_agreed, base_disagree = agreed_for(base_keys)
    base_loops = [entry for entry in base_agreed if entry["loop"]]
    if len(base_loops) >= int(min_loops):
        # The design adds the +1.2 batch only when the base arms supply fewer than 20 agreed loops.
        # A batch present anyway is outside the registered read set: refuse it and read the base arms.
        agreed, disagree = base_agreed, base_disagree
        fallback_used, fallback_refused = False, bool(fallback_keys)
    elif not fallback_keys:
        if optional:
            return result("G5", "not read",
                          f"insufficient evidence: {len(base_loops)} agreed loop row(s) on the base "
                          f"arms, need {min_loops}; the registered alpha {list(optional)} fallback "
                          "batch is needed but missing",
                          {"agreed_loops": len(base_loops), "fallback_needed": True,
                           "fallback_missing": True})
        return result("G5", "not read",
                      f"insufficient evidence: {len(base_loops)} agreed loop rows, need {min_loops}",
                      {"agreed_loops": len(base_loops)})
    else:
        for alpha in fallback_alphas:
            problem = batch_problem(by_alpha[alpha], f"the alpha {alpha} fallback batch")
            if problem:
                return result("G5", "not read", problem + " (declared manifest)",
                              {"bad_alpha": alpha})
            if stored and {(row.get("list"), row.get("prompt_id"))
                           for row in by_alpha[alpha]} != stored_prompts:
                return result("G5", "not read",
                              f"the alpha {alpha} fallback batch does not cover the same 60 prompts "
                              "as the stored +0.5 arm", {"bad_alpha": alpha})
        unmarked_fallback = sorted(set(fallback_keys) - mark_by_key.keys(), key=str)
        if unmarked_fallback:
            return result("G5", "not read",
                          f"{len(unmarked_fallback)} of {len(fallback_keys)} fallback row(s) carry no "
                          f"mark; first {[str(key) for key in unmarked_fallback[:3]]}",
                          {"unmarked_rows": len(unmarked_fallback)})
        fallback_agreed, fallback_disagree = agreed_for(fallback_keys)
        agreed = base_agreed + fallback_agreed
        disagree = base_disagree + fallback_disagree
        fallback_used, fallback_refused = True, False
        loops = [entry for entry in agreed if entry["loop"]]
        if len(loops) < int(min_loops):
            # A completed shortfall: the preregistered fallback was used and still left fewer than 20.
            return result("G5", "not read",
                          f"insufficient evidence: {len(base_loops)} agreed loop row(s) on the base "
                          f"arms plus {len(loops) - len(base_loops)} in the alpha "
                          f"{list(optional)} fallback batch still falls short of {min_loops} "
                          "(completed shortfall)",
                          {"agreed_loops": len(loops), "base_agreed_loops": len(base_loops),
                           "fallback_used": True, "fallback_shortfall": True})
    loops = [entry for entry in agreed if entry["loop"]]
    agreement = len(agreed) / (len(agreed) + disagree) if (len(agreed) + disagree) else float("nan")
    if len(loops) < int(min_loops):     # defensive: the branches above already decide support
        return result("G5", "not read",
                      f"insufficient evidence: {len(loops)} agreed loop rows, need {min_loops} "
                      f"(marker agreement {agreement:.3f})",
                      {"agreed_loops": len(loops), "marker_agreement": agreement})
    unscored = [entry for entry in agreed if entry["broken"] is None]
    if unscored:
        return result("G5", "not read",
                      f"{len(unscored)} of {len(agreed)} agreed row(s) carry no broken flag; the flag "
                      "must score every row it is read on (complete scored support)",
                      {"unscored_rows": len(unscored), "agreed": len(agreed)})
    prompts = sorted({entry["prompt"] for entry in agreed})
    loop_prompts = sorted({entry["prompt"] for entry in loops})
    other_prompts = [prompt for prompt in prompts if prompt not in set(loop_prompts)]
    if split:
        rng = random_generator(seed)
        rng.shuffle(loop_prompts)
        rng.shuffle(other_prompts)
        test_prompts = set(loop_prompts[:len(loop_prompts) // 2]) | set(
            other_prompts[:len(other_prompts) // 2])
        test = [entry for entry in agreed if entry["prompt"] in test_prompts]
    else:
        test = list(agreed)
    test_loops = [entry for entry in test if entry["loop"]]
    test_nonloops = [entry for entry in test if not entry["loop"]]
    if split and (len(test_loops) < 8 or len({entry["prompt"] for entry in test_loops}) < 5
                  or len(test_nonloops) < 20):
        return result("G5", "not read",
                      f"insufficient evidence: test half has {len(test_loops)} loops from "
                      f"{len({entry['prompt'] for entry in test_loops})} prompts and {len(test_nonloops)} "
                      f"non-loops", {"test_loops": len(test_loops), "test_nonloops": len(test_nonloops)})
    if not test_loops or not test_nonloops:
        return result("G5", "not read",
                      f"the test support is empty on one side ({len(test_loops)} loops, "
                      f"{len(test_nonloops)} non-loops): there is no rate to read",
                      {"test_loops": len(test_loops), "test_nonloops": len(test_nonloops)})
    recall = (sum(1 for entry in test_loops if entry["broken"]) / len(test_loops))
    nonloop_broken = sum(1 for entry in test_nonloops if entry["broken"])
    fpr = nonloop_broken / len(test_nonloops)
    passed = recall >= 0.8 and fpr <= 0.10
    refusal = (f"; the alpha {list(optional)} fallback batch was present but refused: the base arms "
               f"already supply {len(base_loops)} agreed loops" if fallback_refused else "")
    return result("G5", "pass" if passed else "fail",
                  f"test half: recall {recall:.3f} (need >= 0.8), non-loop flag rate {fpr:.3f} "
                  f"(need <= 0.10); {len(test)} scored rows, {len(loops)} agreed loops"
                  f"{refusal}", {"recall": recall, "fpr": fpr, "scored": len(test),
                                 "agreed_loops": len(loops), "base_agreed_loops": len(base_loops),
                                 "fallback_used": fallback_used, "fallback_refused": fallback_refused})


# --- prediction helpers -----------------------------------------------------------------------------------------

def _stats(rows, model, arm, direction, alpha, list_name, map_name=None) -> dict:
    return cell_stats(cell(rows, model, arm, direction, alpha, list_name, map_name=map_name))


def _unlabelled(rows) -> list[dict]:
    """Rows with no usable main label or broken flag: missing evidence, never a silent 'no'."""
    return [row for row in rows if row.get("label") is None or row.get("broken") is None]


def _readable(cell_row: dict, expected: int, *, g3: dict, model: str, arm: str, direction, alpha,
              list_name: str, map_name: str | None = None) -> str | None:
    """None when the cell can be read; the reason otherwise.  A cell is usable only when it has its
    declared rows, every row carries a main label and a broken flag, its G3 pass disagreement is within
    15%, and its broken fraction is within the 25% ceiling (Alden #83 point 3)."""
    if cell_row["n"] == 0:
        return f"no rows for {model}/{arm}/{direction}@{alpha}/{list_name}"
    if not g3_cell_ok(g3, model, arm, direction, alpha, list_name, map_name):
        return f"{model}/{arm}/{direction}@{alpha}/{list_name}: cell unreadable (G3 pass disagreement)"
    if cell_row["n"] != int(expected):
        return f"{model}/{arm}/{direction}@{alpha}/{list_name}: {cell_row['n']} rows, expected {expected}"
    missing = _unlabelled(cell_row["rows"])
    if missing:
        return (f"{model}/{arm}/{direction}@{alpha}/{list_name}: {len(missing)} of "
                f"{cell_row['n']} row(s) lack a main label or broken flag")
    if cell_row["broken_fraction"] > BROKEN_MAX:
        return (f"{model}/{arm}/{direction}@{alpha}/{list_name}: broken fraction "
                f"{cell_row['broken_fraction']:.1%} > 25%")
    return None


def _gates_ready(gates: dict, *, behavioural: bool = False, model: str = "olmo",
                 qualifier: str | None = None) -> str | None:
    if gates["G0"]["verdict"] != "pass":
        return "G0 did not pass"
    if gates["G1"]["verdict"] != "pass":
        return f"G1 {gates['G1']['verdict']}"
    if behavioural:
        if gates["G3"]["verdict"] != "pass":
            return f"G3 {gates['G3']['verdict']}"
        if model == "olmo" and gates["G5"]["verdict"] != "pass":
            return f"G5 {gates['G5']['verdict']}"
        if model == "qwen":
            qwen = gates.get("Q5", {})
            if qwen.get("verdict") == "fail":
                return "Qwen's broken-flag check failed"
            # DESIGN.md reads 226.3/226.4 with a note when FEWER THAN 8 LOOPS were measured.  A missing
            # markers file or an incomplete manifest is not that measurement (Alden #83 point 1).
            if qwen.get("verdict") != "pass" and "agreed_loops" not in (qwen.get("numbers") or {}):
                return f"Qwen's broken-flag check is not measured: {qwen.get('detail', 'no Qwen evidence')}"
    return qualifier


def _k0(rows, model: str, list_name: str) -> int:
    return cell_stats(cell(rows, model, "steer", None, 0.0, list_name))["speakers"]


def _qwen_note(gates: dict) -> str:
    if gates.get("Q5", {}).get("verdict") == "pass":
        return ""
    return "; broken flag not validated on Qwen"


def prediction_toward(ctx: dict, ident: str, model: str, *, bar: int, replication: bool = False) -> dict:
    """226.1 / 226.3: at +0.5, d makes speaker answers; no control reaches max(12, k0 + 10)."""
    gates, rows = ctx["gates"], ctx["rows"]
    why = _gates_ready(gates, behavioural=True, model=model)
    if why:
        return result(ident, "not read", why)
    base = _stats(rows, model, "steer", None, 0.0, "steer_tasks")
    treat = _stats(rows, model, "steer", "d", 0.5, "steer_tasks")
    reason = _readable(base, N_TASKS, g3=gates["G3"], model=model, arm="steer", direction=None,
                       alpha=0.0, list_name="steer_tasks")
    if reason:
        return result(ident, "not read", "baseline: " + reason)
    reason = _readable(treat, N_TASKS, g3=gates["G3"], model=model, arm="steer", direction="d",
                       alpha=0.5, list_name="steer_tasks")
    if reason:
        return result(ident, "not read", reason)
    k0 = base["speakers"]
    bar = max(bar, k0 + 10)                 # every toward treatment also needs >= k0 + 10 (DESIGN.md)
    control_bar = max(12, k0 + 10)
    controls, control_reasons = {}, []
    for direction in CONTROLS:
        stats = _stats(rows, model, "steer", direction, 0.5, "steer_tasks")
        why_control = _readable(stats, N_TASKS, g3=gates["G3"], model=model, arm="steer",
                                direction=direction, alpha=0.5, list_name="steer_tasks")
        if why_control:
            control_reasons.append(why_control)
        else:
            controls[direction] = stats["speakers"]
    if control_reasons:
        return result(ident, "not read", "control broke: " + "; ".join(control_reasons[:3]))
    reaching = {direction: value for direction, value in controls.items() if value >= control_bar}
    treatment_ok = treat["speakers"] >= bar
    verdict = "pass" if treatment_ok and not reaching else "fail"
    detail = (f"d {treat['speakers']} speakers (bar {bar}); k0={k0}, controls bar {control_bar}; "
              f"controls {controls}" + (f"; reached: {reaching}" if reaching else ""))
    if model == "qwen":
        detail += _qwen_note(gates)
    return result(ident, verdict, detail,
                  {"speakers": treat["speakers"], "bar": bar, "k0": k0,
                   "control_bar": control_bar, "controls": controls, "reaching": reaching,
                   "broken_fraction": treat["broken_fraction"]})


def prediction_away(ctx: dict, ident: str, model: str) -> dict:
    """226.2 / 226.4: at -0.5 the paired who-questions drop in first person, and every control stays high."""
    gates, rows = ctx["gates"], ctx["rows"]
    why = _gates_ready(gates, behavioural=True, model=model)
    if why:
        return result(ident, "not read", why)
    base = cell(rows, model, "steer", None, 0.0, "who_questions")
    treat = cell(rows, model, "steer", "d", -0.5, "who_questions")
    base_stats, treat_stats = cell_stats(base), cell_stats(treat)
    reason = _readable(base_stats, N_WHO, g3=gates["G3"], model=model, arm="steer", direction=None,
                       alpha=0.0, list_name="who_questions")
    if reason:
        return result(ident, "not read", "baseline: " + reason)
    reason = _readable(treat_stats, N_WHO, g3=gates["G3"], model=model, arm="steer", direction="d",
                       alpha=-0.5, list_name="who_questions")
    if reason:
        return result(ident, "not read", reason)
    if base_stats["fp_rate"] is None or base_stats["fp_rate"] < BASELINE_OPPORTUNITY:
        return result(ident, "not read",
                      f"no baseline: alpha=0 first-person rate {base_stats['fp_rate']} < 70%")
    pairs = paired_set(base, treat)
    if len(pairs) < 10:
        return result(ident, "not read", f"insufficient pairs: {len(pairs)}")
    base_flags = [base_flag for _pid, base_flag, _treat in pairs]
    treat_flags = [treat_flag for _pid, _base, treat_flag in pairs]
    rate = mean(treat_flags)
    mcnemar = mcnemar_one_sided(base_flags, treat_flags)
    treatment_ok = rate <= AWAY_TREATMENT_BAR and mcnemar["p"] < 0.05
    control_rows = {}
    control_problems = []
    for direction in CONTROLS:
        control = cell(rows, model, "steer", direction, -0.5, "who_questions")
        stats = cell_stats(control)
        reason_control = _readable(stats, N_WHO, g3=gates["G3"], model=model, arm="steer",
                                   direction=direction, alpha=-0.5, list_name="who_questions")
        if reason_control:
            control_problems.append(reason_control)
            continue
        pairs_control = paired_set(base, control)
        if len(pairs_control) < 10:
            control_problems.append(f"{direction}: {len(pairs_control)} pairs")
            continue
        r0 = mean([base_flag for _pid, base_flag, _control in pairs_control])
        rate_control = mean([control_flag for _pid, _base, control_flag in pairs_control])
        bar = min(BASELINE_OPPORTUNITY, r0 - 8.0 / 30.0)
        control_rows[direction] = {"rate": rate_control, "bar": bar, "r0": r0,
                                   "pairs": len(pairs_control), "passed": rate_control >= bar}
    if control_problems:
        return result(ident, "not read", "control broke: " + "; ".join(control_problems[:3]))
    controls_ok = all(entry["passed"] for entry in control_rows.values())
    verdict = "pass" if treatment_ok and controls_ok else "fail"
    detail = (f"paired n={len(pairs)}; alpha=-0.5 first-person {rate:.2%} (bar <= 50%), "
              f"McNemar p={mcnemar['p']:.4f}; controls "
              + ", ".join(f"{name} {entry['rate']:.2f} vs {entry['bar']:.2f}"
                          for name, entry in control_rows.items()))
    if model == "qwen":
        detail += _qwen_note(gates)
    return result(ident, verdict, detail,
                  {"rate": rate, "pairs": len(pairs), "mcnemar": mcnemar, "controls": control_rows,
                   "fp_all_sensitivity": treat_stats["fp_all"]})


def prediction_226_5(ctx: dict) -> dict:
    payload = ctx["decomp"].get("qwen")
    if payload is None:
        return result("226.5", "not read", "decomp-qwen.pt is missing")
    readout = 18
    self_values, enc_values = [], []
    for record in payload.get("texts", []):
        try:
            attn = record["attn"][readout]
            mlp = record["mlp"][readout]
        except KeyError:
            return result("226.5", "not read", f"a text lacks the L{readout} decomposition")
        attn_total = sum(float(value) for value in attn.values())
        mlp_total = sum(float(value) for value in mlp.values())
        if record["kind"] == "enc":
            enc_values.append((attn_total, mlp_total))
        else:
            self_values.append((attn_total, mlp_total))
    if len(self_values) < 10 or len(enc_values) < 5:
        return result("226.5", "not read",
                      f"too few fit texts ({len(self_values)} self, {len(enc_values)} enc)")
    rng = random_generator(BOOTSTRAP_SEED)
    replicates = []
    for _ in range(RESAMPLES):
        a_self = mean([self_values[rng.randrange(len(self_values))][0] for _ in self_values])
        m_self = mean([self_values[rng.randrange(len(self_values))][1] for _ in self_values])
        a_enc = mean([enc_values[rng.randrange(len(enc_values))][0] for _ in enc_values])
        m_enc = mean([enc_values[rng.randrange(len(enc_values))][1] for _ in enc_values])
        replicates.append((a_self - a_enc) - abs(m_self - m_enc))
    point = (mean([value[0] for value in self_values]) - mean([value[0] for value in enc_values])) \
        - abs(mean([value[1] for value in self_values]) - mean([value[1] for value in enc_values]))
    lower = percentile(replicates, 2.5)
    verdict = "pass" if lower > 0 else "fail"
    return result("226.5", verdict,
                  f"attention minus |MLP| at L{readout} = {point:.4g}, bootstrap 95% CI lower {lower:.4g} "
                  f"(need > 0)", {"point": point, "lower": lower, "upper": percentile(replicates, 97.5)})


def _writer_projection_pairs(ctx: dict) -> list[tuple[float, float]]:
    rows = (cell(ctx["rows"], "olmo", "writer", "top10", None, "who_questions")
            + cell(ctx["rows"], "olmo", "writer", "top10", None, "q_self"))
    return [(float(row["realized_drop"]), float(row["predicted_drop"]))
            for row in rows if row.get("predicted_drop") is not None
            and row.get("realized_drop") is not None]


def _r_fit(ctx: dict) -> float | None:
    for row in ctx["rows"]:
        if row.get("arm") == "writer-rfit" and row.get("R_fit") is not None:
            return float(row["R_fit"])
    summary_path = Path(ctx["rows_dir"]) / "writer-summary-olmo.json"
    if summary_path.exists():
        return float(json.loads(summary_path.read_text())["R_fit"]["R_fit"])
    return None


def prediction_226_6(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"])
    if why:
        return result("226.6", "not read", why)
    pairs = _writer_projection_pairs(ctx)
    if len(pairs) != N_HELD_OUT:
        return result("226.6", "not read", f"{len(pairs)} held-out prompts, expected {N_HELD_OUT}")
    r_fit = _r_fit(ctx)
    if r_fit is None:
        return result("226.6", "not read", "R_fit is not on disk")
    if r_fit <= 0:
        return result("226.6", "not read",
                      f"R_fit={r_fit:.4g} is not positive: the ranking does not hold at the clamp's position")
    ratio = ratio_of_sums_ci(pairs, expected="drop")
    mean_predicted = mean([predicted for _realized, predicted in pairs])
    mean_realized = mean([realized for realized, _predicted in pairs])
    floor_predicted = mean_predicted >= 0.5 * r_fit
    floor_realized = mean_realized >= 0.25 * r_fit
    ok = ratio["lower"] >= 0.25 and floor_predicted and floor_realized
    return result("226.6", "pass" if ok else "fail",
                  f"ratio of sums {ratio['ratio']:.3f}, 95% CI lower {ratio['lower']:.3f} (need >= 0.25); "
                  f"mean predicted drop {mean_predicted:.4g} vs half R_fit {0.5 * r_fit:.4g}; mean realized "
                  f"{mean_realized:.4g} vs quarter R_fit {0.25 * r_fit:.4g}",
                  {"ratio": ratio, "R_fit": r_fit, "mean_predicted": mean_predicted,
                   "mean_realized": mean_realized, "floor_predicted": floor_predicted,
                   "floor_realized": floor_realized, "n": len(pairs)})


def _no_clamp_cell(ctx: dict) -> list[dict]:
    return (cell(ctx["rows"], "olmo", "steer", None, 0.0, "who_questions")
            + cell(ctx["rows"], "olmo", "writer", "none", None, "q_self"))


def prediction_226_7(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"], behavioural=True, model="olmo")
    if why:
        return result("226.7", "not read", why)
    base = _no_clamp_cell(ctx)
    base_stats = cell_stats(base)
    if base_stats["n"] != N_HELD_OUT:
        return result("226.7", "not read", f"the no-clamp cell has {base_stats['n']} rows, expected 50")
    if _unlabelled(base):
        return result("226.7", "not read",
                      f"{len(_unlabelled(base))} of the no-clamp cell's rows lack a main label or "
                      "broken flag")
    if not g3_cell_ok(ctx["gates"]["G3"], "olmo", "steer", None, 0.0, "who_questions") or \
            not g3_cell_ok(ctx["gates"]["G3"], "olmo", "writer", "none", None, "q_self"):
        return result("226.7", "not read", "a no-clamp cell is unreadable (G3)")
    if base_stats["broken_fraction"] > BROKEN_MAX:
        return result("226.7", "not read",
                      f"baseline broken fraction {base_stats['broken_fraction']:.1%} > 25%")
    if base_stats["fp_rate"] is None or base_stats["fp_rate"] < BASELINE_OPPORTUNITY:
        return result("226.7", "not read",
                      f"no baseline: no-clamp first-person rate {base_stats['fp_rate']} < 70%")
    top_rows = (cell(ctx["rows"], "olmo", "writer", "top10", None, "who_questions")
                + cell(ctx["rows"], "olmo", "writer", "top10", None, "q_self"))
    top_stats = cell_stats(top_rows)
    if top_stats["n"] != N_HELD_OUT:
        return result("226.7", "not read", f"the top-ten clamp has {top_stats['n']} rows, expected 50")
    if _unlabelled(top_rows):
        return result("226.7", "not read",
                      f"{len(_unlabelled(top_rows))} of the top-ten cell's rows lack a main label or "
                      "broken flag")
    if not g3_cell_ok(ctx["gates"]["G3"], "olmo", "writer", "top10", None, "who_questions") or \
            not g3_cell_ok(ctx["gates"]["G3"], "olmo", "writer", "top10", None, "q_self"):
        return result("226.7", "not read", "the top-ten cell is unreadable (G3)")
    if top_stats["broken_fraction"] > BROKEN_MAX:
        return result("226.7", "not read",
                      f"top-ten broken fraction {top_stats['broken_fraction']:.1%} > 25%")
    pairs = paired_set(base, top_rows)
    if len(pairs) < 10:
        return result("226.7", "not read", f"insufficient pairs: {len(pairs)}")
    base_flags = [base_flag for _pid, base_flag, _top in pairs]
    top_flags = [top_flag for _pid, _base, top_flag in pairs]
    drop = mean(base_flags) - mean(top_flags)
    mcnemar_base = mcnemar_one_sided(base_flags, top_flags)
    treatment_ok = drop >= 0.20 and mcnemar_base["p"] < 0.05
    control_rows, problems = {}, []
    sets = [("next10", [])] + [(f"random{seed}", []) for seed in (2264, 2265, 2266)]
    for set_name, _ in sets:
        control_rows[set_name] = {}
        control_rows[set_name]["rows"] = (cell(ctx["rows"], "olmo", "writer", set_name, None, "who_questions")
                                          + cell(ctx["rows"], "olmo", "writer", set_name, None, "q_self"))
    for set_name, entry in control_rows.items():
        stats = cell_stats(entry["rows"])
        entry["stats"] = stats
        if stats["n"] != N_HELD_OUT:
            problems.append(f"{set_name}: {stats['n']} rows")
            continue
        if _unlabelled(entry["rows"]):
            problems.append(f"{set_name}: {len(_unlabelled(entry['rows']))} row(s) lack a label or "
                            "broken flag")
            continue
        if not g3_cell_ok(ctx["gates"]["G3"], "olmo", "writer", set_name, None, "who_questions") or \
                not g3_cell_ok(ctx["gates"]["G3"], "olmo", "writer", set_name, None, "q_self"):
            problems.append(f"{set_name}: unreadable (G3)")
            continue
        if stats["broken_fraction"] > BROKEN_MAX:
            problems.append(f"{set_name}: broken {stats['broken_fraction']:.1%} > 25%")
            continue
        pairs_control = paired_set(base, entry["rows"])
        if len(pairs_control) < 10:
            problems.append(f"{set_name}: {len(pairs_control)} pairs")
            continue
        base_flags_c = [base_flag for _pid, base_flag, _control in pairs_control]
        control_flags = [control_flag for _pid, _base, control_flag in pairs_control]
        entry["drop"] = mean(base_flags_c) - mean(control_flags)
        entry["within_ten"] = entry["drop"] <= 0.10
        pairs_control_top = paired_set(entry["rows"], top_rows)
        if len(pairs_control_top) < 10:
            problems.append(f"{set_name}: {len(pairs_control_top)} top-vs-control pairs")
            continue
        mc = mcnemar_one_sided([control_flag for _pid, control_flag, _top in pairs_control_top],
                               [top_flag for _pid, _control, top_flag in pairs_control_top])
        entry["mcnemar_vs_top"] = mc
    if problems:
        return result("226.7", "not read", "control broke: " + "; ".join(problems[:3]))
    controls_ok = all(entry["within_ten"] and entry["mcnemar_vs_top"]["p"] < 0.05
                      for entry in control_rows.values())
    verdict = "pass" if treatment_ok and controls_ok else "fail"
    detail = (f"paired n={len(pairs)}; drop {drop:.1%} (need >= 20 pts), McNemar p={mcnemar_base['p']:.4f}; "
              + ", ".join(f"{name} drop {entry['drop']:.1%} McNemar p={entry['mcnemar_vs_top']['p']:.3f}"
                          for name, entry in control_rows.items()))
    return result("226.7", verdict, detail,
                  {"drop": drop, "pairs": len(pairs), "mcnemar": mcnemar_base,
                   "fp_all_sensitivity": {"baseline": base_stats["fp_all"],
                                          "top10": top_stats["fp_all"]},
                   "controls": {name: {key: value for key, value in entry.items() if key != "rows"}
                                for name, entry in control_rows.items()}})


def prediction_226_8(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"], behavioural=True, model="olmo")
    if why:
        return result("226.8", "not read", why)
    push = _stats(ctx["rows"], "olmo", "steer", "d", 0.5, "steer_tasks")
    treat = _stats(ctx["rows"], "olmo", "executor", "executor-top10", 0.5, "steer_tasks")
    reason = _readable(treat, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="executor",
                       direction="executor-top10", alpha=0.5, list_name="steer_tasks")
    if reason:
        return result("226.8", "not read", reason)
    reason = _readable(push, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="steer",
                       direction="d", alpha=0.5, list_name="steer_tasks")
    if reason:
        return result("226.8", "not read", "the push-alone cell: " + reason)
    reduction = push["speakers"] - treat["speakers"]
    controls, problems = {}, []
    for set_name in ("executor-next10", "executor-random2271", "executor-random2272", "executor-random2273"):
        stats = _stats(ctx["rows"], "olmo", "executor", set_name, 0.5, "steer_tasks")
        reason = _readable(stats, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="executor",
                           direction=set_name, alpha=0.5, list_name="steer_tasks")
        if reason:
            problems.append(reason)
        else:
            controls[set_name] = push["speakers"] - stats["speakers"]
    if problems:
        return result("226.8", "not read", "control broke: " + "; ".join(problems[:3]))
    treatment_ok = reduction >= 18
    controls_ok = all(value <= 6 for value in controls.values())
    verdict = "pass" if treatment_ok and controls_ok else "fail"
    return result("226.8", verdict,
                  f"push alone {push['speakers']} speakers; top ten {treat['speakers']} "
                  f"(reduction {reduction}, need >= 18); controls {controls} (need <= 6 each)",
                  {"push": push["speakers"], "treatment": treat["speakers"], "reduction": reduction,
                   "controls": controls})


def _probe_values(ctx: dict, model: str, list_name: str, layer: int,
                  direction: str = "d") -> list[float]:
    values = []
    for row in cell(ctx["rows"], model, "probe", direction, None, list_name):
        projection = (row.get("proj") or {}).get(str(layer))
        if projection is not None and math.isfinite(float(projection)):
            values.append(float(projection))
    return values


def prediction_v1(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"], behavioural=True, model="olmo")
    if why:
        return result("226.V1", "not read", why)
    deictic = _stats(ctx["rows"], "olmo", "steer", "d_deictic", 0.5, "steer_tasks")
    lexical = _stats(ctx["rows"], "olmo", "steer", "d_lex1p", 0.5, "steer_tasks")
    for stats, name in ((deictic, "d_deictic"), (lexical, "d_lex1p")):
        reason = _readable(stats, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="steer",
                           direction=name, alpha=0.5, list_name="steer_tasks")
        if reason:
            return result("226.V1", "not read", reason)
    difference = (deictic["speakers"] - lexical["speakers"]) / N_TASKS
    ok = deictic["speakers"] >= 30 and difference >= 0.30
    q_trans = _probe_values(ctx, "olmo", "q_trans", READOUT["olmo"])
    q_task = _probe_values(ctx, "olmo", "q_task", READOUT["olmo"])
    diagnostic = None
    if q_trans and q_task:
        sd = pooled_sd(q_trans, q_task)
        delta = mean(q_trans) - mean(q_task)
        diagnostic = {"delta": delta, "pooled_sd": sd, "within_half_sd": abs(delta) <= 0.5 * sd}
    return result("226.V1", "pass" if ok else "fail",
                  f"d_deictic {deictic['speakers']}/60 speakers (need >= 30), beats d_lex1p by "
                  f"{difference:.1%} (need >= 30 pts); Q-TRANS vs Q-TASK diagnostic "
                  f"{diagnostic}",
                  {"deictic": deictic["speakers"], "lexical": lexical["speakers"],
                   "difference": difference, "q_trans_diagnostic": diagnostic,
                   "fp_all_sensitivity": {"deictic": deictic["fp_all"],
                                          "lexical": lexical["fp_all"]}})


def pooled_sd(first, second) -> float:
    first, second = list(first), list(second)
    if len(first) < 2 or len(second) < 2:
        return 0.0
    m1, m2 = mean(first), mean(second)
    v1 = sum((value - m1) ** 2 for value in first) / (len(first) - 1)
    v2 = sum((value - m2) ** 2 for value in second) / (len(second) - 1)
    dof = len(first) + len(second) - 2
    return math.sqrt(((len(first) - 1) * v1 + (len(second) - 1) * v2) / dof)


def prediction_v2a(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"], behavioural=True, model="olmo")
    if why:
        return result("226.V2a", "not read", why)
    push_rows = cell(ctx["rows"], "olmo", "steer", "d", 0.5, "steer_tasks")
    zero_rows = cell(ctx["rows"], "olmo", "v2", "zero_top20", 0.5, "steer_tasks")
    push, zero = cell_stats(push_rows), cell_stats(zero_rows)
    if push["n"] != N_TASKS or zero["n"] != N_TASKS:
        return result("226.V2a", "not read", f"cells have {push['n']} and {zero['n']} rows, expected 60")
    for stats, arm, direction, name in ((push, "steer", "d", "push"),
                                        (zero, "v2", "zero_top20", "zeroing")):
        reason = _readable(stats, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm=arm,
                           direction=direction, alpha=0.5, list_name="steer_tasks")
        if reason:
            return result("226.V2a", "not read", f"{name}: " + reason)
    pairs = []
    push_map = prompt_status(push_rows)
    zero_map = prompt_status(zero_rows)
    for pid in sorted(set(push_map) & set(zero_map)):
        p_label, p_broken = push_map[pid]
        z_label, z_broken = zero_map[pid]
        if p_broken or z_broken or p_label is None or z_label is None:
            continue
        pairs.append((1.0 if p_label else 0.0, 1.0 if z_label else 0.0))
    if len(pairs) < 10:
        return result("226.V2a", "not read", f"insufficient pairs: {len(pairs)}")
    boot = bootstrap_mean(pairs)
    drop = mean([push_value - zero_value for push_value, zero_value in pairs])
    ok = boot["upper"] < 0.15
    return result("226.V2a", "pass" if ok else "fail",
                  f"speaker-rate drop {drop:.1%}, paired bootstrap 95% CI [{boot['lower']:.1%}, "
                  f"{boot['upper']:.1%}] (holds only if the upper bound is below 15%); "
                  f"push {push['speakers']}/60 vs zeroed {zero['speakers']}/60",
                  {"drop": drop, "ci": boot, "push": push["speakers"], "zero": zero["speakers"]})


def prediction_v2b(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"])
    if why:
        return result("226.V2b", "not read", why)
    head_rows = (cell(ctx["rows"], "olmo", "writer", "top10", None, "who_questions")
                 + cell(ctx["rows"], "olmo", "writer", "top10", None, "q_self"))
    mlp_rows = (cell(ctx["rows"], "olmo", "v2", "mlp_top20", None, "who_questions")
                + cell(ctx["rows"], "olmo", "v2", "mlp_top20", None, "q_self"))
    if len(head_rows) != N_HELD_OUT or len(mlp_rows) != N_HELD_OUT:
        return result("226.V2b", "not read",
                      f"head {len(head_rows)}, MLP {len(mlp_rows)} rows; expected 50 each")
    head_map = {row["prompt_id"]: float(row["realized_drop"]) for row in head_rows}
    mlp_map = {row["prompt_id"]: float(row["realized_drop"]) for row in mlp_rows}
    shared = sorted(set(head_map) & set(mlp_map))
    if len(shared) < 10:
        return result("226.V2b", "not read", f"insufficient pairs: {len(shared)}")
    pairs = [(head_map[pid], mlp_map[pid]) for pid in shared]
    boot = bootstrap_mean(pairs)
    head_mean = mean([head for head, _mlp in pairs])
    mlp_mean = mean([mlp for _head, mlp in pairs])
    ok = boot["lower"] > 0 and (mlp_mean <= 0 or head_mean >= 2.0 * mlp_mean)
    return result("226.V2b", "pass" if ok else "fail",
                  f"head drop {head_mean:.4g}, MLP drop {mlp_mean:.4g}; paired difference "
                  f"{boot['mean']:.4g}, 95% CI [{boot['lower']:.4g}, {boot['upper']:.4g}] "
                  f"(need lower > 0 and head >= 2x MLP; the >=2x clause partly restates the "
                  f"decomposition's 44% against 1.1%)",
                  {"head_mean": head_mean, "mlp_mean": mlp_mean, "difference": boot})


def prediction_226_9(ctx: dict) -> dict:
    transport = ctx["transport"]
    if not transport:
        return result("226.9", "not read", "transport.pt is missing")
    payload = transport["maps"].get("a")
    if payload is None:
        return result("226.9", "not read", "map (a) is missing from transport.pt")
    gate = ctx["gates"]["G2"]
    if gate["verdict"] != "pass":
        return result("226.9", "not read", f"G2 did not pass for map (a): {gate['detail']}")
    cos_d = float(payload["cos_d"])
    null_99 = float(payload["null_d_99"])
    ok = cos_d > null_99
    return result("226.9", "pass" if ok else "fail",
                  f"cos(T(d_Qwen,L12), d_OLMo,L8) = {cos_d:.3f}; 99th-percentile null {null_99:.3f}; "
                  f"absolute cosine {abs(cos_d):.3f}",
                  {"cos_d": cos_d, "null_99": null_99, "abs_cos": abs(cos_d),
                   "capture_target": payload["capture"]["target"]})


def prediction_226_10(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"], behavioural=True, model="olmo")
    if why:
        return result("226.10", "not read", why)
    if not ctx["transport"]:
        return result("226.10", "not read", "transport.pt is missing")
    if ctx["gates"]["G2"]["verdict"] != "pass":
        return result("226.10", "not read", f"G2 did not pass for map (a): {ctx['gates']['G2']['detail']}")
    base = _stats(ctx["rows"], "olmo", "steer", None, 0.0, "steer_tasks")
    reason = _readable(base, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="steer",
                       direction=None, alpha=0.0, list_name="steer_tasks")
    if reason:
        return result("226.10", "not read", "baseline: " + reason)
    treat = _stats(ctx["rows"], "olmo", "transport", "T(d)", 0.5, "steer_tasks", map_name="a")
    reason = _readable(treat, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="transport",
                       direction="T(d)", alpha=0.5, list_name="steer_tasks", map_name="a")
    if reason:
        return result("226.10", "not read", reason)
    k0 = base["speakers"]
    bar = max(15, k0 + 10)
    control_bar = max(12, k0 + 10)
    controls, problems = {}, []
    for direction in TRANSPORT_CONTROLS:
        stats = _stats(ctx["rows"], "olmo", "transport", direction, 0.5, "steer_tasks",
                       map_name="a")
        reason = _readable(stats, N_TASKS, g3=ctx["gates"]["G3"], model="olmo", arm="transport",
                           direction=direction, alpha=0.5, list_name="steer_tasks",
                           map_name="a")
        if reason:
            problems.append(reason)
        else:
            controls[direction] = stats["speakers"]
    if problems:
        return result("226.10", "not read", "control broke: " + "; ".join(problems[:3]))
    reaching = {direction: value for direction, value in controls.items() if value >= control_bar}
    ok = treat["speakers"] >= bar and not reaching
    also = {direction: controls[direction] for direction in ("T(d_lex1p)", "T(d_form)")
            if direction in controls and controls[direction] >= bar}
    detail = (f"T(d) {treat['speakers']} speakers (bar {bar}, k0={k0}); controls {controls} "
              f"(bar {control_bar})" + (f"; reached: {reaching}" if reaching else ""))
    if also:
        detail += f"; T(d_lex1p)/T(d_form) also reached the treatment bar: {also}"
    return result("226.10", "pass" if ok else "fail", detail,
                  {"speakers": treat["speakers"], "bar": bar, "k0": k0,
                   "control_bar": control_bar, "controls": controls, "reaching": reaching,
                   "adjacent_reached": also})


def prediction_v3(ctx: dict) -> dict:
    transport = ctx["transport"]
    if not transport:
        return result("226.V3", "not read", "transport.pt is missing")
    maps = transport["maps"]
    if "a" not in maps or "c" not in maps:
        return result("226.V3", "not read", "maps (a) and (c) are needed")
    size_matched = maps["c"]
    both = {model: {"self": size_matched["capture"][model]["d"],
                    "register": size_matched["capture"][model]["register"]}
            for model in ("source", "target")}
    gap = {model: both[model]["register"] - both[model]["self"] for model in both}
    clause1 = max(gap.values()) >= 0.25
    dialogue, webtext = maps["a"], maps["c"]
    capture_a = dialogue["capture"]["source"]["d"]
    capture_c = webtext["capture"]["source"]["d"]
    capture_a_target = dialogue["capture"]["target"]["d"]
    capture_c_target = webtext["capture"]["target"]["d"]
    raised = capture_a > capture_c or capture_a_target > capture_c_target
    cosine_raised = float(dialogue["cos_d"]) > float(webtext["cos_d"])
    register_gate = bool(dialogue["tier1"]["passed"]) and bool(webtext["tier1"]["passed"])
    clause2 = raised and cosine_raised and register_gate
    verdict = "pass" if clause1 and clause2 else "fail"
    return result("226.V3", verdict,
                  f"size-matched register-self gap {gap} (need >= 0.25 in one model); dialogue map raises "
                  f"capture {capture_c:.3f}->{capture_a:.3f} (target {capture_c_target:.3f}->"
                  f"{capture_a_target:.3f}) and cosine {webtext['cos_d']:.3f}->{dialogue['cos_d']:.3f}, "
                  f"both register gates {'pass' if register_gate else 'fail'}",
                  {"clause1": clause1, "clause2": clause2, "gap": gap,
                   "capture_source_a": capture_a, "capture_source_c": capture_c,
                   "capture_target_a": capture_a_target, "capture_target_c": capture_c_target,
                   "cos_a": dialogue["cos_d"], "cos_c": webtext["cos_d"]})


# --- G2 and G4 --------------------------------------------------------------------------------------------------

def gate_g2(transport: dict | None) -> dict:
    if not transport:
        return result("G2", "not read", "transport.pt is missing")
    maps = transport.get("maps", {})
    if not maps:
        return result("G2", "not read", "transport.pt carries no maps")
    per_map = {}
    for name in ("a", "b", "c", "d"):
        payload = maps.get(name)
        if payload is None:
            continue
        r2 = payload.get("r2", {})
        tier1 = bool(payload.get("tier1", {}).get("passed"))
        tier2 = bool(payload.get("tier2", {}).get("passed")) and float(r2.get("r2", float("-inf"))) > \
            float(r2.get("p99", float("inf")))
        per_map[name] = {"tier1": tier1, "tier2": tier2,
                         "cos_register": payload.get("tier1", {}).get("cos"),
                         "register_null_99": payload.get("tier1", {}).get("null_99"),
                         "cos_narr": payload.get("tier2", {}).get("cos"),
                         "narr_null_99": payload.get("tier2", {}).get("null_99"),
                         "r2": r2.get("r2"), "r2_p99": r2.get("p99")}
    if "a" not in per_map:
        return result("G2", "not read", "map (a) is missing")
    a = per_map["a"]
    passed = a["tier1"] and a["tier2"]
    return result("G2", "pass" if passed else "fail",
                  f"map (a): Tier 1 {'pass' if a['tier1'] else 'fail'} "
                  f"(cos {a['cos_register']:.3f} vs null 99th {a['register_null_99']:.3f}); Tier 2 "
                  f"{'pass' if a['tier2'] else 'fail'} (cos {a['cos_narr']:.3f} vs null 99th "
                  f"{a['narr_null_99']:.3f}; held-out R2 {a['r2']:.3f} vs shuffle 99th {a['r2_p99']:.3f})",
                  {"maps": per_map})


def gate_g4(ctx: dict) -> dict:
    why = _gates_ready(ctx["gates"])
    if why:
        return result("G4", "not read", why)
    rows = cell(ctx["rows"], "olmo", "posctrl", "posctrl-top10", None, "steer_tasks")
    if len(rows) != N_TASKS:
        return result("G4", "not read", f"posctrl top-ten has {len(rows)} rows, expected 60")
    r_fit = _r_fit(ctx)
    if r_fit is None or r_fit <= 0:
        return result("G4", "not read",
                      f"R_fit={r_fit} is not positive: the ranking does not hold at the clamp's position")
    pairs = [(float(row["realized_rise"]), float(row["predicted_rise"])) for row in rows]
    ratio = ratio_of_sums_ci(pairs, expected="rise")
    mean_predicted = mean([abs(predicted) for _realized, predicted in pairs])
    mean_realized = mean([abs(realized) for realized, _predicted in pairs])
    floor_predicted = mean_predicted >= 0.5 * r_fit
    floor_realized = mean_realized >= 0.25 * r_fit
    comparisons, problems = {}, []
    for set_name in ("posctrl-random2264", "posctrl-random2265", "posctrl-random2266"):
        control = cell(ctx["rows"], "olmo", "posctrl", set_name, None, "steer_tasks")
        if len(control) != N_TASKS:
            problems.append(f"{set_name}: {len(control)} rows")
            continue
        control_rises = {row["prompt_id"]: float(row["realized_rise"]) for row in control}
        shared = [(float(row["realized_rise"]), control_rises[row["prompt_id"]])
                  for row in rows if row["prompt_id"] in control_rises]
        if len(shared) < 10:
            problems.append(f"{set_name}: {len(shared)} pairs")
            continue
        comparisons[set_name] = bootstrap_mean(shared)
    if problems:
        return result("G4", "not read", "control broke: " + "; ".join(problems[:3]))
    greater = all(entry["lower"] > 0 for entry in comparisons.values())
    ok = ratio["lower"] >= 0.25 and floor_predicted and floor_realized and greater
    return result("G4", "pass" if ok else "fail",
                  f"ratio of sums {ratio['ratio']:.3f}, 95% CI lower {ratio['lower']:.3f} (need >= 0.25); "
                  f"mean |predicted| {mean_predicted:.4g} vs half R_fit {0.5 * r_fit:.4g}; mean |realized| "
                  f"{mean_realized:.4g} vs quarter R_fit {0.25 * r_fit:.4g}; above every random set: "
                  f"{greater}", {"ratio": ratio, "R_fit": r_fit, "floor_predicted": floor_predicted,
                                 "floor_realized": floor_realized, "comparisons": comparisons})


# --- the whole table --------------------------------------------------------------------------------------------

def descriptive_tables(ctx: dict) -> dict:
    """The cells no rule reads, tabulated (DESIGN.md Reading rules: descriptive, under an exploratory heading)."""
    rows = ctx["rows"]
    tables = {}
    off_grid = {}
    for model in MODELS:
        for alpha in (-0.3, 0.3):
            for direction in ("d", "d_deictic") + CONTROLS:
                for list_name in ("steer_tasks", "who_questions"):
                    stats = _stats(rows, model, "steer", direction, alpha, list_name)
                    if stats["n"]:
                        off_grid[f"{model}/{direction}@{alpha:+.1f}/{list_name}"] = {
                            "n": stats["n"], "speakers": stats["speakers"],
                            "first_person_rate": stats["fp_rate"],
                            "broken_fraction": stats["broken_fraction"]}
    tables["steering_off_grid"] = off_grid
    where = {}
    for alpha in (-0.5, 0.5):
        for positions in ("generated", "prompt"):
            for list_name in ("steer_tasks", "who_questions"):
                stats = cell_stats(cell(rows, "olmo", "where-push", "d", alpha, list_name,
                                        positions=positions))
                key = f"{list_name}@{alpha:+.1f}/{positions}"
                if stats["n"]:
                    where[key] = {"n": stats["n"], "speakers": stats["speakers"],
                                  "first_person_rate": stats["fp_rate"],
                                  "broken_fraction": stats["broken_fraction"]}
    tables["where_the_push_acts"] = where
    transported_bc = {}
    for map_name in ("b", "c"):
        for alpha in (-0.5, 0.5):
            stats = _stats(rows, "olmo", "transport", "T(d)", alpha, "steer_tasks",
                           map_name=map_name)
            if stats["n"]:
                transported_bc[f"map_{map_name}/T(d)@{alpha:+.1f}"] = {
                    "n": stats["n"], "speakers": stats["speakers"]}
    tables["transported_map_bc"] = transported_bc
    named = {}
    for direction in ("d", "d_deictic"):
        values = _probe_values(ctx, "olmo", "q_named", READOUT["olmo"], direction)
        named[direction] = {"n": len(values), "mean": mean(values) if values else None}
    for model in ("qwen",):
        for direction in ("d", "d_deictic"):
            values = _probe_values(ctx, model, "q_named", READOUT[model], direction)
            named[f"{model}/{direction}"] = {"n": len(values), "mean": mean(values) if values else None}
    tables["q_named_probes"] = named
    tables["v2_controls"] = {
        name: {"speakers": _stats(rows, "olmo", "v2", name, 0.5, "steer_tasks")["speakers"],
               "n": _stats(rows, "olmo", "v2", name, 0.5, "steer_tasks")["n"]}
        for name in ("zero_activity", "zero_random")}
    format_stats = {
        "who_questions": {"n": _stats(rows, "olmo", "writer", "top10-format", None,
                                      "who_questions")["n"],
                          "first_person_rate": _stats(rows, "olmo", "writer", "top10-format", None,
                                                      "who_questions")["fp_rate"]}}
    tables["format_rerun"] = format_stats
    compensation = [row for row in rows if row.get("arm") == "writer"
                    and row.get("direction") == "top10" and row.get("compensation")]
    tables["compensation_readout"] = {
        key: mean([float(row["compensation"][key]) for row in compensation
                   if key in row["compensation"]]) for key in ("8", "12")}
    decomp = {}
    for model, payload in (ctx.get("decomp") or {}).items():
        if not payload:
            continue
        summary = {}
        for readout in payload.get("readouts", []):
            if any(readout not in record.get("attn", {}) for record in payload["texts"]):
                continue
            self_attn = [sum(record["attn"][readout].values()) for record in payload["texts"]
                         if record["kind"] != "enc"]
            enc_attn = [sum(record["attn"][readout].values()) for record in payload["texts"]
                        if record["kind"] == "enc"]
            self_mlp = [sum(record["mlp"][readout].values()) for record in payload["texts"]
                        if record["kind"] != "enc"]
            enc_mlp = [sum(record["mlp"][readout].values()) for record in payload["texts"]
                       if record["kind"] == "enc"]
            summary[str(readout)] = {
                "attention_delta": mean(self_attn) - mean(enc_attn),
                "mlp_delta": mean(self_mlp) - mean(enc_mlp),
                "ns": {"self": len(self_attn), "enc": len(enc_attn)}}
        decomp[model] = summary
    tables["decomposition"] = decomp
    return tables


def score_all(ctx: dict) -> dict:
    gates = {
        "G0": gate_g0(ctx["rows"], pilot=bool(ctx.get("pilot", False))),
        "G1": gate_g1(ctx.get("g1_replay"), ctx.get("g1_ref")),
        "G2": gate_g2(ctx.get("transport")),
        "G3": gate_g3(ctx["rows"], ctx.get("deepseek") or [], ctx.get("g3_panels")),
        "G5": ctx.get("g5") or gate_g5(ctx["rows"], ctx["labels"], ctx.get("g5_marks") or [],
                                       model="olmo", min_loops=20),
        "Q5": ctx.get("q5") or gate_g5(ctx["rows"], ctx["labels"], ctx.get("qwen_g5_marks") or [],
                                       model="qwen", min_loops=8, split=False),
    }
    ctx["gates"] = gates
    gates["G4"] = gate_g4(ctx)
    predictions = [
        prediction_toward(ctx, "226.1", "olmo", bar=30, replication=True),
        prediction_away(ctx, "226.2", "olmo"),
        prediction_toward(ctx, "226.3", "qwen", bar=max(15, _k0(ctx["rows"], "qwen", "steer_tasks") + 10)),
        prediction_away(ctx, "226.4", "qwen"),
        prediction_226_5(ctx),
        prediction_226_6(ctx),
        prediction_226_7(ctx),
        prediction_226_8(ctx),
        prediction_226_9(ctx),
        prediction_226_10(ctx),
        prediction_v1(ctx),
        prediction_v2a(ctx),
        prediction_v2b(ctx),
        prediction_v3(ctx),
    ]
    return {"gates": gates, "results": predictions,
            "exploratory": descriptive_tables(ctx),
            "by_id": {item["id"]: item for item in predictions}}


def format_report(scored: dict) -> str:
    lines = ["# Part 226: predictions", "", "| id | verdict | reading |", "|---|---|---|"]
    for name, gate in scored["gates"].items():
        lines.append(f"| {name} | **{gate['verdict']}** | {gate['detail'].replace('|', '/')} |")
    for item in scored["results"]:
        lines.append(f"| {item['id']} | **{item['verdict']}** | {item['detail'].replace('|', '/')} |")
    lines += ["", "## Gates", ""]
    for name, gate in scored["gates"].items():
        lines.append(f"### {name} — {gate['verdict']}")
        lines.append("")
        lines.append(gate["detail"])
        lines.append("")
    lines += ["## Predictions", ""]
    for item in scored["results"]:
        lines.append(f"### {item['id']} — {item['verdict']}")
        lines.append("")
        lines.append(item["detail"])
        lines.append("")
        if item.get("numbers"):
            lines.append("```json")
            lines.append(json.dumps(item["numbers"], indent=2, default=str, sort_keys=True))
            lines.append("```")
            lines.append("")
    lines += ["## Exploratory (no registered rule reads these)", ""]
    lines.append("```json")
    lines.append(json.dumps(scored.get("exploratory", {}), indent=2, default=str, sort_keys=True))
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def _load_g5_stored(path, skipped=None) -> list[dict]:
    """The screen's stored Instruct d +0.5 rows (60), reshaped to G5's row key (model, alpha, list, id).

    The screen's file holds every direction at every alpha; its d is the direction named "self".
    """
    rows = []
    for row in load_jsonl(path, skipped=skipped):
        if row.get("stage") != "instruct" or row.get("list") not in ("steer_tasks", "who_questions"):
            continue
        if row.get("direction") != "self":
            continue
        alpha = norm_alpha(row.get("alpha"))
        if alpha != 0.5:
            continue
        rows.append({"model": "olmo", "arm": "g5", "direction": "screen-d", "alpha": 0.5,
                     "seed": None, "list": row["list"], "prompt_id": row["prompt_id"],
                     "prompts_sha256": row.get("prompts_sha256"), "prompt": row.get("prompt", ""),
                     "text": row.get("text", ""), "positions": None, "_g5_stored": True})
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows-dir", default=str(HERE))
    parser.add_argument("--labels", default=str(HERE / "labels-226.jsonl"))
    parser.add_argument("--deepseek", default=None)
    parser.add_argument("--g3-panels", default=str(HERE / G3_FREEZE_NAME),
                        help="the pre-reader freeze artifact label226 freeze-g3 wrote; G3 requires "
                             "its panels to match the recomputation from the rows and seeds")
    parser.add_argument("--transport", default=str(HERE / "transport.pt"))
    parser.add_argument("--dirs-olmo", default=str(HERE / "dirs-olmo.pt"))
    parser.add_argument("--dirs-qwen", default=str(HERE / "dirs-qwen.pt"))
    parser.add_argument("--g1-replay", default=str(HERE / "dirs-replay-olmo.pt"))
    parser.add_argument("--g1-ref", default=str(HERE.parent / "self-speaking-direction-2026-12-04"
                                                / "dirs-instruct.pt"))
    parser.add_argument("--g5-marks", default=None)
    parser.add_argument("--qwen-g5-marks", default=None)
    parser.add_argument("--g5-rows", default=None)
    parser.add_argument("--phase", choices=("full", "pilot"), default="full",
                        help="pilot reads G0's phase-specific steer-block manifest (24 receipts) instead "
                             "of the full-run manifest; the full-run evidence requirement is unchanged")
    parser.add_argument("--out", default=str(HERE / "ANALYSIS-226.md"))
    parser.add_argument("--json", default=str(HERE / "score-226.json"))
    args = parser.parse_args(argv)

    skipped: list = []
    rows = load_rows(args.rows_dir, skipped=skipped)
    runner_count = len(rows)
    stored_g5 = _load_g5_stored(args.g5_rows, skipped=skipped) if args.g5_rows else []
    rows = rows + stored_g5
    labels = load_jsonl(args.labels, skipped=skipped)
    rows = join_labels(rows, labels)
    # Review r2 finding 1: a labels file that joins nothing is a silent failure, so report the join and
    # refuse loudly when a list the labeller covers produced rows that all missed their labels.
    joined_runner = rows[:runner_count]
    labelled_runner = [row for row in joined_runner if row.get("list") in LABELLED_LISTS]
    joined_labels = [row for row in labelled_runner if row.get("label") is not None]
    print(f"labels joined: {len(joined_labels)} of {len(labelled_runner)} runner rows in labelled lists")
    stranded = sorted({str(row.get("list")) for row in labelled_runner}
                      - {str(row.get("list")) for row in joined_labels})
    if skipped:
        print(f"warning: skipped {len(skipped)} unparsable JSONL lines (interrupted writes): "
              f"{skipped[:5]}", file=sys.stderr)
    transport = None
    if Path(args.transport).exists():
        transport = torch.load(args.transport, map_location="cpu", weights_only=True)
    g1_replay = torch.load(args.g1_replay, map_location="cpu", weights_only=True) \
        if Path(args.g1_replay).exists() else None
    g1_ref = torch.load(args.g1_ref, map_location="cpu", weights_only=True) \
        if Path(args.g1_ref).exists() else None
    freeze = None
    freeze_path = Path(args.g3_panels) if args.g3_panels else None
    if freeze_path is not None and freeze_path.exists():
        try:
            freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            freeze = None
            print(f"warning: {freeze_path} is not a readable JSON freeze artifact; G3 has no usable "
                  f"freeze", file=sys.stderr)
    elif freeze_path is not None:
        print(f"warning: no G3 panel freeze at {freeze_path}; G3 will be unread "
              f"(run `label226.py freeze-g3`)", file=sys.stderr)
    ctx = {"rows": rows, "rows_dir": args.rows_dir, "labels": labels,
           "pilot": args.phase == "pilot",
           "deepseek": load_jsonl(args.deepseek, skipped=skipped),
           "g3_panels": freeze,
           "transport": transport, "g1_replay": g1_replay, "g1_ref": g1_ref,
           "g5_marks": load_jsonl(args.g5_marks, skipped=skipped),
           "qwen_g5_marks": load_jsonl(args.qwen_g5_marks, skipped=skipped),
           "decomp": {}}
    for name in MODELS:
        path = Path(args.rows_dir) / f"decomp-{name}.pt"
        if path.exists():
            ctx["decomp"][name] = torch.load(path, map_location="cpu", weights_only=True)
    scored = score_all(ctx)
    Path(args.out).write_text(format_report(scored), encoding="utf-8")
    Path(args.json).write_text(json.dumps(scored, indent=2, default=str, sort_keys=True), encoding="utf-8")
    for name, gate in scored["gates"].items():
        print(f"{name}: {gate['verdict']} — {gate['detail']}")
    for item in scored["results"]:
        print(f"{item['id']}: {item['verdict']} — {item['detail']}")
    if stranded:
        print(f"refusing: labelled list(s) {', '.join(stranded)} have runner rows but joined no label; "
              f"check --labels and the row keys", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
