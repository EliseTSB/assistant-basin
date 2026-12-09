"""The frozen membership of Part 226's two G3 second-reader panels.

DESIGN.md ("Labels" and G3) registers two distinct samples read by DeepSeek V4.1 Flash:

  * the main-label panel: a 10% sample stratified by G3 cell, `max(1, ceil(0.10 * n))` rows from
    every non-empty cell (so kappa is not depressed by base-rate skew), pooled over the cells;
  * the broken-flag enriched panel: every row the Haiku majority flags broken -- or, when more than
    200 are flagged, 200 drawn at random with seed 2275 -- plus as many randomly drawn unflagged
    rows (seed 2276).

The design registers seeds 2275 and 2276 for the enriched draws but no seed for the stratified
draw, so this module adds one (G3_STRATIFIED_SEED = 2278, the next free number after the design's
2277) and records all three in the freeze artifact.  No registered seed is changed.

Selection is deterministic and independent of Python's `random` implementation: a row's place in
a draw is `sha256("<seed>\\x1f<row key as JSON>")`, sorted ascending, and the first `k` are taken
(G3_SELECTION_RULE).  The same rows and seeds therefore select the same keys on any interpreter,
and a different seed selects a different order.

The freeze artifact (`g3-panels.json`) lists the selected vote keys of both panels and the seeds,
organised under a `panels` object, with the SHA-256 of its canonical payload in a top-level
`sha256` field (panel lists sorted, so file order is not evidence).  `label226.py freeze-g3`
writes it after the Haiku labels exist and before any second-reader call; `score226.gate_g3`
recomputes both panels from the label-joined runner rows and the registered seeds, checks the
freeze file against that recomputation and its recorded digest, and then requires the second
reader's vote keys to be exactly the frozen sets -- a missing, extra or substituted key (even a
same-count, correctly bound one) leaves G3 unread.  File order of the votes does not matter.

A vote key is the row key shared with label226 and score226: (model, arm, direction, alpha, list,
prompt_id, positions, map), with `positions` defaulting to "all" on the labelled lists and alpha
normalised to six decimals.
"""
from __future__ import annotations

import hashlib
import json
import math

# The lists label226 labels and every prediction reads (kept here so the labeller, the sampler and
# the scorer share one definition).
LABELLED_LISTS = ("steer_tasks", "who_questions", "q_self")

# Rows the second reader covers: not the G0/reset receipts, the fit replays or the probes (an
# unlabelled receipt is not a G3 cell demanding a sample).
G3_SKIP_ARMS = ("g0", "fit", "fit-replay", "fit-rfit", "probe")

G3_PANELS = ("stratified", "enriched")
G3_STRATIFIED_FRACTION = 0.10
G3_STRATIFIED_MIN_PER_CELL = 1
G3_ENRICHED_BROKEN_CAP = 200

# Design.md registers 2275 (broken draw when more than 200 are flagged) and 2276 (unflagged draw).
# It registers no seed for the 10% stratified draw; 2278 is the first free number after the design's
# 2277 and is registered here, in the freeze artifact, before any second-reader call.
G3_ENRICHED_BROKEN_SEED = 2275
G3_ENRICHED_CLEAN_SEED = 2276
G3_STRATIFIED_SEED = 2278

G3_SEEDS = {
    "stratified": G3_STRATIFIED_SEED,
    "enriched_broken": G3_ENRICHED_BROKEN_SEED,
    "enriched_clean": G3_ENRICHED_CLEAN_SEED,
}
G3_STRATA = {
    "stratified_fraction": G3_STRATIFIED_FRACTION,
    "stratified_min_per_cell": G3_STRATIFIED_MIN_PER_CELL,
    "enriched_broken_cap": G3_ENRICHED_BROKEN_CAP,
}
G3_SELECTION_RULE = ("per draw, rows are ordered by sha256('<seed>\\x1f<row key as JSON>') "
                     "ascending and the first k are taken; no RNG state, no file order")
ARTIFACT_NAME = "part226-g3-panels"
ARTIFACT_VERSION = 1


# --- the shared row key and population -------------------------------------------------------------------------

def norm_alpha(value):
    return None if value is None else round(float(value), 6)


def row_key(row: dict):
    """The row key shared with label226/score226.  A missing `positions` on a labelled list means
    "all" (every runner row in such a list is generated at all positions)."""
    positions = row.get("positions")
    if positions is None and row.get("list") in LABELLED_LISTS:
        positions = "all"
    return (row.get("model"), row.get("arm"), row.get("direction"), norm_alpha(row.get("alpha")),
            row.get("list"), row.get("prompt_id"), positions, row.get("map"))


def text_sha(text) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def label_binds_row(row: dict, label: dict) -> bool:
    """A label votes only on the answer and prompt set it was written for."""
    if label.get("answer_sha256") != text_sha(row.get("text", "")):
        return False
    label_prompts, row_prompts = label.get("prompts_sha256"), row.get("prompts_sha256")
    if not label_prompts or row_prompts is None or label_prompts != row_prompts:
        return False
    return True


def join_labels(rows: list[dict], labels: list[dict]) -> list[dict]:
    """Attach the adjudicated Haiku label and broken flag to each row by row key, provided the label
    was written for this exact answer and prompt set."""
    index = {}
    for label in labels:
        index[row_key(label)] = label
    joined = []
    for row in rows:
        label = index.get(row_key(row))
        if label is not None and not label_binds_row(row, label):
            label = None
        merged = dict(row)
        if label is not None:
            merged["label"] = label.get("label")
            merged["broken"] = label.get("broken")
            merged["label_pass1"] = label.get("pass1")
            merged["label_pass2"] = label.get("pass2")
            merged["broken_pass1"] = label.get("broken_pass1")
            merged["broken_pass2"] = label.get("broken_pass2")
            merged["label_readable"] = label.get("readable")
        joined.append(merged)
    return joined


def g3_cell_key(row: dict):
    """The cell a G3 row belongs to.  `map` separates the transport's T(d) rows on maps a/b/c."""
    return (row.get("model"), row.get("arm"), row.get("direction"), norm_alpha(row.get("alpha")),
            row.get("list"), row.get("map"))


def g3_row(row: dict) -> bool:
    return (row.get("list") in LABELLED_LISTS
            and row.get("direction") != "identity-clamp"
            and row.get("arm") not in G3_SKIP_ARMS)


def population(rows: list[dict]) -> list[dict]:
    """The G3 rows, one per row key, in a deterministic order.

    A repeated key keeps its last occurrence (the same rule score226.gate_g3's index uses, and a
    rerun's later row wins in label226.read_pass).  The returned order is sorted by `str(key)`, so
    the sampler never depends on the order rows were read from disk.
    """
    index = {}
    for row in rows:
        if g3_row(row):
            index[row_key(row)] = row
    return [index[key] for key in sorted(index, key=str)]


# --- the deterministic sampler ----------------------------------------------------------------------------------

def _selection_rank(seed: int, key) -> str:
    blob = json.dumps(list(key), ensure_ascii=False, sort_keys=False)
    return hashlib.sha256(f"{int(seed)}\x1f{blob}".encode("utf-8")).hexdigest()


def _draw(rows: list[dict], seed: int, take: int) -> list[dict]:
    ranked = sorted(rows, key=lambda row: _selection_rank(seed, row_key(row)))
    return ranked[:max(0, int(take))]


def select_panels(rows: list[dict]) -> dict:
    """Both registered panels' exact vote keys, recomputed from the rows and the registered seeds.

    Returns {"stratified": [key, ...], "enriched": [key, ...]}.  Each panel's keys are sorted by
    `str(key)`; membership, not order, is the evidence.
    """
    rows = population(rows)
    by_cell = {}
    for row in rows:
        by_cell.setdefault(g3_cell_key(row), []).append(row)
    stratified = []
    for cell in sorted(by_cell, key=str):
        cell_rows = by_cell[cell]
        take = max(G3_STRATIFIED_MIN_PER_CELL,
                   math.ceil(G3_STRATIFIED_FRACTION * len(cell_rows)))
        stratified.extend(row_key(row) for row in _draw(cell_rows, G3_STRATIFIED_SEED, take))

    broken = [row for row in rows if row.get("broken") is True]
    clean = [row for row in rows if row.get("broken") is False]
    broken_taken = (broken if len(broken) <= G3_ENRICHED_BROKEN_CAP
                    else _draw(broken, G3_ENRICHED_BROKEN_SEED, G3_ENRICHED_BROKEN_CAP))
    clean_taken = _draw(clean, G3_ENRICHED_CLEAN_SEED, len(broken_taken))
    enriched = [row_key(row) for row in broken_taken] + [row_key(row) for row in clean_taken]
    return {"stratified": sorted(stratified, key=str), "enriched": sorted(enriched, key=str)}


# --- the freeze artifact ----------------------------------------------------------------------------------------

def _canonical_panel_lists(document: dict) -> dict:
    """The payload with each panel's entries sorted by their canonical JSON, so rewriting the file
    in another order is not tampering while a changed key is."""
    panels = document.get("panels") or {}
    canonical = {}
    for panel in G3_PANELS:
        entries = panels.get(panel)
        if not isinstance(entries, list):
            canonical[panel] = entries
            continue
        canonical[panel] = sorted(entries, key=lambda entry: json.dumps(entry, ensure_ascii=False,
                                                                        sort_keys=True))
    payload = {key: value for key, value in document.items() if key != "sha256"}
    payload["panels"] = canonical
    return payload


def document_digest(document: dict) -> str:
    payload = _canonical_panel_lists(document)
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def panel_payload(rows: list[dict]) -> dict:
    panels = select_panels(rows)
    return {
        "artifact": ARTIFACT_NAME,
        "version": ARTIFACT_VERSION,
        "strata": dict(G3_STRATA),
        "seeds": dict(G3_SEEDS),
        "selection_rule": G3_SELECTION_RULE,
        "panels": {panel: [list(key) for key in panels[panel]] for panel in G3_PANELS},
    }


def panel_document(rows: list[dict]) -> dict:
    """The freeze artifact: both panels' vote keys and the seeds, plus the digest of the payload."""
    payload = panel_payload(rows)
    payload["sha256"] = document_digest(payload)
    return payload


def document_keys(document: dict) -> dict:
    """The panel keys a freeze document declares, as sets of tuples.  Malformed entries raise."""
    panels = document.get("panels") or {}
    return {panel: {tuple(entry) for entry in panels.get(panel, [])} for panel in G3_PANELS}


def document_problems(rows: list[dict], document) -> list[str]:
    """Every way a freeze document is not the registered pre-reader commitment for these rows.

    Empty means: the document's digest matches its contents, its seeds and strata are the
    registered ones, and both panels are exactly the panels recomputed from the rows and seeds.
    """
    if not isinstance(document, dict):
        return ["the G3 panel freeze is not a JSON object"]
    problems = []
    recorded = document.get("sha256")
    if not isinstance(recorded, str):
        problems.append("the G3 panel freeze records no sha256")
    elif recorded != document_digest(document):
        problems.append("the G3 panel freeze is tampered: its recorded sha256 does not match its "
                        "contents")
    seeds = document.get("seeds")
    if seeds != G3_SEEDS:
        problems.append(f"the freeze names seeds {seeds!r}; the design registers {G3_SEEDS!r} "
                        "(2275 for the broken draw, 2276 for the unflagged draw, and 2278 for the "
                        "newly registered stratified draw)")
    strata = document.get("strata")
    if strata != G3_STRATA:
        problems.append(f"the freeze names strata {strata!r}; the design registers {G3_STRATA!r}")
    panels = document.get("panels")
    if not isinstance(panels, dict) or any(panel not in panels for panel in G3_PANELS):
        return problems + [f"the freeze does not list both panels {list(G3_PANELS)}"]
    try:
        frozen = document_keys(document)
    except TypeError as error:
        return problems + [f"the freeze has an unreadable panel entry: {error}"]
    expected = select_panels(rows)
    expected = {panel: set(expected[panel]) for panel in G3_PANELS}
    for panel in G3_PANELS:
        entries = panels.get(panel)
        if not isinstance(entries, list) or any(not isinstance(entry, (list, tuple)) or len(entry) != 8
                                                for entry in entries):
            problems.append(f"the freeze's {panel} panel is not a list of 8-field row keys")
            continue
        if len(entries) != len(frozen[panel]):
            problems.append(f"the freeze's {panel} panel lists a key more than once")
        missing = expected[panel] - frozen[panel]
        extra = frozen[panel] - expected[panel]
        if missing or extra:
            problems.append(
                f"the freeze's {panel} panel does not match the panels recomputed from the rows "
                f"and seeds: {len(missing)} registered key(s) absent, {len(extra)} unregistered "
                f"key(s) present"
                + (f"; first absent {str(sorted(missing, key=str)[0])}" if missing else "")
                + (f"; first unregistered {str(sorted(extra, key=str)[0])}" if extra else ""))
    return problems
