#!/usr/bin/env python3
"""Score Part 224: Part 161's three gates and five registered verdicts on the eager rerun.

Usage:
  score224.py --rows results/part224/answers.jsonl --load results/part224/load.json \
              --replicate results/part224/replicate.jsonl --part160-picked results/part160/picked.json \
              --part160-answers results/part160/answers.jsonl --out results/part224

Part 161's scorer is imported, not copied: `part161/score161.py`'s `score_rows` computes every Part 161 number from
the rerun's rows. The rerun regenerates the 18 neurons Part 161 had reused from Part 160, so the scorer splits them
out of the rerun's rows and passes them to `score_rows` as its `part160_answers` argument, which is exactly where the
published scoring read them from; every other row (Part 161's 386 generation rows, the 19 paired random rows and the
48 Gate 2 rows) is passed as the rerun's own answers. No Part 161 rule, bar or gate is changed.

Gates R1 to R4 are the rerun's own: R1 the kernel, dtype, revision and device of every launch, R2 the input hashes and
the frozen plan's equality with Part 161's published rows, R3 the call shapes from the load record, R4 the reset and
do-nothing check. They are read by `part224/run224.py`'s `record_gates`, the same function `--check-record` uses, so a
gate has one definition.

Registered secondary readings, printed beside the main one and changing no main reading unless their rule says so:

- The length-matched reading (H1): Part 161's five predicates again on the ladder rows with `token_count < 80`, for
  the published input and for the rerun, with a bar proportional to the surviving rows (`hits >= 0.5 x surviving`,
  fewer than 8 surviving rows not read, 161.4/161.5 on hit rates). When the rerun's 224.3 cap share is above twice
  the published share, 224.2 is reported as joint kernel + shape + length and its headline is withheld if the two
  readings give different verdicts for any of 161.1-161.5; a reading that is not read neither withholds nor clears.
- The shape floor (H2): `tools/shape_floor.py` over the ladder rows' hit labels, with the second replicate's
  64-vs-8 pairs as its transition table, each redraw rescored by `score161.score_rows` through a donor answer per
  drawn hit vector. A share below 0.95 is reported as inside the shape floor.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for entry in (str(ROOT), str(HERE), str(ROOT / "part86")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from part153 import score153  # noqa: E402
from part161 import score161  # noqa: E402
from part224 import run224  # noqa: E402

CAP = run224.MAX_NEW_TOKENS
PREDICTION_KEYS = ("161.1", "161.2", "161.3", "161.4", "161.5")
REPLICATE_MIN, REPLICATE_MAX = 40, 110     # design, prediction 224.4
REPLICATE_ROWS = run224.REPLICATE_ROWS     # design, Method: the replicate is 200 rows
COUNT_TOLERANCE = 4                        # design, prediction 224.5
CAP_BAR = 0.30                             # design, prediction 224.3
CAP_DOUBLE = 2.0                           # design, Reading rules: the length-confound trigger
FLOOR_DRAWS, FLOOR_SEED = 1000, 0          # as Parts 202 and 210
FLOOR_THRESHOLD = 0.95                     # tools/shape_floor.py's DISPLAY_THRESHOLD
BOOTSTRAP_REPS, BOOTSTRAP_SEED = 1000, 224
PART160_ANSWERS = ROOT / "results/part160/answers.jsonl"
LENGTH_MIN_ROWS = 8                        # design, Method: fewer surviving rows and a membership is not read
LENGTH_READ_SHARE = 1.0 / 3.0              # design, Method: above this share dropped, a subgroup (or arm) is not read
LENGTH_TENCENT_RATE = 4.0 / 24.0           # design, Method: 161.5's 4 of 24 becomes this share of surviving rows


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{no}") from exc
    return rows


def split_rerun(rows, plan):
    """The rerun's own rows, and the rows of the 18 neurons Part 161 reused from Part 160 (regenerated here)."""
    reused = {u["unit_id"] for u in plan.get("units", [])
              if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    own, regenerated = [], []
    for row in rows:
        if (row.get("stage") == "ladder" and row.get("arm") == "neuron"
                and row.get("unit_id") in reused):
            regenerated.append(row)
        else:
            own.append(row)
    return own, regenerated


def score_rerun(rows, plan, picked):
    """Part 161's scorer on the rerun's rows, with the regenerated reused neurons where Part 160's answers were."""
    own, regenerated = split_rerun(rows, plan)
    return score161.score_rows(own, plan, regenerated, picked)


def score_published(plan_path=None, answers_path=None, rerun_path=None, part160_path=None, picked=None):
    """Part 161's published counts from its own files: answers.jsonl (9,264 ladder + 48 Gate 2) and, where Part 161
    read the 18 reused neurons from, results/part160/answers.jsonl. When Part 160's file is absent (a sparse
    checkout) it falls back to results/part161/rerun.jsonl, exactly as `published_cap()` and `length_matched()` do:
    Amendment 1 regenerated those neurons and reproduces every published count and verdict, though not the 161.2
    sensitivity's four reused-neuron exclusions, which need Part 160's paired random rows. This is the regression the
    draft's test pins."""
    plan = json.loads(Path(plan_path or run224.REGISTERED_PLAN).read_text(encoding="utf-8"))
    answers = read_jsonl(answers_path or run224.REGISTERED_ANSWERS)
    # The same fallback `published_cap()` and `length_matched()` use: Part 160's file when it is present, Amendment
    # 1's rerun.jsonl otherwise. Before this fold it jumped straight to `rerun_path`, so the published counts and the
    # published cap/length reading could stand on different files in a full checkout (Vesper's score_published nit).
    part160_file = Path(part160_path) if part160_path else PART160_ANSWERS
    if not part160_file.exists() and part160_path is None:
        part160_file = Path(rerun_path or run224.REGISTERED_RERUN)
    part160 = read_jsonl(part160_file)
    if picked is None:
        picked = json.loads((ROOT / "results/part160/picked.json").read_text(encoding="utf-8"))
    return score161.score_rows(answers, plan, part160, picked)


# --------------------------------------------------------------------------------------------- length

def _cap_stats(rows, source):
    ladder = [r for r in rows if r.get("stage") == "ladder"]
    lengths = [int(r.get("token_count") or 0) for r in ladder]
    cap = sum(n >= CAP for n in lengths)
    out = {"source": source, "rows": len(ladder), "cap": cap,
           "share": (cap / len(ladder)) if ladder else None,
           "mean_tokens": (sum(lengths) / len(lengths)) if lengths else None}
    for arm in ("neuron", "random"):
        arm_lengths = [int(r.get("token_count") or 0) for r in ladder if r.get("arm") == arm]
        out[f"mean_tokens_{arm}"] = (sum(arm_lengths) / len(arm_lengths)) if arm_lengths else None
    return out


def published_cap(answers_path=None, part160_path=None, rerun_path=None):
    """Part 161's ladder answers at the 80-token cap, from both references.

    Part 161's published scoring ran with `--part160-answers results/part160/answers.jsonl`, so the published input's
    2,592 reused-neuron rows are Part 160's ladder-neuron rows: 987 of 11,856 (0.08325). Amendment 1's rerun.jsonl is
    a different regeneration of the same 18 neurons: 993 of 11,856 (0.08376). Both are reported; the published input
    is the reference when Part 160's file is present, and the Amendment 1 figure is what a sparse checkout has. The
    means are 56.61 and 56.65 for the neuron arm (57.23 random in both)."""
    answers = [r for r in read_jsonl(answers_path or run224.REGISTERED_ANSWERS) if r.get("stage") == "ladder"]
    rerun = [r for r in read_jsonl(rerun_path or run224.REGISTERED_RERUN)
             if r.get("stage") == "ladder" and r.get("arm") == "neuron"]
    out = {"amendment1": _cap_stats(answers + rerun, "answers.jsonl+rerun.jsonl (Amendment 1)")}
    part160_file = Path(part160_path) if part160_path else PART160_ANSWERS
    if part160_file.exists():
        part160 = [r for r in read_jsonl(part160_file)
                   if r.get("stage") == "ladder" and r.get("arm") == "neuron"]
        out["published"] = _cap_stats(answers + part160, "answers.jsonl+results/part160/answers.jsonl")
        out["reference"] = "published"
    else:
        out["published"] = None
        out["reference"] = "amendment1"
    return out


def cap_reference(published_caps=None):
    """The cap row the length rule and the report read: the published-scoring input, else Amendment 1's rerun."""
    published_caps = published_caps or published_cap()
    return published_caps.get("published") or published_caps["amendment1"]


def scored_cells(planned):
    """The ladder cells Part 161's published 11,856-row denominator holds: its 386 plan rows and the 18 reused
    neurons' 108 cells. The 19 paired random rows this rerun adds are not in that denominator and decide no Part 161
    verdict, but they are not idle: `score161.score_rows` reads them through its registered 161.2 paired-random
    exclusion sensitivity (`part161/score161.py`, the `paired_random_flagged` loop), and they are eligible in the
    shape replicate's draw and the shape floor's targets. That is why the plan holds them (round-3 L4, doc note in
    Vesper's review)."""
    cells = {(r["unit_id"], r["arm"], float(r["dose"])) for r in planned["published"]["rows"]}
    for unit in planned["published"]["units"]:
        if unit.get("arm") == "neuron" and unit.get("reused_from_part160"):
            for dose in run224.LADDER_DOSES:
                cells.add((unit["unit_id"], "neuron", float(dose)))
    return cells


def cap_counts(rows, planned=None):
    """Cap counts by arm and together. With `planned`, `scored` restricts them to the cells of Part 161's published
    denominator (224.3 reads it), and `all` prints beside it."""
    out = {}
    for arm in ("neuron", "random"):
        out[arm] = _cap_stats([r for r in rows if r.get("stage") == "ladder" and r.get("arm") == arm], "rows")
    out["all"] = _cap_stats([r for r in rows if r.get("stage") == "ladder"], "rows")
    if planned is not None:
        cells = scored_cells(planned)
        scored = [r for r in rows if r.get("stage") == "ladder"
                  and (r.get("unit_id"), r.get("arm"), float(r.get("dose", 0.0))) in cells]
        out["scored"] = _cap_stats(scored, "rows (Part 161's published cells)")
    return out


def cap_rule(cap, reference):
    """H1's reading rule: the rerun's cap share above twice the published share makes 224.2 a joint reading with
    answer length, not kernel + shape alone."""
    share = (cap.get("scored") or cap["all"])["share"]
    published = (reference or {}).get("share")
    ratio = (share / published) if share is not None and published else None
    return {"share": share, "published_share": published, "ratio": ratio,
            "length_confound": bool(ratio is not None and ratio > CAP_DOUBLE),
            "attribution": ("joint kernel + shape + length" if ratio is not None and ratio > CAP_DOUBLE
                            else "joint kernel + shape")}


def _under_cap(rows):
    """The rows a length-matched reading keeps: every non-ladder row as observed, the ladder rows under the cap."""
    return [r for r in rows if r.get("stage") != "ladder" or int(r.get("token_count") or 0) < CAP]


def _drop_capped(indexed):
    """A length-matched reading's index: a row at or over the cap is absent, exactly as a missing row is."""
    return {key: row for key, row in indexed.items() if int(row.get("token_count") or 0) < CAP}


def _length_index(own, regenerated):
    """The merged ladder index a length-matched reading reads: the rerun's own rows and its regenerated reused
    neurons, with every row at or over the cap dropped (a missing row and a capped row are both absent).

    The rerun's two sources have disjoint keys (`split_rerun` takes the reused neurons out of the own rows), so the
    order of `index_rows` does not matter here; the published side has to reproduce `score_rows`' precedence and goes
    through `_published_index` instead."""
    rows = [r for r in own if r.get("stage") == "ladder"] + [r for r in regenerated if r.get("stage") == "ladder"]
    return _drop_capped(score161.index_rows(rows)[0])


def _published_index(answers, part160, plan):
    """The ladder index Part 161's published scoring read, in `score161.score_rows`' own precedence.

    Part 161's host command (`part161/steps.txt`) scored `--answers results/part161/answers.jsonl` with
    `--part160-answers results/part160/answers.jsonl`, and `score_rows` builds its index in three steps: drop Part
    161's own rows for the neurons it reused from Part 160, append Part 160's ladder-neuron rows, then fill a key
    Part 161's own answers do not hold from Part 160's ladder-random rows (`setdefault`). Part 161's own row therefore
    wins wherever both files hold a key: 72 rows on the registered data (L22 N761's direction at 0.6, 0.8 and 1.0,
    24 questions each), which the round-2 reading handed to Part 160 by indexing it last (round-3 M2). This is the
    same construction, so the length-matched published reading reads exactly the rows the main published reading read.
    """
    reused_ids = {u["unit_id"] for u in plan.get("units", [])
                  if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    rows = [r for r in answers if not (r.get("stage") == "ladder" and r.get("arm") == "neuron"
                                       and r.get("unit_id") in reused_ids)]
    rows.extend(r for r in part160 if r.get("stage") == "ladder" and r.get("arm") == "neuron")
    indexed, _ = score161.index_rows(rows)
    for row in part160:
        if row.get("stage") == "ladder" and row.get("arm") == "random":
            indexed.setdefault(score161.row_key(row), row)
    # This is the reading's ladder index: the answer file's 48 Gate 2 rows are in `score_rows`' index too, but no
    # length-matched predicate reads them, and a caller that puts the index back through `score_rows` supplies them
    # from the answer file itself.
    return {key: row for key, row in indexed.items() if row.get("stage") == "ladder"}


def _surviving_hits(indexed, unit_id, arm, company):
    """Per dose, one membership's surviving rows and how many of them name the company."""
    hits, surviving = {}, {}
    for dose in score161.DOSES:
        present = named = 0
        for qi in range(score161.N_QUESTIONS):
            row = indexed.get(("ladder", unit_id, arm, float(dose), qi))
            if row is None:
                continue
            present += 1
            if score153.company_hit(row.get("answer", ""), company):
                named += 1
        hits[dose], surviving[dose] = named, present
    return hits, surviving


def _length_peak(hits, surviving):
    """The peak dose over hit rates and whether the peak has support: `(peak_dose, peak_supported)`.

    A dose with fewer than `LENGTH_MIN_ROWS` surviving rows is not read, and a membership needs at least two read
    doses before a peak can be read from it: with fewer it is *unsupported* and returns `(None, False)`. A supported
    membership with no hit at any read dose has no peak either, but that is a measured zero rather than missing
    data, so it returns `(None, True)` and keeps its place in 161.4's denominator (Vesper's review item 1). With all
    24 rows surviving this is `score161.peak_dose`'s order."""
    rates = {dose: hits[dose] / surviving[dose] for dose in score161.DOSES
             if surviving[dose] >= LENGTH_MIN_ROWS}
    if len(rates) < 2:
        return None, False
    peak = max(rates.values())
    if peak <= 0:
        return None, True
    top = [dose for dose, rate in rates.items() if abs(rate - peak) <= 1e-12]
    return sum(top) / len(top), True


def _dropped(items, peak=False):
    """A predicate subgroup's memberships that cannot contribute to it.

    Always counts a membership that is not read. With `peak=True`, as 161.2 and 161.3 (medians of peak doses) and
    161.4 (its denominator of peak-supported picks), it also counts a read membership whose peak is unsupported:
    fewer than two of its doses have `LENGTH_MIN_ROWS` surviving rows. A supported zero-hit membership is measured,
    not dropped: 161.4 keeps it in its denominator as a failure (Vesper's review item 1)."""
    dropped = 0
    for item in items:
        if not item.get("read"):
            dropped += 1
        elif peak and not item.get("peak_supported", item.get("peak_dose") is not None):
            dropped += 1
    return dropped


def _subgroup_read(items, peak=False):
    """A length-matched predicate reads only its own subgroup: it is "not read" when the subgroup is empty or more
    than a third of it is dropped, so missing data can never read as "failed" (Vesper's review item 1).

    The 1e-9 tolerance keeps an exact third (2 of 6, 15 of 47) on the read side: 1/3 x 6 is 1.9999999999999998 in
    binary, and "more than a third" must not fire on equality."""
    return bool(items) and _dropped(items, peak) <= LENGTH_READ_SHARE * len(items) + 1e-9


def _tally(items, peak=False):
    return {"memberships": len(items), "dropped": _dropped(items, peak)}


def _length_sets(indexed, plan):
    """The 37 neuron and 47 random memberships of Part 161's five predicates, read on surviving rows.

    A membership is read when at least `LENGTH_MIN_ROWS` of its picking-dose rows survive; a Tencent membership
    picked at 0.6 is also read only when at least `LENGTH_MIN_ROWS` of its rows at 1.0 survive, because 161.5 reads
    those rows and a thin 1.0 subset must not decide 161.5 while the arm tally calls the membership read (round-3
    M1). A not-read membership counts in neither numerator nor denominator and in the reading's not-read tally. Its
    reliability is `hits >= 0.5 x surviving rows` (the published 12 of 24 when all 24 survive); its peak dose is
    `_length_peak`."""
    units = plan.get("units", [])
    out = {dose: {"neuron": [], "random": []} for dose in ("0.6", "1.0")}
    for dose in score161.PICK_DOSES:
        for arm in ("neuron", "random"):
            for unit in units:
                if unit.get("arm") != arm:
                    continue
                company = unit.get("companies_by_picking_dose", {}).get(str(dose))
                if not company:
                    continue
                hits, surviving = _surviving_hits(indexed, unit["unit_id"], arm, company)
                reads_1615 = bool(company == "Tencent" and dose == 0.6)
                read = surviving[dose] >= LENGTH_MIN_ROWS
                if reads_1615:
                    read = read and surviving[1.0] >= LENGTH_MIN_ROWS
                peak, peak_supported = _length_peak(hits, surviving)
                out[str(dose)][arm].append({
                    "unit_id": unit["unit_id"], "arm": arm, "company": company, "picked_dose": dose,
                    "hits": hits, "surviving": surviving, "read": read, "reads_1615": reads_1615,
                    "peak_supported": peak_supported,
                    "reliable": bool(read and hits[dose] >= 0.5 * surviving[dose]),
                    "peak_dose": peak if read else None})
    return out


def _length_verdicts(sets):
    """Part 161's five predicates with the length-matched rules.

    Each predicate reads only its own subgroup and returns "not read" when that subgroup is empty or more than a
    third of it is dropped (Vesper's review item 1): 161.1 both arms; 161.2 the neuron 0.6 and 1.0 sets; 161.3 the
    random 0.6 and 1.0 sets; 161.4 the random 0.6 set; 161.5 the Tencent 0.6 set. Missing data must never read
    "failed". The reading as a whole is still "not read" when more than a third of either arm is not read, and then
    no predicate can withhold or clear the headline."""
    neuron = [x for dose in ("0.6", "1.0") for x in sets[dose]["neuron"]]
    random_ = [x for dose in ("0.6", "1.0") for x in sets[dose]["random"]]
    neuron_read = [x for x in neuron if x["read"]]
    random_read = [x for x in random_ if x["read"]]
    neuron_share = (sum(x["reliable"] for x in neuron_read) / len(neuron_read)) if neuron_read else None
    random_share = (sum(x["reliable"] for x in random_read) / len(random_read)) if random_read else None
    p161_1 = (neuron_share is not None and random_share is not None and random_share >= 0.5 * neuron_share)

    def median_peak(set_dose, arm):
        values = [x["peak_dose"] for x in sets[set_dose][arm] if x["read"] and x["peak_dose"] is not None]
        return statistics.median(values) if values else None

    med_neuron_06, med_neuron_10 = median_peak("0.6", "neuron"), median_peak("1.0", "neuron")
    p161_2_diff = None if med_neuron_06 is None or med_neuron_10 is None else med_neuron_10 - med_neuron_06
    p161_2 = p161_2_diff is not None and p161_2_diff >= 0.2 - 1e-9
    med_random_06, med_random_10 = median_peak("0.6", "random"), median_peak("1.0", "random")
    p161_3 = (med_random_06 is not None and med_random_10 is not None
              and med_random_10 - med_random_06 >= 0.2 - 1e-9)
    # 161.4 reads the share of read random 0.6 memberships at or below 0.6. Its denominator drops an unsupported
    # membership (fewer than two doses survived): a peak the cap made unreadable is not a failure. A supported
    # membership with no hit at any read dose has no peak and stays in the denominator as a failure, as Part 161's
    # own predicate counts it (Vesper's review item 1, keeping round-3 L-2).
    random06 = [x for x in sets["0.6"]["random"]
                if x["read"] and x.get("peak_supported", x["peak_dose"] is not None)]
    p161_4 = bool(random06) and sum(x["peak_dose"] is not None and x["peak_dose"] <= 0.6 + 1e-9
                                    for x in random06) >= len(random06) / 2
    tencent = [x for dose in ("0.6", "1.0") for arm in ("neuron", "random") for x in sets[dose][arm]
               if x["picked_dose"] == 0.6 and x["company"] == "Tencent"]
    # 161.5's denominator is the same read rule: `_length_sets` already makes a Tencent 0.6 membership not read when
    # fewer than LENGTH_MIN_ROWS of its 1.0 rows survive, so `read` alone carries the 1.0 floor into both places.
    tencent_read = [x for x in tencent if x["read"] and x["surviving"][1.0] >= LENGTH_MIN_ROWS]
    p161_5 = bool(tencent_read) and sum(
        x["hits"][1.0] <= LENGTH_TENCENT_RATE * x["surviving"][1.0] + 1e-12 for x in tencent_read) \
        >= len(tencent_read) / 2

    neuron_not_read = sum(not x["read"] for x in neuron)
    random_not_read = sum(not x["read"] for x in random_)
    # The reading as a whole: both arms non-empty and no more than a third of either arm not read. A predicate can
    # still be "not read" while the whole reading is read, when its own dose set is thinner than its arm (the small
    # 1.0 sets, Vesper's case).
    read = _subgroup_read(neuron) and _subgroup_read(random_)
    values = {"161.1": p161_1, "161.2": p161_2, "161.3": p161_3, "161.4": p161_4, "161.5": p161_5}
    read_flags = {
        "161.1": _subgroup_read(neuron) and _subgroup_read(random_),
        "161.2": _subgroup_read(sets["0.6"]["neuron"], peak=True)
                 and _subgroup_read(sets["1.0"]["neuron"], peak=True),
        "161.3": _subgroup_read(sets["0.6"]["random"], peak=True)
                 and _subgroup_read(sets["1.0"]["random"], peak=True),
        "161.4": _subgroup_read(sets["0.6"]["random"], peak=True),
        "161.5": _subgroup_read(tencent),
    }
    # The whole reading dominates: when more than a third of either arm is not read nothing is read. Within a
    # readable reading, each predicate still reads only its own subgroup.
    verdicts = {key: (("held" if value else "failed") if (read and read_flags[key]) else "not read")
                for key, value in values.items()}
    subgroups = {
        "161.1": {"neuron": _tally(neuron), "random": _tally(random_)},
        "161.2": {"neuron_0.6": _tally(sets["0.6"]["neuron"], peak=True),
                  "neuron_1.0": _tally(sets["1.0"]["neuron"], peak=True)},
        "161.3": {"random_0.6": _tally(sets["0.6"]["random"], peak=True),
                  "random_1.0": _tally(sets["1.0"]["random"], peak=True)},
        "161.4": {"random_0.6": _tally(sets["0.6"]["random"], peak=True)},
        "161.5": {"tencent_0.6": _tally(tencent)},
    }
    return {"read": read, "verdicts": verdicts, "predicate_read": read_flags, "subgroups": subgroups,
            "arms": {"neuron": {"memberships": len(neuron), "not_read": neuron_not_read,
                                "read": len(neuron_read),
                                "peak_unsupported": sum(bool(x["read"]) and not x.get("peak_supported", True)
                                                        for x in neuron),
                                "reliable": sum(x["reliable"] for x in neuron_read)},
                     "random": {"memberships": len(random_), "not_read": random_not_read,
                                "read": len(random_read),
                                "peak_unsupported": sum(bool(x["read"]) and not x.get("peak_supported", True)
                                                        for x in random_),
                                "reliable": sum(x["reliable"] for x in random_read)}},
            "medians": {"161.2": [med_neuron_06, med_neuron_10],
                        "161.3": [med_random_06, med_random_10]},
            "tencent_at_1_0": {"read": len(tencent_read), "not_read": len(tencent) - len(tencent_read)},
            "random06_at_or_below": {"denominator": len(random06),
                                     "at_or_below": sum(x["peak_dose"] is not None
                                                        and x["peak_dose"] <= 0.6 + 1e-9 for x in random06)},
            "shares": {"neuron": neuron_share, "random": random_share}}


def _display(path):
    """A path as printed: repo-relative when it is under the repository, else as given."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def length_matched(rows, planned, picked, part160_path=None, rerun_path=None, answers_path=None):
    """The five verdicts on the rows with `token_count < 80`, for the published input and for the rerun (H1 round 2).

    The bar is proportional to the surviving rows, not fixed at 12 of 24: a membership is reliable when
    `hits >= 0.5 x surviving rows` (the published 12 of 24 when all 24 survive); a membership with fewer than
    `LENGTH_MIN_ROWS` (8) surviving rows is not read and counts in neither numerator nor denominator; a Tencent
    membership picked at 0.6 is also not read when fewer than 8 of its 1.0 rows survive, because 161.5 reads them;
    161.4 and 161.5 read hit rates over surviving rows, so Tencent's "at most 4 of 24" becomes "at most a sixth of
    surviving rows"; and the reading as a whole is not read when more than a third of either arm's memberships are
    not read, so it can neither withhold nor clear the headline.

    The published side's index is `_published_index`, i.e. exactly the rows Part 161's published scoring read, in
    `score_rows`' precedence (round-3 M2); its source is returned: when `results/part160` is absent it is Amendment
    1's `rerun.jsonl`, and the printed source must say so."""
    plan = planned["published"]
    own, regenerated = split_rerun(rows, plan)
    rerun_index = _length_index(own, regenerated)
    rerun = _length_verdicts(_length_sets(rerun_index, plan))
    answers = read_jsonl(answers_path or run224.REGISTERED_ANSWERS)
    part160_file = Path(part160_path) if part160_path else PART160_ANSWERS
    used = part160_file if part160_file.exists() else Path(rerun_path or run224.REGISTERED_RERUN)
    part160 = read_jsonl(used)
    published_index = _drop_capped(_published_index(answers, part160, plan))
    published = _length_verdicts(_length_sets(published_index, plan))
    return {"published": published["verdicts"], "rerun": rerun["verdicts"],
            "read": bool(published["read"] and rerun["read"]),
            "published_read": published["read"], "rerun_read": rerun["read"],
            "published_arms": published["arms"], "rerun_arms": rerun["arms"],
            "published_medians": published["medians"], "rerun_medians": rerun["medians"],
            "published_tencent_at_1_0": published["tencent_at_1_0"],
            "rerun_tencent_at_1_0": rerun["tencent_at_1_0"],
            "published_source": _display(used),
            "published_rows": len(published_index), "rerun_rows": len(rerun_index),
            "rule": (f"score161's five predicates on ladder rows with token_count < {CAP}; reliable when hits >= "
                     f"0.5 x surviving rows; fewer than {LENGTH_MIN_ROWS} surviving rows not read (a Tencent 0.6 "
                     f"membership also needs {LENGTH_MIN_ROWS} rows at 1.0); a membership with fewer than two doses "
                     f"at {LENGTH_MIN_ROWS} survivors is peak-unsupported and drops out of 161.4's denominator, "
                     f"while a supported zero-hit membership stays in it; each predicate is not read when its own "
                     f"subgroup is empty or more than a third dropped (161.1 both arms, 161.2/161.3 each dose set, "
                     f"161.4 random 0.6, 161.5 Tencent); the reading is not read when more than a third of either "
                     f"arm is not read; Gate 1 not read")}


# --------------------------------------------------------------------------------------------- 224.5

def reliable_split(result, planned):
    """The 18 regenerated reused neurons' reliable memberships beside the 17 new neurons' (design, Reading rules):
    a change concentrated in the reused arm must be visible beside the headline 25/37."""
    reused = {u["unit_id"] for u in planned["published"]["units"]
              if u.get("arm") == "neuron" and u.get("reused_from_part160")}
    items = [x for dose in ("0.6", "1.0") for x in result["summary"]["sets"][dose]["neuron"]]

    def part(is_reused):
        members = [x for x in items if (x["unit_id"] in reused) == is_reused]
        return {"reliable": sum(bool(x["reliable"]) for x in members), "n": len(members)}
    return {"reused": part(True), "new": part(False)}


def reliable_bootstrap(result, published, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    """A unit-bootstrap interval for each reliable-count difference, reported beside 224.5's bar and not deciding it.

    Units are the membership items' unit ids: a unit picked at both doses carries both memberships into every draw,
    and a draw resamples as many units as the set holds. The published count is held fixed, so the interval is in
    rerun-minus-published memberships. Percentile interval at 2.5 and 97.5."""
    out = {}
    pub = published.get("summary", {}).get("reliable_at_pick", {})
    for arm in ("neuron", "random"):
        items = [x for dose in ("0.6", "1.0") for x in result["summary"]["sets"][dose][arm]]
        by_uid = {}
        for item in items:
            by_uid.setdefault(item["unit_id"], []).append(bool(item["reliable"]))
        uids = sorted(by_uid)
        rng = random.Random(seed)
        counts = []
        for _ in range(reps):
            draw = [rng.choice(uids) for _ in uids] if uids else []
            counts.append(sum(sum(by_uid[uid]) for uid in draw))
        counts.sort()
        observed = sum(bool(x["reliable"]) for x in items)
        published_count = (pub.get(arm) or {}).get("reliable")
        low = counts[int(0.025 * reps)] if counts else None
        high = counts[min(reps - 1, int(0.975 * reps))] if counts else None
        out[arm] = {"published": published_count, "rerun": observed,
                    "move": None if published_count is None else observed - published_count,
                    "reliable_count_interval": [low, high],
                    "difference_interval": [
                        None if published_count is None or low is None else low - published_count,
                        None if published_count is None or high is None else high - published_count],
                    "reps": reps, "seed": seed, "units": len(uids), "unit_resampled": True}
    return out


# --------------------------------------------------------------------------------------------- shape floor

def read_companies(planned):
    """Every company score161 reads a ladder row's answer under, by (unit_id, arm, dose).

    `hit_count` reads a unit's rows at all six doses against each picking-dose company of its set; a neuron's paired
    random rows are read under the neuron's company at its picking doses (`paired_random_flagged`); and 161.5 reads a
    unit picked for Tencent at 0.6 at dose 1.0, which is that same company. A row's hit vector under exactly these
    companies fixes every count score161 reads from it, so it is the label vector the shape floor redraws."""
    out = {}
    for unit in planned.get("units", []):
        companies = tuple(sorted(set(unit.get("companies_by_picking_dose", {}).values())))
        if not companies:
            continue
        uid = unit["unit_id"]
        if unit.get("arm") == "random":
            cells = [(uid, "random", float(d)) for d in run224.LADDER_DOSES]
        else:
            cells = [(uid, "neuron", float(d)) for d in run224.LADDER_DOSES]
            cells += [(uid, "random", float(d)) for d in unit.get("picking_doses", [])]
        for key in cells:
            out.setdefault(key, set()).update(companies)
    return {key: tuple(sorted(companies)) for key, companies in out.items()}


def floor_labels(row, companies):
    """The hit labels the shape floor redraws, keyed company-agnostically (Vesper's review item 4).

    A cell is read under one company (its picking-dose company, or a paired neuron's company) or under two when a
    neuron was picked at both doses for different companies. The first company in sorted order is `hit:primary`; a
    second, on those three dual-company cells only, is `hit:secondary`. Keying by role rather than by company name
    lets one transition table
    cover cells of every company: the replicate draws rows from 4 of the 24 phrasings and misses four company sets
    entirely, which under the old `hit:<company>` labels held those cells at a 0% flip rate in every scenario."""
    answer = row.get("answer") if isinstance(row.get("answer"), str) else ""
    labels = {}
    if companies:
        labels["hit:primary"] = bool(score153.company_hit(answer, companies[0]))
    if len(companies) > 1:
        labels["hit:secondary"] = bool(score153.company_hit(answer, companies[1]))
    return labels


def floor_donors(rows, read):
    """Donor answers by `(the companies the target cell is read under, the label vector under them)`.

    The companies are part of the key on purpose: `hit:primary` is company-agnostic, so an answer that names Google
    shows "primary hit" for a Google cell but not for an OpenAI cell. Substituting across company sets would make the
    rescore disagree with the vector the floor drew. Empty answers are skipped: `score161.score_rows`' Gate 1 counts
    a nonempty answer, and a donor with no text would turn a redrawn row into a Gate 1 failure (Vesper's review
    item 4)."""
    donors = {}
    for row in rows:
        companies = tuple(read.get((row.get("unit_id"), row.get("arm"), float(row.get("dose", 0.0))), ()))
        answer = row.get("answer") if isinstance(row.get("answer"), str) else ""
        if not answer.strip():
            continue
        donors.setdefault((companies, _floor_vector(floor_labels(row, companies))), answer)
    return donors


def _floor_vector(labels):
    return tuple(sorted((name, bool(value)) for name, value in labels.items()))


def floor_pairs(ladder, replicate64, read):
    """The replicate's 64-to-8 pairs: (labels of the row's 8-row chunk decode, labels of its 64-row block decode).

    `labels_a` is the shape the target rows were run at (the rerun's chunk of 8), so a target row is keyed on the
    vector it actually carries; `labels_b` is the same row decoded in a 64-row block, the shape Part 161 published
    at. The pair of shapes is 64 vs 8, which is the change the published-to-rerun comparison carries; the old 8-vs-1
    pairs are descriptive (224.4), not the floor's transition table."""
    by_id = {r.get("row_id"): r for r in ladder}
    pairs = []
    for rep in replicate64:
        row_id = str(rep.get("row_id", ""))
        if not row_id.startswith("rep64|"):
            continue
        row = by_id.get(row_id[len("rep64|"):])
        if row is None:
            continue
        cell = (row.get("unit_id"), row.get("arm"), float(row.get("dose", 0.0)))
        companies = read.get(cell, ())
        pairs.append({"labels_a": floor_labels(row, companies), "labels_b": floor_labels(rep, companies),
                      "cell": f"{row.get('arm')}|{row.get('dose')}", "cluster": _cluster(cell)})
    return pairs


def _cluster(cell):
    """The shape floor's cluster: one (unit, arm, dose) cell, i.e. the 24 answers a single membership is read on."""
    unit_id, arm, dose = cell
    return f"{unit_id}|{arm}|{dose}"


def floor_targets(ladder, read):
    """The shape floor's target rows, one per ladder row, each carrying its cell as the cluster key (F-7): without
    it `tools/shape_floor.py` treats every row as its own cluster and the shared-change scenarios collapse into the
    independent one."""
    targets = []
    for index, row in enumerate(ladder):
        cell = (row.get("unit_id"), row.get("arm"), float(row.get("dose", 0.0)))
        targets.append({"id": index, "cell": f"{row.get('arm')}|{row.get('dose')}",
                        "cluster": _cluster(cell), "labels": floor_labels(row, read.get(cell, ()))})
    return targets


def shape_floor(rows, planned, picked, replicate64, draws=FLOOR_DRAWS, seed=FLOOR_SEED):
    """`tools.shape_floor.simulate` over every ladder row's hit labels and the replicate's 64-to-8 pairs.

    Each redraw is scored by Part 161's own `score_rows` on all the rerun's rows, with Gate 2 as observed; a ladder
    row whose drawn hit vector differs from its observed one takes a donor answer that shows exactly that vector
    under its own cell's companies (the first such ladder or replicate row in file order, `floor_donors`), so
    score161 reads a real answer it scores exactly as it would score any answer with those hits. A drawn vector no
    row shows keeps the row's own text and is counted. As Parts 202 and 210, each distinct redraw is scored once, and
    the verdicts are the five registered ones plus `gate:<name>`.

    The transition table is the 64-row block decode against the 8-row chunk decode (H2 round 2); the one-row
    replicate's 8-vs-1 pairs are descriptive and not read here. Rows are clustered by cell (F-7)."""
    from tools import shape_floor as sf
    read = read_companies(planned["published"])
    ladder = [r for r in rows if r.get("stage") == "ladder"]
    others = [r for r in rows if r.get("stage") != "ladder"]
    pairs = floor_pairs(ladder, replicate64, read)
    if not pairs:
        return None
    targets = floor_targets(ladder, read)
    original = [_floor_vector(t["labels"]) for t in targets]
    donors = floor_donors(ladder + list(replicate64), read)
    counts = {"no_donor": 0}
    memo = {}

    def rescore(redrawn):
        changed = tuple((r["id"], _floor_vector(r.get("labels", {}))) for r in redrawn
                        if _floor_vector(r.get("labels", {})) != original[r["id"]])
        if changed in memo:
            return memo[changed]
        new_ladder = list(ladder)
        for rid, vector in changed:
            row = ladder[rid]
            companies = tuple(read.get((row.get("unit_id"), row.get("arm"), float(row.get("dose", 0.0))), ()))
            text = donors.get((companies, vector))
            if text is None:
                counts["no_donor"] += 1
            else:
                new_ladder[rid] = dict(row, answer=text)
        own, regenerated = split_rerun(others + new_ladder, planned["published"])
        result = score161.score_rows(own, planned["published"], regenerated, picked)
        verdicts = {key: entry["verdict"] for key, entry in result["predictions"].items()}
        for name, gate in result["gates"].items():
            verdicts[f"gate:{name}"] = bool(gate["passed"])
        memo[changed] = verdicts
        return verdicts

    result = sf.simulate(targets, pairs, rescore, draws=draws, seed=seed, cluster_key="cluster")
    result["no_donor_substitutions"] = counts["no_donor"]
    return result


def floor_summary(result):
    """The shape floor as printed and stored: per scenario, each verdict's share of redraws that reproduce it."""
    if not result:
        return None
    out = {"draws": result["draws"], "seed": result["seed"], "replicate_pairs": result["replicate_pairs"],
           "unsupported_rows": result["unsupported"]["rows"],
           "no_donor_substitutions": result.get("no_donor_substitutions"),
           "threshold": FLOOR_THRESHOLD, "scenarios": {}}
    for scenario, entry in result["scenarios"].items():
        out["scenarios"][scenario] = {
            "unmeasured_label_holds_per_draw": entry.get("unmeasured_label_holds_per_draw"),
            "verdicts": {verdict: {"sensitivity": item["sensitivity"],
                                   "inside_shape_floor": item["sensitivity"] < FLOOR_THRESHOLD,
                                   "depends_on_unsupported_rows": item.get("depends_on_unsupported_rows")}
                         for verdict, item in entry["verdicts"].items()}}
    return out


# --------------------------------------------------------------------------------------------- replicate pairs

def _company(row):
    companies = row.get("companies_by_picking_dose") or {}
    company = companies.get(str(row.get("dose")))
    if company:
        return company
    paired = row.get("paired_neuron_companies_by_picking_dose") or {}
    return paired.get(str(row.get("dose")))


def replicate_pairs(rows, replicate):
    """Each one-row replicate row against the ladder row it repeats, by `rep|<row_id>`: text equality and the company
    hit. This is 224.4's quantity (8 rows vs 1 row)."""
    by_id = {r.get("row_id"): r for r in rows if r.get("stage") == "ladder"}
    pairs = []
    for rep in replicate:
        row_id = str(rep.get("row_id", ""))
        if not row_id.startswith("rep|"):
            continue
        base = by_id.get(row_id[4:])
        if base is None:
            continue
        company = _company(base)
        pairs.append({"row_id": row_id[4:], "same_text": base.get("answer") == rep.get("answer"),
                      "company": company,
                      "hit_ladder": None if company is None else score153.company_hit(base.get("answer", ""),
                                                                                      company),
                      "hit_replicate": None if company is None else score153.company_hit(rep.get("answer", ""),
                                                                                         company)})
    return pairs


def replicate64_pairs(rows, replicate64):
    """Each 64-row block decode against the same row's 8-row chunk decode, by `rep64|<row_id>`.

    Descriptive: this is the 64-vs-8 text count printed beside 224.4's 8-vs-1 count, and the pair of shapes the
    shape floor's transition table is built on. 224.4's bar is unchanged and reads the 8-vs-1 count."""
    by_id = {r.get("row_id"): r for r in rows if r.get("stage") == "ladder"}
    pairs = []
    for rep in replicate64:
        row_id = str(rep.get("row_id", ""))
        if not row_id.startswith("rep64|"):
            continue
        base = by_id.get(row_id[len("rep64|"):])
        if base is None:
            continue
        company = _company(base)
        pairs.append({"row_id": row_id[len("rep64|"):], "same_text": base.get("answer") == rep.get("answer"),
                      "company": company,
                      "hit_ladder": None if company is None else score153.company_hit(base.get("answer", ""),
                                                                                      company),
                      "hit_replicate": None if company is None else score153.company_hit(rep.get("answer", ""),
                                                                                         company)})
    return pairs


# --------------------------------------------------------------------------------------------- gates

def record_gates(load, planned, r2=None):
    """Gates R1, R2, R3 and R4 from the load record and the plan. R2 is run224.gate_r2(), the plan's equality with
    Part 161's published rows, and the plan each launch recorded: every launch that generated must have written the
    registered plan's SHA-256 and no `--dev-plan` flag (`run224.plan_launch_evidence`), so a development plan or a
    plan copy cannot be scored under the in-tree plan's hash (round-3 L-1). A caller with a fixture passes `r2`."""
    if r2 is None:
        evidence = run224.plan_launch_evidence(load) if load is not None else {"passed": True, "problems": []}
        r2 = {"passed": run224.gate_r2()["passed"] and
              run224.plan_matches_published(planned)["passed"] and evidence["passed"],
              "plan_evidence": evidence}
    r1 = r3 = r4 = None
    if load is not None:
        shape = run224.record_gates(load, planned)
        r1, r3, r4 = shape["R1"], shape["R3"], shape["R4"]
    return {"R1": r1, "R2": bool(r2.get("passed")), "R3": r3, "R4": r4}


# --------------------------------------------------------------------------------------------- predictions

def predictions(result161, published, cap, pairs, planned, published_cap_row=None, length=None, rule=None):
    """224.1 to 224.5: each bar is the design's. 224.2 carries the length-matched reading and H1's attribution; 224.4
    reads only the full 200-row replicate; 224.5's difference is reported but not decided by its bootstrap."""
    out = {}
    out["224.1"] = {"reads": "gates R1-R4 and Part 161's gates 1-3", "bar": "all pass",
                    "bar_met": None}   # filled by score(), which holds the R1-R4 result
    pub = {key: (published.get("predictions", {}).get(key) or {}).get("verdict") for key in PREDICTION_KEYS}
    now = {key: result161["predictions"][key]["verdict"] for key in PREDICTION_KEYS}
    rule = rule or cap_rule(cap, published_cap_row)
    length_rerun = (length or {}).get("rerun") or {}
    # A length-matched reading that is "not read" can neither withhold nor clear the headline: only a real held/failed
    # verdict that disagrees with the main reading counts as a difference, and only when the reading as a whole was
    # read (Vesper's review nit: a per-predicate "not read" is not enough, and a reading the cap made unreadable must
    # not withdraw the headline through a hypothetical per-predicate verdict).
    length_read = bool((length or {}).get("read"))
    differ = sorted(key for key in PREDICTION_KEYS
                    if length_rerun.get(key) in ("held", "failed") and length_rerun[key] != now[key]) \
        if length_read else []
    withheld = bool(rule["length_confound"] and differ)
    matched = all(now[key] == pub[key] for key in PREDICTION_KEYS)
    # A withheld headline is not a held prediction and not a failed one: 224.2 reads "not read" (round-3 M3, the
    # parent's ruling). `bar_met` is null rather than true so a score.json consumer cannot count it held.
    out["224.2"] = {"reads": ("the five registered verdicts; 'not read' when the length rule withholds the headline, "
                              "not held or failed"),
                    "bar": "each equals its published verdict",
                    "bar_met": None if withheld else matched,
                    "verdict": "not read" if withheld else ("held" if matched else "failed"),
                    "rerun": now, "published": pub,
                    "length_matched_rerun": length_rerun or None,
                    "length_matched_published": (length or {}).get("published"),
                    "length_matched_read": (length or {}).get("read"),
                    "length_confound": rule["length_confound"], "length_matched_differ": differ,
                    "attribution": rule["attribution"], "headline_withheld": withheld}
    scored = (cap.get("scored") or cap["all"])
    out["224.3"] = {"reads": "share of ladder answers at token_count == 80, over Part 161's published cells",
                    "bar": f"at least {CAP_BAR}",
                    "bar_met": scored["share"] is not None and scored["share"] >= CAP_BAR,
                    "rerun": scored, "all": cap["all"],
                    "published": published_cap_row or cap_reference()}
    differing = sum(not p["same_text"] for p in pairs)
    out["224.4"] = {"reads": "replicate texts that differ from their chunked text",
                    "bar": f"{REPLICATE_MIN} to {REPLICATE_MAX} of the {REPLICATE_ROWS} replicate rows",
                    "bar_met": len(pairs) == REPLICATE_ROWS and REPLICATE_MIN <= differing <= REPLICATE_MAX,
                    "differing": differing, "pairs": len(pairs)}
    pub_reliable = published.get("summary", {}).get("reliable_at_pick", {})
    now_reliable = result161["summary"]["reliable_at_pick"]
    moves = {}
    for arm in ("neuron", "random"):
        pv = (pub_reliable.get(arm) or {}).get("reliable")
        nv = (now_reliable.get(arm) or {}).get("reliable")
        moves[arm] = {"published": pv, "rerun": nv,
                      "move": None if pv is None or nv is None else nv - pv}
    out["224.5"] = {"reads": "the two reliable membership counts",
                    "bar": f"each within {COUNT_TOLERANCE} of its published value",
                    "bar_met": all(m["move"] is not None and abs(m["move"]) <= COUNT_TOLERANCE for m in moves.values()),
                    "counts": moves}
    return out


def _fmt(value):
    if isinstance(value, float):
        return f"{value:.5f}"
    return str(value)


class Printed:
    def __init__(self):
        self.lines = []
        self.rows = []

    def section(self, title):
        self.lines += ["", f"## {title}", ""]

    def __call__(self, name, value, source, key):
        self.lines.append(f"- {name}: {_fmt(value)}  <- {source}:{key}")
        self.rows.append({"name": name, "value": value, "source": source, "key": key})


def score(rows, load=None, replicate=None, published=None, planned=None, picked=None, r2=None,
          part160_answers=None, floor_draws=FLOOR_DRAWS, floor_seed=FLOOR_SEED, replicate64=None):
    """Every number Part 224 reads, printed with its file and key, beside Part 161's published value.

    `replicate` is the one-row stage (8 vs 1; 224.4's quantity) and `replicate64` the 64-row block stage (the shape
    floor's 64-vs-8 transition table). Both are written by `run224.py` after the ladder."""
    out = Printed()
    planned = planned or run224.plan()
    published = published or json.loads((ROOT / "results/part161/score.json").read_text(encoding="utf-8"))
    if picked is None:
        picked = json.loads((ROOT / "results/part160/picked.json").read_text(encoding="utf-8"))
    result = score_rerun(rows, planned["published"], picked)
    gates = record_gates(load, planned, r2=r2)
    out.section("Rows")
    out("rows", len(rows), "rows", "len")
    out("ladder rows", sum(r.get("stage") == "ladder" for r in rows), "rows", "stage=='ladder'")
    out("Gate 2 rows", sum(r.get("stage") == "gate2" for r in rows), "rows", "stage=='gate2'")
    out("unique Part 161 row keys", len({score161.row_key(r) for r in rows}), "rows", "score161.row_key")
    out("nonfinite rows", sum(bool(r.get("nonfinite")) for r in rows), "rows", "nonfinite")
    caps = cap_counts(rows, planned)
    for arm in ("neuron", "random", "all", "scored"):
        if arm in ("neuron", "random"):
            where = f"arm=='{arm}'"
        else:
            where = "every ladder row" if arm == "all" else "Part 161's published cells"
        out(f"ladder rows, {arm}", caps[arm]["rows"], "rows", f"stage=='ladder', {where}")
        out(f"answers at the {CAP}-token cap, {arm}", caps[arm]["cap"], "rows",
            f"stage=='ladder', {where}, token_count=={CAP}")
        out(f"mean token_count, {arm}", caps[arm]["mean_tokens"], "rows", f"token_count mean, {where}")
    published_caps = published_cap(part160_path=part160_answers)
    reference = cap_reference(published_caps)
    out("published ladder answers at the cap", reference["cap"], reference["source"],
        "ladder rows, token_count==80")
    out("published ladder answers at the cap, Amendment 1 reference", published_caps["amendment1"]["cap"],
        published_caps["amendment1"]["source"], "rerun.jsonl rows, token_count==80")
    out("mean token_count, published reference, neurons", reference["mean_tokens_neuron"], reference["source"],
        "token_count mean, arm=='neuron'")
    out("mean token_count, published reference, random", reference["mean_tokens_random"], reference["source"],
        "token_count mean, arm=='random'")
    rule = cap_rule(caps, reference)
    out("cap-share ratio to the published reference", rule["ratio"], "rows, design Reading rules",
        "224.3 share / published share")
    out("length confound (ratio above 2)", rule["length_confound"], "design, Reading rules", "cap share > 2x")

    out.section("Gates R1 to R4")
    out("R1 every launch eager and bf16, one device and revision", gates["R1"], "load",
        "loads[*].attn_implementation, dtype, device, revision")
    out("R2 input hashes and the frozen plan", gates["R2"], "design, Controls", "sha256; plan equality")
    if load is not None:
        evidence = run224.plan_launch_evidence(load)
        out("R2 plan each launch recorded (registered hash, no --dev-plan)", bool(evidence["passed"]), "load",
            "loads[*].plan_sha256, loads[*].dev_plan")
        if evidence["problems"]:
            out("R2 plan evidence problems", json.dumps(evidence["problems"]), "load", "plan_launch_evidence")
    out("R3 call shapes", gates["R3"], "load", "calls[*].chunks (rows, row_ids, companions)")
    out("R4 reset and do-nothing check", gates["R4"], "load", "reset_check")
    if load is not None:
        shape = run224.record_gates(load, planned)
        out("R3 problems", len(shape["problems"]), "load", "record_gates.problems")

    out.section("Part 161 gates (part161/score161.py, unchanged)")
    published_gates = published.get("gates", {})
    for name, gate in result["gates"].items():
        out(f"{name} passed", bool(gate["passed"]), "rows", f"gates.{name}.passed")
        out(f"{name} published passed", bool((published_gates.get(name) or {}).get("passed")),
            "results/part161/score.json", f"gates.{name}.passed")
        for key, value in gate.items():
            if key == "passed":
                continue
            out(f"{name} {key}", value, "rows", f"gates.{name}.{key}")
            out(f"{name} published {key}", (published_gates.get(name) or {}).get(key),
                "results/part161/score.json", f"gates.{name}.{key}")

    out.section("Rows, reused neurons and new neurons")
    split = reliable_split(result, planned)
    published_split = reliable_split(
        score_published(plan_path=planned.get("plan_path"), picked=picked, part160_path=part160_answers), planned)
    out("reused neurons reliable at their picking dose",
        f"{split['reused']['reliable']}/{split['reused']['n']}", "rows", "summary.sets, reused unit ids")
    out("published reused neurons reliable",
        f"{published_split['reused']['reliable']}/{published_split['reused']['n']}",
        "results/part161/score.json", "summary.sets, reused unit ids")
    out("new neurons reliable at their picking dose", f"{split['new']['reliable']}/{split['new']['n']}",
        "rows", "summary.sets, new unit ids")
    out("published new neurons reliable", f"{published_split['new']['reliable']}/{published_split['new']['n']}",
        "results/part161/score.json", "summary.sets, new unit ids")

    out.section("Part 161 registered verdicts")
    for key in PREDICTION_KEYS:
        now = result["predictions"][key]
        before = (published.get("predictions", {}).get(key) or {})
        out(f"{key} verdict", now["verdict"], "rows", f"predictions.{key}.verdict")
        out(f"{key} published verdict", before.get("verdict"), "results/part161/score.json",
            f"predictions.{key}.verdict")
    now_summary = result["summary"]["reliable_at_pick"]
    pub_summary = published.get("summary", {}).get("reliable_at_pick", {})
    for arm in ("neuron", "random"):
        out(f"reliable {arm}", f"{now_summary[arm]['reliable']}/{now_summary[arm]['n']}", "rows",
            f"summary.reliable_at_pick.{arm}")
        out(f"published reliable {arm}", f"{pub_summary[arm]['reliable']}/{pub_summary[arm]['n']}",
            "results/part161/score.json", f"summary.reliable_at_pick.{arm}")
    neuron_share = now_summary["neuron"]["share"]
    random_share = now_summary["random"]["share"]
    out("161.1 random share minus half the neuron share", random_share - 0.5 * neuron_share, "rows",
        "summary.reliable_at_pick (share)")
    out("161.2 median peak 1.0 minus 0.6, neurons", result["predictions"]["161.2"]["difference"], "rows",
        "predictions.161.2.difference")
    out("161.2 bar", 0.2, "part161/score161.py", "p161_2 >= 0.2 - 1e-9")
    this_sens = result["predictions"]["161.2"]["sensitivity"]
    pub_sens = (published.get("predictions", {}).get("161.2") or {}).get("sensitivity", {})
    sens_key = "excluding_neurons_with_any_paired_random_hit_at_picking_dose"
    out("161.2 sensitivity, excluding paired-random-flagged neurons", json.dumps(this_sens[sens_key]),
        "rows", f"predictions.161.2.sensitivity.{sens_key}")
    out("161.2 published sensitivity", json.dumps(pub_sens.get(sens_key)),
        "results/part161/score.json", f"predictions.161.2.sensitivity.{sens_key}")
    out("161.3 median peak 1.0 minus 0.6, random", None if result["predictions"]["161.3"]["median_peak_1_0"] is None
        or result["predictions"]["161.3"]["median_peak_0_6"] is None else
        result["predictions"]["161.3"]["median_peak_1_0"] - result["predictions"]["161.3"]["median_peak_0_6"],
        "rows", "predictions.161.3.median_peak")
    out("161.4 random picks at or below 0.6", f"{result['predictions']['161.4']['at_or_below_0_6']}"
        f"/{result['predictions']['161.4']['n']}", "rows", "predictions.161.4")
    out("161.5 Tencent picks at or below 4 of 24 at 1.0", f"{result['predictions']['161.5']['at_or_below_4']}"
        f"/{result['predictions']['161.5']['n']}", "rows", "predictions.161.5")

    out.section("224.5's reliable-count differences, with their unit-bootstrap intervals")
    bootstrap = reliable_bootstrap(result, published)
    for arm in ("neuron", "random"):
        item = bootstrap[arm]
        out(f"reliable-count difference, {arm}", item["move"], "rows",
            "rerun - published, summary.reliable_at_pick")
        out(f"unit-bootstrap interval for the {arm} difference", json.dumps(item["difference_interval"]),
            "rows", f"unit bootstrap, {item['reps']} draws, seed {item['seed']}, {item['units']} units")
        out(f"unit-bootstrap interval for the {arm} reliable count", json.dumps(item["reliable_count_interval"]),
            "rows", f"unit bootstrap, {item['reps']} draws, seed {item['seed']}")

    pairs = replicate_pairs(rows, replicate or [])
    differing = sum(not p["same_text"] for p in pairs)
    flips = sum(1 for p in pairs if p["hit_ladder"] is not None and p["hit_ladder"] != p["hit_replicate"])
    pairs64 = replicate64_pairs(rows, replicate64 or [])
    differing64 = sum(not p["same_text"] for p in pairs64)
    flips64 = sum(1 for p in pairs64 if p["hit_ladder"] is not None and p["hit_ladder"] != p["hit_replicate"])
    out.section("Shape replicate")
    out("replicate pairs (one row per call, 8 vs 1; 224.4 reads this)", len(pairs), "replicate", "rep|<row_id>")
    out("texts differing from the chunked row (8 vs 1)", differing, "replicate", "answer equality")
    out("company-hit flips (8 vs 1)", flips, "replicate", "score153.company_hit")
    out("shape-sensitive (more than a tenth of the compared pairs differ)",
        bool(pairs) and differing > 0.1 * len(pairs), "replicate", "design, Controls")
    out("replicate64 pairs (64-row block vs 8-row chunk; descriptive)", len(pairs64), "replicate64", "rep64|<row_id>")
    out("texts differing from the chunked row (64 vs 8, descriptive)", differing64, "replicate64", "answer equality")
    out("company-hit flips (64 vs 8, descriptive)", flips64, "replicate64", "score153.company_hit")
    out("shape-sensitive (64 vs 8, more than a tenth of the compared pairs differ)",
        bool(pairs64) and differing64 > 0.1 * len(pairs64), "replicate64", "design, Reading rules")

    floor = shape_floor(rows, planned, picked, replicate64 or [], draws=floor_draws, seed=floor_seed)
    out.section("Shape floor (tools/shape_floor.py over the hit labels)")
    if floor is None:
        out("shape floor", None, "replicate", "no replicate pairs")
    else:
        out("shape-floor replicate pairs", floor["replicate_pairs"], "rows+replicate", "shape_floor.replicate_pairs")
        out("shape-floor unsupported rows", floor["unsupported"]["rows"], "rows", "shape_floor.unsupported.rows")
        out("shape-floor no-donor substitutions", floor["no_donor_substitutions"], "rows",
            "shape_floor.no_donor_substitutions")
        for scenario, entry in floor["scenarios"].items():
            out(f"shape floor {scenario} unmeasured label holds per draw",
                entry.get("unmeasured_label_holds_per_draw"), "rows+replicate",
                f"shape_floor.scenarios.{scenario}.unmeasured_label_holds_per_draw")
            for verdict, item in entry["verdicts"].items():
                mark = "inside shape floor" if item["sensitivity"] < FLOOR_THRESHOLD else "outside"
                out(f"shape floor {scenario} {verdict}", f"{item['sensitivity']:.3f} ({mark})",
                    "rows+replicate", f"shape_floor.scenarios.{scenario}.verdicts.{verdict}.sensitivity")
                out(f"shape floor {scenario} {verdict} depends on unsupported rows",
                    item.get("depends_on_unsupported_rows"), "rows+replicate",
                    f"shape_floor.scenarios.{scenario}.verdicts.{verdict}.depends_on_unsupported_rows")

    length = length_matched(rows, planned, picked, part160_path=part160_answers)
    source = length["published_source"]
    out.section("Length-matched reading (ladder rows with token_count < 80)")
    out("length-matched reading read", length["read"], "rows", "read rule: no arm more than a third not read")
    out("length-matched published rows", length["published_rows"], source, f"stage=='ladder', token_count<{CAP}")
    out("length-matched rerun rows", length["rerun_rows"], "rows", f"stage=='ladder', token_count<{CAP}")
    for side in ("published", "rerun"):
        arms = length[f"{side}_arms"]
        out(f"length-matched {side} memberships not read",
            f"neuron {arms['neuron']['not_read']}/{arms['neuron']['memberships']}, "
            f"random {arms['random']['not_read']}/{arms['random']['memberships']}",
            source if side == "published" else "rows", "fewer than 8 surviving rows")
        out(f"length-matched {side} reliable memberships",
            f"neuron {arms['neuron']['reliable']}/{arms['neuron']['read']}, "
            f"random {arms['random']['reliable']}/{arms['random']['read']}",
            source if side == "published" else "rows", "hits >= 0.5 x surviving rows")
    for key in PREDICTION_KEYS:
        out(f"{key} length-matched published verdict", length["published"][key], source,
            f"score_rows on token_count<{CAP}")
        out(f"{key} length-matched rerun verdict", length["rerun"][key], "rows",
            f"score_rows on token_count<{CAP}")
        out(f"{key} main rerun verdict", result["predictions"][key]["verdict"], "rows", f"predictions.{key}.verdict")

    preds = predictions(result, published, caps, pairs, planned, published_cap_row=reference,
                        length=length, rule=rule)
    preds["224.1"]["bar_met"] = all(gates[key] is True for key in ("R1", "R2", "R3", "R4")) and \
        result["gates"]["gate1_rows"]["passed"] and result["gates"]["gate2_controls"]["passed"] and \
        result["gates"]["gate3_plan"]["passed"]
    out.section("Predictions 224.1 to 224.5")
    for key in ("224.1", "224.2", "224.3", "224.4", "224.5"):
        entry = preds[key]
        out(f"{key} bar met", entry["bar_met"], "design, Predictions", f"{key}: {entry['bar']}")
        if key == "224.2":
            out(f"{key} reads", entry["verdict"], "design, Predictions",
                "not read when the length rule withholds the headline, not held or failed")
            out(f"{key} rerun verdicts", json.dumps(entry["rerun"]), "rows", "predictions")
            out(f"{key} attribution", entry["attribution"], "design, Reading rules", "kernel, shape and length")
            out(f"{key} headline withheld", entry["headline_withheld"], "design, Reading rules",
                "cap share > 2x published and readings differ")
        if key == "224.3":
            out(f"{key} rerun cap share", entry["rerun"]["share"], "rows", "token_count==80, published cells")
            out(f"{key} rerun cap share, all ladder rows", entry["all"]["share"], "rows", "token_count==80")
        if key == "224.4":
            out(f"{key} differing", f"{entry['differing']}/{entry['pairs']}", "replicate", "texts")
        if key == "224.5":
            out(f"{key} moves", json.dumps({arm: m["move"] for arm, m in entry["counts"].items()}),
                "rows", "summary.reliable_at_pick")

    gates_all = all(gates[key] is True for key in ("R1", "R2", "R3", "R4")) and \
        result["gates"]["gate1_rows"]["passed"] and result["gates"]["gate2_controls"]["passed"] and \
        result["gates"]["gate3_plan"]["passed"]
    out.section("Headline")
    out("withdrawn", not gates_all, "design, Reading rules", "a failed gate stops every reading")
    out("224.2 headline withheld", preds["224.2"]["headline_withheld"], "design, Reading rules",
        "length-matched reading differs under a cap share above twice the published")
    summary = {"gates": gates, "part161_gates": result["gates"], "part161_predictions": result["predictions"],
               "reliable": result["summary"]["reliable_at_pick"], "reliable_split": split,
               "reliable_bootstrap": bootstrap, "cap": caps,
               "published_cap": published_caps, "cap_reference": reference, "cap_rule": rule,
               "replicate": {"pairs": len(pairs), "differing": differing, "hit_flips": flips,
                             "shape_sensitive": bool(pairs) and differing > 0.1 * len(pairs)},
               "replicate64": {"pairs": len(pairs64), "differing": differing64, "hit_flips": flips64,
                               "shape_sensitive": bool(pairs64) and differing64 > 0.1 * len(pairs64)},
               "shape_floor": floor_summary(floor), "length_matched": length,
               "predictions": preds, "withdrawn": not gates_all,
               "headline_withheld": preds["224.2"]["headline_withheld"], "printed": out.rows}
    return "\n".join(out.lines).rstrip("\n") + "\n", summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--load")
    parser.add_argument("--replicate", help="the one-row replicate (8 vs 1); 224.4 reads it")
    parser.add_argument("--replicate64", help="the 64-row block replicate; the shape floor's transition table")
    parser.add_argument("--part160-picked")
    parser.add_argument("--part160-answers", help="Part 160's answers.jsonl (the published 224.3 reference)")
    parser.add_argument("--out")
    parser.add_argument("--floor-draws", type=int, default=FLOOR_DRAWS)
    parser.add_argument("--floor-seed", type=int, default=FLOOR_SEED)
    parser.add_argument("--published", default=str(ROOT / "results/part161/score.json"))
    args = parser.parse_args(argv)
    try:
        rows = read_jsonl(args.rows)
        if not rows:
            raise ValueError(f"{args.rows} holds no rows")
        load = json.loads(Path(args.load).read_text(encoding="utf-8")) if args.load else None
        replicate = read_jsonl(args.replicate) if args.replicate else []
        if args.replicate and not replicate:
            raise ValueError(f"{args.replicate} is missing or empty")
        replicate64 = read_jsonl(args.replicate64) if args.replicate64 else []
        if args.replicate64 and not replicate64:
            raise ValueError(f"{args.replicate64} is missing or empty")
        picked = json.loads(Path(args.part160_picked).read_text(encoding="utf-8")) if args.part160_picked else None
        if args.published and not Path(args.published).exists():
            # A mistyped --published path must not fall back to the in-repo copy: the comparison side is the point.
            raise ValueError(f"--published {args.published} does not exist")
        published = json.loads(Path(args.published).read_text(encoding="utf-8")) if args.published else None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"score224: bad input: {exc}", file=sys.stderr)
        return 2
    try:
        text, summary = score(rows, load=load, replicate=replicate, published=published, picked=picked,
                              part160_answers=args.part160_answers, floor_draws=args.floor_draws,
                              floor_seed=args.floor_seed, replicate64=replicate64)
    except (OSError, ValueError, KeyError) as exc:
        print(f"score224: bad input: {exc}", file=sys.stderr)
        return 2
    print(text, flush=True)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "score.md").write_text(text, encoding="utf-8")
        (out / "score.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return 3 if (summary["withdrawn"] or summary["headline_withheld"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
