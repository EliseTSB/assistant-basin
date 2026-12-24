# Part 224 fold v1 — Vesper's review

Folds `part224/REVIEW-vesper-v1.md` into the Part 224 draft on branch `part224` at `337f1900`. The changes are in the
working tree; nothing is committed. No model was loaded, no GPU and no network were used, and `part161/` is untouched.
All four items and all four nits are folded as proposed; none is declined. No bar, predicted value or confidence in
the Predictions table changed.

## SUMMARY

- **Item 1 (length-matched reading).** `_length_peak` now returns `(peak_dose, peak_supported)`: a membership with
  fewer than two doses at 8+ surviving rows is *unsupported*, not a failure, and 161.4 drops it from its denominator
  while a supported zero-hit membership stays in it. Every predicate now reads only its own subgroup and returns
  "not read" when that subgroup is empty or more than a third dropped (161.1 both arms; 161.2/161.3 each dose set;
  161.4 random 0.6; 161.5 Tencent). The whole reading still dominates, so missing data can never print "failed" or
  withhold 224.2 on its own.
- **Item 2 (runner).** The unused `answers_file.open("a")` handle is gone; decoded rows are filtered against `done`
  (already initialized from `_existing_whole` and updated after every append) instead of re-reading and parsing the
  growing `answers.jsonl` on all 240 calls.
- **Item 3 (Gate R3).** On a registered plan, R3 now requires `replicate_rows == REPLICATE_ROWS` and
  `replicate64_rows == REPLICATE_ROWS`; a smaller count is allowed only when every generating launch recorded
  `--dev-plan`. The real `launch_index` is threaded into both replicate stages, so their rows no longer say `-1`.
- **Item 4 (shape floor).** Floor labels are keyed company-agnostically: `hit:primary`, plus `hit:secondary` on the
  three dual-company cells, so the replicate's transition rates cover all 513 cells rather than only the companies it
  happens to draw. `depends_on_unsupported_rows` and `unmeasured_label_holds` are printed in `score.md` and stored by
  `floor_summary()`; donors are keyed by the target cell's companies and never take an empty answer; the design's
  Limits states the real seed-224 draw (4 of 24 phrasings, 0 of the 18 reused neurons, 4 company sets / 25 cells /
  600 rows missing).
- **Nits.** The batch-8 prelaunch now requires an xpu, bf16, eager candidate at the pinned revision;
  `score_published`'s fallback matches `published_cap()`/`length_matched()`; `predictions()` gates withholding on the
  reading's own `read`; and `scored_cells`' doc note says the 19 paired random rows are read by 161.2's paired-random
  exclusion sensitivity.
- **Tests: 78 passed, 0 failed, 0 skipped** (16.7-17.7 s across the final runs)
  (`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part224/test_part224.py -q -p no:cacheprovider`), was 65.
  **All 13 new tests fail on a pristine `337f1900`** (65 passed there) in `/tmp/part224-base`, built with
  `git show 337f1900:part224/run224.py` / `score224.py` over real copies of the imported packages. The imported
  parts' suites still pass: 26 passed in 3.08 s (`part161/test_part161.py`, `tools/test_margin_recorder.py`,
  `tools/test_shape_floor.py`).

## Item 1 — length-matched reading: peak support and per-predicate "not read"

`part224/score224.py:269` (`_length_peak`) now returns `(peak_dose, peak_supported)`. A membership with fewer than
two doses at `LENGTH_MIN_ROWS` (8) surviving rows returns `(None, False)`; a supported membership with no hit at any
read dose returns `(None, True)` and keeps its place in 161.4's denominator as a measured failure. `_length_sets`
stores `peak_supported` on every membership (`score224.py:343-349`).

`_dropped` (`score224.py:288`) counts a subgroup's not-read memberships and, when the predicate reads a median or a
denominator of peaks, its read-but-unsupported ones. `_subgroup_read` (`score224.py:304`) makes a predicate "not
read" when its subgroup is empty or more than a third is dropped; the 1e-9 tolerance keeps an exact third (2 of 6,
15 of 47) on the read side.

`_length_verdicts` (`score224.py:351`) now computes:

- 161.1 read when both arms are readable;
- 161.2 read when the neuron 0.6 and neuron 1.0 sets are both readable (peak support counts as dropped);
- 161.3 read when the random 0.6 and random 1.0 sets are both readable;
- 161.4 read when the random 0.6 set is readable, with its denominator (`random06`) restricted to read,
  peak-supported memberships;
- 161.5 read when the Tencent 0.6 subgroup is readable (the 1.0-survival floor is already carried by `read`);
- the whole reading `read` is still "no more than a third of either arm not read", and it dominates: when it is
  false every verdict is "not read". Within a readable reading, a thin dose set makes only its own predicate
  "not read".

The returned dict adds `predicate_read`, `subgroups` (memberships/dropped per required set), `random06_at_or_below`
and a per-arm `peak_unsupported` count; the old `read`, `verdicts`, `arms`, `medians`, `tencent_at_1_0` and `shares`
keys are unchanged.

The design's Method bullets (the length-matched reading), Controls "Length-matched reading", Reading rules and the
`length_matched` `rule` string now say exactly this. No value, bar or confidence moved.

Real-data check: on the published-registered input under the cap (10,863 rows from the 11,856-row index) the new rules
drop 0 memberships, `predicate_read` is true for all five, and all five verdicts are "held" — the fold changes no
published length-matched verdict on the registered data.

Tests (4, all fail on `337f1900`): `test_a_peak_unsupported_membership_is_not_a_161_4_failure`;
`test_an_empty_length_matched_subgroup_reads_not_read_not_failed`;
`test_a_thin_dose_set_makes_its_predicate_not_read_while_the_arm_is_read`;
`test_a_thin_tencent_subgroup_reads_not_read`.

## Item 2 — the runner's per-call re-read and unused handle

`part224/run224.py:861` (the Gate 2/ladder block): the `with answers_file.open("a", ...) as fh:` wrapper is removed
(`run201._append` opens the file itself), and both loops filter their decoded rows with
`output = [r for r in output if run161.row_key(r) not in done]`. `done` is still initialized from `_existing_whole`
under the folder lock and updated after every append, so the filtered set is identical to the old on-disk set without
240 full parses of the margin-rich file. The once-per-run reads that remain (`gate2_check`, R4's `recorded`) are
unchanged.

Test: `test_the_ladder_does_not_reread_the_answer_file_on_every_call` wraps `read_jsonl` and `_chunk_generate` and
asserts the answers-file read count at the start of each ladder call does not move. On `337f1900` it climbs by one per
call and the test fails.

## Item 3 — Gate R3's replicate counts and the launch index

`_replicate_problems` (`part224/run224.py:1150`) now opens with a registered-plan check: when
`planned["registered"]` is true and the generating launches did not all record `--dev-plan`, `replicate_rows` and
`replicate64_rows` must both equal `REPLICATE_ROWS` (200). A missing key and a 0 are both reported; a fixture's or a
development plan's smaller count is still accepted. An empty `loads` list stays strict (`bool(loads) and all(...)`).

`run_replicate_stage` and `run_replicate64_stage` (`run224.py:998`, `run224.py:1030`) take `launch_index=-1` and pass
it to `_decode_stage_call`; `run()` passes the real `launch_index` (`run224.py:944-949`). Both replicate files' rows
now carry the launch that wrote them.

Tests (2, both fail on `337f1900`): `test_gate_r3_requires_the_full_replicate_on_a_registered_plan` and
`test_the_replicate_rows_name_the_launch_that_wrote_them`.

## Item 4 — shape floor: company-agnostic labels, donor guard, printed support fields

`floor_labels` (`part224/score224.py:569`) now returns `{"hit:primary": ...}` for every cell (the first of the
cell's companies in sorted order) and adds `{"hit:secondary": ...}` only where a cell has two companies (exactly three
cells on the registered plan). Every one of the 513 cells therefore has a primary label, so the replicate's
transitions pool across companies rather than giving a company the draw misses a 0% flip rate.

`floor_donors` (`score224.py:587`) builds donors keyed by `(the target cell's companies, the label vector under
them)` and skips empty or whitespace-only answers. The companies are part of the key because `hit:primary` is
company-agnostic: a Google answer that shows `{hit:primary: True}` must not be substituted into an OpenAI cell, where
it would rescore as False and contradict the drawn vector. `shape_floor` uses that keyed lookup during rescoring.

`floor_summary` (`score224.py:702`) now returns, per scenario, `unmeasured_label_holds_per_draw` and a nested
`verdicts` map carrying each verdict's `sensitivity`, `inside_shape_floor` and `depends_on_unsupported_rows`.
`score()` prints both fields in the shape-floor section of `score.md` (`score224.py:1037-1047`).

Design Limits now states the real seed-224 draw: `replicate64_specs(run224.plan())` takes q5 (64 rows), q14 (64),
q19 (64) and the first 8 rows of q15 — 4 of the 24 maker phrasings, 102 neuron and 98 random rows, and none of the 18
reused neurons. Four company sets have no pair at all: OpenAI 12 cells, Huawei 6, Amazon 6 and (Google, Microsoft) 1,
together 25 of 513 cells and 600 of the 12,312 target rows. The (Google, Microsoft) two-label vector has no pair of
its own and uses the tool's per-label fallback; `score.md` prints that residue as `depends_on_unsupported_rows` and
`unmeasured_label_holds`. The floor's Method and Controls sections say the labels are keyed by role.

Tests (3, all fail on `337f1900`): `test_the_shape_floor_labels_are_keyed_by_role_not_by_company` (all 513 cells on
`hit:primary`, three dual cells adding `hit:secondary`); `test_empty_answers_never_become_shape_floor_donors`; and
`test_the_shape_floor_publishes_unsupported_and_unmeasured_counts` (both fields reach the summary and `score.md`).

## Nits

- **Kernel prelaunch candidate** (`run224.py:1260-1276`): `kernel_prelaunch` now refuses a candidate that is not
  `device: xpu`, not bf16, not `attn_implementation: eager`, or not at `run155._common().REVISION`, with one problem
  naming each. `_kernel_record` in the test file gained the revision and `attn_implementation` fields; the new test
  `test_the_kernel_prelaunch_requires_an_xpu_bf16_eager_candidate_at_the_pinned_revision` mutates each of the four and
  fails on `337f1900`. The design's Method and Controls prelaunch paragraphs and `steps.txt` say so.
- **`score_published` fallback** (`score224.py:107-114`): it now picks `PART160_ANSWERS` when that file exists and
  `rerun_path or REGISTERED_RERUN` otherwise, the same fallback `published_cap()` and `length_matched()` use, instead
  of jumping straight to `rerun_path`. Test `test_score_published_falls_back_to_the_same_file_as_the_cap_reading`
  monkeypatches `PART160_ANSWERS` to an existing file and asserts it is read; on `337f1900` it is not, and the test
  fails.
- **`predictions()` gates `differ` on the reading's own `read`** (`score224.py:812-816`): when
  `length["read"]` is false `differ` is empty, so no hypothetical held/failed subset verdict can disagree or withhold
  (`withheld = rule["length_confound"] and differ`). The existing headline test's synthetic `length` dicts gained
  `"read": True` (they were relying on the ungated path). New test
  `test_a_not_read_length_reading_cannot_withhold_on_a_subset_verdict` fails on `337f1900`, where the same dict with
  `read: False` lists `["161.3"]` and withholds.
- **Doc note** (`score224.py:164-171`): `scored_cells` now says the 19 added paired random rows are read by
  `score161.score_rows`' registered 161.2 paired-random exclusion sensitivity (its `paired_random_flagged` loop), not
  only by the replicate and floor.

## Verification

- Suite after the fold: **78 passed**, 0 failed, 0 skipped (16.7-17.7 s across the final runs).
- Pristine-base check: `/tmp/part224-base` holds `337f1900`'s `run224.py` and `score224.py` plus the new test file and
  real copies of part148/153/155/160/161/199/201/202/86, `tools/`, `results/` and `neuron_report.py`. There:
  **13 failed, 65 passed**. Every new test fails and every pre-existing test passes, so no new test is green by
  accident and no old test was weakened to fit the code.
- The symlink-only first attempt at that copy produced a false 13-passed result because imported modules resolve
  `__file__` and insert the original worktree on `sys.path`; the final check uses real copies and I verified
  `run224.__file__` and `score224.__file__` both point into `/tmp/part224-base`. This is filed as a papercut.
- Imported parts: 26 passed in 3.08 s.

## Design changes

`PART224-DESIGN.md`: the length-matched Method bullets, the shape-floor Method paragraph, Controls "Gate R3",
"Shape floor", "Length-matched reading" and "Batch-8 kernel prelaunch", Reading rules, Limits (the real 64-row draw
and its missing company sets) and a new 2026-12-04 Changes entry naming `part224/REVIEW-vesper-v1.md` and this
report. `part224/steps.txt`: the prelaunch candidate bar, the R3 full-replicate requirement and the length-reading
summary.

## Files touched

- `PART224-DESIGN.md`
- `part224/run224.py`
- `part224/score224.py`
- `part224/test_part224.py`
- `part224/steps.txt`
- `part224/REPORT-fold-v1.md` (this report)

## BLOCKERS

None. Nothing is committed; the caller reviews and commits the working-tree diff.
