# Part 224 fold round 3 — report

Folds DS review round 3 into the Part 224 draft on branch `part224` at `a4e62788`, plus the parent's control message
`r2-64block-composition` (seq 1). The changes are in the working tree; nothing is committed. No model was loaded, no
GPU and no network were used, and `part161/` is untouched. Every finding below was folded as proposed; none is
declined, and the parent's five rulings (M2, M3, M-1/M-2, M-3, "everything else as proposed") are implemented as
written.

## SUMMARY

- **Design M1** (161.5's unregistered 1.0-survival floor): the floor is registered. A Tencent 0.6 membership with
  fewer than 8 surviving rows at 1.0 is now *not read*: it counts in the arm not-read tally, is excluded from all
  predicate denominators, and 161.5's denominator uses the same `read` flag. The reverse gap is closed too — a
  membership with too few picking rows no longer decides 161.5 just because its 1.0 rows survive.
- **Design M2 / parent ruling** (published precedence): `score224._published_index` now builds the published side's
  ladder index in `score161.score_rows`' exact order (drop Part 161's reused-neuron rows, append Part 160's
  ladder-neuron rows, then `setdefault` Part 160's random rows). Part 161's own answer wins on the 72 shared keys. Two
  tests: a synthetic precedence case and a reproduction of `results/part161/score.json` from the index through
  `score_rows`.
- **Design M3 / parent ruling**: a withheld headline makes 224.2 read "not read" (`bar_met` is null, `verdict` is
  "not read"), not held or failed; the Predictions row's Reads column and Reading rules say so. No bar, value or
  confidence changes.
- **Design L1**: the push-shape paragraph now states the ninth block (384 + 64 + 64 + 1 = 513); the eighth block is
  described exactly (46 reused-neuron rows + the first 18 paired random rows).
- **Design L2**: the length range is "about four- to nine-fold" with Part 202's 9.4x/8.9x, Part 210's five- to
  seven-fold and Part 200's 4.2x; the 224.3 table prose admits Part 202's 66% (45-66%).
- **Design L3**: a chunk whose rows all ended at their first generated token runs no decode forward; it now passes on
  `generation_steps == 1` and every row's `finish` being "eos", with Part 201's wording, and the receipt records
  `finishes`. Controls registers it.
- **Design L4**: `scored_cells`' sentence now says the 19 paired rows are not read by a *Part 161 verdict* and names
  where they are read (the replicate draw and the shape floor).
- **Design L5 / Code M-1, M-2 / parent ruling**: `kernel_prelaunch` requires the CPU float32 reference (device cpu,
  float32 dtype) with exactly the registered eight prompts, and gates on batch 8 only; batches 1 and 2 are compared
  and printed under `other_batches`, not gating. `kind` is deliberately not the identifier (the tool writes
  `kernel-reference` for the card's record too).
- **Design L6**: the 64-vs-8 replicate stage prints and stores its own `shape_sensitive` flag beside the 8-vs-1 one.
- **Code M-3**: every rule round 2 added is pinned by a test that goes red under the reviewer's six sabotages; the
  suite was run against 17 mutants (six plus the round-2 gate rules and the round-3 fixes) and all 17 are CAUGHT.
- **Code M-4**: Gate R3 now reads the push evidence of both replicate stages (`_push_evidence`), and the 64-row block
  must account for its decoded rows (`len(scored) + len(companions) == rows`).
- **Code L-1**: `run()` writes `plan_sha256` and `dev_plan` into every launch entry; `run224.plan_launch_evidence`
  proves the registered plan for every generating launch, and `score224.record_gates` folds it into R2. A dev-plan or
  copied-plan run now fails R2.
- **Code L-2**: 161.4's denominator is every *read* random 0.6 membership; a peak-less membership stays in it.
- **Control message r2-64block-composition (acted)**: the 64-row replicate is redrawn from Part 161's published
  64-row blocks (one question per call, three whole blocks + 8 rows of a fourth), not from the cell-ordered replicate
  list. A test fails if any 64-row call mixes questions.
- **Tests: 65 passed, 0 failed, 0 skipped** in about 10.1 s
  (`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part224/test_part224.py -q -p no:cacheprovider`), was 48.
  **14 of the 65 fail on a pristine `a4e62788`** with the new test file (checked in `/tmp/before224`, built with
  `git archive a4e62788`). The imported parts' suites still pass: 26 passed in 3.2 s
  (`part161/test_part161.py`, `tools/test_margin_recorder.py`, `tools/test_shape_floor.py`).
- No bar, predicted value or confidence in the Predictions table changed. The table edits are prose: 224.2's Reads
  column (the M3 ruling), and 224.3's parenthetical lengthened to 45-66% (L2).

## Design review findings

### M1 — the length-matched 161.5 denominator's unregistered 1.0-survival floor — fixed

`score224._length_sets` now marks a membership `reads_1615` when it is a Tencent membership picked at 0.6, and
`read = read and surviving[1.0] >= LENGTH_MIN_ROWS` for it. `_length_verdicts` uses `read` in both places: the arm
not-read tally (`neuron_not_read`/`random_not_read`, hence the whole-reading rule) and 161.5's denominator
(`tencent_read`, which also keeps the explicit 1.0 check for the reader). A not-read membership is in neither
numerator nor denominator of any of the five predicates, as the registered rule already says for a thin picking dose.

This covers both directions the reviewer named. A Tencent 0.6 membership with 12 rows at 0.6 and 3 at 1.0 used to be
counted "read" in the tally and silently dropped from 161.5; now it is not read in both. The reverse — 5 rows at 0.6
and 24 at 1.0 — used to be "not read" yet could decide 161.5 on its 1.0 rows; it no longer can.

Design: Method's bullet list gains the Tencent 1.0 bullet and 161.4's peak-less sentence; Controls' "Length-matched
reading" and `length_matched`'s rule string say the same. Tests:
`test_the_length_matched_reading_needs_eight_rows_at_1_0_for_a_tencent_membership` (red on `a4e62788`: `KeyError:
'reads_1615'`, and the old `read` is True) and the mutant `_length_sets drops the Tencent 1.0 floor` (CAUGHT).

### M2 — the published index gave Part 160 precedence on 72 shared random keys — fixed

`score224._drop_capped` was added, `_length_index` now indexes and then drops the capped rows (the rerun's two
sources have disjoint keys, so order does not matter there), and the published side goes through the new
`_published_index(answers, part160, plan)`: exactly `score161.score_rows`' construction — drop the answers' ladder
rows for the reused neurons, extend with Part 160's ladder-neuron rows, and `setdefault` Part 160's ladder-random rows
so Part 161's own answer wins wherever both files hold the key. It returns the ladder rows only; the answer file's 48
Gate 2 rows are supplied by the caller when the index is put back through `score_rows`.

Tests: `test_the_published_length_index_gives_part_161s_answer_precedence` (synthetic: a shared key whose Part 161 row
is under the cap and names the company, whose Part 160 row is capped and does not; the membership keeps its row and
its hit; red on `a4e62788` with `AttributeError: _published_index`, and under the mutant `_published_index keeps Part
160 last`, CAUGHT) and `test_the_published_length_index_reproduces_the_published_score` (the parent's requested
reproduction: the index's rows, with the answer file's Gate 2 rows, put back through `score161.score_rows` must
reproduce `results/part161/score.json`'s reliable counts, five verdicts, 161.4's 41, 161.5's 38 and the 161.2 medians;
in a full checkout it also reproduces the 161.2 sensitivity). This sparse checkout has no `results/part160`, so both
tests use the documented Amendment 1 fallback; the synthetic test is what pins precedence here.

Design: Method's "The length-matched reading" and Controls' bullet name the host command, the three-step precedence
and the 72 rows (L22 N761 at 0.6, 0.8, 1.0).

### M3 — 224.2's `bar_met` was independent of `headline_withheld` — fixed

`score224.predictions` computes `matched` and `withheld` first and stores
`bar_met = None if withheld else matched`, plus `verdict = "not read" if withheld else "held"/"failed"`. `main` still
exits 3 on `withdrawn or headline_withheld`. The Predictions section prints `224.2 reads: not read` beside the bar,
and the table row's Reads column says it. Bar, predicted value, confidence and author are unchanged.

Tests: `test_the_length_rule_withholds_the_headline_when_the_readings_differ` now asserts `bar_met is None`,
`verdict == "not read"` in the withheld case, `bar_met is True`/`"held"` in the agreeing case, and
`bar_met is False`/`"failed"` when the main reading moves without a confound. Red on `a4e62788`
(`assert True is None`; the old JSON said `bar_met: true` while withheld). Mutant `224.2 bar_met independent of
headline_withheld` CAUGHT.

### L1 — the push-shape paragraph omitted the eighth block — fixed

The paragraph now says nine blocks hold 513 rows: six of Part 161's first 384, the seventh with published rows
384-385 and 62 reused-neuron rows, the eighth with 46 reused-neuron rows and the first 18 paired random rows, the
ninth with the last paired random row (384 + 64 + 64 + 1 = 513). The arithmetic was checked against `run224.plan()`,
not only against the reviewer's note: the eighth block really is 46 reused + 18 paired, not 64 reused.

### L2 — "five- to eight-fold" understated Part 202 — fixed

Method's length paragraph now reads 45-66% and cites Part 202's 63.2%/66.1% against 6.75%/7.46% (9.4x/8.9x), Part
210's five- to seven-fold, and Part 200's 4.2x. Limits reads "about four- to nine-fold" with the same citations. The
224.3 table parenthetical reads 45-66%. The round-1 historical bullet in "Changes before registration" is left as
the record of that ruling; the round-3 entry notes the correction.

### L3 — Gate R3's `forward_passes > 0` failed a legitimate zero-decode chunk — fixed

Both receipt builders (the ladder/Gate 2 `decode_call` receipt and `_stage_receipt`) now record
`finishes = sorted({finish})` per chunk, and `_push_evidence` passes a chunk with `generation_steps == 1` and
`finishes == ["eos"]` without a firing count: the first token is the prefill forward, where no push applies, which is
Part 201's `attempt_problems` case ("that is not a wrong push and must not be reported as one"). Anything else still
needs a non-empty firing map equal to `forward_passes`.

Test: `test_a_chunk_that_ended_at_its_first_token_needs_no_push_firing` (accepts `{}` and `{"11": 0}` with the
evidence; rejects `finishes ["cap"]`, `[]`, and a five-step chunk with no firings). Red on `a4e62788`. Mutant
`_push_evidence has no zero-decode exemption` CAUGHT. Design Controls registers the exemption.

### L4 — "the 19 paired random rows ... are read only by 161.2's sensitivity" was false — fixed

The statement lived in `score224.scored_cells`' docstring (the design has no copy of it). It now says the 19 rows are
not read by a Part 161 verdict, that Part 161's published denominator does not hold them, and that they are eligible in
the shape replicate's draw and the shape floor's targets. No behaviour change.

### L5 — the kernel prelaunch was stricter than its registered bar — fixed with M-1/M-2

See Code M-1 and M-2 below; the design's Method and Controls now state the batch-8-only bar and the CPU float32 /
eight-prompt reference requirement. `steps.txt`'s host comment says the same.

### L6 — the 64-vs-8 stage printed no shape-sensitivity flag — fixed

`score()` prints `shape-sensitive (64 vs 8, more than a tenth of the compared pairs differ)` and stores
`summary["replicate64"]["shape_sensitive"]` next to the pair count, differing count and hit flips. Reading rules and
Controls say both stages print it.

Test: `test_the_shape_replicate_prints_a_shape_sensitive_flag_for_both_stages` (two differing 64-vs-8 pairs → printed
True and stored True; `shape_floor` stubbed out because the test reads the replicate print only). Red on `a4e62788`
(the old code prints no such line and stores no such key).

## Code review findings

### M-1 — the prelaunch accepted a non-CPU-float32 "reference" and never checked eight prompts — fixed

`kernel_prelaunch` now requires `kind == "kernel-reference"`, `device == "cpu"` and a float32 `dtype` (from `dtype` or
`dtype_requested`), `questions == tools.kernel_reference.QUESTIONS` (the registered eight), and a batch-8 run of
exactly eight rows in each record. The reviewer's suggested `candidate.kind == "kernel-candidate"` is deliberately not
used: `tools/kernel_reference.build_record` writes `kind: "kernel-reference"` for every record made without a
`--reference` argument, and the card's Part 183 record is one of those (design line 53). Device and dtype are what
separate the pair, and the docstring says so.

Test: `test_the_kernel_prelaunch_requires_the_cpu_float32_reference_and_eight_prompts` — a card-shaped record used as
the reference fails with "not the CPU float32 record"; a two-prompt pair fails with "registered eight prompts"; the
real shape of the pair (both `kernel-reference`, reference CPU float32, card xpu bf16) passes. Red on `a4e62788`
(the old step accepts the card as its own reference). Mutant `kernel prelaunch does not require the CPU float32
reference` CAUGHT.

### M-2 — the prelaunch stopped a pair that met the registered bar, because batch 1 also gated — fixed

`kernel_prelaunch` builds a one-batch view of each record and calls `part_check.kernel_check` on batch 8 only;
`compared` is `["8"]`. Every other shared batch is compared separately into `other_batches` (pass/fail and problems)
and printed, not gating. The design's Prior art's "batch 1 is a distinct regime" now matches the code.

Test: `test_the_kernel_prelaunch_gates_on_batch_8_only` — a pair that agrees at batch 8 and diverges at batches 1 and
2 passes, `compared == ["8"]`, and both other batches are recorded failed. Red on `a4e62788` (`assert False is True`:
the old step fails it). Mutant `kernel prelaunch compares every shared batch` CAUGHT. `steps.txt` and the design's
Method/Controls describe the same bar.

### M-3 — the round-2 headline rules were not pinned by tests — fixed

Six new tests, one per sabotage the reviewer listed, plus two for the replicate-receipt mutants, drive the real
functions with boundary inputs:

| Reviewer's sabotage | Test that now goes red | Result |
|---|---|---|
| 161.5 fixed 4 instead of a sixth of surviving rows | `test_the_length_matched_tencent_bar_is_a_sixth_of_surviving_rows` (4 of 12 fails, 2 of 12 passes) | CAUGHT |
| `LENGTH_MIN_ROWS` 8 -> 1 | `test_the_length_matched_read_floor_is_eight_surviving_rows` (7 not read, 8 read) | CAUGHT |
| 161.2/161.3 peak from hit counts, not rates | `test_the_length_matched_peak_reads_hit_rates_not_counts` (6/24 at 0.6 vs 4/8 at 1.0; peak is 1.0) | CAUGHT |
| 161.4 counts a peak-less read membership in the denominator | `test_the_length_matched_161_4_keeps_a_peak_less_membership_in_the_denominator` (1 of 3 -> failed) | CAUGHT |
| whole length reading never "not read" | `test_the_length_matched_whole_reading_is_not_read_when_a_third_of_an_arm_is_thin` and `test_a_65_percent_cap_makes_the_length_matched_reading_not_read` | CAUGHT |
| `LENGTH_READ_SHARE` 1/3 -> 1.0 | both tests above (15/47 read, 17/47 not read) | CAUGHT |
| `_replicate_problems` one-row row count dropped | `test_gate_r3_checks_the_replicate_stages_push_evidence_and_accounting` | CAUGHT |
| `_replicate_problems` block companion check dropped | same test and `test_the_replicate64_receipt_must_account_for_its_decoded_rows` | CAUGHT |

The 161.4 case is the L-2 fix seen from the test side: the round-2 code excluded a peak-less read membership from
`random06`, so the mutant that *counts* it was green; the code now counts it and the test goes red if the filter
returns. The two whole-reading tests use a hand-built tally at the 1/3 boundary and the reviewer's 65%-cap draw
(16/37 neuron and 20/47 random not read at seed 31), which is the second failure mode the round-2 fold named.
`_replicate_problems` also gained the ladder branch's accounting check (`len(scored) + len(companions) ==
rows`) for the 64-row block, tested by a monkeypatched plan whose block does not sum (the plan's own blocks always do,
so this is the only way to isolate the line).

The full mutant harness is in the worker folder (`mutate_fold3.py`, output `mutants.txt`): 17 mutants, 17 CAUGHT, 0
survivors.

### M-4 — Gate R3 never checked the replicate stages' push evidence — fixed

`_replicate_problems` now calls `_push_evidence` on every one-row receipt and every 64-row block receipt, beside the
existing shape checks. An honest run's receipts pass it (the reviewer measured `{'0': 6}` firings against 6 forward
passes; the tiny-model run agrees). Controls' R3 bullet says the replicate stages carry the same push evidence.

Test: `test_gate_r3_checks_the_replicate_stages_push_evidence_and_accounting` — a real `run()` with
`replicate_rows=4`, then zeroing one stage's firings and forward passes turns R3 red for each stage separately, a
one-row receipt claiming 8 decoded rows is red, and a block with one companion removed is red. Mutants for both
push-evidence branches are CAUGHT.

### L-1 — the scorer's Gate R2 never read the plan the run used — fixed

`run()` writes `plan_sha256 = sha256(plan_path)` and `dev_plan` into every launch entry (including a refused one).
The new `run224.plan_launch_evidence(record)` requires, for every launch whose status is not "refused", the
registered plan's SHA-256 and `dev_plan` false; an entry without the fields fails closed, and a record with no
generating launch fails. `score224.record_gates` folds it into R2 when `r2` is not supplied by a fixture, and `score()`
prints the evidence and its problems.

Tests: `test_the_launch_record_carries_the_plan_it_ran` (a real dev-plan run records the flag and the fixture plan's
hash; the evidence passes only after the entry is rewritten to the registered hash and no flag; missing hash fails) and
`test_r2_reads_the_plan_the_launch_recorded` (with `gate_r2`/`plan_matches_published` stubbed to pass, a dev-plan
record gives R2 false and a registered record gives R2 true). Both red on `a4e62788` (`KeyError: 'dev_plan'`,
`assert True is False`). Mutant `launch entry does not record the plan it ran` CAUGHT. Design Controls R2 and
`steps.txt` say it.

### L-2 — 161.4's denominator dropped read memberships with no peak — fixed

`random06` is now every read random 0.6 membership; the numerator keeps
`peak_dose is not None and peak_dose <= 0.6 + 1e-9`, so a peak-less membership is a denominator-only non-pass, as
`score161`'s own predicate counts it. The 50%-cap published simulation and the published reproduction still give the
same verdicts.

Test: `test_the_length_matched_161_4_keeps_a_peak_less_membership_in_the_denominator` (one membership peaks at 0.6,
two have no peak; 1 of 3 is failed, not held). Red on `a4e62788` (`assert 'held' == 'failed'`). Mutant CAUGHT.

## Parent control message r2-64block-composition (seq 1) — acted

The message (found by Part 225's review F2) is right for Part 224 as well: `run161.run` loops over the 24 maker
phrasings and batches 64 of one question's plan rows, so every Part 161 published call held one prompt and nothing was
padded. The round-2 `replicate64_specs` re-idded the cell-ordered one-row replicate draw, and `replicate_blocks` cut
that list into 64-row calls, so a call mixed up to eight questions and `run201.generate_rows` left-padded it — Part
201 measured that composite at 147/384 rows against 86/192 for one-row vs 8-row.

`replicate64_specs` now draws from Part 161's published blocks: per question, the rerun's first 386 rows are Part 161's
published rows in order, so its six full 64-row blocks are the published blocks; `random.Random(224)` orders the 24 x 6
blocks and the draw takes three whole blocks and the first 8 rows of a fourth (200 = 3x64 + 8). Every call
`replicate_blocks` builds is one question and one prompt; the last call's 56 companions duplicate its own question's
rows, so no call mixes prompts or is left-padded. The one-row stage and 224.4 are unchanged (they read the separate
cell draw). The 4 chosen blocks are questions 5, 14, 19 and 15 on the registered plan; all twelve (arm, dose) cells
appear among the 200 rows. The design's Method, Controls, Limits, Size and round-3 log entry are updated; Limits now
records what remains different (the tail is a padded same-question call, not the published 2-row tail, and the draw
covers four of the 144 published blocks).

Test: `test_the_replicate64_blocks_are_part_161s_published_64_row_blocks` — each call holds one `question_index` and
one `question` string, its scored rows are consecutive plan rows inside Part 161's 386, and the seeded draw is stable.
Red on `a4e62788` (`assert {0, 2, 3, 4, 5, 6, ...} == {22}`: the round-2 blocks mix eight questions under left
padding). The mutant harness does not mutate this draw because the round-2 code path itself is the evidence.

## Files touched

- `PART224-DESIGN.md` — Method (length reading, kernel prelaunch, second replicate decode), Controls (R2, R3, shape
  replicate, length reading, kernel prelaunch), Predictions (224.2 Reads, 224.3 prose), Reading rules, Limits,
  Changes before registration (round-3 entry).
- `part224/score224.py` — `_drop_capped`, `_published_index`, `_length_index`, `_length_sets`, `_length_verdicts`,
  `length_matched`, `record_gates`, `predictions`, `score` (R2 evidence print, 64-vs-8 flag), `scored_cells` docstring.
- `part224/run224.py` — `plan_launch_evidence` and the launch-entry fields, `finishes` in both receipt builders,
  `_push_evidence`, `_replicate_problems`, `replicate64_specs`, docstrings.
- `part224/test_part224.py` — 18 new test functions (one replaces `test_the_replicate_blocks_are_64_rows_and_cover_
  the_same_200_rows`) and 2 existing tests updated; 65 total, was 48.
- `part224/steps.txt` — host kernel-prelaunch and scoring comments.
- `part224/REPORT-fold-r3.md` — this report.

`part161/`, `results/` and `tools/` are untouched (`git status --short` lists only the five files above and the
untracked brief).

## Tests and evidence

- Current tree: **65 passed, 0 failed, 0 skipped in 10.05 s**
  (`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part224/test_part224.py -q -p no:cacheprovider`).
- `a4e62788` + the new test file (`/tmp/before224`, `git archive a4e62788`): **14 failed, 51 passed in 11.43 s**,
  and each failure is the fix's own behaviour, not an import error where a call path exists. The 14:
  `test_gate_r3_checks_the_replicate_stages_push_evidence_and_accounting`,
  `test_the_replicate64_receipt_must_account_for_its_decoded_rows`,
  `test_the_replicate64_blocks_are_part_161s_published_64_row_blocks`,
  `test_the_kernel_prelaunch_requires_the_cpu_float32_reference_and_eight_prompts`,
  `test_the_kernel_prelaunch_gates_on_batch_8_only`, `test_the_launch_record_carries_the_plan_it_ran`,
  `test_r2_reads_the_plan_the_launch_recorded`, `test_a_chunk_that_ended_at_its_first_token_needs_no_push_firing`,
  `test_the_shape_replicate_prints_a_shape_sensitive_flag_for_both_stages`,
  `test_the_length_rule_withholds_the_headline_when_the_readings_differ`,
  `test_the_length_matched_reading_needs_eight_rows_at_1_0_for_a_tencent_membership`,
  `test_the_length_matched_161_4_keeps_a_peak_less_membership_in_the_denominator`,
  `test_the_published_length_index_gives_part_161s_answer_precedence`,
  `test_the_published_length_index_reproduces_the_published_score`.
- Mutants (`mutate_fold3.py`, `mutants.txt` in the worker folder): **17 CAUGHT, 0 GREEN, 0 anchor failures**.
- Imported suites: 26 passed in 3.2 s (`part161/test_part161.py`, `tools/test_margin_recorder.py`,
  `tools/test_shape_floor.py`).
- No model, no GPU, no network, no real weights; tiny random models only, as the brief requires.

## BLOCKERS

none.

## Self-assessment

- **M1's side effect.** Making the Tencent 1.0 floor part of the general `read` flag removes such a membership from
  161.1's share and the 161.2/161.3 medians too, not only from 161.5. That is the conservative direction (more
  not-read → the whole reading is more likely "not read", never a spurious verdict), and no registered-data verdict
  moves: the 50%-cap simulation and the published reproduction still pass. The design says the membership is "not
  read" without enumerating each predicate.
- **M2 on this checkout.** `results/part160` is absent here, so both M2 tests run through the Amendment 1 fallback
  (`rerun.jsonl`), where the two published files have no overlapping keys. The precedence test is synthetic by
  necessity; the reproduction test proves the index feeds `score_rows` to the published numbers, but only the host's
  full checkout exercises the real 72-key overlap. The reproduction test asserts the 161.2 sensitivity only when Part
  160 is present (as the round-2 test already does).
- **The replicate64 redraw** trades the all-question cell draw for exact published-block composition. The floor now
  samples 4 of the 144 published blocks; its `unsupported rows` count and per-scenario shares will differ from round
  2's, and I could not run the floor on a real 64-row decode (no model). The floor changes no registered verdict, and
  Limits records the sampling and the padded tail.
- **Kernel prelaunch.** The real card record has `kind: "kernel-reference"`, so I identify the reference by
  device/dtype/questions; if the operator ever regenerates a CPU float32 record with a different `kind`, the step
  fails closed with the message, which seems right. The eight-prompt check is duplicated for both records' batch-8
  rows; `kernel_check` still compares `prompt_sha256` itself.
- **Small fixtures.** `replicate64_specs` falls back to a short block when the plan has no full 64-row published
  block (the tiny test plan has 12 published rows); the registered plan always uses the six full blocks.
- I did not try to reopen any finding the parent ruled fixed, and I left the round-1/round-2 "Changes before
  registration" entries as the historical record except where the round-3 entry explicitly supersedes them.
