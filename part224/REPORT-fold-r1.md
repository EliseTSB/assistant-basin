# Part 224 fold round 1 — report

Folds DS review round 1 (design review `cheap-part224-design-ds-r1-ds-r1.md`, H1, H2, M1-M5, L1-L10; code review
`cheap-part224-code-ds-r1-ds-r1.md`, F1-F9) into the Part 224 draft on branch `part224` at `13defc24`. The changes are
in the working tree; nothing is committed. No model was loaded, no GPU and no network were used, and `part161/` is
untouched.

## SUMMARY

- Every finding is folded. Nothing is declined. One check is adapted rather than copied literally (F9's suggested
  `not (set(row_ids) & set(companions))`): this runner's companions are marked duplicates of scored rows and keep
  their target's `row_id`, so the disjointness test could never pass; the receipt is instead checked against the
  plan's own companion list, which is stronger than disjointness. Written up under F9.
- `score224.py` gains the registered length-matched reading and its cap-doubling rule (H1), the shape floor over the
  hit labels (H2), both published cap references — 987/11,856 from the rows Part 161's published scoring read and
  993/11,856 from Amendment 1's rerun (M2), the reused/new reliable split, per-arm row counts, the 161.2 sensitivity
  and the published gate values (M4/F3), a unit bootstrap beside 224.5's bar (M5), and 224.3/224.4's denominator and
  pair-count fixes (L8, L2/F7).
- `run224.py` writes `paired_neuron_companies_by_picking_dose` (F1), checks every Gate 2 plain row (M3/F4), excludes
  refused launches and adds the device to R1 (L1/F5), refuses a non-registered snapshot (F6), and verifies the
  companion accounting and Gate 2 row ids (L3/F9).
- `PART224-DESIGN.md` is corrected throughout (H1/H2 registrations, M1-M5, L3-L10) and gets a "Changes before
  registration" entry for this round. `part224/steps.txt` passes `--part160-answers`.
- Tests: **35 passed, 0 failed, 0 skipped, 8.16 s** (was 21). 14 tests are new; 13 of them fail on a pristine
  `13defc24` copy with the new test file, and the 14th pins a `run()` branch that was already correct (F8b).
  `part161/test_part161.py`, `tools/test_margin_recorder.py` and `tools/test_shape_floor.py`: 26 passed, 3.07 s.

## Design review findings

### H1 — length confound — fixed

The five-verdict headline was read over answers whose length distribution the design itself predicts will move 5-8x,
with no registered length reading. Added:

- `score224.length_matched`: `part161.score161.score_rows` on the ladder rows with `token_count < 80`, for the
  published input and for the rerun, printed verdict by verdict beside the main reading. A cap-dropped row contributes
  no hit in either input, so the comparison is like for like. `score161.verdict` is swapped for the subset call only
  (`_verdicts_ungated`), because a cap-truncated subset cannot pass Gate 1; the predicates and every count stay
  `score161`'s own.
- `score224.cap_rule`: the rerun's 224.3 cap share (the `scored` cells, the same quantity 224.3 reads) above twice
  the published share sets `length_confound` and the attribution string "joint kernel + shape + length"; 224.2's
  `headline_withheld` is set when, under that rule, the main and length-matched rerun readings disagree on any of
  161.1-161.5, and the differing verdicts are named. `headline_withheld` also makes `score224.py` exit 3, consistent
  with `steps.txt`'s "exit 3 withdraws the headline reading".
- Design: Method's "The length-matched reading", Controls' "Length-matched reading", the Reading rules paragraph,
  and answer length in the Limits joint-attribution sentence.
- Test: `test_the_length_rule_withholds_the_headline_when_the_readings_differ` and
  `test_the_length_matched_reading_scores_only_rows_under_the_cap`.
- Fails before: on `13defc24`, `cap_rule` and `_under_cap` do not exist (`AttributeError`).

### H2 — shape floor — fixed

The design declined a floor on a misreading of the tool. It now registers one, as Parts 202 and 210 do:

- `score224.read_companies` builds, from the plan, every company `score161` can read each ladder row under: the
  unit's picking-dose companies at all six doses, the paired-neuron company on a neuron's paired random rows, and the
  161.5 Tencent read. There are 513 cells, one per ladder row's (unit, arm, dose), and every paired-only row resolves
  to its neuron's company.
- `score224.floor_labels` labels a row with Part 153's hit rule under those companies;
  `score224.shape_floor` builds the replicate's (chunked `labels_a`, one-row `labels_b`) pairs, targets every ladder
  row, and calls `tools.shape_floor.simulate(draws=1000, seed=0)`. Each redraw is rescored by `score161.score_rows`
  on all the rerun's rows, a moved row taking a donor answer with exactly the drawn hit vector; a vector no row shows
  keeps its own text and is counted (`no_donor_substitutions`). The five verdicts and `gate:<name>` are printed per
  scenario, and a share below 0.95 is marked inside the shape floor.
- Design: Method's "The shape floor", Controls' "Shape floor", the Reading rules and Limits. The misdescribing
  sentence ("the replicate's 200 rows cannot resample every unit's 24 answers") is replaced with the tool's actual
  mechanism, and `part224/REPORT-draft.md` carries a one-line note that the design and this report supersede it.
- Test: `test_the_shape_floor_redraws_the_hit_labels_and_moves_a_verdict` builds replicate pairs that flip every
  Tencent miss at dose 1.0 to a hit; on the real published rows 161.5's observed "held" moves to sensitivity 0.0
  while 161.1 and Gate 1 stay at 1.0. That can only happen through real donor substitution.
- Fails before: `score224.read_companies` / `shape_floor` do not exist on `13defc24` (`AttributeError`).

### M1 — peak-dose grid — fixed (design text)

`score161.peak_dose` averages all tied top doses, so peaks are not on 0.2 steps: 7 of the 84 published memberships
are off-grid (0.5, four at 0.7, 0.9, 1.1). The Size bullets for 161.2 and 161.3 now describe the tie average and the
directional boundary (161.3 fails if the 1.0 random median falls by 0.1 — the 6-member set's median is a two-value
average — or the 0.6 median rises; a rise of the 1.0 median passes). "Smallest effect" now says half-step, not
one step. No code change: `peak_dose` is in the frozen, hashed `part161/score161.py`.

### M2 — published cap reference — fixed

`score224.published_cap` now reports both references and names which one the main reading stands on:
`answers.jsonl` + `results/part160/answers.jsonl`'s ladder-neuron rows = 987/11,856 (0.083249, neuron mean 56.61);
`answers.jsonl` + `rerun.jsonl` = 993/11,856 (0.083755, neuron mean 56.65). Where Part 160's file is absent (this
sparse worktree) the Amendment 1 figure is reported and labelled. The design's Prior-art bullet states both, and the
224.3 table row names both (`scored.share` and the bar unchanged).
- Test: `test_published_cap_reports_part_160s_rows_and_amendment_1s` (fixtures, plus the real 987/993 and 56.61/56.65
  assertions when `results/part160/answers.jsonl` exists).
- Fails before: `published_cap()` takes no `part160_path` on `13defc24` (`TypeError`).

### M3 — Gate R4 plain rows — fixed

`reset_check`'s zero-push half no longer filters by the repeated call's `question_index`: it reads every recorded
`stage == "gate2"`, `arm == "plain"` row. The repeat half stays on the first call, which is the one decoded twice.
- Test: `test_the_reset_check_reads_every_gate2_plain_row` (q0 clean, q1-q23 carrying a push; old code returned
  `passed True, zero_push True`).
- Fails before: `assert True is False` at the zero-push assertion.

### M4 — scorer outputs — fixed

The scorer now prints, and returns in `summary`: per-arm and `all`/`scored` row counts; the 18 reused neurons'
reliable count beside the 17 new neurons' (published 15/20 vs 10/17); the rerun's and the published 161.2 sensitivity
with its excluded ids; and every Part 161 gate value beside the published one (including Gate 2's 19/24 and 0
no-push). `score_published` feeds the published split.
- Test: `test_the_scorer_prints_the_reused_split_and_the_161_2_sensitivity` (asserts the printed lines and
  `summary["reliable_split"]`).
- Fails before: the reused-split line is absent from the printed text.

### M5 — 224.5 tolerance and interval — fixed

The 4-membership tolerance is kept and now justified from Amendment 1's zero crossings (per-membership hits moved
-4 to +2 at another batch shape, no membership crossed 12/24, reliability stayed 25 of 37). `score224.reliable_bootstrap`
resamples the member units (a unit picked at both doses carries both memberships) and reports a percentile interval
for each reliable-count difference beside the bar; 224.5 does not read it.
- Test: `test_the_reliable_bootstrap_brackets_the_count_and_is_seeded`.
- Fails before: `reliable_bootstrap` does not exist (`AttributeError`).

### L1 — refused launch poisons R1 — fixed

`record_gates` excludes `status: "refused"` entries from R1's launch check (they generated nothing and carry the
non-eager kernel that caused the refusal), while still requiring the last launch to be `done`.
- Test: `test_gate_r1_ignores_a_refused_launch_and_refuses_two_devices` (refused + eager launch passes; a refusal-only
  record fails).
- Fails before: `assert False is True` on the refused + eager record.

### L2 / F7 — 224.4 on a short replicate — fixed

`bar_met` now requires `len(pairs) == REPLICATE_ROWS` as well as 40-110 differing, and the shape-sensitive flag uses
`differing > 0.1 * len(pairs)` rather than a bare 20.
- Test: `test_224_4_needs_the_full_200_row_replicate` (41/41 differing is not the bar; 41/200 is).
- Fails before: `predictions()` has no `published_cap_row`/full-replicate logic (`TypeError`).

### L3 / F5 / F9 — gate descriptions vs checks — fixed

- R1 now includes the load device and the model snapshot in its identity/refusal (F5, F6).
- R3 now checks each ladder chunk's scored ids against the plan, its companion ids against the plan's own list, and
  `len(scored) + len(companions) == rows`; the Gate 2 chunk's `row_ids` are compared with the plan's, not only its
  count (F9).
- The design's wording is narrowed to what the record holds ("the load record's per-chunk inputs", "not the input
  tensors themselves").
- Test: `test_gate_r3_checks_companion_accounting_and_gate2_row_ids` (dropped companions and swapped Gate 2 ids both
  go red on the new code, green on `13defc24`).
- Fails before: `assert True is False` at the dropped-companion assertion.

### L4 — rate citations — fixed (design text)

0.89 answers/s is Part 200's measured rate (3,416/3,836.6 s = 0.8904); Part 202's design only projected its 6,716 at
that rate. The Part 199 0.73 answers/s and 880 calls/152 minutes/10.4 s a call are quoted from `PART200-DESIGN.md`,
which is where they come from; Part 199's own records hold no rate. The design now says so in Method, Size and
Optimization.

### L5 — the 480/1,536 parenthetical — fixed (design text)

The audit's 1,536 = 408 (17 new neurons x 24) + 1,128 (47 random directions x 24) and excludes the 18 reused
neurons' 480 picking-dose answers (20 memberships x 24); the sentence now reads that way.

### L6 — kernel-check sentence — fixed (design text)

The cited record has `reference: null`, `kind: "kernel-reference"` and batch sizes 1, 2 and 8; its `argmax_agrees` is
its own "every token was the raw argmax of its logits" self-check, false on prompts 4 and 6, not a reference
agreement flag. The design now says the record is a candidate checked against the CPU float32 reference (batches 1
and 2; near-tie divergences), and that batch 8 is a hand check. Verified against the record and
`results/kernel-reference/qwen-qwen3.5-4b-cpu-float32.json` (batch sizes [1, 2]).

### L7 — block and row order — fixed (design text)

The rerun has 9 blocks per question (8x64 + 1), not Part 161's 7 (6x64 + 2): published rows 384-385 now sit at the
head of a 64-row block with 62 reused-neuron rows. Method now says the first six published blocks are unchanged and
the old tail's companions change.

### L8 — 224.3 denominator — fixed

`cap_counts(rows, planned)` now also computes `scored`, restricted to the cells of Part 161's published denominator
(its 386 plan rows plus the 18 reused neurons' 108 cells); the 19 added paired random rows (456 answers) are excluded
from 224.3 and `all.share` is printed beside it. The Predictions table's Reads column names `scored.share`; its bar,
predicted value and confidence are unchanged.
- Test: `test_224_3_reads_the_published_cells_not_the_added_paired_rows`.
- Fails before: `scored_cells` does not exist (`AttributeError`).

### L9 — data with no reader — fixed (design text)

Method now states that only `push_sha256`/`push_max_abs_diff` (R4), `nonfinite` (printed count) and the receipt's
`hook_firings`/`forward_passes` are read, and that the margin recorder's other fields are for the record only; the
replicate's hit-flip count is stated to have no frozen bar.

### L10 — Gate 3 subsumed — fixed (design text)

Controls now say Gate 3 cannot fail once Gate R2's plan re-derivation passes, that it is kept as Part 161's
registered gate and is not an independent check.

## Code review findings

### F1 — paired rows lose their company — fixed

`_row_from_decode` copies `paired_neuron_companies_by_picking_dose` from the plan spec. This unblocks
`score224._company` for the 33 of 36 paired rows whose own company map is empty (all 19 added rows plus 14 published
ones).
- Test: `test_a_paired_random_row_carries_its_neurons_company` asserts the written row's map is `{"0.6": "Tencent"}`
  and `_company` returns Tencent.
- Fails before: `KeyError: 'paired_neuron_companies_by_picking_dose'`.

### F2 — sparse-checkout test — fixed

`test_gate_r2_hashes_the_files_that_exist_and_refuses_a_changed_one` no longer asserts that `results/part112` is
missing or that R2 fails. It asserts every present file matches and `passed is (no file missing)`, so it is green in
this sparse tree and on a full checkout.
- Fails-before evidence (this one cannot fail in the sparse tree): I built a full root at `/tmp/fullroot` from the
  HEAD blobs of the four absent files plus copies of the other 14; `run224.gate_r2('/tmp/fullroot')` returns
  `passed True`, `results/part112/medians.json`'s sha256 is not None, and there are 0 mismatches. The draft's two
  assertions (`sha256 is None`, `passed is False`) contradict that root, which is exactly F2.

### F8 — missing runner-path tests — fixed

- `test_the_reset_check_reads_every_gate2_plain_row` exercises `reset_check`'s zero-push branch directly (the draft's
  `test_gate_r4_failure...` monkeypatched `reset_check` away).
- `test_a_registered_plan_with_the_wrong_counts_is_refused` runs `run()` with `REGISTERED_PLAN` pointed at the fixture
  plan and asserts exit 3 on the 42-answer count, exercising the `planned["registered"]` branch the draft never ran.
  This one passes on `13defc24` too: the branch was already right, the coverage was missing.

### F9 — R3 companion accounting — fixed, with one adaptation

R3 now checks `len(scored) + len(companions) == rows`, the scored ids against the plan, and the companion ids against
the plan's own list; Gate 2's `row_ids` are compared with the plan's.

**Adaptation:** the review's suggested `not (set(row_ids) & set(companions))` cannot hold here. `run224.plan` builds a
companion as a copy of a scored row with `companion_of` set and keeps the copied `row_id`, so for the one-row tail the
receipt's `companions` is seven repetitions of the scored row's id — by construction `companions ⊆ row_ids`. The
disjointness test would fail on every valid run. Comparing the receipt's companion list with the plan's own list is
strictly stronger for the failure the review names (a chunk that silently treated a companion as scored would not
match the plan's companion list, and its scored ids would not match either). Written up here so a later reader knows
the difference is deliberate.

## Numbers used (re-derived, not quoted)

- Published cap references: `answers` + `part160` ladder-neuron = 987/11,856 = 0.083249, neuron mean 56.606;
  `answers` + `rerun` = 993/11,856 = 0.083755, neuron mean 56.652; random mean 57.228 in both. (Computed with
  `score224.published_cap(part160_path=/tmp/fullroot/results/part160/answers.jsonl)`.)
- Peak doses: 7 of 84 published memberships off the 0.2 grid (0.6 neuron L23N4892 0.9, L23N5580 0.5; 0.6 random
  L24N1847, L24N6082, L25N3507, L25N446 at 0.7; 1.0 neuron L24N5904 1.1).
- Kernel record: `reference null`, `kind kernel-reference`, `batch_sizes [1, 2, 8]`; CPU reference `batch_sizes
  [1, 2]`.
- The reused/new split on the published stand-in: reused 15/20, new 10/17 (sums to 25/37).

## Tests and commands

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part224/test_part224.py -q -p no:cacheprovider
    -> 35 passed in 8.16s

/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest -q part161/test_part161.py tools/test_margin_recorder.py \
    tools/test_shape_floor.py -p no:cacheprovider
    -> 26 passed in 3.07s
```

Fails-before: `/tmp/before224` is a copy of the worktree with `part224/run224.py`, `part224/score224.py`,
`part224/test_part224.py`, `PART224-DESIGN.md` and `part224/steps.txt` restored from `git show 13defc24:...`, then the
new test file copied in. Running the suite there gives **13 failed, 22 passed**: every new test except the F8b
registered-plan coverage test fails, for the reasons quoted in each section above. `/tmp/before224` is scratch and is
discarded with the session.

Other checks run: `score224.py`'s CLI end to end on the published rows plus a 20-row synthetic replicate and the real
`picked.json`/`answers.jsonl` from `/tmp/fullroot`, exit 0 with the floor and length sections printed;
`run224.check_record` on the tiny end-to-end record (in the suite); `py_compile` on all three modules.

## Files touched (working tree, uncommitted)

- `PART224-DESIGN.md` — H1/H2/M1-M5/L3-L10 corrections and a "Changes before registration" entry.
- `part224/run224.py` — F1, F4/M3, F5/L3, F6, F9/L1.
- `part224/score224.py` — H1, H2, M2, M4/F3, M5, L2/F7, L8; `main` gains `--part160-answers`, `--floor-draws`,
  `--floor-seed`, and exits 3 when 224.2's headline is withheld.
- `part224/test_part224.py` — 14 new tests and the F2 rewrite (21 -> 35 tests).
- `part224/steps.txt` — the score line passes `--part160-answers` and the comment names the new readings.
- `part224/REPORT-draft.md` — one note at the top pointing to the design and this report.
- `part224/REPORT-fold-r1.md` — this file.

## BLOCKERS

None. Two facts a reader should know:

1. This worktree is sparse (`results/part161` only), so `run224.gate_r2()` cannot pass here and the suite's gate-R2
   test branches on file presence. The full-checkout behaviour was verified from the HEAD blobs (`/tmp/fullroot`):
   all 18 files present and matching, R2 `passed True`. On the host the scorer will run with `results/part160`
   present and will report the 987 reference; here it reports the 993 Amendment 1 reference and says so.
2. The shape floor and the length-matched reading are new code paths exercised on real published files and on
   synthetic replicate pairs (draws=4 in tests); neither has seen a real eager run's rows, which do not exist yet.
