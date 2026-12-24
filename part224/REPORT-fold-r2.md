# Part 224 fold round 2 — report

Folds DS review round 2 (design review `cheap-part224-design-ds-r2-ds-r2.md`, H1-H3, M1-M3, L1-L4; code review
`cheap-part224-code-ds-r2-ds-r2.md`, F-1 to F-8) into the Part 224 draft on branch `part224` at `2ce8992e`. The changes
are in the working tree; nothing is committed. No model was loaded, no GPU and no network were used, and `part161/`
is untouched.

## SUMMARY

- Every finding is folded; nothing is declined. H1 is reimplemented as the parent ruled (a proportional reliability
  bar, an 8-surviving-row read floor, 161.4/161.5 on hit rates, and a whole-reading "not read" rule), with the
  reviewer's 50%-cap simulation as a test that fails on `2ce8992e` with 161.1 failed and passes now with all five
  held. H2 adds a second replicate decode of the same 200 rows in blocks of 64 and moves the shape floor to the
  64-vs-8 pairs; 224.4 still reads the 8-vs-1 count, unchanged. H3 restores Part 161's stop set (the union of
  `common86.eos_ids` and `run201._eos`, recorded in the load record) and its three-attempt non-finite retry. M1 adds
  a batch-8 kernel prelaunch against the CPU float32 reference, with its bar in Controls. M2/F-5 register the plan by
  content, hash the plan the run reads, and refuse a non-registered plan unless `--dev-plan`. M3 leaves 224.5 a point
  prediction and corrects the sentence that sourced its tolerance. L1-L4 and F-1, F-3, F-4, F-6, F-7, F-8 are folded
  in code and/or design; F-2 is a test-only fix, shown red by a mutant that deletes the companion check.
- Tests: **48 passed, 0 failed, 0 skipped** (`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest
  part224/test_part224.py -q -p no:cacheprovider`; 8.8-9.5 s across runs), was 35. 20 of the 48 fail on a pristine
  `2ce8992e` copy with the new test file (checked in `/tmp/before224`, built with `git archive 2ce8992e` over the
  imported parts and `results/part161`). The imported parts' suites still pass: 26 passed in 3.0 s
  (`part161/test_part161.py`, `tools/test_margin_recorder.py`, `tools/test_shape_floor.py`).
- No bar, predicted value or confidence in the Predictions table changed. The only table edit is 224.3's prose
  parenthetical, corrected for L2; its quantity, bar, value, confidence and author are untouched.

## Design review findings

### H1 — the length-matched reading's fixed 12/24 bar — fixed

The parent's ruling is implemented exactly. `score224._length_index` builds each side's ladder index from the rows
under the cap; `_length_sets` reads every membership (the 37 neuron and 47 random picking-dose memberships) on its
surviving rows; `_length_verdicts` applies the five predicates with the registered rules:

- **reliability:** `hits >= 0.5 x surviving rows` at the picking dose (the published 12 of 24 when all 24 survive);
- **not read:** a membership with fewer than 8 surviving rows at its picking dose counts in neither numerator nor
  denominator;
- **161.4 and 161.5:** hit rates. 161.4 reads the share of read random 0.6 memberships whose peak is at or below 0.6;
  161.5 reads `hits at 1.0 <= (4/24) x surviving rows`, i.e. at most a sixth (with 24 surviving that is exactly the
  published 4);
- **161.2 and 161.3:** peak dose over per-dose hit rates. A dose with fewer than 8 surviving rows is not read and a
  membership needs at least two read doses. This is the one extension the ruling did not spell out: with unequal
  surviving counts per dose, a count-based peak would reintroduce the denominator bias the fix is for. It is
  registered in Method ("The length-matched reading") and Controls.
- **the whole reading:** not read when more than a third of either arm's memberships are not read
  (`not_read <= len/3` keeps it read); `predictions()` now filters "not read" out of `length_matched_differ`, so a
  not-read reading can neither withhold nor clear the headline.

The reviewer's simulation is `test_the_length_matched_bar_scales_to_surviving_rows`: the published rows (answers +
Amendment 1 rerun, identical content on both sides) with 50% of ladder rows marked capped under
`random.Random(31)`, written to two files so both sides are the same capped content. On `2ce8992e` it fails with
`{'161.1': 'failed'} != {'161.1': 'held'}` (the fixed 12 bar crushed both arms; the reviewer saw neuron 3/37, random
1/47 at their own draw); now both sides give all five held, with 24/37 neuron and 33/47 random memberships reliable
and 3 random memberships not read. A separate probe of the new reading at a 65% cap gives the other failure mode the
reviewer named: 19/37 neuron and 17/47 random memberships are not read, so the reading is "not read" rather than
"all five held". `test_the_length_matched_membership_rules` pins the three numeric rules directly (6 of 12 reliable;
7 surviving not read; 4 of 24 passes while 4 of 12 does not).

Design: Method's "The length-matched reading" rewritten with the bullet list above; Controls' "Length-matched
reading" and Reading rules updated with the not-read rule; Limits says what the reading still under-counts. Test:
`test_the_length_matched_reading_scores_only_rows_under_the_cap` updated for the new return fields, plus the two
tests above. Fails before: `KeyError: 'read'` / `AttributeError: _length_index` on `2ce8992e`, and the 50%-cap test
fails for the verdict itself.

### H2 — the shape control tested 8-to-1, not 64-to-8 — fixed

`run224.replicate64_specs` re-ids the same 200 drawn rows as `rep64|<row_id>`; `replicate_blocks` groups them into
calls of exactly 64 rows (200 = 3x64 + 8, so three full blocks and one block of 8 scored rows padded with 56 marked
duplicate companions); `run_replicate64_stage` decodes them into `results/part224/replicate64.jsonl` after the
one-row stage, skipping a block only when all its scored rows are already on disk. Each call writes a receipt whose
chunk rows come from the decode.

`score224.floor_pairs` now reads `rep64|` pairs only: `labels_a` is the row's 8-row chunk decode (the shape the
target rows were run at, which is what a target row carries) and `labels_b` its 64-row block decode. The one-row
stage's 8-vs-1 pairs are no longer the floor's table. `score224.replicate64_pairs` prints the 64-vs-8 text count and
hit flips beside the 8-vs-1 count as descriptive; `replicate_pairs` and 224.4 are unchanged, and the design says
plainly that 224.4 reads the 8-vs-1 count and its bar is unchanged.

The blocks are drawn in cell order, so a block mixes questions and its prompts are left-padded, unlike Part 161's
same-question 64-row blocks. That composition is registered as a limit: the pairs estimate a 64-vs-8 transition
under the closest available composition, not the published composition itself.

Tests: `test_the_replicate_blocks_are_64_rows_and_cover_the_same_200_rows` (4 calls, scored counts 64/64/64/8,
companions 0/0/0/56, every chunk 64 rows, the same 200 row ids) and
`test_the_two_replicate_stages_decode_one_row_per_call_and_blocks_of_64` (a real `run()` with `replicate_rows=4`
writes 4 one-row rows and 4 block rows; the block receipt says 64 decoded rows and 60 companions; a receipt that
claims one row where the block decoded 64 turns R3 red). The floor test now builds `rep64|` pairs and asserts the
floor uses them. Fails before: no `replicate64_specs`/`replicate_blocks`, and the old floor returns `None` for the
`rep64|` input.

### H3 — the stop set and the non-finite retry — fixed

`run224._eos` is `list(dict.fromkeys(common86.eos_ids(tok, model) + run201._eos(tok, model)))`: a superset of Part
161's stop set, so 248044 is present even though `run201._eos` never reads `config.text_config.eos_token_id`.
`_stop_set` installs that list into `run201.generate_rows` for each call (generate_rows builds its
`GenerationConfig.eos_token_id` from `run201._eos`, so that is the function that must return the superset; it is
restored in a `finally`). The load record's launch entry now carries `stop_token_ids`.

`_decode_chunk` wraps every call in `run160._nonfinite_processor` (Part 161's watcher, reused) and retries the whole
call when the generation logits go non-finite, printing a `nonfinite_retry` event per attempt and raising after three
attempts; the recorded seconds sum every attempt. Tests: `test_the_stop_set_is_a_superset_of_part_161s` (a config with
`text_config.eos_token_id=248044`, `eos_token_id=248046`), `test_the_decode_call_generates_under_the_union_stop_set`
(the fake `generate_rows` sees the union from inside the call), and
`test_a_nonfinite_call_is_retried_and_aborts_after_three` (two bad attempts then a clean third; three bad attempts
raise). Fails before: 248044 absent, and no retry at all.

Design: the Method "What stays and what changes" list gains a "Stop set and non-finite handling: restored" bullet,
and the Changes section records it.

### M1 — batch 8 was only hand-checked — fixed

`run224.kernel_prelaunch(reference, candidate, min_margin=0.5, batch=8)` is the prelaunch step, exposed as
`run224.py --kernel-check [--kernel-reference ... --kernel-candidate ... --min-margin ...]`. It requires both records
to hold a batch-8 run of the same eight prompts/model/revision/new-token count, requires the CPU reference to be a
pure greedy decode, and runs `tools/part_check.py`'s `kernel_check` (the same comparison `part_check.py kernel`
runs). A record without batch 8 fails with the command that makes it (`tools/kernel_reference.py --batch-sizes
1,2,8`). The step loads no model and runs nothing on the card.

Bar, written in Controls before launch: "both records hold batch 8, the CPU float32 reference is a pure greedy
decode, and the card's batch-8 decode follows the reference at every position where the reference's top-two margin
is at least 0.5; near-tie divergences are noted and pass. A record without batch 8, or a divergence above the bar,
stops the launch." Method's "The batch-8 kernel prelaunch" paragraph describes it, the Prior art kernel-check
paragraph no longer says batch 8 "stays a hand check", and `steps.txt` carries the two host commands.

Tests: `test_the_kernel_prelaunch_checks_batch_8_against_the_cpu_reference` (synthetic reference/candidate records:
a pass, a candidate that leaves the reference at a 1.0-margin position at batch 8, and a reference with no batch 8
that fails with the `--batch-sizes 1,2,8` message) and `test_the_kernel_prelaunch_cli_exits_nonzero_on_a_bad_pair`
(exit 3). Fails before: no `kernel_prelaunch` and no `--kernel-check`. **Not run on the GPU**: the records used are
synthetic. On the real sparse tree the CLI exits 2 with a clear "bad kernel record" message because
`results/kernel-reference/qwen-qwen3.5-4b-cpu-float32.json` and `results/part183/kernel-check.json` are not in this
checkout; the batch-8 reference must be regenerated once on CPU before the launch (recorded under BLOCKERS as a
prelaunch prerequisite, not a fold blocker).

### M2 — `registered` was path equality — fixed

`run224.plan()` sets `registered` by content: the plan file's SHA-256 equals `EXPECTED_SHA256`'s registered plan hash.
A byte-identical copy at another path is therefore registered and still gets the count check and
`plan_matches_published`; a changed copy is not. `gate_r2(root=None, plan_path=None)` hashes the plan the run
actually reads as an extra `--plan` entry, and `run()` passes `args.plan`. `run()` refuses a non-registered plan
unless the operator passes `--dev-plan`; with `--dev-plan` the plan hash is not proved either (the flag is the
explicit override, and the registered line never sets it).

Tests: `test_a_plan_is_registered_by_content_not_by_path` (a byte-identical copy is registered; a copy with a row
removed is not and `run()` returns 3 without writing answers) and `test_gate_r2_hashes_the_plan_the_run_will_read`
(the `--plan` entry passes for the registered file and a byte copy, fails for a changed copy, and the gate's overall
`passed` is false). `test_a_registered_plan_with_the_wrong_counts_is_refused` now monkeypatches the expected hash
instead of `REGISTERED_PLAN`. Fails before: no `plan_path` parameter, and path equality.

### M3 — 224.5's tolerance and its interval — design only, as ruled

224.5 stays a point prediction with its bar at 4; no value, confidence or bar changed. The Size bullet now says
Amendment 1's −4 to +2 is a per-membership hit scale and not a count scale (its reliable count moved by 0), that 4 is
the round tolerance adopted before data, not a measured interval, and that `score224.reliable_bootstrap`'s interval is
printed beside it as descriptive with no rule reading it. Reading rules already said the interval does not decide the
bar; it now also calls it descriptive. No code change (the bootstrap was already descriptive).

### L1 — Part 161's 65 minutes — fixed

Optimization's "Measured" bullet now says Part 161 generated 9,312 answers in 3,511.96 s (58.5 minutes, 2.65
answers/s; `results/part161/run-stdout.txt`) and notes that the 65-minute figure was the design estimate at 2.4
answers/s. The run-time estimate is unchanged (it uses 0.89).

### L2 — "45–65% against 6–11%" — fixed

Method's length paragraph now says Parts 202 and 210 are the 45-65% against 6-11% cases and Part 200's random arm is
the exception (13.6% to 57%, a 4.2x rise). Limits says "four- to eight-fold" with the 4.2x case named. The Predictions
table's 224.3 prose parenthetical is corrected the same way; its quantity, bar, value, confidence and author are
unchanged.

### L3 — "smallest effect worth knowing" — fixed

The Size bullet now states the smallest *failing* changes: 161.2 at a 0.3 fall of the 1.0 neuron median (0.4 to 0.1)
or a 0.3 rise of the 0.6 median, 161.4 at 10 memberships (30 to 20 fails; 9 flips still pass at 21), 161.5 at 13 (31
to 18 fails; 12 flips still pass at 19) and 161.1 at 18 (33 to 15 fails; 17 flips still pass at 16). The headrooms
earlier in Size are unchanged and were already correct.

### L4 — "worst at batch 1" — fixed

Prior art now separates Part 178's two findings: the SDPA path leaves the CPU float32 reference past 64 keys (6 of 8
prompts on 4B, positions 65-73), and separately Qwen3.5's greedy tokens at batch 1 differed from batches 2 to 16
under eager bf16. The mechanism H2 relies on (batch 1 is a distinct regime) is unchanged.

## Code review findings

### F-1 — no gate read the push evidence for a ladder chunk — fixed

`run224._push_evidence(chunk)` requires a non-empty `hook_firings` map, `forward_passes > 0`, and every layer's
firing count equal to `forward_passes`. `record_gates` applies it to every ladder chunk and every Gate 2 chunk; the
counts come from the recorder, so a chunk whose hook never fired (a transformers change, a layer-path change, a hook
removed elsewhere) is red even though the rows' own `push_sha256` would look normal. For symmetry with Part 201 the
Gate 2 positive row is now read too: `reset_check` requires every non-plain Gate 2 row to carry a non-zero push hash
and `push_max_abs_diff == 0.0`, so the positive control cannot be a second do-nothing row. `record_gates`' docstring,
Controls' R3 and R4 bullets, and the host-check comment in `steps.txt` say so.

Test: `test_gate_r3_checks_companion_accounting_gate2_row_ids_and_push_evidence` now feeds `firings={}`, `firings={"0":
0}` with `passes=0`, and `firings={"0": 3}` with `passes=5`, all of which must be R3-red;
`test_the_reset_check_reads_every_gate2_plain_row_and_the_positive_push` adds a positive row with no hash. Fails
before: all three firing cases were R3-green.

### F-2 — the companion-list equality was never isolated by a test — fixed (test only)

The R3 test gains the reviewer's fifth record: scored ids equal to the plan, 7 companions, `len(scored) +
len(companions) == rows`, but companion ids not the plan's (`comps=("rX",)*7`). The real code returns
`False ['ladder call 0 chunk 0 does not mark its planned companions']`; a mutant built in `/tmp/mut224` with exactly
that block deleted returns `True`. No production code changed.

### F-3 — R1 counted a refused launch in "the last launch must be done" — fixed

`record_gates` now tests `used[-1].get("status") == "done"` over the non-refused launches, and the docstring says why.
`test_gate_r1_ignores_a_refused_launch_and_refuses_two_devices` adds `[done, refused]` (R1 true) and keeps
`[good, stopped]` red. Fails before: `[done, refused]` was R1-false.

### F-4 — the replicate stage wrote no receipt — fixed

Both replicate stages write a receipt per call into the same load record (`record["replicate_rows"]` /
`record["replicate64_rows"]` carry the planned count). `_replicate_problems` recomputes the deterministic plan and
requires: for the one-row stage, one receipt per drawn row with one scored id, no companions and a decoded chunk of
exactly 1 row; for the 64-row stage, one receipt per block with a decoded chunk of exactly 64 rows, the block's scored
ids and its marked companions. The receipt's row count comes from the decode (`len(decode["rows"])`), not from the
spec, so a stage that decoded 8 rows but labelled one would show `rows: 8` and go red.
`test_the_two_replicate_stages_decode_one_row_per_call_and_blocks_of_64` drives a real `run()` and then mutates the
block receipt to `rows: 1`, which turns R3 red. Fails before: no receipts and no check.

### F-5 — a non-registered `--plan` skipped the proofs — fixed

Closed with M2: the plan is registered by content, `run()` refuses a non-registered plan unless `--dev-plan`, and
Gate R2 hashes the plan the run reads. Tests under M2. Fails before: the changed-copy run returned `done`.

### F-6 — a nonexistent `--published` fell back silently — fixed

`score224.main` now raises a `bad input` error and returns 2 when `--published` was passed and the path does not
exist; `--published ""` still means "no published file". Test:
`test_the_scorer_refuses_a_missing_published_path` (exit 2 and "does not exist" on stderr). Fails before: the scorer
ran and compared against the in-repo copy (exit 3 in the probe, not 2).

### F-7 — the shape floor passed no cluster key — fixed

`score224.floor_targets` gives every target row `cluster = "unit|arm|dose"` (the 24 answers one membership is read
on); `floor_pairs` puts the same cluster on every pair; `shape_floor` calls `simulate(..., cluster_key="cluster")`.
The tool's support table now reports `distinct_pair_clusters` (38 on supported vectors in a probe; `None` on
unsupported ones). Test: the floor test monkeypatches `tools.shape_floor.simulate` and asserts the `cluster_key`
kwarg, and asserts the targets and pairs carry the key. Fails before: no helper and no kwarg. Honest limit: the
shared-change scenario shares the *change event* per cluster, and where a redraw's outcome is saturated (as in the
Tencent-flip test) the three scenarios still coincide numerically; the coupling is now present, not guaranteed to
separate.

### F-8 — the length-matched published source was a constant — fixed

`length_matched` returns `published_source` (the file it actually read, repo-relative when under the repository) and
`score()` prints it as the source of the published-side rows. Test:
`test_the_length_matched_published_source_is_the_file_it_read` (a missing `part160` path with an explicit
`rerun_path` returns that rerun path) and the source assertion in
`test_the_length_matched_reading_scores_only_rows_under_the_cap`. Fails before: no such key.

## What I checked and found sound, and the deviations I made

- The new length reading reproduces the published main reading when every row survives (probe: all five held, no
  membership not read), and differs only by the rows the cap drops (published input: neuron 23/37, random 32/47
  reliable on 91.7% of rows, all five held).
- At a 50% cap the reading is read at seeds 31 and 7 with all five held; at seed 0 it flips 161.3 (the verdict that
  sits exactly at its 0.2 bar) — that is a genuine thin-sample movement, not the denominator artefact H1 fixed, and
  the reading rule withholds the headline when it disagrees. At 65% the whole reading is "not read", which is the
  reviewer's second failure mode closed.
- The replicate64 blocks are mixed-question and left-padded; registered as a limit. The floor's `labels_a` is the
  8-row chunk because that is the shape the target rows were run at (the tool's contract), and the pair of shapes is
  64 vs 8.
- `part_check.py prelaunch 224 --no-fetch` reports six failures, all draft-state or sparse-checkout facts: no
  registration line, no `## Part 224` in PREDICTIONS.md, not on origin/main, and the kernel candidate unreadable
  because `results/part183/` is absent from this checkout. The Size, Controls, Predictions and Optimization checks
  pass, and the kernel-check failure is the sparse checkout's, not a new one (the design has always cited that file).
- `part161/` is untouched; `git status` lists only `PART224-DESIGN.md`, `part224/run224.py`, `part224/score224.py`,
  `part224/steps.txt`, `part224/test_part224.py` (plus the dispatcher's untracked `BRIEF-part224-fold-r2.md`).

## BLOCKERS

- None for the fold. Two prelaunch prerequisites, both registered in the design rather than fixed here because the
  brief says not to run them: (1) the CPU float32 reference must be regenerated at `--batch-sizes 1,2,8` (the in-repo
  record holds batches 1 and 2), or `--kernel-check` refuses; (2) the card's batch-8 record is the existing
  `results/part183/kernel-check.json`, which is not in this sparse checkout, so the real-record path of the prelaunch
  step is untested here (only synthetic records are).
