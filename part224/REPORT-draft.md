# Part 224 draft report

> This is the design session's draft, kept as written. DS review round 1's findings are folded into
> `PART224-DESIGN.md` and recorded in `part224/REPORT-fold-r1.md`; where the two differ (notably the shape-floor
> description in item 7 below and the cap reference in open question 5), the design and the fold report are current.

## SUMMARY

Part 224 is drafted: `PART224-DESIGN.md`, `part224/run224.py`, `part224/score224.py`, `part224/test_part224.py` and
`part224/steps.txt`. It reruns Part 161's ladder on eager attention, with Part 161's units, doses, prompts and scoring
rule unchanged; the plan adds the 18 neurons Part 161 reused from Part 160 (and their 19 paired random rows) so no
scored answer comes from the audited SDPA kernel. The runner wraps Part 161's plan rather than `run161.run()`, whose
hardcoded 1.5 answers/s pilot cannot be reached at chunks of 8 and which `part161/` may not be edited. Tests: 21
passed, 0 failed, 0 skipped, in 4.24 s, on a tiny Qwen3.5 model on CPU through the real `part155.pushes_for` and the
real Part 201 hook path; they include an eager-load assertion and a reproduction of Part 161's published 25/37 and
33/47 counts. No model was run, nothing was committed, and `part161/` was not edited.

## What is reused bit for bit

- The model revision 851bf6e8, bf16, thinking off, greedy decoding, 80 new tokens, and Part 148's push hook through
  `part155.pushes_for` (same medians, same random seeds, row-isolated pushes).
- The 24 maker phrasings, in order, from `part155.questions()`.
- Part 161's frozen plan: `results/part161/plan.json`'s 94 units and 386 generation rows, in their published order.
- Part 161's scorer: `part161/score161.py`'s `score_rows` computes every number, unchanged (12-of-24 bar, peak-dose
  rule, 161.1 share comparison, 161.2 to 161.5 rules, gates 1 to 3).
- Part 161's Gate 2 rows (L24 N5017 at +0.8 and the no-push row) and its 2-row call shape.
- Part 153's hit rule (`score153.company_hit`) and Part 86's triage behind it.

## What changes, and why

1. **Kernel: eager.** Part 178's fault is in the A770's fused bf16 SDPA path past 64 keys; the whole point of the
   rerun. The loader refuses a non-eager or non-bf16 load before generating (Gate R1).
2. **Push batch shape: blocks of 64 split into chunks of exactly 8.** Part 161 generated 64-row ladder batches (and a
   2-row tail). Chunks of 8 are the shape Part 183's kernel check covers (batches 1 and 2 by machine, 8 by hand) and
   the one Parts 199, 200, 202 and 210 used. The one-row tail is padded with seven marked duplicate companions and
   discarded, as Part 202 pads. Gate 2's registered 2-row calls keep their shape: they are the positive control.
3. **The 18 reused neurons are regenerated.** Part 161 read their answers from Part 160, generated at batch 64 on
   SDPA. They are 20 of the 37 neuron memberships and 15 of the 25 reliable ones, and the audit's 125-of-1,536
   exposure count does not include their 480 picking-dose answers. Part 161's Amendment 1 already regenerated them for
   the batch-shape reason, and the procedure's Part 161 lesson says to compare arms generated in the same run. This
   adds 108 neuron rows and 19 paired random rows (513 ladder rows, 12,312 ladder answers).
4. **Pilot rate guard: 0.572 answers/s after the first three pushed calls** (12,360 answers over six hours). Part
   161's 1.5 answers/s is unreachable at chunks of 8 (Part 199 measured 0.73, Part 202 0.89), and the rule is a
   broken-path guard, not a content measure. A pilot stop is a HOLD.
5. **Load record, receipts and resume.** The run loads through `neuron_report.load_model` with
   `attn_implementation="eager"`, writes `results/part224/load.json` under Part 199's folder lock, and resumes by
   `run161.row_key`, decoding a call whole or not at all.
6. **Gate R4, the reset and do-nothing check.** The first Gate 2 call is decoded a second time at the same 2-row shape
   and must be identical (a fresh hook per call, a new sequence), and every Gate 2 plain row's push must be exactly
   zero (no push hash, measured delta 0.0). This is the "reset" check the brief asks for; it is also the do-nothing
   control.
7. **A 200-row shape replicate**, drawn over the twelve (arm, dose) cells by largest remainder with
   `random.Random(224)`, one row per call. More than 20 of 200 differing texts marks the arm counts shape-sensitive
   (Part 200's rule). No shape floor: Part 161's verdicts read per-unit counts over 24 phrasings, and 200 rows cannot
   resample every unit's 24 answers.

## Tests

Command: `/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part224/test_part224.py -q -p no:cacheprovider`.

**21 passed, 0 failed, 0 skipped, 4.24 s.** They cover: the plan's equality with the published rows and
`rerun.jsonl`; the 216 calls, 1,560 chunks and 168 companions; Gate R2's hashes and a changed row; the eager and bf16
refusals; the end-to-end tiny run (42 answers, chunks of 8, receipts, `--check-record`); the eager load assertion; the
zero-push plain row; resume of a half-written call; the pilot stop; the Gate 2 and R4 stops; the one-row replicate;
the seeded replicate allocation; a missing receipt and a 7-row chunk; the registered Gate 2 rule; the reproduction of
Part 161's published counts; the reused-neuron split; the published-beside-rerun output; and the replicate pair
comparison.

Deliberate breaks were demonstrated in memory (no tracked file edited): `CHUNK = 16` makes every plan chunk 16 rows
(the 8-row test would fail); hashing an all-zero push instead of `None` makes R4's `zero_push` false (the do-nothing
test would fail); and dropping the regenerated reused neurons in `split_rerun` moves the neuron count from 25/37 to
10/37 (the published-counts test would fail).

`part161/test_part161.py` (10 passed) and `tools/test_margin_recorder.py` (5 passed) also pass.

## Open design questions for the parent

1. **Predictions 224.1 to 224.5.** The bars in the table are the drafter's proposal (gates pass; the five verdicts
   keep their published verdicts; the cap share beats the published 8.4%; 40 to 110 replicate texts differ; each
   reliable count is within 4 memberships). The parent should confirm or rewrite them and update
   `part224/score224.py`'s `REPLICATE_MIN`, `REPLICATE_MAX`, `COUNT_TOLERANCE` and the 224.3 reference if they change.
2. **Regenerating the 18 reused neurons.** This is the largest design choice: it adds 2,592 + 456 answers and removes
   the audited kernel from the whole neuron arm. The alternative (score Part 160's answers for those 18) is cheaper but
   leaves 15 of the 25 reliable neuron memberships on the faulty kernel. I recommend regenerating; the parent should
   confirm.
3. **Gate 2's 2-row shape.** I kept it because it is the registered control. If the parent wants every pushed call at 8
   rows, Gate 2's control would change shape too, and the published 19/24 would be compared across shapes.
4. **No shape floor.** Parts 202 and 210 use `tools/shape_floor.py`; this claim's labels are per-unit counts, so a
   floor would have to redraw 24 answers per unit. I used Part 200's shape-sensitivity flag instead. The parent should
   say whether that is enough for a rerun of a count claim.
5. **The published cap reference.** `results/part161/README.md` says the ladder cap share is 11.8%, attributed to
   `extra161.py`, but that script types 0.118 in (`cap_report`, "specified in the task brief") and its computed
   `ladder_80` over `answers.jsonl` is 752/9,264 = 8.1%; over `answers.jsonl` + `rerun.jsonl` it is 993/11,856 = 8.4%.
   I used 8.4% and filed a papercut. The parent should pick the published reference for 224.3.
6. **Gate R4's repeat call** is stored in `load.json`'s `reset_check` (the two answer lists and the pass/fail), not in
   `answers.jsonl`, so Part 161's Gate 1 row count is unaffected. The parent should confirm that is the right place
   for a control row.

## What I could not determine, and caveats

- This sparse worktree has only `results/part161`. `results/part112/medians.json`, `results/part160/answers.jsonl`,
  `results/part160/picked.json` and `results/part183/kernel-check.json` are absent, so Gate R2's hash check cannot pass
  here (the test asserts the present files match and the absent ones are reported missing) and the Part 160
  re-derivation is not run by the test. I verified both by hand from the git blobs: `run161.plan_units` on Part 160's
  stored screen reproduces `plan.json`'s units and rows exactly, and `score161.score_rows` with Part 160's answers
  reproduces `results/part161/score.json`'s predictions and gates exactly (including 161.2's sensitivity and its 9
  excluded neurons). With only `rerun.jsonl` as the stand-in, every count and verdict is reproduced but 161.2's
  sensitivity excludes 5 neurons instead of 9, because Part 160's paired random rows are absent.
- The audit's 125-of-1,536 exposure figure covers Part 161's own generated rows only; the 18 reused neurons' 480
  picking-dose answers were never measured, which is a further reason to regenerate them.
- `results/part161/extra161.py`'s typed 11.8% cap share (see open question 5 and the papercut).
- The design is a draft: the registration line is not dated/signed by the parent, and no `PREDICTIONS.md` entry has
  been made.

## BLOCKERS

None for the draft. The only work-stopping fact is the sparse `results/` checkout described above; it does not block
the design or the code, and the full repository has the files.
