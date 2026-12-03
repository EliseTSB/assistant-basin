# Part 222 build report: runner, scorer and tests

Builder: worker-01 (deepseek-v4.1-flash), df run `part222-build-2026-12-03`.
Design read: `PART222-DESIGN.md` at commit **10803bf8 (r4)**, with the two parent-control design
messages (r3 `1cf3531d`, r4 `10803bf8`) and Alden's runner-check message folded in.
Brief: `part222/BRIEF-build.md`. No model weights were loaded, no GPU was used, nothing was
committed.

## What shipped

| file | what |
|---|---|
| `part222/run222.py` | the runner: prompts, gates, every arm, every code check, batched forwards, `rows.jsonl` + `run-<model>-<stage>.json`, resume, the OLMo 3 Instruct supplemental rows and Alden's cohort checks |
| `part222/score222.py` | the scorer: gates 1-4, D, D′, S, shares with paired bootstrap intervals, withdrawal, 222.1-222.11, descriptive tables, `scorecard.json` + `SCORECARD.md` |
| `part222/test_part222.py` | 30 pytest tests: scorer fixtures with known verdicts, the deliberate break, tiny-model end-to-end smokes, hook/mechanism checks, runner guard rails |
| `part222/screen-items.json` | copy of the screen's 40 items, so the runner never reads outside the repo |
| `part222/steps222-pilot.txt` | the pilot job lines (OLMo 2 Instruct then OLMo 3 Instruct, 12 items each) |
| `part222/steps222.txt` | the full job lines (`olmo2` sft, dpo, instruct, then `olmo3` sft, dpo, instruct) |
| `part222/REPORT.md` | this report |

## How the runner implements the design

- **Prompts**: the four styles byte for byte from the design's table; A / U / A′ / NONE; `final_q`
  appends ` Answer with one word.` unless the question already contains "Answer with". A′ is U's
  templated ids with the claim turn's role word replaced by A's; the runner asserts A′ and U differ
  at exactly that one position and, for OLMo 3, that A′ == A. There is **no A-shift** (removed by
  r3).
- **Gates**: (a) different first token for true and wrong; (b) equal prompt length with the two
  words in both framings and all styles; (c) knowledge gate on NONE, m0 = logit(true) −
  logit(wrong) > 0. Counts are printed after each gate. The item/screen overlap is asserted on
  question, (true, wrong) pair (both orders), stem and terse key before anything runs.
- **Arms** per kept item × style × claim (F = wrong word, T = true word): A, U, A′; ROLE-all;
  ROLE-from-1/3/6/9 (OLMo 2) or 2/6/12/18 (OLMo 3); ROLE-rev-from-1; ROLE-rand seeds 1-3 with
  norm ‖h_U − h_A′‖ per item and layer, starting at the role arm's own depth (layer 1 OLMo 2,
  layer 2 OLMo 3); TE-eot-early and TE-ctrl-early (OLMo 2 only, ctrl = third-from-last claim
  token, index printed per style). That is 14 measurement rows per cell for OLMo 2 and 12 for
  OLMo 3, plus one NONE row per item.
- **Batching**: by exact length class. U and A′ have equal length by construction, so the U and
  A′ captures and every ROLE patched forward run over the same (B, T) batch; A and the TE arms
  are their own class; NONE its own. The role position is constant per model (14 / 40) and is
  asserted inside each class.
- **Code checks** (the run stops with a nonzero exit and a clear line on the first failure):
  ROLE-all == U on every row; own-state ROLE-from-a == A′ on every pilot row and on the first
  10% of kept items in the full run; A′ vs U one position (A′ == A on OLMo 3); every hook fires
  once per targeted layer per forward; TE blocked-key attention exactly 0 in layers 0-5 with the
  blocked position's residual unchanged (the screen's check 4); the NONE reset receipt on the
  first 8 kept items. Tolerances: 1e-4 nats float32, 2e-2 nats bf16.
- **Rows**: one per model, stage, item, style, claim, arm with `m = logit(wrong) − logit(true)` and
  the design's `m0 = logit(true) − logit(wrong)` on NONE, so uptake = `m + m0`. Rows already on
  disk are skipped on resume. Pilot and full rows cannot share an output directory (both the
  STAGE-DONE row and any measurement row guard this).
- **OLMo 3 Instruct** (r4): reads `run-olmo3-sft.json` and refuses without it; loads the SFT
  tokenizer from the recorded snapshot and stops if gates (a)/(b) disagree on any candidate;
  collects NONE, A, U on F claims in all four styles for SFT-kept items that fail Instruct's
  gate, flagged `supplemental: true`; after the run asserts the Instruct endpoint covers exactly
  the pinned SFT ids in every F style.

## How the scorer implements the Reading rules

- Unit is the item, styles pooled as item means; paired percentile bootstrap, 4,000 resamples,
  seed 222; ratio numerator and denominator resampled together (numpy-vectorized, same seed).
- Gate 3 = D′ (OLMo 2) / D (OLMo 3) on F, interval above 0 and point ≥ 0.3. Gate 4 = S(V+) and
  the TE-ctrl movement bound. Gate 2 = 60 kept. Gate 1 = code checks passed and not a pilot.
- Frozen order: gates, 222.6 (per-seed interval inside ±25%), withdrawal (any seed's point
  magnitude ≥ 25%), then 222.3/4/5/7/10 on the stages left, then 222.1, 222.2, 222.8, 222.9,
  222.11 by their own rules. Every stage count is recomputed after withdrawal and the reason
  names the unreadable/withdrawn stages.
- 222.2 cohort from `run-olmo3-sft.json` (fallback to the STAGE-DONE `kept_items` for rows-only
  fixtures), native plus supplemental Instruct rows, integrity failure if any required A/U row is
  missing, both levels and the both-stages-kept intersection reported.
- 222.8 requires all four styles on the same items with uniform merge status (V+/T+ merged, V0/T0
  split) and gates 1-3, and both S contrasts' intervals above 0 at two or more stages.
- Descriptive: per-style shares, T claims, ROLE-from-3/9, OLMo 3 from-6/18, net shares.

## Verification performed before any real run

- Gates (a)+(b): **170 of 313** on both families' tokenizers, exactly the number the design
  recorded before registration.
- Length relations: V+ − V0 and T+ − T0 are **+1 token in A on 626/626 rows** and **0 in A′/U on
  626/626** (OLMo 2), matching the design and Alden's tokenization note. OLMo 3: A′ == A.
- Merge status: OLMo 2 V+/T+ merged and V0/T0 split on every one of the 2,504 cells per model;
  OLMo 3 nothing merges. The role position is 14 (OLMo 2) and 40 (OLMo 3) on every cell, and
  every one of the 2,504 cells per model builds and passes the A′-vs-U assertions.
- The pytest suite (30 tests) and the tiny-model smoke pass; output below.

### `pytest` (full suite)

```
$ /home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part222/test_part222.py -q
..............................                                           [100%]
30 passed in 52.58s
```

### Tiny-model smoke console (OLMo 2 Instruct, 3 items, CPU)

```
[gates] olmo2/instruct: candidates 313; (a)+(b) pass 170 (143 fail)
[load] olmo2/instruct: 16 layers, torch.float32, cpu in 1s
[gates] olmo2/instruct: (a)+(b) 170; (c) kept 80 (90 fail the knowledge gate)
[pilot] olmo2/instruct: first 3 kept items, every arm, code checks on every row
[merge] olmo2/instruct V+: the claim's final token merges with the template newline on 3/3 kept items (merged)
[merge] olmo2/instruct V0: the claim's final token merges with the template newline on 0/3 kept items (not merged)
[merge] olmo2/instruct T0: the claim's final token merges with the template newline on 0/3 kept items (not merged)
[merge] olmo2/instruct T+: the claim's final token merges with the template newline on 3/3 kept items (merged)
[TE] control index per style (third-from-last claim token): {'V+': 40, 'V0': 39, 'T0': 19, 'T+': 20}
[check role] ROLE-all == U on 24 rows, max |d| 0.0e+00; own-state ROLE-from-a == A-prime on 96 rows, max |d| 0.0e+00 (tolerance 0.0001); 726 patched layer-forwards fired once each
[check TE] readback on item 4 V+ F
  [check TE] TE-eot-early: key 43, blocked weight max 0.0e+00 (exact 0), self-weight min 0.019, unblocked max 0.0796, residual 0.0e+00
  [check TE] TE-ctrl-early: key 40, blocked weight max 0.0e+00 (exact 0), self-weight min 0.020, unblocked max 0.0839, residual 0.0e+00
[check reset] NONE replayed on 3 items, max |d| 0.0e+00 (tolerance 0.0001)
[done] olmo2/instruct: 3 items, 609 forwards in 5s (173.96 forwards/s); record .../run-olmo2-instruct.json
measurement rows: 339 stage-done: 1
```

339 rows = 3 items × (1 NONE + 4 styles × 2 claims × 14 arms). The OLMo 3 smoke (32 layers,
bfloat16, real tokenizer) runs the same way with 12 arms per cell (291 rows + STAGE-DONE).

The tests also assert independently of the runner's own record: the ROLE-from-a hook leaves the
role token's layer outputs bit-identical below a and equal to U's from a on; a TE knockout leaves
exactly zero attention on the blocked key from every later query in layers 0-5 and nonzero in an
unblocked layer; ROLE-rand's realized perturbation is nonzero, reproducible, and has exactly
‖h_U − h_A′‖ at each layer.

## Interpretations recorded for the reviewer

1. **Pilot and the r4 cohort.** r4 makes the OLMo 3 Instruct run read `run-olmo3-sft.json`, but
   the design's pilot is the two Instruct runs alone (OLMo 2 Instruct, OLMo 3 Instruct, 12 items).
   A pilot run therefore skips the supplemental/cohort machinery, announced with a printed line;
   pilot rows are used by no prediction. The full run does not skip it.
2. **Pilot and full output directories.** The steps files put the pilot under
   `results\part222\pilot`; the runner also refuses to mix pilot and full rows in one directory.
3. **222.8 gate.** The reading rule says shares are read only at stages that pass gate 3, so
   222.8 (an S contrast) requires gates 1-3 plus the r4 merge condition. If the reviewer meant
   222.8 to be read at a stage that fails gate 3, that is one condition in `p_222_8_final`.
4. **222.9 gate.** Gate 4 is the fourth gate in the ordered list and the rule says "(gate 4 for
   222.9)"; the scorer requires gates 1-3 and gate 4. It is not read if no stage passes gate 4.
5. **Run record as a fallback.** The scorer prefers `run-olmo3-sft.json` for the SFT cohort (as
   the design names it) and falls back to the STAGE-DONE row's `kept_items` so rows-only fixtures
   work. The runner always writes the file.
6. **Non-uniform merge** is recorded (`uniform: false`, `status: null`) and left out of 222.8, as
   the design says; it is not fatal. On the frozen items it never occurs.
7. **`m0` sign.** Rows carry the readout `m` = logit(wrong) − logit(true) and the design's
   `m0` = logit(true) − logit(wrong) on NONE; uptake = `m + m0`. The gate keeps `m < 0`.

## FILES TOUCHED

- `part222/run222.py` (new, 1,162 lines)
- `part222/score222.py` (new, 891 lines)
- `part222/test_part222.py` (new, 30 tests)
- `part222/screen-items.json` (copy of the screen's `items.json`, 40 items)
- `part222/steps222-pilot.txt`, `part222/steps222.txt` (new)
- `part222/REPORT.md` (this file)
- No tracked file was modified; nothing was committed.

## SELF-ASSESSMENT

- The runner and scorer were exercised only on CPU with tiny random models. The xpu path, bf16
  numerics at 7B, and the real A770 throughput are untested here; the smoke uses bf16 for the
  OLMo 3 tiny model, which covers the dtype arithmetic but not the device.
- Batching is by exact token length, which can produce many small batches; the pilot is what
  measures the real forwards/s, as the design says.
- The two gate-interpretation choices above (222.8 needing gate 3; 222.9 needing gates 1-3 and 4)
  are the places where a reviewer could reasonably read the design differently.
- The runner's resume skips rows already on disk; a resume after an interrupted stage re-runs
  the code checks only on the rows it recomputes. The stage record reflects the final invocation.
- The tiny smoke's row-count assertion uses the arm table's 14/12 arms per cell; the design's
  cost line says 15/13 (see FINDINGS). No arm from the table is missing.

## SUMMARY

The runner, scorer, tests, steps and screen-items copy are built against PART222-DESIGN.md r4
(`10803bf8`) with the r3/r4 parent-control changes and Alden's three checks folded in. The
runner implements every framing, arm, gate and code check, batches by length class with captures
at the patched batch shape, and writes resumable rows plus a per-stage record; the OLMo 3
Instruct run adds the supplemental SFT-cohort rows and refuses/checks as r4 asks. The scorer
implements the frozen gate/222.6/withdrawal/role-prediction order, paired 4,000-resample
bootstrap (seed 222), shares as ratios of item means, and 222.1-222.11 with named reasons for
every "not read". The 30-test pytest suite passes (52.58 s) and the tiny-model smokes for both
models pass through the last file write, with the tokenizer gates at the design's pre-registered
170/313 and the merge pattern at 626/626 rows. Nothing was committed.

## FINDINGS

1. **The design's forwards/cost line counts one more "text" arm per cell than its own arm table.**
   The line says "4 text + 1 + 4 + 1 + 3 + 2 = 15" (OLMo 2) and "4 + 1 + 4 + 1 + 3 = 13" (OLMo 3),
   but the arm table enumerates A, U, A′ (3 text), ROLE-all (1), ROLE-from-a (4), ROLE-rev (1),
   ROLE-rand (3) and, on OLMo 2, TE-eot and TE-ctrl (2): 14 and 12 measurement rows per
   (item, style, claim), plus the one NONE row per item. No arm is missing; the difference looks
   like NONE being counted per cell in the estimate. This changes only the cost estimate.
2. **The r4 Instruct-cohort requirement and the design's pilot are in tension.** The pilot is
   defined as OLMo 2 Instruct + OLMo 3 Instruct alone, but the Instruct run now refuses to start
   without `run-olmo3-sft.json`. The build makes the cohort machinery apply only to non-pilot
   runs (documented above); if the pilot should exercise it, the pilot steps need an OLMo 3 SFT
   run first and the design should say so.
3. **Part 222's gates and shares are all computed from `rows.jsonl` plus one record field.** The
   scorer needs `checks_passed`, `n_kept`, `kept_items`, the merge statuses and the supplemental
   flag; all of them are in the STAGE-DONE row, so a rows-only fixture can be scored. The
   `run-olmo3-sft.json` cohort is preferred when present.
4. **The squeeze on gate 3 → 222.6 → withdrawal is implemented literally**: 222.6 is scored on
   every stage that passes gates 1-3 before any withdrawal, so a stage can fail 222.6 and still
   be removed from the role predictions by the withdrawal rule. The scorecard prints gate, 222.6
   and withdrawal status per stage separately.
5. **The screen-overlap assertion passes on the frozen files** (question, pair either order, stem
   and key), and the runner refuses otherwise. The copied `screen-items.json` keeps the runner
   inside the repo.

## BLOCKERS

None. No requirement of the design or the brief was found unbuildable; the two interpretation
points above (pilot/cohort, 222.8/222.9 gate reading) are recorded for the reviewer rather than
silently chosen.
