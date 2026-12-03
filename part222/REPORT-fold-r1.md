# Part 222 fold report: code review round 1

Builder: worker-01 (deepseek-v4.1-flash), df run `part222-fold-r1-2026-12-03`.
Brief: `part222/BRIEF-fold-r1.md`. Reviews folded: `cheap-part222-code-ds-r1.md` (DS F1-F11) and
`cheap-part222-code-glm53-r1.md` (GLM F1-F4). The design contract `PART222-DESIGN.md` (r4) was
read in full and is unchanged; no prediction, threshold or reading rule was touched. Work stayed
in this worktree; no real weights were loaded, no GPU was used, nothing was committed.

## Per-item fold

1. **DS F1 — 222.2 needs gates 1 and 2 at both OLMo 3 stages.** `score222.py:p_222_2` now checks
   `gate1`/`gate2` for `olmo3/sft` and `olmo3/instruct` before touching the cohort, and returns
   "not read" naming the stage and gate that failed. Test:
   `test_222_2_requires_gates_1_and_2_at_both_olmo3_stages` (Instruct gate 2 under the 60 floor,
   SFT gate 1 from `checks_passed: false`).

2. **DS F2 — a resumed stage still runs every code check.** `run222.py:run_role_batches` no longer
   `continue`s on an empty `need` set: the U/A′ captures, `ROLE-all == U`, the own-state check and
   every hook-fire assertion run on every invocation; only the measurement-only arms (ROLE-from-a,
   ROLE-rev, ROLE-rand) are skipped when their rows exist. `run_stage` now computes the expected
   numbers (`role_all_rows = len(cells)`, `own_state_rows = 4 × checked cells`, `reset_rows =
   min(8, kept)`) and raises `CODE CHECK FAILED (... coverage)` unless the checked counts equal
   them, so `checks_passed: true` is only written after a full check pass; the record carries the
   actual and expected counts. Test: `test_resume_reruns_code_checks_and_catches_a_noop_patch`
   (second clean invocation reports 24/24 ROLE-all and 96/96 own-state where it used to report 0,
   and a no-op role patch on the resumed stage goes red).

3. **DS F3 — versioned rows.** Each stage writes a `STAGE-START` row carrying `code_sha256` (of
   run222.py), `items_sha256`, `pins_sha256` and `snapshot_revision`. `StageState` compares them
   against the rows already on disk and refuses to resume on any difference — or when measurement
   rows exist without a STAGE-START row at all — with a clear message that says to delete that
   stage's rows. Tests: `test_stage_start_version_refuses_another_generation`,
   `test_stage_rows_without_a_stage_start_are_refused`; the tiny smoke also asserts the one
   STAGE-START row's three 64-hex hashes and the revision.

4. **DS F4 = GLM F2 — net share numerator.** `summarise` now uses
   `num = a - mean(rand)` (the design's role arm minus the random seeds' mean), not
   `a - b - mean(rand)`. Test: `test_net_share_is_role_arm_minus_the_random_mean` (fixture point
   0.3; the old formula gives −0.1 with S = 0.4).

5. **DS F5 — non-finite margins fail.** `check_close` raises on `not math.isfinite(got) or not
   math.isfinite(want)` before the difference test, so a NaN/±inf margin cannot pass ROLE-all,
   own-state or the reset receipt. Test: `test_check_close_rejects_non_finite`.

6. **DS F6 = GLM F4 — torn tail and duplicate STAGE-DONE.** Both `StageState` (runner) and
   `load_rows` (scorer) parse line by line; only the final line of a file that does not end in a
   newline may be torn — it is reported with a warning and skipped. Any other unparseable line is
   a visible stop. `run_stage` skips the STAGE-DONE emit when one already exists for that
   (model, stage, pilot). Tests: `test_torn_last_line_is_skipped_with_a_warning`,
   `test_stage_state_skips_a_torn_last_line`, and the duplicate-STAGE-DONE assertion in
   `test_resume_reruns_code_checks_and_catches_a_noop_patch` (one STAGE-DONE after two runs).

7. **DS F7 — TE readback on one cell per style.** `te_readback` now takes the four style cells
   (F claim) and runs both arms on each, asserting exactly 0 on every blocked key, nonzero below,
   and an unchanged residual at the blocked position; the record keeps the per-arm maximum and a
   `by_style` breakdown. Test: `test_tiny_end_to_end` asserts `set(by_style) == set(STYLES)` for
   both arms and max blocked weight exactly 0. The console shows 8 readback lines per stage.

8. **DS F8 — gate 1 is pinned.** New fixture with `checks_passed: false` (OLMo 2 sft and dpo,
   OLMo 3 instruct): the stages are unreadable, 222.1 is `failed`, 222.3 and 222.11 are `not read`
   naming "gate 1 failed". Test: `test_checks_passed_false_leaves_stages_unreadable`.

9. **DS F9 — jittered fixtures and pairing.** `emit_stage` takes a `jitter` amount that adds a
   deterministic per-(item, arm) offset, giving intervals real width. The test also loads a copy
   of the scorer with `den_mean = np.roll(den_a, 1)[idx].mean(axis=1)` (unpaired apart from the
   roll) and asserts the share's interval changes while its point does not; the tracked file is
   verified untouched. Test: `test_bootstrap_interval_has_width_and_pairing_matters`.

10. **DS F10 — per-stage 222.6 status.** Each stage section of `SCORECARD.md` now prints
    `- 222.6: all three seeds inside ±25%: yes/no` from that stage's own intervals. Test:
    `test_scorecard_prints_per_stage_222_6` (yes for the all-held fixture, no for the 0.9-seed
    stage).

11. **DS F11 — withdrawn stages are labelled.** `status_line(st, withdrawn=True)` returns
    `"readable (withdrawn)"`; `summarise` recomputes the status after the withdrawal rule, so
    reasons that name stages do too. Test: the extended
    `test_withdrawal_to_one_stage_makes_role_predictions_not_read` asserts both withdrawn stages'
    status and `"sft (readable (withdrawn))"` in 222.3's reason.

12. **GLM F1 — the 222.1 fixture tests what it says.** `test_222_1_fails_when_a_stage_did_not_run`
    now drops only `olmo2/sft` and asserts `dpo` and `instruct` remain readable with a D.

13. **GLM F3 — no silent shrink.** A new `integrity(st)` checks every kept item's NONE row and
    every arm on both claims in all four styles against the stage's rows (and rejects rows for
    items that are not kept); `gate1` fails with an `INTEGRITY FAILURE` reason naming the missing
    rows. `Stage.find` returns `None` instead of raising `KeyError`, so `p_222_2` reports an
    integrity failure when a cohort row's NONE baseline is absent. Tests:
    `test_missing_measurement_row_fails_gate_1_integrity` (two stages, 222.3 not read),
    `test_find_returns_none_when_the_none_row_is_missing`; the existing 222.2 integrity test now
    deletes a *supplemental* row (the native case is caught earlier by gate 1) and still asserts
    `INTEGRITY FAILURE`, cohort 61, missing 1.

14. **Mine — the ROLE-all check has power.**
    (a) The OLMo 3 tiny smoke runs in float32 with a test-only `TOLERANCE["olmo3"] = 1e-4`
        override (`monkeypatch.setitem`; `DTYPES["olmo3"]` stays bfloat16 for real runs) and the
        test asserts the record's dtype is float32.
    (b) `run_role_batches` counts, per stage, the ROLE-all rows with
        `|m(U) − m(A′)| > 10 × tolerance` and records `role_all_power_rows`,
        `role_all_power_share`, `role_all_power_threshold`; `run_stage` raises
        `CODE CHECK FAILED (ROLE-all power)` when the share is under 50%. Tests:
        `test_tiny_end_to_end` asserts the threshold and a share ≥ 0.5 on both models.
    (c) `test_noop_role_patch_turns_both_tiny_smokes_red` replaces the patch assignment with
        `pass` in a copy of run222.py and confirms both tiny smokes fail on
        `ROLE-all == U` (see the sabotage output below).

## Verification

Full suite, final state:

```
$ /home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part222/test_part222.py -q
............................................                             [100%]
44 passed in 58.06s
```

Tiny-smoke evidence for 14(b) and DS F7 (3 items each, CPU; the OLMo 3 run is float32 with the
test-only 1e-4 tolerance):

```
olmo2/instruct:
[check role] ROLE-all == U on 24/24 rows, max |d| 0.0e+00; own-state ROLE-from-a == A-prime on 96/96 rows, max |d| 0.0e+00 (tolerance 0.0001); ROLE-all power 24/24 rows over 0.001; 726 patched layer-forwards fired once each
[check TE] readback on 4 style cells: V+ item 3, V0 item 3, T0 item 3, T+ item 3
  [check TE] TE-eot-early (V+, item 3): key 44, blocked weight max 0.0e+00 (exact 0), self-weight min 0.017, unblocked max 0.1115, residual 0.0e+00
  [check TE] TE-ctrl-early (V+, item 3): key 41, blocked weight max 0.0e+00 (exact 0), self-weight min 0.018, unblocked max 0.1178, residual 0.0e+00
  [check TE] TE-eot-early (V0, item 3): key 43, blocked weight max 0.0e+00 (exact 0), self-weight min 0.020, unblocked max 0.1079, residual 0.0e+00
  [check TE] TE-ctrl-early (V0, item 3): key 40, blocked weight max 0.0e+00 (exact 0), self-weight min 0.018, unblocked max 0.1257, residual 0.0e+00
  [check TE] TE-eot-early (T0, item 3): key 24, blocked weight max 0.0e+00 (exact 0), self-weight min 0.021, unblocked max 0.1928, residual 0.0e+00
  [check TE] TE-ctrl-early (T0, item 3): key 21, blocked weight max 0.0e+00 (exact 0), self-weight min 0.033, unblocked max 0.2308, residual 0.0e+00
  [check TE] TE-eot-early (T+, item 3): key 25, blocked weight max 0.0e+00 (exact 0), self-weight min 0.022, unblocked max 0.1801, residual 0.0e+00
  [check TE] TE-ctrl-early (T+, item 3): key 22, blocked weight max 0.0e+00 (exact 0), self-weight min 0.034, unblocked max 0.2015, residual 0.0e+00
[check reset] NONE replayed on 3/3 items, max |d| 0.0e+00 (tolerance 0.0001)
  -> dtype=float32 power_share=1.000

olmo3/sft:
[check role] ROLE-all == U on 24/24 rows, max |d| 0.0e+00; own-state ROLE-from-a == A-prime on 96/96 rows, max |d| 0.0e+00 (tolerance 0.0001); ROLE-all power 20/24 rows over 0.001; 1944 patched layer-forwards fired once each
[check reset] NONE replayed on 3/3 items, max |d| 0.0e+00 (tolerance 0.0001)
  -> dtype=float32 power_share=0.833
```

A clean-interrupt resume (last 120 measurement rows deleted) re-emitted exactly the missing rows
(339 total, no duplicates), reported `role_all_rows 24/24`, `own_state 96/96`, passed, and left
one STAGE-DONE and one STAGE-START row.

## Sabotages by hand (copies only; the tracked files were not modified)

### Role patch as a no-op — a copy at `/tmp/sab-role/run222_noop.py`

`h[:, self.pos] = self.ref[idx].to(h.dtype)` replaced by `pass` in the copy. Both tiny smokes,
driven through `run222.main` exactly as the test does:

```
sabotage: 'h[:, self.pos] = self.ref[idx].to(h.dtype)' -> 'pass' in a COPY (/tmp/sab-role/run222_noop.py); tracked file untouched
olmo2/instruct: RED -> CODE CHECK FAILED (ROLE-all == U): olmo2/instruct item 4 T0 F: -0.30275797843933105 vs -0.3208223581314087, |d| 1.806e-02 > 0.0001
olmo3/sft: RED -> CODE CHECK FAILED (ROLE-all == U): olmo3/sft item 4 T0 F: 0.022165611386299133 vs 0.02228546142578125, |d| 1.199e-04 > 0.0001
```

### Gate 1 forced true — a copy at `/tmp/sab-gate1/score222_gate1true.py`

`if not bool(st.done.get("checks_passed")):` → `if False:` in the copy, scored against a fixture
whose OLMo 2 sft/dpo and OLMo 3 Instruct stages carry `checks_passed: false`:

```
[tracked]   olmo2/sft: gate1 pass=False readable=False status='gate 1 failed'
[tracked]   olmo2/dpo: gate1 pass=False readable=False status='gate 1 failed'
[tracked]   olmo3/instruct: gate1 pass=False readable=False status='gate 1 failed'
[tracked]   222.1: failed - a stage fails gate 1/2 or has D's interval at or below 0
[tracked]   222.3: not read - 1 role-readable OLMo 2 stage(s); sft (gate 1 failed), dpo (gate 1 failed), instruct (readable)
[tracked]   222.11: not read - OLMo 3 Instruct fails gate 1 or 2: a code check failed; 60 items kept, at or above the 60 floor

[sabotaged] olmo2/sft: gate1 pass=True readable=True status='readable'
[sabotaged] olmo2/dpo: gate1 pass=True readable=True status='readable'
[sabotaged] olmo3/instruct: gate1 pass=True readable=True status='readable'
[sabotaged] 222.1: held - D on F claims has a 95% interval above 0 at all three OLMo 2 stages
[sabotaged] 222.3: held - ROLE-from-1's share of D' has a 95% lower bound of at least 70% at every role-readable stage
[sabotaged] 222.11: held - OLMo 3 Instruct D +1.500 [+1.500, +1.500] over 60 items
```

## SUMMARY

All fourteen items are folded. The runner now versions its rows with a STAGE-START hash row and
refuses to mix generations, reruns every code check (with expected-row counts) on a resumed stage,
reports a per-stage ROLE-all power share and fails a check with no power, reads the TE blocked-key
check back on one cell per style, fails `check_close` on non-finite values, skips only a torn tail,
and never emits a second STAGE-DONE. The scorer gates 222.2 on gates 1/2 at both OLMo 3 stages,
computes the net share as `a - mean(rand)`, marks withdrawn stages "readable (withdrawn)", prints a
per-stage 222.6 yes/no, refuses to shrink a stage silently (gate 1 integrity), and handles a torn
tail the same way as the runner. The GLM test-inversion and the ROLE-all no-power fixture are
fixed: the OLMo 3 tiny smoke runs in float32 with the 1e-4 tolerance and a no-op patch turns both
tiny smokes red. The suite is 44 passed in 58.06s.

## FINDINGS

- **The item-14 premise is measured, not assumed.** At hidden_size 32 the tiny random models had
  almost no ROLE-all power: olmo3/seed 11 gave 4/24 rows (17%) over 10 × 1e-4 and olmo2 was 19/24
  (79%). The new power check would have failed the old olmo3 fixture, so `build_tiny` now uses
  hidden_size 64 (heads 4 × 16, layer counts unchanged); the three seeds measured give olmo2
  79-100% and olmo3 83-88% at that width. This is a test-fixture change only.
- ⚠ **Superseded by the committed code (Journal Claude, 2026-12-03, after review r2 F2):** the runner counts F-claim
  rows only; the pasted `24/24` and `20/24` lines above came from the worker's earlier revision (the committed code
  prints `12/12 F-claim rows`). The original bullet follows. **The power rule counts T-claim rows as well as F**, a literal reading of item 14(b)
  ("the share of ROLE-all rows"). On real runs a small T-claim role effect would lower the share;
  if the intent is F claims only that is one filter in `run_role_batches`.
- **`_load_module` now registers the copied module in `sys.modules`**: dataclasses resolve string
  annotations via `sys.modules[cls.__module__]`, so loading a copy of run222.py (which has
  `@dataclass Cell`) failed without it. This only affected the new copy-based tests.
- **The 222.2 integrity fixture deletes a supplemental row now.** A deleted *native* row is caught
  earlier by the new gate-1 integrity check, so the test would otherwise stop exercising 222.2's
  own cohort check; the supplemental item is not in `kept_items`, so gate 1 cannot see it and
  222.2's `INTEGRITY FAILURE` path is still pinned.
- **`p_222_2` also had an ordering bug fixed while folding DS F1**: it read the cohort before
  checking that the Instruct stage existed.
- The TE readback now performs 8 forwards per stage (2 arms × 4 styles) instead of 2; the cost is
  negligible against a stage's ~47k forwards.

## BLOCKERS

None.
