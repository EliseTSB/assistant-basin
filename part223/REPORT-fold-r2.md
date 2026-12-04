# Part 223 fold round 2 report

Brief: `part223/BRIEF-fold-r2.md`, base `e860fa10` (fold r1), design `PART223-DESIGN.md` at
`ce894dcb` plus Amendment 1 as restated in `REPORT-fold-r1.md`. Vesper's code review
(council `open-part223-graft-2026-12-03` #30) is items 1–6; a parent-control message
(seq 1, `ds-r2-findings`) added DS round 2's four Low findings as items 7–10 and was acted
on.

## SUMMARY

- Items 1–6 (Vesper #30) and 7–10 (DS round 2) are fixed in `part223/run223.py`,
  `part223/score223.py`, `part223/test_part223.py` and `part223/REPORT.md`. No registered
  prediction, threshold or number changed; the reading-rule changes are the ones the brief
  names (flags fail closed, W3's missing seed, decomposition's readable gate, the
  withdrawal's finite-share rule, W4's descriptive line).
- Every code fix has a test that **fails on e860fa10** and passes here: the old code
  (`git show e860fa10:part223/run223.py`, `score223.py`, `REPORT.md`) was copied into
  `/tmp/r2-old` with the new test file, and 18 of the round-2 tests go red there. The two
  scorer fail-open fixes (item 4 flags, item 5 W3) also have sabotage copies that turn
  their tests red.
- Whole suite: **66 passed, 0 failed in 232.84 s (0:03:52)**, including the tiny
  end-to-end (which now also checks the reset replay groups and the PAIR-START flags).
- No commit; no GPU; no real model weights; only the tiny random models the tests build.

## Item 1 — Runner, CUDA numerics (TF32 and the reset receipt's batches)

**Fix.** `configure_numerics(device)` runs at the top of `run_pair`, before anything is
loaded: when `torch.device(device).type == "cuda"` it sets
`torch.backends.cuda.matmul.allow_tf32 = False` and
`torch.backends.cudnn.allow_tf32 = False`, and it returns both flags. They go into the
PAIR-START version row as `tf32_matmul` and `tf32_cudnn`.

The reset receipt no longer replays one item at a time. `batch_jobs(jobs, batch)` is now
the single definition of the length-class batching `run_jobs` uses (group by sequence
length, sorted, then chunks of `batch`); `run_jobs` calls it. `reset_replay_jobs(jobs,
keep_items, batch)` selects every first-pass chunk that carries a `NONE`/`main` job of one
of the first 8 kept items, and the receipt replays each selected chunk **whole** on the
rebuilt P. The first-pass job list is `model_jobs(kept, cells, none_cells, PREFILLS, ...)`,
which is exactly the parent P scoring pass (P is an anchor model). PAIR-DONE's `reset`
object now records `batch`, `n_groups`, `first_pass_groups` and `replay_groups` (each group
a list of `[frame, item, style, claim, prefill]` keys), beside `rows` and `max_abs_delta`.

**Tests.**
`test_tf32_is_disabled_on_cuda_and_the_flags_are_returned` sets both backend flags True,
calls `configure_numerics(torch.device("cuda"))`, and requires both False and returned;
a CPU call records the flags without rewriting them.
`test_reset_receipt_replays_the_first_pass_batches_not_single_items` builds five synthetic
jobs of two length classes and requires the two 2-job chunks carrying items 0 and 1, not
five single-item batches. `test_tiny_pilot_end_to_end` now requires
`reset["replay_groups"] == reset["first_pass_groups"]`, `n_groups == 1` and
`[len(g) for g in replay_groups] == [8]`: with the real tokenizer the twelve pilot
NONE/main prompts share one length class, so the first pass scored items 0–7 in a single
batch, and the old receipt replayed that as eight batches of one. It also requires both
PAIR-START flags to be bools.

**Fails before.** On e860fa10 the unit test has no `configure_numerics`/`reset_replay_jobs`
(AttributeError), and the end-to-end raises `KeyError: 'replay_groups'` (measured:
`1 failed ... KeyError: 'repla...'`).

## Item 2 — Runner, pilot stop rule (2a missing record, 2b ref m0 ≤ 0, 2c resume)

**Fix.** PAIR-DONE now carries `"pilot_stop_triggered": bool`, written before the non-zero
exit, so the shape (PAIR-DONE, then `RunnerError`) is kept.

2a: `integrity_flags` returns `known: False, readable: False` for a missing or incomplete
record instead of raising; the pilot print no longer indexes `flags["nll"]` when the record
is unknown. `pilot_endpoint_reading(flags)` turns an unknown endpoint into
`readable: False`, and the stop list is now every endpoint whose `readable` is False, not
`broken or impaired` (whose `None` was falsy).

2b: `integrity_flags` computes `m0_test_readable = ref_m0 is not None and ref_m0 > 0` and
only then `impaired_m0 = m0 < 0.5 * ref_m0`, so a reference parent at or below 0 cannot
invert the sign. `pilot_endpoint_reading` reports such an endpoint as
`"not readable (ref m0 ≤ 0)"` and stops. The final message prints each endpoint's failure
reason.

2c: on `--resume` (PAIR-INFO on disk) `load_stored_scores` reads B's and P's rows back from
`rows.jsonl`; if `complete(name, anchor)` holds, the parent is neither scored nor given a
second MODEL-INTEGRITY row. The full run's knowledge-gate `none_margins` pass is skipped
too (PAIR-INFO already carries `kept_items`, and the existing check refuses a different
set). If a partial file forces a parent re-score, an integrity record already on disk is
reused rather than duplicated. This also makes the reset receipt compare against the
recorded first pass, not a fresh one.

**Tests.** Three lean tiny pilots (four models, two items, ~7–10 s each):
`test_pilot_stop_rule_missing_integrity_record_stops` drops FWD-16's MODEL-INTEGRITY row on
write; the run must not crash, must write PAIR-DONE with
`pilot_endpoint["FWD-16"]["known"] is False`, `readable is False`, `"no integrity record"`
and `pilot_stop_triggered is True`, and must exit non-zero.
`test_pilot_stop_rule_reports_a_reference_parent_m0_not_readable` forces both parents'
`m0_mean` to −0.5 in the emitted record; both endpoints must show `m0_test_readable False`
and `"ref m0 ≤ 0"` in the reason and must stop.
`test_resume_does_not_rescore_parents_or_duplicate_their_records` runs the same pilot
twice; the resumed run must call `score_model` exactly three times (the three do-nothing
checks), leave exactly one integrity record each for B and P, and still write the reset
receipt (`rows == 2`). The existing stop-rule test now also asserts
`pilot_stop_triggered is True`.

**Fails before.** On e860fa10 the missing-record test dies with `KeyError: 'nll'`; the
ref-m0 test measures the sign inversion (FWD-16 m0 −0.101 against a −0.5 reference is
`IMPAIRED=False`) and the old run exits 0; the resume test measures five `score_model`
calls and duplicate parent records.

## Item 3 — Runner, the k = 16 seam

**Fix.** `check_architecture(base, post, n_layers, fresh=None)` now compares
`rms_norm_eps`, `rope_theta`, `rope_scaling` and `hidden_act` (plus the previous keys)
across base, post and, when given, the fresh model, and checks the layer count of all three.
`build_graft` calls it with the fresh model it just created, so the production path is the
three-config check. `build_graft` also compares `named_buffers()` across fresh/base/post:
the sets must match and every buffer (rotary `inv_freq` and `original_inv_freq` on this
transformers) must be `torch.equal`; otherwise it raises with the buffer's name. Buffers are
not copied from a donor, so this is the seam that would otherwise mix two rotations.

**Tests.** `test_check_architecture_compares_the_three_configs_and_the_seam_keys` mutates
each of the four keys on post in turn (and then on the fresh model) and requires a
`RunnerError` naming the key; the untouched three-config call passes.
`test_build_graft_requires_identical_rotary_buffers_across_the_parents` adds 1.0 to the
post's `model.rotary_emb.inv_freq` in place and requires `build_graft` to raise naming the
buffer.

**Fails before.** On e860fa10 the three-config call has no `fresh` parameter (TypeError) and
the graft builder ignores buffers (`DID NOT RAISE SystemExit`).

## Item 4 — Scorer, `Pair.flags` fails closed

**Fix.** `flags()` now builds an `unreadable` list and `readable` is True only when the
model is not BROKEN/IMPAIRED **and** that list is empty. The list gets: the model's own
`record_problems(model)` (missing record, nll, m0, or any frame's mass); for a non-parent,
a missing reference-parent record or one with `record_problems`; a missing NLL ceiling
(B or P has no nll); and a reference parent whose m0 is ≤ 0, because the m0-impairment test
then has no readable sign (the same bug 2b rule, applied in the scorer). The reason becomes
`not readable: …`. Parents are exempt from the reference and m0 clauses (they have no
reference).

**Tests.** `test_flags_fail_closed_on_a_partial_integrity_record` strips REV-4's nll
(`readable False`, `receipt_problems == ["no nll"]`, 223.1 not read) and, separately, FWD-4's
AP mass (`readable False`, `no mass for AP`, 223.2 not read).
`test_flags_fail_closed_when_the_reference_parent_is_missing` deletes B's record: FWD-4 and
FWD-16 are unreadable with `reference parent B` in the reason and 223.2 is not read.

**Sabotage.** `_broken_scorer` copy replaces `unreadable = []; if problems:` with
`if False and problems:` (the fix undone); the partial-record fixture then reads clean and
223.2 is **held**, which the test asserts. The tracked scorer is asserted unchanged.

**Fails before.** On e860fa10 both tests read the model as clean (223.1/223.2 held).

## Item 5 — Scorer, 223.W3 and a `missing` seed

**Fix.** After the per-seed outcomes are built, any `missing` seed returns
`pred("not read", …)` listing all three outcomes and saying that W3 needs a complete receipt
for every seed; the two-of-three count is not read. The reason still carries `k`, `seeds`
and `crossing`, so the per-seed print remains.

**Test.** `test_w3_missing_or_incomplete_receipt_is_missing_not_clean` (changed): a deleted
seed record (s2 and s3 IMPAIRED) must now be **not read**, not held; the incomplete case
(nll and AP mass stripped from s2) must also be not read, with `s2 missing` in the reason.
The per-seed outcome assertions from fold r1 are unchanged.

**Sabotage.** `_broken_scorer` copy with `if False:  # deliberate break` restores the old
behaviour; the missing fixture then reads **held**, which the test asserts.

**Fails before.** On e860fa10 the missing-record case is `held`.

## Item 6 — Nits

- **`withdrawal()` non-finite share.** New `finite_share(iv)` requires point, lo and hi to be
  finite; a seed with a non-finite share is `readable: False` (and carries `finite: False`),
  so it cannot count toward the two readable seeds. Test
  `test_withdrawal_treats_a_non_finite_share_as_not_readable` builds a real `Pair` from the
  happy fixture and patches one NOISE-REV-4 seed's `share_iv` to a NaN point: that seed is
  not readable, `n_readable == 2`, `too_few` False. On e860fa10 it counts as readable
  (`n_readable == 3`).
- **`decomposition()` needs a readable REV(4).** It now returns `{"read": False, "reason":
  "REV(4) is not readable (…)"}` when `pair.readable("REV-4")` is false, before the OUTSIDE
  check. Test `test_decomposition_is_not_read_for_a_broken_rev4` makes REV(4) BROKEN (AP mass
  0.01) and requires no decomposition and "not read:" in SCORECARD.md; the parent scorer
  computed it. The OUTSIDE test is unchanged.
- **W4's parent-span descriptive line.** The handler now records a per-style `verdict`, and
  the parent-span line says `"not read: <reason>"` when its crossing is not read (or when the
  D′ zero crossing its difference needs is not read) instead of defaulting to "would fail".
  The not-read return prints only the not-read styles' own reasons, which now name the
  failing crossing and its reason (`the same-head S crossing is not read: …`, `the D′ zero
  crossing is not read: …`); the SCORECARD rows print the same reasons. Test
  `test_w4_parent_span_line_says_not_read_when_its_crossing_is_not_read` builds REV(16) S =
  1.85 (same-head crossing k=2, parent-span crossing k=4), REV(2) D′ = −0.6 (D′ zero
  crossing k=2) and REV(4) BROKEN (blocks the parent-span crossing at 4): the style reads
  "failed" with difference 0 and the reason carries `parent-span S crossing k=4` and
  `not read: REV-4 BROKEN in AP`. On e860fa10 the line says "would fail".
- **W1 under gate 4: left as is.** W1 remains exempt from gate 5 only; REV(16) failing gate
  4 makes the whole REV sweep not read and W1 with it. This is recorded as REPORT.md design
  reading 15.

## Item 7 (DS r2 F1) — REPORT reading 9 said the pilot exits 0

**Fix.** `REPORT.md` reading 9 now says the pilot's endpoint check is enforced by the pilot:
it records `pilot_endpoint` and `pilot_stop_triggered` in PAIR-DONE and exits non-zero, so a
pipeline or Colab cell stops; it also states that a missing/incomplete record or a reference
m0 ≤ 0 makes an endpoint not certifiable and stops.

**Test.** `test_report_readings_match_the_shipped_pilot_and_crossing_behaviour` reads
`REPORT.md` and requires `"the pilot exits 0"` absent and `"exits non-zero"` present. It is
red on e860fa10's REPORT.md.

## Item 8 (DS r2 F2) — the descriptive `rev_25` crossing was non-strict

**Fix.** `Pair.summary`'s `crossings["rev_25"]` is now `self.crossing("rev", LEVEL_25,
strict=True)`, the same rule 223.W3 reads, so SCORECARD can no longer print a `rev_25` k
that the W3 verdict did not use.

**Test.** `test_rev_25_summary_crossing_is_strict` builds the exact-0.25 fixture (REV(2)'s
share is exactly 0.25, REV(4) 0.75, noise broken at k=4): `crossings.rev_25["strict"] is
True`, its k is 4, and 223.W3's detail k is 4. On e860fa10 the summary reads k=2 with
`strict` absent.

## Item 9 (DS r2 F3) — a pilot file concatenated into a full one

**Fix.** `check_generations` now also collects every PAIR-INFO's pair and `pilot` flag and
refuses (`SystemExit`) a pair that has PAIR-INFO rows from both a pilot and a full run,
mirroring the runner's RowStore refusal. It runs before any pair or scorecard output is
built.

**Test.** `test_scorer_refuses_a_pilot_file_concatenated_into_a_full_one` writes a full
fixture and a pilot fixture for the same pair, concatenates the two files verbatim
(including both PAIR-INFO and PAIR-DONE rows), and requires a `SystemExit` whose message
names PAIR-INFO and pilot, with no `scorecard.json` written. On e860fa10 the last PAIR-INFO
wins, the pair turns "pilot", and the call returns a card.

## Item 10 (DS r2 F4) — REPORT reading 4 on a zero denominator

**Fix.** The last sentence of reading 4 now says a zero or missing denominator makes that
share "not read" (`censored: false`, "no crossing at or after it can be certified"), and
that right-censored is reserved for a crossing that never reaches its level.

**Test.** The same doc test requires `"for a zero/undefined denominator"` absent and
`"not a censored crossing"` present; it is red on e860fa10's REPORT.md.

## Suite

Command (from the worktree root):

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part223/test_part223.py -q -p no:cacheprovider
```

**66 passed, 0 failed in 232.84 s (0:03:52).**

The fails-before run used `/tmp/r2-old`: `git show e860fa10:part223/run223.py`,
`score223.py` and `REPORT.md` copied beside the new `test_part223.py`, with `pins.json`,
`part222/items.json` and the wikitext fixture. **18 of the round-2 tests are red there**:
the 15 new tests plus the three changed ones (W3 missing, the pilot-stop exit, and the tiny
end-to-end). Per item: 1 (TF32 + reset groups), 2 (2a, 2b, resume), 3 (two), 4 (two),
5 (one), 6 (three), 7/10 (the doc test), 8 (one), 9 (one). The new-tree run of the same
selection is green.

## Files touched

- `part223/run223.py` — TF32 + PAIR-START flags; `batch_jobs`/`reset_replay_jobs` and the
  reset receipt's group replay; `check_architecture`'s seam keys and three-config check;
  `build_graft`'s buffer assertion; `integrity_flags` and `pilot_endpoint_reading`;
  `load_stored_scores`; resume skips for the parents and the knowledge gate;
  `pilot_stop_triggered` in PAIR-DONE.
- `part223/score223.py` — `finite_share`; `check_generations` PAIR-INFO pilot/full refusal;
  `Pair.flags` fails closed; `withdrawal` finite shares; `rev_25` strict;
  `p_223_w3` missing-seed not read; `p_223_w4` parent-span "not read" and per-style reasons;
  `decomposition` readable gate; render reasons.
- `part223/test_part223.py` — 15 new tests and the three changed ones, plus two scorer
  sabotages (items 4 and 5).
- `part223/REPORT.md` — readings 4, 6, 9 and 13 corrected; readings 15 (W1 under gate 4)
  and 16 (reset batches/TF32/buffers) added.
- `part223/REPORT-fold-r2.md` — this report.

Nothing was committed.

## BLOCKERS

None. No commit; the worktree holds the changes for the caller to review.

## SELF-ASSESSMENT

- No CUDA device is available on this box. The TF32 path is exercised by calling
  `configure_numerics(torch.device("cuda"))` on a CPU torch build (the backend flags are
  writable there), and the reset-group behaviour is measured on CPU; the actual CUDA
  numerics (TF32 off, same-batch replay reproducing the first pass bit-for-bit) can only be
  confirmed on the L4.
- The "three configs" in item 3 are base, post and the fresh model `build_graft` creates
  from the base's config; that is the only third config in the runner. `rope_theta` does not
  exist as a top-level attribute in this transformers version (`rope_scaling` carries it),
  so the `rope_theta` comparison is a `getattr(..., None)` no-op there; `rope_scaling` does
  the work.
- `integrity_flags`' incomplete-record branch (`known: False`) is not exercised by a real
  run (the runner only writes complete records); the unit-level behaviour is covered by the
  `pilot_endpoint_reading` path in the missing-record lean pilot.
- The resume test proves "not re-scored" by counting `score_model` calls; the parents are
  still loaded from disk and the do-nothing checks still run, as they must.
- `--batch` is not part of PAIR-START's generation keys, so a resume that changes
  `--batch` is not refused. The reset receipt rebuilds the first pass's groups from the
  current `--batch`; with a changed value those are not literally the batches the first
  process used. On CPU this changes nothing and the receipt still passes; on CUDA the
  pre-existing do-nothing comparison against stored parent rows already assumes the same
  batching, so recording the batch would be the natural follow-up if resumes ever change
  it. The number used is recorded in `reset["batch"]`.
