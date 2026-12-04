# Part 223 fold round 1 report

Brief: `part223/BRIEF-fold-r1.md`, against the registered design `PART223-DESIGN.md` at
ce894dcb. Two parent-control messages changed this round's plan and were acted on:
seq 1 (`w4-amendment-2026-12-04`) and seq 2 (`glm-f7-unpinned-rules`).

## SUMMARY

- Items 1–13 fixed in `run223.py`, `score223.py`, `test_part223.py` and `REPORT.md`; no
  prediction or threshold was changed. The reading-level choices this round needed (three
  scorer readings, plus the W4 amendment) are recorded as REPORT.md "Design readings"
  11–14.
- 223.W4 follows **Amendment 1 (dated 2026-12-04)**: the verdict reads the same-head S
  share, the parent-span share is descriptive, and Alden's amended fixture is a test.
- Item 14 (GLM F7 a–g) added: seven fixtures that each pin one frozen rule, each with a
  sabotage copy that turns it red.
- Every fix test was also run against the original tracked code (`git show HEAD:` copies
  of `run223.py`/`score223.py` in a scratch tree): all 15 failed there and all pass here.
- Full suite: **51 passed, 0 failed** (390 s; see the end of this report)
- No commit, no GPU, no real model weights.

## W4 Amendment 1 (control message seq 1, acted)

223.W4 is now implemented as the amendment asks, not as the original brief's wording
alone:

- REV only, per style. The S share at k is the **same-head** share
  `(S_REV(k) − S_P) / (S_REV(16) − S_P)`, a ratio of item means through `boot_ratio`
  (numerator and denominator resampled together).
- A style is readable only if the same-head span `S_REV(16) − S_P` has a 95% lower bound
  above 0.5 nats **and** REV(16) is complete and readable (not BROKEN / IMPAIRED).
- The first S crossing is the first k whose point estimate reaches 50%, by the same
  first-crossing rule (an earlier BROKEN/IMPAIRED model blocks it). D′ remains the
  absolute zero crossing (first k whose 95% upper bound is below 0). Held/failed is
  unchanged: held iff the S crossing is at least 2 layers before the D′ crossing.
- The parent-span share `(S_REV(k) − S_P) / (S_B − S_P)`, also a ratio of item means, is
  printed beside it descriptive only, with its own crossing and a "would hold / would
  fail" line. The FWD side stays descriptive.
- Alden's fixture is `test_w4_amendment_alden_fixture_same_head_fails_parent_span_would_hold`:
  S_P=0, S_B=1, S_REV(16)=3, S_REV(2)=0.6, S_REV(4)=1.8, D′ zero crossing at k=4. The
  amended same-head share crosses at k=4, so W4 **fails**; the parent-span share crosses
  at k=2 and the reason prints "parent-span S crossing k=2, difference 2, would hold —
  descriptive only". On the original code this fixture returns **held**, so the test is
  red before the amendment.

## Item 1 — DS F1 (High): `noise_delta` mixed devices

**Fix.** `noise_delta` now builds the direction on the CPU and moves the *delta* to the
CPU before the arithmetic (`delta.cpu()`), so no operand mixes devices; `build_graft`
already moves the returned delta to the parameter's device. A meta tensor cannot be moved
to CPU (PyTorch: "Cannot copy out of meta tensor; no data!"), so when the inputs are meta
the CPU direction is moved to the tensor's device instead and the arithmetic stays
single-device. Both branches (row-wise embedding and whole-tensor) are covered.

**Test.** `test_noise_delta_never_mixes_devices_with_meta_parents` calls the real
`noise_delta` with the parents' embedding and layer tensors on the `meta` device (the CPU
box's stand-in for CUDA) and asserts a meta result; it also re-checks the CPU row-norm
invariant. On the original code it raises `RuntimeError: Tensor on device meta is not on
the expected device cpu!` (row-wise) / `NotImplementedError` (whole-tensor), so it fails
before and passes after.

**Sabotage.** `_sabotaged_run223` writes a copy with `return direction * norms` replaced
by `return gv / gn * norms` (the fix undone); the same meta call then raises
`RuntimeError`, which the test's `pytest.raises` pins. (The tracked file is asserted
unchanged by `_sabotaged_run223`.)

## Item 2 — DS F2 = GLM F1 (High): 223.W4's S-share estimator (as amended)

**Fix.** New `Pair.s_share_parts` / `Pair.s_share` compute the S share as a ratio of item
means through `boot_ratio`; the per-item `all(abs(d) > 1e-12)` guard is gone (the span gate
guards the pooled denominator). Following Amendment 1, W4's verdict reads the same-head
share; the parent-span share is descriptive.

**Test.** `test_w4_s_share_is_ratio_of_item_means` builds 60 items whose per-item same-head
S span is 4.5 on half and 0.02 on half, with the REV(2) S share 0.60 on the first half and
0.05 on the second (ratio of means 0.598, mean of per-item ratios 0.325), and REV(4) at
0.55 with D′ zero-crossing at k=4. The amended scorer reads the ratio of means (crossing
k=2, W4 held); the original mean-of-ratios gives crossing k=4 and W4 failed. The test also
asserts the printed share at k=2 is 0.598, not 0.325.

**Sabotage.** `_broken_scorer` writes a copy replacing the W4 same-head share with
`boot_mean([n / d ...])` (the fix undone); W4 turns **failed**, which the test asserts.

## Item 3 — DS F3: pilot/generation discipline in the scorer

**Fix.** `Pair.__init__` drops every row (and MODEL-INTEGRITY record) whose `pilot` flag
does not equal the pair's. `check_generations(records, expected)` refuses a file whose
PAIR-START/PAIR-INFO records for a pair carry more than one `code_sha256`, and — when the
scorer sits beside its runner (`main` hashes `run223.py`) — one that differs from that
runner's hash. `score()` accepts an explicit `expected_code_sha256` for tests.

**Tests.** `test_pilot_rows_appended_to_a_full_file_change_nothing` appends a pilot file's
rows (REV(4) share 0.04) after a full file's rows; 223.1 stays held (the original reads the
appended rows and turns it failed). `test_generation_records_must_agree` refuses two
different PAIR-START hashes, accepts two copies of one hash, and refuses a hash that
differs from an explicit expected hash; the original scorer does not read PAIR-START at
all, so the refusal never happens and the test is red.

## Item 4 — DS F4: 223.W3 "missing" seeds

**Fix.** `Pair.record_problems` reports a missing record, a missing `nll` or `m0_mean`, or
a missing median for any of the four frames' mass. `p_223_w3` labels such a seed
`missing`, never `clean`, and it cannot count toward the two BROKEN/IMPAIRED seeds.

**Test.** `test_w3_missing_or_incomplete_receipt_is_missing_not_clean` deletes one broken
seed's record (original: `clean`) and, separately, strips `nll` and one frame's mass from
another seed's record (original: `clean`); both must be `missing`.

## Item 5 — DS F5: one scorecard for both pairs

**Fix.** `score()` accepts one path or a list of paths, merges their rows and records, and
writes one `scorecard.json`/`SCORECARD.md`; `out_dir` defaults to the first file's
directory. `main` takes `rows` as `nargs="*"` and documents the command. REPORT.md's
command lines now score both files with `--out results/part223`.

**Test.** `test_one_scorecard_from_both_pairs_rows_files` scores an instruct-only fixture
and an sft-only fixture together: one card with both pairs, 223.1 and 223.6 both held,
`scorecard.json` in `--out`, and the default output beside the first file. The original
`score()` takes one path (a list raises `TypeError`), so the test is red.

## Item 6 — DS F6: 223.W3 crosses strictly above 25%

**Fix.** `Pair.crossing(..., strict=True)` compares `point > level`; 223.W3 uses it.
223.3/223.W2 keep `>= 50%`.

**Test.** `test_w3_crossing_is_strict_at_25_percent`: jitter 0, REV(2)'s share exactly
0.25 = 0.5/2.0 (binary-exact D′ 1.5 against a 2.0 denominator), REV(4) 0.75; the
NOISE-REV(4) seeds are BROKEN and the NOISE-REV(2) seeds clean. The strict walk reads
k=4 (W3 held); the original `>=` walk reads k=2 and W3 failed.

## Item 7 — DS F7 = GLM F3: the missing descriptive prints

**Fix.** W4 details now carry the same-head S share (and its crossing) beside the
parent-span one; each pair prints a `w4_fwd_descriptive` block (FWD S share, same-head S
share, both crossings, and the mirrored FWD D′ zero crossing, no verdict); and each pair
prints an `anchor_comparison` table with B/P/REV(4)/FWD(4) D′ and parent-span shares under
`Answer:` (the runner scores those rows; the within-head endpoint is not scored under the
anchor — see REPORT.md reading 12). SCORECARD.md renders all three.

**Test.** `test_w4_prints_same_head_share_fwd_side_and_anchor_table` asserts the new
detail keys and the three rendered sections; the original W4 detail has none of them, so
it raises `KeyError`.

## Item 8 — DS F8 = GLM F3.4: the decomposition is not read when REV(4) is OUTSIDE

**Fix.** `decomposition()` returns `{"read": False, "reason": ...}` when REV(4) is OUTSIDE,
and the scorecard prints "not read".

**Test.** `test_decomposition_is_not_read_for_an_outside_rev4` makes REV(4) share 160%:
the original decomposition prints Δuptake anyway; the fixed one reports not read.

## Item 9 — DS F9: REPORT.md wikitext provenance

**Fix.** REPORT.md now says `wikitext-passages.json` is added by the build commit and
matches the raw wikitext-103 test text — 27 of 50 strip-equal to the cached pre-tokenized
v1 split and 23 differing only where that split has `<unk>` and the file has the raw word
— instead of "was already present". I reproduced the token-level check against the cached
`Salesforce/wikitext` `wikitext-103-v1` test parquet: 27 passages are token-equal to a row
of the split, 23 are equal with `<unk>` substituted on the parquet side, 0 are unmatched,
and the matched rows are in increasing order (the file is the raw variant, not the
pre-tokenized one).

**Test.** `test_report_states_the_wikitext_provenance` reads `REPORT.md`; the original
text says "was already present", so it is red.

## Item 10 — DS F10 = GLM F2: 223.W1 is not blocked by gate 5

**Fix.** `p_223_w1` calls `ready(sweeps=("rev",), anchor=False)`; gate 5's stated
consequence covers share predictions, and W1 is a sign claim.

**Test.** `test_w1_sign_claim_is_read_when_gate5_fails`: gate 5 fails (base anchor D′
+0.4) while REV(4)'s per-style intervals are positive; 223.1 is not read, 223.W1 is held.
The original reads W1 as "not read".

## Item 11 — GLM F4: RowStore newline before the first append

**Fix.** `RowStore.__init__` records `needs_newline` when the file is non-empty and does
not end in a newline (but its final line parses); the first `emit` writes the missing
newline before its row. The torn-line truncation path clears the flag.

**Test.** `test_row_store_appends_a_newline_before_the_first_append` writes one valid row
without a trailing newline, emits a second, and requires two parseable lines; the original
glues them into one unparseable line. It also re-checks that a torn final line is still cut
before the append.

## Item 12 — GLM F5: `default_entry("MID-FWD")`

**Fix.** `default_entry` sends `MID-FWD` to sweep `fwd`, reference `B` (MID-REV and
MID-REV-bEMB keep sweep `rev`, reference `P`).

**Test.** `test_default_entry_mid_fwd_is_a_forward_graft` asserts the four fallback
classifications; the original returns sweep `rev` for MID-FWD.

## Item 13 — GLM F6: the pilot stop rule exits non-zero

**Fix.** When FWD(16) or REV(16) is BROKEN or IMPAIRED on the pilot, the runner still
writes PAIR-DONE with `pilot_endpoint`, then raises `RunnerError` (a non-zero exit). A
pipeline or Colab cell stops.

**Test.** `test_pilot_stop_rule_exits_non_zero_after_pair_done` runs a lean pilot (four
arms, two pilot items) with `integrity_flags` patched to mark the endpoints BROKEN; it
requires `SystemExit` containing "STOP RULE" and a PAIR-DONE row with
`pilot_endpoint["FWD-16"]["broken"] is True`. The original returns rc 0, so the test is
red.

## Item 14 — GLM F7 (a)–(g): frozen-rule pins (control message seq 2, acted)

Each fixture is constructed so the named clause is load-bearing, and each has a
`_broken_scorer` copy that undoes the clause and must go red.

| # | Test | Red under the sabotage |
|---|---|---|
| a | `test_223_1_and_6_lower_bound_clause_is_pinned` — 223.1/223.6 share point 55%, 95% LB ≈ 21% → failed | remove `and iv["lo"] >= 0.3` from 223.1 → held |
| b | `test_223_2_point_clause_is_pinned` — FWD(4) point 35%, 95% UB ≈ 37% → failed | remove `and iv["point"] <= 0.3` → held |
| c | `test_223_w2_three_layer_gap_is_inconclusive` — FWD crossing 4, REV crossing 1 → inconclusive | make `diff <= 3` held → held |
| d | `test_223_4_noise_band_edges_are_pinned` — seed +22% → 223.4 failed; +18% → held | `NOISE_BAND = 0.25` → +22% guarded as held |
| e | `test_223_v1_band_edge_is_pinned` — REV(0) share +27% → 223.V1 failed | `V1_BAND = 0.30` → held |
| f | `test_first_crossing_cannot_skip_a_broken_earlier_model` — BROKEN REV(2), crossing at k=4 → 223.3/223.W2/223.W3 not read | crossing returns `"read": True` ignoring blockers → 223.3 reads |
| g | `test_withdrawal_with_fewer_than_two_readable_noise_seeds` — two BROKEN seeds → 223.4 failed and 223.1/2/3/5/8/V2 not read | `too_few = False` → 223.1 held |

All seven run twice (good scorer and sabotaged copy) inside the suite. Their fixtures pass
on the original scorer too (they pin rules the original already implemented); the
sabotages are what proves the pins bite.

## Suite

Command (from the worktree root):

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part223/test_part223.py -q -p no:cacheprovider
```

**51 passed, 0 failed, in 390.37 s (6 min 30 s)**, exit 0. The suite includes the tiny
end-to-end (`test_tiny_pilot_end_to_end`), which runs the real `run223.py --pilot` CLI on
two tiny random OLMo 2 parents and scores the result. (The tiny endpoints trip the
design's stop rule on this CPU box — FWD(16)'s mean m0 falls below half the reference
parent's — so the run exits non-zero *after* writing PAIR-DONE; the test asserts that
exit is the stop rule and then checks every row, the integrity records and the pilot
scorecard. The stop rule itself is exercised deliberately by
`test_pilot_stop_rule_exits_non_zero_after_pair_done`.)

The fails-before check: `git show HEAD:part223/run223.py` and
`git show HEAD:part223/score223.py` were copied into a scratch tree with the new test file
and the original REPORT.md; the 15 fix tests (items 1–13, plus the amendment and the
wikitext doc test) all failed there. On the fixed tree all pass.

## BLOCKERS

None. No commit was made; the worktree holds the changes for the caller to review.
