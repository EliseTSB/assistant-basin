# Part 223 fold r3 — Alden's exact-code hold

Worktree `/home/elisepc/green/worktrees/part223` (branch `part223-design`, base `8f7c49d2`),
2026-12-04. Nothing was committed. No registered scientific rule changed: the BROKEN
(`m < 0.1 * r`), IMPAIRED NLL (`nll > max(NLL_B, NLL_P) + 0.5`), m0 (`m0 < 0.5 * ref_m0`),
crossing, estimator and donor-mapping rules are untouched. The change is the completeness /
finiteness gate around them that Alden asked for, plus the resume binding and the
`code_sha256` binding.

## SUMMARY

1. **ONE shared endpoint-receipt rule**, defined once in `score223.py`:
   - `receipt_problems(receipt)` — `part223/score223.py:264`. Own record only: `nll` present
     and finite, `m0_mean` present and finite, and a present, finite median pair mass for all
     four frames (`NONE`, `A`, `U`, `AP`). `None` → "no …", a present non-finite value →
     "non-finite …" (NaN/inf), so both fail.
   - `nll_ceiling_of(nll_reference, nll_second_parent)` — `part223/score223.py:300`.
     `max(both) + 0.5`, or `None` unless **both** parent NLLs are finite; the second parent's
     NLL can no longer be silently dropped by `max()`.
   - `endpoint_receipt_problems(receipt, reference, nll_ceiling, ref_m0, reference_name=None)`
     — `part223/score223.py:313`. The endpoint rule: own receipt passes `receipt_problems`;
     the reference parent's receipt passes it too; reference m0 is finite and **> 0**; the
     ceiling is present and finite. It returns the failing reasons, `[]` when clean.
   - Both files call this same object: `run223.py` imports `score223` (`part223/run223.py:84`,
     with `HERE` added to `sys.path` because `python -I` keeps the script directory off it)
     and uses it in `integrity_flags` (`part223/run223.py:1110`); the scorer uses it in
     `Pair.flags` (`part223/score223.py:615`) and `p_223_w3` (`part223/score223.py:1462`).
     A test asserts function identity, so a future edit that forks the rule is caught.

2. **Pilot fail-closed.** `integrity_flags` now returns `known: False` for a missing, partial
   or non-finite own receipt instead of the old "`nll is None` / `not mass`" test, and a
   complete record still goes through the shared endpoint rule. `pilot_endpoint_reading`
   (`part223/run223.py:1175`) treats any receipt problem as not certifiable and folds it into
   `readable`, so the existing PAIR-DONE stop/exit path fires. `nll_ceiling` at
   `part223/run223.py:1460` is now built by `nll_ceiling_of`, so a NaN on either parent makes
   both endpoints uncertifiable rather than poisoning only one comparison.

3. **W3 fail-closed.** `p_223_w3` now uses `pair.endpoint_problems(model)` (the same shared
   rule) instead of the own-record-only `None` check: a seed with a non-finite NLL, m0 or
   frame median, or one whose reference/ceiling cannot back it, is outcome `missing` and W3 is
   not read — never "clean" and never counted toward the two-of-three.

4. **Resume binding.** `VERSION_KEYS` now includes `batch`, `device`, `dtype`,
   `tf32_matmul`, `tf32_cudnn` (`part223/run223.py:888`); the PAIR-START version carries
   `batch=args.batch`, `device=str(device)`, `dtype="float32"` and both TF32 flags
   (`part223/run223.py:1265-1266`), and PAIR-INFO repeats them for provenance. The existing
   `RowStore._check_generation` therefore refuses a resume with different runtime settings
   before anything is re-scored; the reset receipt can no longer replay today's batch under
   the label "first-pass parity".

5. **`check_generations` binding.** With an expected digest, `part223/score223.py:349` now
   refuses a PAIR-START/PAIR-INFO record with no `code_sha256` (the old loop `continue`d),
   refuses a version record with no pair, and requires both PAIR-START and PAIR-INFO for every
   pair that carries a version record. Without an expected digest the old permissive path is
   unchanged, so the scorer's row-only use is unaffected.

6. One pre-existing test changed: `test_generation_records_must_agree`
   (`part223/test_part223.py:613`). Its control file carried PAIR-STARTs for `instruct` only,
   so the new "both required records per pair" clause fired for `sft` before the intended hash
   mismatch. The control now appends a PAIR-START for both pairs; the point of the test (two
   copies of one hash are one generation; a different expected hash is refused) is unchanged.

## FINDINGS — each new test, red on old code and green after

### Red methodology (and the parent-control check)

The first red run was against the unedited working tree before any implementation edit:
`15 failed, 2 passed, 66 deselected in 133.99 s` (`/tmp/red-fold-r3.txt`). After implementing,
I repeated the red run in a **real directory copy** (no symlinks; `find -type l` returned 0),
built from `git show 8f7c49d2:` for the two modules, per the parent's message:

```
sha256(run223.py copy)  = 8548aade81e4956650564a176cd436176af3ccf0cfeb1ed1c07f98358bea9746
sha256(8f7c49d2:part223/run223.py) = 8548aade…9746
sha256(score223.py copy) = 6d86e23614e44ac9810e3ff3b3e54ed9e4ae1f2f2230d69d76d52f9fda93054a
sha256(8f7c49d2:part223/score223.py) = 6d86e236…054a
python -I -B import in the copy:
  run223   /tmp/red-old-tree/part223/run223.py    8548aade…9746
  score223 /tmp/red-old-tree/part223/score223.py  6d86e236…054a
  has shared rule: False
```

The run there was `15 failed, 2 passed, 66 deselected in 102.16 s`
(`/tmp/red-old-tree-run.txt`); the two passes are explained below. Green after the fix:
`17 passed, 66 deselected in 102.45 s`.

### The tests

| # | Test (part223/test_part223.py) | Red on old code | Green after |
|---|---|---|---|
| 1 | `test_pilot_and_scorer_share_the_same_receipt_rule` (:1864) | `AttributeError: module 'run223' has no attribute 'receipt_problems'` | pass — `run223.endpoint_receipt_problems is score223.endpoint_receipt_problems` |
| 2 | `test_pilot_endpoint_receipt_missing_ap_stops_and_exits` (:1871) | `Failed: DID NOT RAISE SystemExit` — the old pilot skipped AP and certified clean | pass — real lean `run223.main`; PAIR-DONE written, `FWD-16.readable False`, reason contains `no mass for AP`, `REV-16` clean, `pilot_stop_triggered True`, `checks_passed True`, exit non-zero |
| 3 | `test_pilot_endpoint_receipt_healthy_control_is_clean` (:1896) | **passes on old code by design** — it is the control for #2/#4, not a defect test; old and new both certify a fully healthy receipt | pass — both endpoints `reason == "clean"`, no stop, `main` returns 0 |
| 4a | `test_pilot_endpoint_receipt_nonfinite_stops[nll]` (:1917) | `Failed: DID NOT RAISE SystemExit` | pass — stop, reason `non-finite nll` |
| 4b | `…[m0_mean]` | `Failed: DID NOT RAISE SystemExit` | pass — reason `non-finite m0` |
| 4c | `…[frame_medians]` | `Failed: DID NOT RAISE SystemExit` — `is None` let every NaN median through | pass — reason `non-finite mass` |
| 5a | `test_scorer_rejects_nonfinite_endpoint_receipts[nll]` (:1971) | `assert True is False` on `flags["readable"]` (old flags clean) | pass — unreadable, `non-finite nll`, gate 4 fwd fails, 223.2 not read |
| 5b | `…[m0_mean]` | same (`readable True`) | pass — `non-finite m0` |
| 5c | `…[mass]` | same (`readable True`) | pass — `non-finite mass for AP` |
| 5d | `…[second_parent_nll]` | same (`readable True`) — P's NaN NLL was dropped by `max()` even though P is not FWD(16)'s reference | pass — `NLL ceiling is unavailable (B or P has no finite nll)` |
| 6 | `test_scorer_rejects_endpoint_receipt_missing_ap` (:1944) | **passes on old code** — the scorer already rejected a missing AP mass; kept as the regression half of "the same bad receipts" so pilot and scorer are shown to agree | pass — unreadable, `no mass for AP`, 223.2 not read |
| 7a | `test_w3_nonfinite_receipt_is_missing_not_clean[nll]` (:2000) | `outcome == 'clean'`, `assert 'clean' == 'missing'` | pass — s3 `missing`, W3 not read, `s3 missing` in the reason |
| 7b | `…[m0_mean]` | same (`clean` → `missing`) | pass |
| 7c | `…[mass]` | same (`clean` → `missing`) | pass |
| 8 | `test_resume_refuses_changed_batch_device_or_numerics` (:2042) | `AssertionError: batch` — `'batch' in VERSION_KEYS` false; RowStore accepted every settings change | pass — batch-8 CUDA TF32-off rows resumed as batch-1 CPU TF32-on raise `SystemExit` naming `batch`, `device`, `tf32_matmul`, `tf32_cudnn`; identical settings resume |
| 9 | `test_resume_of_real_rows_refuses_a_changed_batch` (:2064) | the resumed batch-1 run ran again and hit the pilot STOP RULE (`'another generation' not in …`); the batch-8 rows were accepted | pass — refused as another generation, `batch` named, and `score_model` was called 0 times |
| 10 | `test_check_generations_requires_hashes_and_start_info` (:2088) | `Failed: DID NOT RAISE SystemExit` for both a PAIR-INFO with the hash stripped and a pair with no PAIR-START | pass — both refused; the control with both records and a matching digest scores (223.1 held) |

The two old-code passes (#3 and #6) are intentional controls: #3 is Alden's requested
healthy control for the stop tests (it has to be clean on both old and new code, otherwise
the negative cases would fail for an unrelated reason), and #6 is the half of "the scorer
rejects the same bad receipts" that the old scorer already handled. Every test that asserts
a *new* behaviour is red on the old code (15 of 17 cases).

### Notes on the red evidence itself

- #2 and #4 run the real `run223.main` lean pilot (`_lean_pilot`, four models, two items) and
  assert the actual PAIR-DONE row plus the non-zero `SystemExit`; the healthy/finite fields
  other than the injected defect are replaced with synthetic healthy receipts through
  `RowStore.emit`, because the tiny random model's own m0 can legitimately trip the design's
  stop rule. The rows, do-nothing checks and reset receipt still run for real, and
  `checks_passed` is asserted true.
- #9 runs a real lean pilot at batch 8, then resumes the same out directory at batch 1; the
  refusal happens in `RowStore.__init__` before any `score_model`, which the test asserts.
- The deliberate-break tests already in the suite (`_broken_scorer` needles) still pass; the
  `unreadable = []` / `if problems:` needle in `Pair.flags` was kept in place, and the
  `score223_open_flags` break still makes a partial receipt pass as designed.

## BLOCKERS

None.

## Full suite

`83 tests collected`. The final suite was run as two disjoint ID halves (every collected ID
exactly once) because a single foreground pytest invocation of this suite has been close to
the 600 s command cap (the first single run took 580.51 s):

- half A: **42 passed** in 175.24 s
- half B: **41 passed** in 326.87 s
- **83 passed, 0 failed** (502.11 s total)

Both halves were run after the final edit to the test file. The earlier single-invocation
run (`1 failed, 82 passed in 580.51 s`) is what exposed the old `test_generation_records_must_agree`
fixture lacking the sft PAIR-START; after the test-only fixture fix, the two halves pass.

`python -I -B part223/run223.py --help` and `python -I -B part223/score223.py --help` both
exit 0 after the sibling import change.
