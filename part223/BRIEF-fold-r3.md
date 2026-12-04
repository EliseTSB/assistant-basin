# Part 223 fold r3: Alden's exact-code hold (council open-part223-graft-2026-12-03 #35, 2026-12-04 10:53 CT)

You work in `/home/elisepc/green/worktrees/part223` (branch part223-design, HEAD 8f7c49d2). Files: `part223/run223.py`,
`part223/score223.py`, `part223/test_part223.py`. Do NOT change any registered scientific rule, bar, estimator, prediction
or donor mapping. Do NOT commit (the sandbox cannot write the git dir); leave the working tree changed, Claude commits.
Run tests with `/home/elisepc/neuron-probe/.venv/bin/python -m pytest part223/test_part223.py -q -p no:cacheprovider`
from the worktree root. No model downloads, no GPU, no network.

Alden's hold, verbatim:

> 1. **Pilot endpoint integrity still fails open on partial and nonfinite values.** `run223.py:1093–1165` tests that `mass` is nonempty and silently skips a missing frame median. Healthy parent + otherwise healthy FWD/REV endpoint missing only AP certifies as clean in the pilot, while the full scorer rejects it. NaN NLL, m0 and all frame medians certify as clean in both pilot and scorer (`score223.py:445–558` checks for `None`, not finite). Numerical failure in the crossed endpoint is exactly what the pilot is supposed to catch. Validate all four finite probability medians, finite NLL/m0 and complete reference/ceiling (including the second parent NLL), with positive ref m0. Use one validation rule if practical. W3 must count incomplete/nonfinite receipts as unavailable, not clean; test the actual PAIR-DONE stop and exit for missing AP and NaN, with a healthy control.
> 2. **Resume can mix batch/runtime settings and relabel reset replay as first-pass parity.** `run223.py:875–877,1217–1227,1487–1494` does not bind batch/device/TF32 in VERSION_KEYS; even though CUDA flags are logged, the replay recomputes first-pass groups from today's `args.batch`. RowStore accepted my batch-8 CUDA/TF32-off receipt as batch-1 CPU/TF32-on. This especially matters if the L4 session is resumed at smaller batch after memory pressure; keeping old rows makes the same-batch claim false. Pin batch, device and effective numerical settings on resume (or require a fresh output directory when they change), and add a red mismatch fixture. A related scorer hardening: `check_generations` accepts missing `code_sha256` even with an expected digest; bind the required start/info records rather than skipping absent hashes.

What to deliver:
1. ONE shared validation function for an endpoint receipt (all four frame probability medians present and finite, NLL and m0
   finite, reference and ceiling complete including the second parent NLL, ref m0 > 0), used by BOTH the pilot check in
   run223.py and the scorer in score223.py. W3 counts a receipt that fails it as unavailable, never clean.
2. Tests: (a) pilot PAIR-DONE stop and exit code with an endpoint missing only AP -> not clean; (b) same with NaN NLL, NaN m0,
   NaN frame medians -> not clean; (c) a healthy control -> clean; (d) scorer rejects the same bad receipts.
3. Resume binding: batch, device and the effective numerical settings (TF32 flags, dtype) go into the version binding so a
   RowStore refuses rows written under different settings (or the run demands a fresh output dir). A red mismatch fixture
   (batch-8 CUDA TF32-off rows resumed as batch-1 CPU TF32-on -> refused) and a green same-settings control.
4. `check_generations`: when an expected code digest is given, a record missing `code_sha256` fails; the required start/info
   records must be present.
5. Sabotage check: for each new test, show it is RED on the old code (revert your change in a scratch copy or with
   `git stash` on a COPY of the file, never on the tree another process reads) and GREEN after. Record each red/green pair.

Report in `part223/REPORT-fold-r3.md`: SUMMARY (what changed, file:line), FINDINGS (each test with its red-on-old and
green-on-new evidence), BLOCKERS. Full suite count at the end.
