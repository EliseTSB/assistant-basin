# Fold brief: Part 222 code, review round 1

Two cold reviews of `part222/run222.py`, `part222/score222.py` and `part222/test_part222.py` (commit b6be7a05) are at
`/home/elisepc/green/Journal/reviews/cheap-part222-code-ds-r1.md` and `.../cheap-part222-code-glm53-r1.md`. Read both
in full, then `PART222-DESIGN.md` (the registered contract; do not change it, PREDICTIONS.md, or any threshold).
Same rules as `part222/BRIEF-build.md`: work only in this worktree, no real weights, no GPU,
`/home/elisepc/neuron-probe/.venv/bin/python -I` for every Python run, do not commit. Write `part222/REPORT-fold-r1.md`
early, ending with SUMMARY, FINDINGS, BLOCKERS, and one line per item below saying what you changed and which test now
covers it.

Fold every finding:

1. DS F1: `p_222_2` requires gates 1 and 2 at both OLMo 3 SFT and Instruct, else "not read" naming the failed gate.
2. DS F2: a resumed stage must still run every code check. Run the capture and check forwards (ROLE-all == U,
   own-state, hook fires, TE readback, reset receipt) even when the measurement rows already exist, and only write
   `checks_passed: true` when the number of checked rows equals the number expected for the stage.
3. DS F3: version the rows. Write a STAGE-START row carrying sha256 of run222.py, items.json and pins.json, and the
   snapshot revision. On resume, refuse with a clear message if any of them differs from the rows already on disk.
   Never mix generations. The fix after a failed check is to delete that stage's rows, and the message says so.
4. DS F4 = GLM F2: net share numerator is `a − mean(rand)`.
5. DS F5: `check_close` fails on any non-finite value.
6. DS F6 = GLM F4: a torn last line is reported and skipped with a warning (only the last line, only if the file does
   not end in a newline). Any other unparseable line is a RunnerError. Skip the STAGE-DONE emit when one already exists
   for that (model, stage, pilot). The scorer handles the same torn tail the same way.
7. DS F7: the TE readback runs on one cell per style (four per stage), asserting exactly 0 on every blocked key.
8. DS F8: add a fixture with `checks_passed: false` and assert the stage is unreadable for 222.1, 222.3 and 222.11.
9. DS F9: jitter fixture items so intervals have width. Add a test that an unpaired numerator and denominator draw (in a
   copy of the scorer) changes a ratio's interval, so the suite can see pairing broken.
10. DS F10: SCORECARD.md prints a per-stage "222.6: all three seeds inside ±25%: yes/no".
11. DS F11: `status_line` says "readable (withdrawn)" for a withdrawn stage.
12. GLM F1: fix `test_222_1_fails_when_a_stage_did_not_run` to drop only olmo2/sft, and assert dpo and instruct are
    readable.
13. GLM F3: compare each stage's measured item set against its kept items. Any difference makes the stage fail
    gate 1 with an integrity reason, so no silent shrink. `Stage.find` returns None instead of raising KeyError, and
    p_222_2 then reports an integrity failure.
14. Mine (Journal Claude): the OLMo 3 tiny end-to-end smoke stays green with the role patch disabled. In bf16 on a tiny
    random model, U and A′ margins differ by less than the 2e-2 tolerance, so ROLE-all == U cannot fail there.
    (a) Run the OLMo 3 tiny smoke in float32 with the 1e-4 tolerance (a test-only override, not a change to the
    registered dtype).
    (b) The runner records, per stage, the share of ROLE-all rows where |m(U) − m(A′)| exceeds 10 × tolerance, and fails
    the code check if that share is under 50% ("the ROLE-all check had no power").
    (c) Add a test that makes the role patch a no-op in a copy of run222.py and confirms both tiny smokes go red.

Run the full suite and paste its output. Then run two sabotages by hand, each in a copy, never the tracked file:
the role patch as a no-op, and gate 1 forced true. Paste both outputs.
