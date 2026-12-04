# Part 223 build, fold round 1

Fix every finding below in `part223/run223.py`, `part223/score223.py`, `part223/test_part223.py` and `part223/REPORT.md`
against the registered design `PART223-DESIGN.md` (ce894dcb). The two reviews are beside this file:
`REVIEW-ds-r1.md` (complete) and `REVIEW-glm-r1-partial.md` (GLM ran out of time; its findings section is complete
enough to act on). Change NO prediction, threshold or reading rule. Where a fix is a reading the design leaves open,
say so in REPORT.md under "Design readings".

Every fix gets a test that FAILS on the current code and passes after (state which in REPORT.md), and for the two High
findings also a sabotage (copy of the tracked file with the fix undone turns that test red).

1. **High (DS F1):** `noise_delta` mixes devices; NOISE-REV dies on CUDA. Compute on CPU (the delta is moved to the
   param's device in build_graft) and test with parents on a non-CPU device (`meta` works on a CPU box).
2. **High (DS F2 = GLM F1):** 223.W4's S share must be a ratio of item means through `boot_ratio`, like every other
   share; drop the per-item nonzero guard (span_ok guards the pooled denominator). Fixture with varying per-item
   denominators where the two estimators give different W4 verdicts.
3. **DS F3:** the scorer must use only rows whose `pilot` flag matches the pair's, and refuse a file whose PAIR-START
   generation records disagree (more than one code_sha256 for a pair, or one that differs from the scorer's expected
   runner hash if that is available; at minimum the first). Test: pilot rows appended to a full file change nothing.
4. **DS F4:** 223.W3: a seed with no integrity record (or one missing any frame's mass, nll or m0) is outcome `missing`,
   never `clean`.
5. **DS F5:** one scorecard for both pairs: `score223.py` accepts several rows files (both pairs' rows.jsonl) and writes
   one scorecard (path given by `--out`, default beside the first file). Update REPORT.md's commands.
6. **DS F6:** 223.W3 crossing at share strictly greater than 25% (the design says "exceeds"); 223.3/W2 stay ≥ 50%.
7. **DS F7 = GLM F3 (1-3):** print the same-head S share `(S_REV(k) − S_P)/(S_REV(16) − S_P)` beside W4's, the FWD-side
   S/D′ crossing comparison (descriptive), and a table of REV(4) and FWD(4) D′ and shares under `Answer:` (the runner
   already scores those rows).
8. **DS F8 = GLM F3.4:** the A′/U decomposition is not read when REV(4) is OUTSIDE.
9. **DS F9:** REPORT.md: the wikitext file is added by the build commit (not "already present"); state it matches the
   raw wikitext-103 test text (23 of 50 differ from the pre-tokenized v1 split only where that split has `<unk>`).
10. **DS F10 = GLM F2:** 223.W1 is a sign claim, not a share: `ready(sweeps=("rev",), anchor=False)`.
11. **GLM F4:** RowStore: if a non-empty rows file does not end with a newline, write one before the first append.
12. **GLM F5:** `default_entry("MID-FWD")` → sweep fwd, reference B.
13. **GLM F6:** when the pilot stop rule fires, exit non-zero (after writing PAIR-DONE).

Then run the whole suite and report the count; run the tiny end-to-end. Commit nothing; report in
`part223/REPORT-fold-r1.md` with a SUMMARY, each item's fix, test, and sabotage result.
