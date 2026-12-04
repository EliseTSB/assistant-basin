# Part 223 build, fold round 2 (Vesper's code review, council open-part223-graft-2026-12-03 #30)

Base: e860fa10 (fold r1). Design: PART223-DESIGN.md (ce894dcb) plus PART223-AMENDMENT-1.md (W4; restated in
REPORT-fold-r1.md). Change NO prediction, threshold or reading rule. Every fix gets a test that FAILS on e860fa10 and
passes after (run the old code from `git show e860fa10:<file>` copies in a scratch tree); the two scorer fail-open
fixes also get a sabotage (copy with the fix undone → test red).

1. **Runner, CUDA numerics.** Disable TF32 explicitly at startup when the device is CUDA
   (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`) and record both flags
   in PAIR-START. The reset receipt must replay `kept[:8]` in the SAME batches the first pass used (same batch size and
   grouping), not batch 1. Test: the receipt's replay groups equal the first pass's groups.
2. **Runner, pilot stop rule.** Keep the shape (PAIR-DONE written, then non-zero exit) and add
   `"pilot_stop_triggered": bool` to PAIR-DONE. Bug 2a: a missing integrity record (`known: False`) must not crash
   (KeyError 'nll') and must STOP (treated as a failed endpoint), not pass as falsy. Bug 2b: in the pilot, if a
   reference parent's m0 is ≤ 0 the m0-impairment test cannot be read; report that endpoint as "not readable (ref m0 ≤
   0)" and stop, never let the sign invert the test. Minor: on --resume, parents B and P must not be re-scored or get
   duplicate MODEL-INTEGRITY records.
3. **Runner, k = 16 seam.** `check_architecture` also compares rms_norm_eps, rope_theta, rope_scaling and hidden_act
   across the three configs; `build_graft` asserts the fresh model's named_buffers (e.g. rotary inv_freq) equal the
   base's and the post's (they must be identical across parents; fail loudly if not).
4. **Scorer, Pair.flags fails closed.** readable = False whenever the model's integrity record has problems
   (`record_problems(model)` non-empty), or, for a non-parent model, its reference parent is missing or has record
   problems, or the ceiling is None. Tests: a partial record, and a missing reference parent, each make the model
   unreadable (not "clean").
5. **Scorer, W3.** Any of the three noise seeds with outcome "missing" makes 223.W3 "not read", not "failed".
6. Nits: `withdrawal()` treats a non-finite share as not readable (math.isfinite); `decomposition()` also requires
   REV-4 readable (not BROKEN/IMPAIRED); W4's parent-span descriptive line says "not read" when its crossing is not
   read, and a not-read style's reason prints; W1 under gate 4: leave as is (REV-16 failing gate 4 blocks W1 under
   "the whole sweep is not read") and say so in REPORT.md's design readings.

Run the whole suite (from the worktree root) and the tiny end-to-end. Commit nothing; report in
part223/REPORT-fold-r2.md: SUMMARY, one section per item (fix, fails-before test, sabotage where asked), the suite
count, BLOCKERS. A parent-control message may add DS round-2 findings: do them too, same rules.
