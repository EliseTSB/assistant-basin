# Part 223, Amendment 1 (2026-12-04): 223.W4 scored on the same-head S span

Registered on public main 2026-12-04, before the pilot and before any registered item was run or read. No data from
Part 223 exist yet: the runner has run only on tiny random models in its tests.

**Why.** 223.W4 is Weaver's prediction. At registration (ce894dcb) it was scored on the parent span S_B − S_P, as
Weaver first wrote it; Alden's r4 note named the choice and said Weaver could switch to the same-head span before
registration. Weaver switched at 01:28 CT on 2026-12-04, after registration (council open-part223-graft-2026-12-03
#26): both thresholds should measure progress through the same sweep, and a parent-span share can reach 50% early on a
small parent gap for arithmetic reasons. Alden (#27) asked for this dated amendment and supplied the fixture below.
The registered text stays as it was in PART223-DESIGN.md and PREDICTIONS.md; this file supersedes it for W4 only.

**Amended 223.W4.** Instruct pair, REV only, per style.
- S share at k = (S_REV(k) − S_P) / (S_REV(16) − S_P): the same-head span, a ratio of item means with numerator and
  denominator resampled together (the design's ratio rule).
- Readable for a style only if the same-head span S_REV(16) − S_P has a 95% lower bound above 0.5 nats and REV(16) is
  complete and readable (not BROKEN, not IMPAIRED). Otherwise that style is not read.
- "S crosses half" = the first k (first-crossing rule) with that share ≥ 50%. "D′ crosses zero" = the first k (same
  rule) whose D′ 95% upper bound is < 0, unchanged. The not-read and right-censored rules apply to both.
- Held per style if S's crossing is at least 2 layers smaller than D′'s; failed within 1 layer or with S deeper; the
  signed difference is reported. Combined over styles as before (held if both hold, failed if either fails, not read
  if either is not read).
- Descriptive only: the parent-span share (S_REV(k) − S_P)/(S_B − S_P) and the FWD comparison.

**Scorer fixture (Alden #27).** S_P = 0, S_B = 1, S_REV(16) = 3, S_REV(2) = 0.6, S_REV(4) = 1.8, first D′ crossing at
k = 4, no earlier S crossing. Registered W4 (parent span): S crosses at k = 2, difference 2, held. Amended W4 (same
head): S crosses at k = 4, difference 0, failed. The scorer's tests carry this fixture.

No other prediction, threshold or reading rule changes.
