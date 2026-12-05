# Part 223, Amendment 2 (2026-12-05): integrity flags judged against both parents

Written after the instruct pilot (r3d) stopped on its own stopping rule, and before the full run and before any
registered item was read. What the pilot showed was its integrity records: NLL, m0 and per-frame median pair mass for
all 32 models. Nobody on the council (Vesper #44, Weaver, Journal Claude #42 and #45) read the pilot's D′ or shares
before agreeing this amendment. The full run has not started.

**Why.** The pilot's stopping rule fired on REV(16): BROKEN in NONE and IMPAIRED on m0. REV(16) was close to B on the
measured NLL and mean m0: NLL 2.745 against B's 2.701 and P's 3.132, mean m0 +1.96 against B's +2.08 and P's +5.55. The
registered rule judged every lower bar against one reference parent, P for every REV model, so a reverse graft that
moved toward B on these measures could never pass. Vesper printed all 32 records and found the same fault one step
earlier. REV(12) sits between the parents on every measure: NLL 2.880, m0 1.27 times B's, NONE mass 1.69 times B's,
and the three claim-frame masses all above B's. It was still flagged on both counts. Under the frozen first-crossing
rule (design line 212), that would have made any REV crossing at k ≥ 12 not read. The upper bar had already been made
symmetric before registration (Vesper #20: NLL against max(NLL_B, NLL_P) + 0.5). The two lower bars were left
anchored to one parent, which taxed REV(k) for moving toward B and gave FWD(k) B's low floor for free.

**The amended integrity rule.**
- NLL, unchanged, for every model: IMPAIRED if NLL > max(NLL_B, NLL_P) + 0.5.
- For a graft chimera (every weight drawn from B or P: FWD(k), REV(k), FWD4-recEMB, REV4-recEMB, MID-FWD, MID-REV,
  MID-REV-bEMB):
  - m0: IMPAIRED if mean m0 < 0.5 × min(m0_B, m0_P). That minimum must be positive, or the test is not readable and
    the model is not read.
  - Pair mass, each frame (NONE, A, U, AP) separately: BROKEN if the median < 0.1 × min(median_B(f), median_P(f)).
- For NOISE-REV(k) (noise added to P, never a graft of B): P stays the only reference, for m0 and for every frame. A
  noise control must not be able to hide behind B's lower floors.
- A missing or incomplete record for the model or for any envelope parent is not readable, as before (Vesper #30).
- The pilot's stopping rule uses the same rule for both k = 16 endpoints.

**What "passed integrity" means.** It means the model functions as a language model on these measures. It does not
mean the graft worked. Whether the graft moved the discount is what D′ and the shares measure. Judging a model that
moved toward B against P alone is how REV(16) was flagged in the first place.

**The price, stated (Weaver).** The envelope is looser than a single-parent rule. A damaged REV(4) with mean m0 1.1
passes under the envelope (B's floor is 1.04) and would have failed against P (floor 2.77). The A, U and AP floors stay
tight, because both parents are high there (floors 0.056, 0.046 and 0.074 on the pilot). The NONE floor on the base
side is not: B's median NONE mass is 0.0112, so the floor is 0.00112 and BROKEN in NONE almost cannot fire for a model
that resembles B. The design said this in prose at line 150. This amendment states it as a limit of the rule: a passed
NONE check is not evidence of health.

**Reported, not tested (Vesper #44, Weaver).** The integrity table prints every model's ratio to both parents at every k
(m0, each frame's median mass) and its NLL minus each parent's, beside the flags. One number per model per parent, so
a model's position between the parents is readable without re-deriving the envelope.

**Descriptive observation, not a prediction.** On the instruct pilot, REV(16) was close to B on the measured NLL and
mean m0 (2.745 vs 2.701, +1.96 vs +2.08) and cleared the amended integrity floors; REV(12) sits between the parents.
This gate rules out specified coarse failures. It does not establish donor reconstruction or the absence of damage
(Alden #53). The original r3d stop stands in the record; replaying the pilot's integrity records under the amended rule
certifies both endpoints, which is not a retroactive pass under the old rule and not a research outcome.

**Code.** One shared rule, used by both the pilot check and the scorer so they cannot drift:
`score223.envelope_of` (which parents set a model's lower bars), `score223.integrity_core` (the flags), and
`score223.endpoint_receipt_problems` (fails closed unless the model's own receipt and every envelope parent's receipt
are complete and finite, the envelope's minimum m0 is > 0, and the NLL ceiling has both parents' finite NLLs).
`score223.vs_parents` gives the report's ratios to both parents.

**Test.** `part223/fixtures/r3d-integrity.jsonl` holds the pilot's 32 integrity records, trimmed to the fields the rule
reads. The tests check that:
- under the registered rule, REV(12) and REV(16) are flagged, and under this amendment all 30 non-parent models pass;
- a constructed damaged graft still fails under both rules, whether by m0 at half the envelope floor, a claim-frame
  collapse, or NLL over the ceiling (Weaver), so passing all 30 is not what a check returning "ok" would give;
- a noise control with an m0 between B's and P's floors is IMPAIRED, while a graft with the same m0 passes;
- a non-finite mass in an envelope parent makes a graft not readable but leaves a noise control (P only) alone;
- the runner's pilot check and the scorer agree on every model, and both k = 16 endpoints certify;
- the rendered scorecard carries the both-parents table (Vesper #49).

Eight of the ten tests fail against the pre-amendment code at 80a8be9d, the first because the old rule flags
"REV-12 BROKEN in NONE"; all pass after the change.

No prediction, threshold or reading rule changes other than the integrity flags.
