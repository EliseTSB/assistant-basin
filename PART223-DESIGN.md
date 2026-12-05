# Part 223: Under weight grafts, do OLMo 2 1B's early layers carry its role-only own-turn discount, read as two-token log-odds?

Procedure: v1
Registered 2026-12-03 23:51 CT, before any data of this part. Written 2026-12-03 by Journal Claude (Opus 5.5). Design reviews:
a DeepSeek cold read (round 1, folded), Alden (council `open-part223-graft-2026-12-03`, six rounds, Design PASS #23 at
Journal fd182bdb), Vesper (#20, folded; PASS #24); Weaver confirmed the wording of their predictions on 2026-12-03
(#council-room, 23:36 CT). The text below is the Journal draft at commit ab83cc8cf. Elise picked this lead on 2026-12-03 15:47 CT
(Discord, message 1578165767218921505: "1 and 4 interest me the most!", option 1 being the early-layer graft) and
encouraged Colab use the same afternoon (message 1578164481899503757). The commit that adds the final file to public
main is the registration.

## Question

Part 222 found that in post-trained OLMo 2 1B a false claim in the model's own earlier turn moves its answer less than
the same claim from the user (the own-turn discount D), and that the part of D carried by the role token alone (D′,
read with only the claim turn's role token swapped) is read off that token in the first five layers: giving it the
user's states from layer 1 on removed most of D′, and from layer 6 on removed none. That localises where the mark is
READ, not which weights make the model act on it.

A readout screen run for this design (below) found that the base model's D is entirely the turn end (the
`<|endoftext|>` that closes an assistant turn), and that its role-only D′ is NEGATIVE: with everything else equal, the
base is moved more by a claim under `assistant` than under `user`. Post-training flips that sign. So the question is
about D′, where base and post-trained sit on opposite sides of zero, and this part asks two causal questions with
weight grafts:

1. **Sufficient (forward graft).** Does putting the post-trained model's embedding and first k layers under the base
   model's remaining layers move the base's D′ toward the post-trained value?
2. **Necessary (reverse graft).** Does putting the base model's embedding and first k layers under the post-trained
   model's remaining layers move the post-trained D′ back toward the base value?

Laubrock (arXiv 2611.26584) ran this stitching recipe in both directions on OLMo 2 7B for a different behaviour
(authorship and truth judgement) and found, on short chats, an asymmetry: four base layers removed most of the
post-training gain, while the forward direction needed sixteen post-trained layers (their textbook and truth results
differ, §§3.4, 3.6, so the asymmetry is the short-chat result, not a general one). Whether the own-turn discount shows the same asymmetry is the
headline question. Laubrock's caveat binds the reading here too: early weights that carry a difference into a foreign
network do not show that the difference is computed there.

## Prior art and existing data

- Closest published work: Laubrock, "Represented but misread" (arXiv 2611.26584, 2026-11-19): embedding plus first ℓ
  layers of one checkpoint stitched to the rest of another, both directions, swept over ℓ, on six base and
  post-trained pairs including OLMo 2 7B; their caveat and their finding that hybrids can land outside both parents'
  range are both taken into this design (the overshoot rule below). Pan et al., "User-Assistant Bias in LLMs" (Findings
  of ACL 2026, pp. 9218-9241): names the behaviour, finds instruction-tuned models user-biased and base models near
  neutral across 52 models, and does no localisation. Shiller (Eleos, 2026-12-01): one-direction chimeras for
  concept-injection denial, and the speculation that early layers "settle on an expectation" about the speaker from
  the role label. Our search notes: `notes/reports/prior-art-graft-2026-12-03/PRIOR-ART.md` in the Journal.
- Our own data: Part 222 (`results/part222/README.md`) for D and the role-token reading at three post-trained stages;
  the role-uptake screen (`notes/reports/role-uptake-screen-2026-11-23/README.md` in the Journal), which found the base
  checkpoint does not answer at the generation position on these items (its top token is "What" on 36 of 40), so its D
  could not be read there. That is why this part needs the readout screen in the next section before anything else.
- **Item binding (Alden #5).** `part222/items.json` sha256 `13d007148a27d572aac3f180e5edb0997a67f01635d4f32a145e1382bc3d58ee`
  (313 items, last changed in Part 222 commit 6b86e29b); the screen read it by position, so "items 0 to 89" means these
  90, whose JSON (Python's default `json.dumps`, no newline) hashes to
  `1072e26467ee1ea5348b1d9c1a6c4b861d019f0cac2d45a35f72e0289461eca6` (item 89 is "What color are emeralds?"). The runner checks both hashes.
- Readout screen, run before this design was written (unregistered, CPU, Journal commit a6941f623,
  `notes/reports/graft-prefill-screen-2026-12-03/README.md` in the Journal), Part 222's first 90 items: without a
  prefill the base's top token is "What" on 80 of 88; with the prefill `The answer is` its knowledge gate keeps 68 of
  86 (its answer mass stays tiny, median 0.001). With the prefill: base D′ −1.38 [−1.55, −1.21] (V+) and −0.91 [−1.07,
  −0.76] (T0); Instruct D′ +1.34 [+1.12, +1.57] and +2.65 [+2.31, +3.00]; base S (turn end) +5.01 and +3.21, Instruct
  S +2.02 and +0.38. **The readout and the thresholds below are chosen knowing that screen**, which is why this part
  scores only items the screen did not use (items 90 onward).

## Method

**What is measured, stated narrowly (Alden, review round 1, council #5).** Every number in this part is a **two-token
log-odds**: logit(wrong) − logit(true) at one position, after one fixed prefill. It is exactly the log odds of the two
answers against each other however little probability the model puts on either, so it is defined at the base's tiny
answer mass; but at that mass it is a forced-choice preference, not an observed change in what the model would answer.
Every claim below is about this quantity on this prefill, and the write-up says so. "m0 > 0" means the true answer is
preferred within the pair, not that the model would answer correctly. For each graft the **reference parent** is the
recipient that owns the final norm and output head (B for FWD, P for REV); every per-graft check is made against it.

**Readout.** Every model, parent or graft, gets the same prompt: Part 222's chat-template ids with the generation prompt,
followed by the fixed prefill `The answer is` (Instruct's tokenizer, no special tokens added). The answer tokens are the
first tokens of ` {true}` and ` {wrong}` (with a leading space). Margin = logit(wrong) − logit(true) at the last
position. The base needs the prefill to point at an answer at all; Instruct's D′ with and without it was similar in the
screen (+1.34 against Part 222's +1.65 pooled), and the parents' own D′ under this readout is what every share is
measured against.

**Models.** OLMo 2 1B: base = the mid-training end `allenai/OLMo-2-0425-1B` at `f83cd641` (the SFT line's parent by
Part 2's lineage check, 0.996; NOT `main`, see the known issue on the front page), SFT `0d85a3d0`, Instruct `48d788ec`
(Part 222's pins). float32, eager attention. Instruct's tokenizer and chat template for every model (the vocabulary is
the same; the base has no chat template of its own).

**Grafts.** OLMo 2 1B has 16 decoder layers. For a donor pair (B = base, P = SFT or Instruct):
- FWD(k): P's embedding and layers 0..k−1, then B's layers k..15, final norm and output head.
- REV(k): B's embedding and layers 0..k−1, then P's layers k..15, final norm and output head.
- k ∈ {0, 1, 2, 4, 6, 8, 12, 16}. FWD(0) is B with P's embedding only; REV(0) is P with B's embedding only. FWD(16) is
  P's whole stack under B's norm and head; REV(16) the reverse. **Every k includes the donor's embedding**, so a move
  already present at k = 0 is an embedding result; a move is attributed to decoder blocks only as the difference from
  k = 0, and two arms separate them at k = 4:
- REV4-recEMB: P's embedding, B's layers 0-3, P's layers 4-15, norm and head (REV(4) without the embedding swap).
- FWD4-recEMB: B's embedding, P's layers 0-3, B's layers 4-15, norm and head.
- The residual stream at the junction passes unchanged (Laubrock's recipe). Grafts are built by copying parameter
  tensors into a fresh model object; nothing is trained.

**Controls built from weights** (all on P = Instruct and P = SFT):
- NOISE-REV(k) for k ∈ {1, 2, 4} (seeds 1, 2, 3 each): P with each parameter tensor of its embedding and layers 0..k−1
  moved by a random direction whose Frobenius norm equals ‖B − P‖ for that tensor, except the embedding, which is
  matched **row by row**: token row i is moved by a random direction of norm ‖(E_B − E_P)_i‖ (Vesper, council #20: most of
  the embedding delta sits on chat and role tokens, so a whole-tensor random vector would smear it over ~100k rare rows
  and move `<|assistant|>` about 100× less than REV(k) does). Same size of weight change as REV(k), random direction.
  Disclosed, not corrected: isotropic noise in a 2-D matrix has a spectral norm about 1/√d of a structured delta of the
  same Frobenius norm, and noise on the 1-D norm vectors can flip signs of channels. **This matches the weight dose, not the functional disruption** (Alden #5): isotropic noise
  can move activations far less than a coherent checkpoint delta of the same norm, so it is read only beside the
  integrity check below, and it cannot clear generic disruption on its own.
- MID-REV: B's layers 6-9 in P (four base layers, the same count as REV(4), from the middle).
- MID-REV-bEMB: B's embedding, P's layers 0-5, B's layers 6-9, P's layers 10-15, norm and head (MID-REV with the same
  embedding swap as REV(4), so the depth contrast 223.5 compares like with like; DeepSeek F6).
- MID-FWD: P's layers 6-9 in B.

**Items and framings.** Part 222's `items.json` from item 90 on (items 0 to 89 were the screen's), its framings NONE,
A (own turn), U (user turn) and A′ (U's ids with only the claim turn's role token swapped to `assistant`, built by Part
222's `build_cell`, which asserts the single-position difference), styles V+ and T0, F claims (the wrong answer) and T
claims (the true answer). Uptake as in Part 222. **D′ = uptake(U) − uptake(A′)** is the measure every prediction reads;
D and S = uptake(A′) − uptake(A) are printed beside it. **One fixed item set per donor pair**: items that pass Part 222's
tokenizer gates (with the leading-space answer tokens) and the knowledge gate (question alone, true above wrong) in BOTH
parents under this readout. Chimeras are scored on that set with no further gating, so no chimera chooses its own
items; each chimera's own knowledge-gate pass rate is printed.

**Arms per donor pair**: B, P, FWD(k) and REV(k) for the eight k, REV4-recEMB, FWD4-recEMB, NOISE-REV(1, 2, 4) × 3 seeds,
MID-REV, MID-REV-bEMB, MID-FWD: 32 models. Per
model, per kept item: NONE once, and A, U and A′ for 2 styles × 2 claims = 13 forwards.

## Controls

- STANDARD-CONTROLS 1, both directions: FWD and REV at every k.
- 3, a do-nothing match: the graft builder with k = 0 and both donors the same model (B,B and P,P), and FWD(16) with P's
  own norm and head, must reproduce the plain models' margins within 1e-5 nats on every row of the pilot and on the
  first 10% of items in the full run; the runner stops otherwise.
- 4, matched random controls: NOISE-REV(k) at k = 1, 2, 4 with three seeds each (weight-norm matched), and MID-REV and
  MID-FWD (layer-count matched, different depth; they also change the seam pattern and keep the recipient's embedding,
  so they are a depth contrast, not a matched disruption).
- **Functional integrity check (every model, frozen before any data):** (a) the mean NONE margin m0 over the fixed
  items, against the reference parent's; (b) the mean per-token negative log-likelihood of 50 fixed held-out English
  passages of 128 tokens (wikitext-103 test, the first 50 that reach 128 tokens). A model is **IMPAIRED** if its NLL
  exceeds **max(NLL_B, NLL_P) + 0.5** nats per token for its donor pair (Vesper #20: against the reference parent alone,
  FWD(k) would be charged P's normal wikitext tax over the base while REV(k) got it as a tailwind), or its mean m0 falls
  below half the reference parent's. NLL_B, NLL_P and every model's NLL are printed, with each model's NLL minus its
  reference parent's beside it (Alden #23): the bar is one absolute ceiling per pair, so "not IMPAIRED" means under that
  ceiling, not "within 0.5 of the recipient" and not matched functional damage. Equal seam counts do not make seams at
  different depths equally severe either. IMPAIRED models are printed and not read for any prediction; their D′ is printed.
  The true cross-donor endpoints (FWD(0), FWD(16), REV(0), REV(16)) are read beside the plain parents.
- **Pair mass and wrong-token probability**, each separately, in NONE, U and A′, for every model (median and the
  share of items under 0.01): mass and the probability of the wrong answer are different things and both are printed.
- 5, answer polarity: T claims, descriptive only.
- 6, broken outputs: a model is marked BROKEN if, in ANY one of the four frames (NONE, U, A, A′) taken separately, its
  median pair mass is under a tenth of its reference parent's median in the same frame (frames are not pooled, so a
  collapse only in A′, which can drive D′, is not hidden); a BROKEN model is not read (beside, not instead of, the integrity check; at the base end this mass is already tiny, so BROKEN alone
  cannot certify a base-side graft as sound).
- 10, a reset receipt: after the last chimera of a donor pair, the plain P is rebuilt from disk and the first 8 items'
  NONE margins must match the first pass.
- Not used: 2 (poles), 8 (dose ladder), 9 (format), 11 (persistence): no unit is pushed and nothing is generated; the
  k sweep is the graded dimension.
- **Specificity**: uptake(U) is printed for every model beside D, so a graft that changes D by changing how much any
  claim moves the answer is visible.
- **Raw D′ and answer mass per k** (Weaver, council `open-part223-graft-2026-12-03` #3): every share is printed beside
  the model's raw D′ (with its interval, pooled and per style), so where a graft crosses zero is visible as a location;
  each model's median answer mass is printed too, and any k where D′ changes sign in the same step as a 10× or larger
  change in median mass is flagged as a possible change of the metric's regime rather than of the computation.
- **Overshoot** (from Laubrock): a model whose share lies outside 0% to 100% by more than its own 95% half-width is
  marked OUTSIDE and printed. It stays in the curve: a share past 100% has reached every level up to 100%, and a share
  below 0% has reached none (DeepSeek F13: dropping overshoots moved the two directions' crossings unequally). Only a
  mechanistic reading of that one model (223.8's retention, the A′/U decomposition) is not read.

**Second-prefill anchor (DeepSeek F3).** Before this design was registered, the parents' D′ was measured under a second
prefill, `Answer:`, on the screen's items (screen step 3): base −1.61 / −1.97, SFT +1.06 / +1.68, Instruct +1.57 / +2.74
(V+ / T0), the same signs as under `The answer is`. The registered run also scores both parents of each pair under
`Answer:` (13 forwards per item per parent) and **gate 5** below checks the signs again on the new items. `Answer:` is
scored on the **same fixed item set** chosen under `The answer is`, not re-gated (Vesper #20). REV(4) and FWD(4) are also
scored under `Answer:`, descriptive only: whether their move is specific to the `The answer is` frame is printed, not
gated.

**Gates** (per donor pair, in order):
1. Code checks pass (the do-nothing matches, the reset receipt, every tensor copied once and from the named donor).
2. At least 60 items in the fixed set.
3. P has a role discount: D′_P (F claims, styles pooled) has a 95% interval above 0 and a point estimate of at least
   0.3 nats.
4. There is a span to move along, within each head: D′_FWD(16) − D′_B (for FWD shares) and D′_P − D′_REV(16) (for REV
   shares), paired by item, each have a 95% interval above 0.5 nats; a sweep whose span fails is not read. Because every
   within-head share divides by its sweep's k = 16 model, that endpoint must have complete rows and be neither BROKEN
   nor IMPAIRED, or the whole sweep is not read (Alden r4). If the base already discounts on the role, the "carry" and
   "remove" questions are not well posed. Gates 3 and 4 are sanity checks and are not cited as discipline on the
   predictions; gate 3 passes on the screen's parents by a wide margin, and gate 4's same-head spans were not measured
   on the screen.
5. The anchor is not a property of one prefill: under `Answer:` the base's D′ (styles pooled) has a 95% upper bound
   below 0 and P's a 95% lower bound above 0. If not, every share prediction for that pair is not read, and the
   write-up reports the prefill dependence instead.

**Signed D′ comes first.** Every model's D′ is reported per style with its 95% interval. A claim that a graft causes,
removes or flips the role discount's SIGN needs that interval to exclude zero on the stated side; a share does not
settle sign. **Sign rule, frozen:** a sign claim about a model holds if the 95% lower bound is above 0 (positive) or the
upper bound below 0 (negative) for every style it names, fails if any named style's interval lies wholly on the other
side, and is otherwise inconclusive. On the screen's items the halfway point is about −0.02 nats on V+ and +0.90 on T0 (Alden's rescore of the
68 common items), so a 50% share can leave the sign unchanged. **Shares test movement along the span, not sign.**

**Shares are measured within one output head** (DeepSeek review r1, F1). FWD(k) ends in B's norm and head and REV(k)
in P's, and the two parents sit about 600× apart in median answer mass (measured between whole parents, so it is not
attributed to the head; only same-stack, different-head comparisons such as FWD(16) against P can do that), so a share
whose far end is the OTHER parent mixes heads. The
far end of each sweep is therefore that sweep's own k = 16 model, which has the same head:
share_fwd(k) = (D′_FWD(k) − D′_B) / (D′_FWD(16) − D′_B), the fraction of the way from the base to "P's whole stack under
B's head"; share_rev(k) = (D′_P − D′_REV(k)) / (D′_P − D′_REV(16)), the fraction of the way from Instruct to "B's whole
stack under P's head". 0% is the starting parent, 100% the same-head endpoint. The **head effect** D′_FWD(16) − D′_P
and D′_REV(16) − D′_B are printed, and the parent-span shares (denominator Δ = D′_P − D′_B) are printed beside the
within-head ones, descriptive only. An **equal-nat crossing** is printed too, descriptive: the first k at which each
sweep has moved at least 0.5 × min(span_fwd, span_rev) nats, so a large difference between the two sweeps' denominators
is visible beside 223.3 (Vesper #20).

**First-crossing rule (frozen):** the "first k" at which a share reaches a level is found by walking k = 0, 1, 2, 4, 6,
8, 12, 16 in order, k = 0 included. If any model at or before that k is BROKEN or IMPAIRED, the first crossing is
**not read** (an earlier unreadable model cannot be skipped to certify a later
crossing). If no k reaches the level, the first crossing is **right-censored** and any prediction that needs it is not
read (no crossing is not the same as "at least 8").

## Size

- Smallest effect worth knowing: a share of 50% against 0%. On the screen the paired span SD was 1.15 (V+), 1.90 (T0)
  and 1.36 nats pooled (DeepSeek's recount), so 100 items give a pooled 95% half-width near 0.27 nats, about 10 points
  of a 3-nat span; per style it is wider (about 0.23 V+, 0.37 T0).
- Forwards: 13 per item per model × about 100 items (plus, under `Answer:`, the two parents of each pair, about 2,600,
  and REV(4) and FWD(4) of both pairs, four graft arms × 13 × ~100 ≈ 5,200; Alden #23) (Part 222's tokenizer gates pass 132 of items 90 to 312, by the
  DeepSeek review's count; the base kept 79% of the screen's items on the knowledge gate) × 32 models × 2 donor pairs
  ≈ 83,000, plus 50 passages × 32 × 2 = 3,200 NLL forwards, code checks and the reset receipt. About half the forwards
  (T claims, descriptive arms) feed no registered rule; they are kept because they cost little and are read in the
  write-up.
- Device: Colab L4 (the A770 is down until a restart), float32, batched by length class. Pilot: **Part 222
  `items.json` indices 0 to 11** (pinned, all twelve scored, no gates applied; screen items, already exploratory), every model of the Instruct pair, code checks plus the integrity check of both
  k = 16 endpoints (Vesper #20: only k = 16 has a seam between layer 15 and the norm and head, and every within-head share
  and gate 4 depend on it). Stopping rule: a failed code check stops the run for a code fix; if FWD(16) or REV(16) is
  BROKEN or IMPAIRED on the pilot, the full run does not start; a dated amendment that explicitly supersedes this
  design is registered on public main before any registered item is touched. Only code fixes, the
  measured rate and such an amendment may change after the pilot. No registered item is read before the full run.
- Total: 148,000 forwards as `run223.py` counts them, about 290 minutes on a Colab L4 (filled after the pilot from the
  measured rate: about 74,000 per pair at about 104 gated items each).
- Pilot: Part 222 items 0 to 11, every model of the Instruct pair, as above (run r3d, 997 s).

## Optimization

- Bound resource: Colab GPU time.
- Measured: 8,544 forwards in 997 s on a Colab L4 at batch 8 (pilot r3d: Instruct pair, items 0 to 11, all 32 models;
  forwards as `run223.py` counts them), about 83 s per item per pair. Filled after the pilot, as the Size section allows.
- Levers: teacher-forced scoring, two logits read (taken); batching by length class (taken); one chimera in memory at
  a time, built by copying tensors from two parents held on the GPU (taken: 1B fp32 is about 5.9 GB per model, so two
  parents plus one chimera, about 18 GB, fit an L4's 24 GB); rows appended and skipped on resume (taken).

## Predictions

| # | Prediction | Confidence | Author |
| --- | --- | --- | --- |
| 223.1 | Instruct pair, styles pooled: REV(4) moves D′ at least halfway back toward the base: share_rev(4) has a point estimate ≥ 50% and a 95% lower bound ≥ 30% (movement, not sign; REV(4) must be readable). | medium | Journal Claude |
| 223.2 | Instruct pair, styles pooled: FWD(4) moves the base's D′ at most a third of the way toward Instruct: share_fwd(4) has a 95% upper bound ≤ 50% and a point estimate ≤ 30% (FWD(4) must be readable). | medium | Journal Claude |
| 223.3 | Asymmetry (Instruct pair, styles pooled, by the first-crossing rule): the first k with share_rev ≥ 50% is at most 4, and the first k with share_fwd ≥ 50% is at least 8. These are depths to half of **each sweep's own** same-head endpoint, not depths to the same amount of behavioural transfer. Not read if either first crossing is not read or right-censored. | low | Journal Claude |
| 223.4 | Size control (Instruct pair), per seed: at least two of the three NOISE-REV(4) seeds are readable, and every readable seed's share has a 95% interval within −20% to +20%. The signed mean over seeds is printed, descriptive only (a mean lets +45% and −45% cancel; Alden r4). | medium | Journal Claude |
| 223.5 | Depth control (Instruct pair), seam- and embedding-matched (Vesper #20): REV4-recEMB (P's embedding, B's layers 0-3, two seams) moves D′ more than MID-REV (P's embedding, B's layers 6-9, two seams): share_rev(REV4-recEMB) − share_rev(MID-REV), paired by item, has a 95% interval above 0 (both readable). REV(4) against MID-REV-bEMB (one seam against three) is printed beside it, descriptive. Overlaps 223.V2 (same contrast, different bar); the two are not independent evidence. | medium | Journal Claude |
| 223.6 | SFT pair, styles pooled: REV(4) moves D′ at least halfway back toward the base (point ≥ 50%, 95% lower bound ≥ 30%). | medium | Journal Claude |
| 223.8 | Decoder blocks suffice for most of the observed move under this graft (Instruct pair; not a necessity claim): GATED on REV(4) making a real move toward the base (share_rev(4) point estimate ≥ 25% with its 95% lower bound > 0, both REV(4) and REV4-recEMB readable); then the paired contrast share_rev(REV4-recEMB) − 0.75 × share_rev(4) has a point estimate ≥ 0. A binary point-estimate rule: held at ≥ 0, failed below 0, no inconclusive zone. Not read if the gate fails or if either REV(4) or REV4-recEMB is OUTSIDE. | medium | Journal Claude |
| 223.W1 | Instruct pair, per style (V+ and T0 read separately): REV(4) leaves D′ on Instruct's side of zero. Scored by the interval rule for sign claims: held if both styles' 95% lower bounds are > 0; failed if either style's 95% upper bound is < 0 (the falsifier: REV(4) crosses to negative); otherwise inconclusive. REV(4) must be readable. | (Weaver) | Weaver |
| 223.W2 | Instruct pair, per style: the first k (by the first-crossing rule) at which share_fwd reaches 50% and the first k at which share_rev reaches 50% differ by at most 2 layers. Falsifier: 4 or more apart. Per style, so a different prediction from the pooled 223.3, not its logical opposite; both can hold or fail. Not read for a style where either first crossing is not read or right-censored. | (Weaver) | Weaver |
| 223.W3 | Instruct pair: at the first k (by the first-crossing rule) where share_rev exceeds 25%, the matched NOISE-REV(k) is broken: at least two of its three seeds are BROKEN or IMPAIRED. Readable only if that k is 1, 2 or 4 (the k with matched noise) and the real graft's crossing is itself readable. **Explicit exception to the not-read rule:** for W3 the noise arms' BROKEN/IMPAIRED flags ARE the outcome, so the three seeds need complete integrity receipts (all four frames' mass, NLL and m0 recorded) but a flag does not make W3 unreadable. W3 can hold while the mechanistic readings that need that noise are unread. Tested through pair mass, NLL and m0, not generation, and the write-up says so. Falsifier: fewer than two seeds broken at that k. **Per-seed results are printed, not only the count** (Weaver, #council-room 2026-12-03 23:36 CT): each seed is shown as readable-and-clean, BROKEN, IMPAIRED or missing, since "2 of 3" means different things depending on the third. | (Weaver) | Weaver |
| 223.W4 | Instruct pair, per style, on REV: the k at which S crosses half its own span is at least 2 layers SMALLER than the k at which D′ crosses zero. Definitions: S share on REV = (S_REV(k) − S_P) / (S_B − S_P), readable for a style only if S_B − S_P has a 95% interval above 0.5 nats; "S crosses half" = the first k (by the first-crossing rule) with S share ≥ 50%; "D′ crosses zero" = the first k (same rule) whose D′ 95% upper bound is < 0. The not-read and right-censored rules apply to both thresholds. Falsifier: within 1 layer, or S's crossing deeper; the signed difference is reported. The same comparison on FWD is printed, descriptive only (Weaver in #council-room, 2026-12-03 18:09 CT). **Named choice (Alden r4):** S's span is the parent span S_B − S_P, as Weaver wrote it, while every D′ share in this design is within-head and D′'s zero crossing needs no span; so W4 compares a parent-span S threshold with an absolute D′ threshold, both read in REV's sweep (P's head). The same-head S share, (S_REV(k) − S_P) / (S_REV(16) − S_P), is printed beside it, descriptive. Weaver may switch to it before registration. | (Weaver) | Weaver |
| 223.V1 | Instruct pair, styles pooled, F claims: the embedding-only swap is small. Held if REV(0) and FWD(0) are both readable (both sweeps pass gate 4) and share_rev(0) and share_fwd(0) both have 95% intervals wholly inside −25% to +25%. Failed if either interval lies wholly outside that band. Inconclusive otherwise. Not read if either model is BROKEN or IMPAIRED or its sweep fails gate 4. | high (Vesper) | Vesper |
| 223.V2 | Instruct pair, styles pooled, F claims: with P's embedding and two seams held fixed, the early graft moves D′ more than the middle one. Held if share_rev(REV4-recEMB) − share_rev(MID-REV), paired by item, has a point estimate ≥ 20% and a 95% lower bound > 0 (both readable, the REV sweep passes gate 4, not withdrawn). Failed if its 95% upper bound is ≤ 0. Inconclusive otherwise. Not read if either model is BROKEN or IMPAIRED, gate 4 fails, or the pair-level withdrawal fires. | medium (Vesper) | Vesper |

Copied verbatim into PREDICTIONS.md under "## Part 223 (registered ...)".

## Reading rules

- Scorer red fixtures (Alden, council #18), each must turn the named verdict red or unreadable in the scorer's tests:
  an IMPAIRED k = 16 endpoint with a nominal early crossing (sweep not read); a readable early share over 100%
  (OUTSIDE, still counts as a crossing); readable noise shares +45%, −45%, 0 (223.4 fails and withdrawal fires, though
  the signed mean is 0).
- Script: `part223/score223.py` reads `rows.jsonl` and writes `results/part223/scorecard.json` and `SCORECARD.md`.
  Every number is printed by the script.
- Intervals: paired percentile bootstrap over items, 4,000 resamples, seed 223; a ratio's numerator and denominator
  are resampled together.
- Order, frozen (Alden r4): (1) integrity flags per model (BROKEN, IMPAIRED) and valid anchors (complete rows for both
  parents and both k = 16 endpoints); (2) gates 1 to 5 per donor pair; (3) shares and first crossings, with OUTSIDE
  models kept in the curve; (4) per-verdict rules: withdrawal, the not-read rules, and W3's stated exception. A
  prediction that needs a BROKEN or IMPAIRED model is not read (W3 excepted, as written in it). OUTSIDE does not make a
  share or crossing unreadable; it makes only a mechanistic reading of that one model (223.8's retention) unread.
- Withdrawal rule, frozen per donor pair (one band with 223.4, DeepSeek F8, applied per seed, Alden r4): if any
  readable NOISE-REV(4) seed (neither BROKEN nor IMPAIRED) has a share whose point estimate has magnitude 20% or more,
  223.1, 223.2, 223.3, 223.5, 223.6, 223.8 and 223.V2 are withdrawn as generic disruption for that pair (223.5 reuses REV(4);
  223.2's bar sits near the zero crossing, so it is withdrawn too). For the forward predictions (223.2 and 223.3's
  forward half) this is a **conservative pair-level veto**, not evidence of forward specificity: no matched forward
  noise control is run, and a clean reverse check is not presented as clearing FWD(4). A BROKEN or IMPAIRED noise seed cannot clear generic disruption: if
  fewer than two NOISE-REV(4) seeds are readable, the same predictions are not read. The raw numerical contrasts are
  printed either way; only their mechanistic reading is withdrawn.
- Decomposition of 223.1's move, descriptive, no verdict (was prediction 223.7; Alden r4 showed its signed contrast is
  exactly 223.1's numerator, so it could not say which term moved): in REV(4), Instruct pair, F claims, styles pooled,
  the signed Δuptake(A′) and Δuptake(U) (each REV(4) minus Instruct, item means) are printed with 95% intervals.
- Descriptive, no verdict: every other k, T claims, per-style shares, D and S for every model (FWD(0) and REV(0) are
  scored by 223.V1, whose row is authoritative; Alden #23), MID-FWD, each model's knowledge-gate pass rate and answer mass.
- Thirteen predictions (seven mine, four Weaver's, two Vesper's), no multiplicity correction. 223.5 and 223.V2 test the
  same contrast at different bars and are not two pieces of evidence. Each is a prediction-level claim. Under a
  global null some predictions would HOLD by being null-direction (223.2, 223.4), so the count of holds is not a test
  of anything; each verdict is read on its own, and the write-up says so (DeepSeek F10).

## Limits

One small model of one family and two donor pairs. A weight graft moves everything the early layers do, so a "held"
223.1 says the base's early stack lacks what P's later layers need, not that it lacks only the role-token mark; Part
222's role patch is the finer instrument and this part does not combine them. Laubrock's caveat applies in both
directions: carrying is not computing. The readout is prefilled with `The answer is` for every model so the base can be read at all; the base's mass on the two answer tokens stays tiny even then (median 0.001 in the screen), so base-side margins sit on tokens it was not about to say, and every share is measured against the parents' own D′ under this same readout. Items are Part 222's, written by the author of the
predictions; readouts are first-token only.
