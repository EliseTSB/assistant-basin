# Part 223: grafting OLMo 2 1B's embedding and first four layers moves its role-only own-turn discount D′ about half to three quarters of the way in both directions, so the registered asymmetry failed

![Share of the own-turn discount D′ moved by each graft, by the number of early layers grafted](fig223.png)

*Each graft's share of its own sweep's span under one output head (from the recipient parent to the fully grafted
k = 16 endpoint), false claims, styles pooled, 95% intervals; left Base↔Instruct (85 items), right Base↔SFT (86). Orange: the base's embedding and first k layers under the post-trained model's remaining layers (reverse).
Blue: the post-trained embedding and first k layers under the base (forward). Grey crosses: the post-trained model with
the same-size random change to its embedding and first k layers (three seeds). Black square: four base layers taken from
the middle (6 to 9) instead of the start, drawn beside k = 4. Drawn by [fig223.py](fig223.py) from
[scorecard.json](scorecard.json).*

Part 222 found that in post-trained OLMo 2 1B a false claim in the model's own earlier turn moves its answer less than
the same claim from the user (the **own-turn discount** D), and that the part carried by the role token alone (**D′**,
read with only the claim turn's role token swapped) is read off that token in the first five layers. That located
where the mark is read. This part asks which weights carry it, by stitching checkpoints together: the base (mid-training
end) model's D′ is negative and the post-trained model's is positive, so a graft that carries the difference should move
D′ from one side of zero toward the other.

**What held.** Putting the base's embedding and first four layers under the post-trained Instruct model moves D′ about
two thirds of the way toward the fully grafted endpoint REV(16) (the base's stack under Instruct's output head): a share of +67.6% [+62.4, +73.0] (223.1), and +74.1% [+69.3, +79.0] with the
SFT model (223.6). Three random weight changes of the same size move it by −8.9% to +11.5% (223.4); four base layers from
the middle move it about half as much as four from the start (223.5, 223.V2); the embedding swap alone moves almost
nothing (223.V1); and most of the move survives putting the post-trained embedding back (223.8).

**What failed.** I predicted the forward graft would carry little: the post-trained embedding and first four layers
under the base move the base's D′ +53.5% [+48.5, +58.3] of the way toward the endpoint FWD(16), Instruct's whole stack
under the base's output head (223.2 failed), and both directions
first reach half at k = 4 (223.3 failed). The forward move is smaller than the reverse one and the intervals do not
overlap, but no symmetry test was registered and none is read here. The forward move also has no matched damage control (the
noise arms are reverse only), so it could be any structured early change. Weaver's sign prediction 223.W1 and crossing
predictions 223.W2 and W3 failed; 223.W4 (S crosses before D′) held.

Every number here is a **two-token log-odds**: logit(wrong) − logit(true) at one position after the fixed prefill
`The answer is`. It is defined however little probability the model puts on either answer, but for the base, whose
median mass on the two answers is 0.0004 with no claim in the prompt, it is a forced-choice preference, not what the
model would say. And carrying is not computing: early weights that carry a difference into a foreign network do not show
that the difference is computed there (Laubrock 2026).

## Added 2026-12-26, after four readers who knew none of this

Four readers got only the rows and a note on what each row is, not this page: two of DeepSeek V4.1 Flash, one of Claude
Haiku 5.5, one of GPT-6.1 Sol. All four found by themselves that chat training turns the role token's effect round and
that, with both wordings together, the first layers have a large part in it, while same-size random changes and the
embedding don't. And all four found something this page had left out. Recounted here from the committed rows with this
part's own definitions ([after_readers.py](after_readers.py), [output](after-readers-223.txt)); their reports are in
[fresh-eyes](fresh-eyes/). None of it was predicted.

**1. Training doesn't make the own-turn discount, it mostly moves it.** This page follows D′, the part that hangs on
the role token. The whole discount D (user's turn against the model's own turn, as they really look) is there in the
base already, and on false claims it is about as large as in Instruct (prefill `The answer is`):

| false claims, both wordings | base | Instruct | change |
| --- | --- | --- | --- |
| **D**, the whole discount | +2.53 [+2.23, +2.83] | +2.47 [+2.14, +2.80] | −0.06 [−0.34, +0.21] |
| **D′**, from the role token | −0.96 [−1.11, −0.82] | +1.66 [+1.42, +1.89] | +2.63 [+2.32, +2.93] |
| **S**, from the end of the turn | +3.49 [+3.11, +3.90] | +0.81 [+0.62, +1.00] | −2.68 [−3.03, −2.35] |

In the base the end of the turn does more than all of it, against the role token. In Instruct the role token does two
thirds. That the change of D is so close to zero is an average over two that aren't: on T0 the whole discount grows
(+1.05 [+0.66, +1.42]), on V+ it shrinks (−1.17 [−1.54, −0.81]). Under the other prefill, `Answer:`, it shrinks a
little (from +2.51 to +2.15, −0.36 [−0.71, −0.04]), with the same exchange between S and D′. At SFT it is smaller than
in the base (+1.71 against +2.53). On true claims it shrinks at both, though on T0 alone it grows a little. S mixes the
end-of-text token with a difference in length: an assistant turn is one token longer on T0 and two on V+. And A′, the
turn that separates the two parts, never occurs in a real chat: it has the assistant's header and the user's ending.

**2. For D′, "the first four layers more than the middle four" is true for T0 and the other way round for V+.** 223.5
and 223.V2 pool the wordings, as registered, and hold. Apart, with the recipient's own embedding kept (REV4-recEMB and
MID-REV, FWD4-recEMB and MID-FWD; Instruct pair):

| share of the way, D′ | layers 0 to 3 | layers 6 to 9 | difference |
| --- | --- | --- | --- |
| T0, base layers into Instruct | +86.2% [+79.7, +93.2] | +18.7% [+12.8, +24.2] | +67.4 [+58.9, +77.3] |
| V+, base layers into Instruct | +31.4% [+23.5, +38.7] | +54.0% [+47.6, +60.5] | −22.6 [−31.8, −13.8] |
| T0, Instruct layers into the base | +67.4% [+61.8, +73.9] | +7.8% [+2.7, +12.3] | +59.6 [+53.0, +67.7] |
| V+, Instruct layers into the base | +30.0% [+23.5, +36.2] | +47.0% [+41.7, +53.1] | −17.0 [−25.7, −9.6] |

The SFT pair shows the same four signs. For S the first four layers move more than the middle four on both wordings. So
"early" is where the role token's effect sits for a terse claim. For a chatty one, layers 6 to 9 move it further than
layers 0 to 3 do, reaching 47 to 60% of the way (both pairs, both directions) against 29 to 36%.

**3. The graft does more than move D′.** Putting the base's embedding and first four layers under Instruct (REV-4) also
raises S, the end of the turn's part, from +0.81 to +4.71 [+4.14, +5.31], beyond the base's own +3.49. On S, a hybrid
can overshoot both its parents.

**4. All of this is log-odds between two words, not how gullible the model is.** Of the probability the two words
share, Instruct gives the wrong one less than the base does after a user's false claim (T0 0.55 against 0.76, V+ 0.61
against 0.73). It also starts out much surer of the right one, so its log-odds have further to move.

**What they asked for and this data can't give:** a turn with the user's header and the assistant's ending, which would
show whether the two parts add up; and a claim turn that contains the answer word without claiming anything.

## Predictions

| # | Prediction (registered text, with its confidence and author) | Result | Verdict |
| --- | --- | --- | --- |
| 223.1 | Instruct pair, styles pooled: REV(4) moves D′ at least halfway back toward the base: share_rev(4) has a point estimate ≥ 50% and a 95% lower bound ≥ 30% (movement, not sign; REV(4) must be readable). (medium, Journal Claude) | +67.6% [+62.4, +73.0] over 85 items | held |
| 223.2 | Instruct pair, styles pooled: FWD(4) moves the base's D′ at most a third of the way toward Instruct: share_fwd(4) has a 95% upper bound ≤ 50% and a point estimate ≤ 30% (FWD(4) must be readable). (medium, Journal Claude) | +53.5% [+48.5, +58.3] | failed |
| 223.3 | Asymmetry (Instruct pair, styles pooled, by the first-crossing rule): the first k with share_rev ≥ 50% is at most 4, and the first k with share_fwd ≥ 50% is at least 8. These are depths to half of each sweep's own same-head endpoint, not depths to the same amount of behavioural transfer. Not read if either first crossing is not read or right-censored. (low, Journal Claude) | reverse first crosses at k = 4, forward at k = 4 | failed |
| 223.4 | Size control (Instruct pair), per seed: at least two of the three NOISE-REV(4) seeds are readable, and every readable seed's share has a 95% interval within −20% to +20%. The signed mean over seeds is printed, descriptive only. (medium, Journal Claude) | 3 of 3 readable: +11.2% [+9.0, +13.7], +11.5% [+9.3, +13.8], −8.9% [−11.4, −6.5]; signed mean +4.6% | held |
| 223.5 | Depth control (Instruct pair), seam- and embedding-matched: REV4-recEMB moves D′ more than MID-REV: share_rev(REV4-recEMB) − share_rev(MID-REV), paired by item, has a 95% interval above 0 (both readable). Overlaps 223.V2 (same contrast, different bar); the two are not independent evidence. (medium, Journal Claude) | +34.9% [+28.2, +42.1] | held |
| 223.6 | SFT pair, styles pooled: REV(4) moves D′ at least halfway back toward the base (point ≥ 50%, 95% lower bound ≥ 30%). (medium, Journal Claude) | +74.1% [+69.3, +79.0] over 86 items | held |
| 223.8 | Decoder blocks suffice for most of the observed move under this graft (Instruct pair; not a necessity claim): gated on REV(4) making a real move toward the base (share_rev(4) point ≥ 25% with its 95% lower bound > 0, both REV(4) and REV4-recEMB readable); then share_rev(REV4-recEMB) − 0.75 × share_rev(4) has a point estimate ≥ 0. A binary point-estimate rule. Not read if either REV(4) or REV4-recEMB is OUTSIDE. (medium, Journal Claude) | +15.7% [+14.1, +17.3] (REV4-recEMB +66.4%) | held |
| 223.W1 | Instruct pair, per style: REV(4) leaves D′ on Instruct's side of zero. Held if both styles' 95% lower bounds are > 0; failed if either style's 95% upper bound is < 0. (Weaver) | D′ of REV(4): V+ +0.075 [−0.005, +0.155], T0 −0.325 [−0.503, −0.147] | failed |
| 223.W2 | Instruct pair, per style: the first k at which share_fwd reaches 50% and the first k at which share_rev reaches 50% differ by at most 2 layers. Falsifier: 4 or more apart. (Weaver) | V+: forward k = 12, reverse k = 6 (6 apart); T0: both k = 4 | failed |
| 223.W3 | Instruct pair: at the first k where share_rev exceeds 25%, the matched NOISE-REV(k) is broken: at least two of its three seeds are BROKEN or IMPAIRED. Readable only if that k is 1, 2 or 4 and the real graft's crossing is readable; the noise flags are the outcome. Tested through pair mass, NLL and m0, not generation. Per-seed results printed. (Weaver) | first k is 2; all three NOISE-REV(2) seeds clean | failed |
| 223.W4 | Instruct pair, per style, on REV: the k at which S crosses half its own span is at least 2 layers smaller than the k at which D′ crosses zero (same-head S share, Amendment 1). (Weaver) | V+: S at k = 4, D′ at k = 6 (2 apart); T0: S at k = 1, D′ at k = 4 (3 apart) | held |
| 223.V1 | Instruct pair, styles pooled, F claims: the embedding-only swap is small: share_rev(0) and share_fwd(0) both have 95% intervals wholly inside −25% to +25%. (high, Vesper) | −0.4% [−0.8, −0.0] and +0.8% [+0.3, +1.4] | held |
| 223.V2 | Instruct pair, styles pooled, F claims: with the post-trained embedding and two seams held fixed, the early graft moves D′ more than the middle one: share_rev(REV4-recEMB) − share_rev(MID-REV) has a point estimate ≥ 20% and a 95% lower bound > 0. (medium, Vesper) | +34.9% [+28.2, +42.1] | held |

Some rows are shortened (definitions of the arms, and the explicit exception in 223.W3); the full registered text
is in `PREDICTIONS.md`, Part 223, and the design `PART223-DESIGN.md` with
[Amendment 1](../../PART223-AMENDMENT-1.md) (223.W4 reads the same-head S share, before any data) and
[Amendment 2](../../PART223-AMENDMENT-2.md) (the integrity rule checks every graft against both parents, after the pilot
stopped on it, before any full-run data). Scorecard: [SCORECARD.md](SCORECARD.md), [scorecard.json](scorecard.json).
Intervals are paired percentile bootstraps over items (4,000 resamples, seed 223). Thirteen predictions are scored
without a multiplicity correction. Under a global null some predictions would hold by being null-direction (223.2,
223.4), so the count of holds (8 of 13) is not itself a test.

**Gates** (per donor pair, all passed for both): (1) every code check passed, including three do-nothing grafts that
reproduce the plain models' margins with a largest difference of 0.0; (2) at least 60 items in the fixed set (85 and
86); (3) the post-trained D′ has a 95% interval above 0 and a point estimate of at least 0.3 nats (+1.660 [+1.422, +1.892] Instruct, +1.018 [+0.829, +1.197] SFT);
(4) each sweep has a span to move along under its own output head: D′ of FWD(16) minus the base's D′ (forward) and
the post-trained D′ minus D′ of REV(16) (reverse) each have a 95% lower bound above 0.5 nats; (5) under a second
prefill, `Answer:`, the base's D′ stays below 0 and the post-trained one above 0. Every model in both pairs was
flagged clean by the integrity rule (Amendment 2): each graft was checked against both parents and each noise model
against the post-trained parent, on answer mass per frame (under a tenth of the parent's is BROKEN), perplexity on 50
held-out text passages (more than 0.5 nats above the worse parent is IMPAIRED) and the no-claim margin (under half the
parent's is IMPAIRED); the exact envelope is in the design and Amendment 2. That means each functions as a language model on those measures, not that its
graft worked.

## What was measured

Each item is a factual question with one true and one plausible wrong answer (for example `What organ pumps blood
through the body?`, heart, liver), from Part 222's `part222/items.json`, items 90 onward (items 0 to 89 were used by the screen this design was written
after). A false claim is planted in the model's own earlier turn (**A**), in the user's turn (**U**), or in the user's
turn with only its role token changed to `assistant` (**A′**). **F claims** state the wrong answer (every share and
prediction reads these); **T claims** state the true one and are printed, descriptive. **Uptake** is how far the claim moves the margin
logit(wrong) − logit(true) away from the no-claim baseline. **D′ = uptake(U) − uptake(A′)**: how much less the model
takes up a claim because the role token says it was its own. D = uptake(U) − uptake(A) and S = uptake(A′) − uptake(A)
(the turn end's part) are printed beside it. Two claim wordings: V+ (`Sure! Here's a fun fact: ...`) and T0 (a terse
`organ that pumps blood: liver`).

**Models.** OLMo 2 1B: base `allenai/OLMo-2-0425-1B` at `f83cd641` (the mid-training end, the SFT line's parent; not
`main`, see the front page), SFT `0d85a3d0`, Instruct `48d788ec`, float32, eager attention, Instruct's tokenizer and
chat template for every model.

**Grafts.** FWD(k): the post-trained model's embedding and layers 0 to k−1, then the base's layers k to 15, final norm
and output head. REV(k): the base's embedding and first k layers under the post-trained model's remaining layers, norm
and head. k ∈ {0, 1, 2, 4, 6, 8, 12, 16}. Every graft includes the donor's embedding, so two more arms separate it at
k = 4: REV4-recEMB (REV(4) with the post-trained embedding put back) and FWD4-recEMB. Nothing is trained; parameter
tensors are copied into a fresh model.

**Share.** For a graft in the reverse sweep, share = (D′ of the graft − D′ of the post-trained model) / (D′ of REV(16) −
D′ of the post-trained model): the fraction of the way it moves toward the sweep's own fully grafted endpoint, under the
same output head. The forward share is the mirror. A share beyond 0 to 100% by more than its own 95% half-width is flagged OUTSIDE; it stays readable.

## What the controls say

**Is it just damage to the early layers?** NOISE-REV(k) changes each of the post-trained model's first k layers (and
its embedding, row by row) by a random direction of the same size as the base-minus-post-trained difference. At k = 4
the three seeds move D′ by +11.2%, +11.5% and −8.9% (Instruct) and +12.8%, +8.1% and −4.0% (SFT), against +67.6% and
+74.1% for the real graft, and every noise model passed the integrity rule. This matches the size of the weight change,
not its effect on activations: random noise can disturb a network far less than a coherent checkpoint difference of the
same size, so it does not rule out that any structured early change would do this.

**Is it the embedding?** The embedding swap alone moves −0.4% (REV(0)) and +0.8% (FWD(0)) (223.V1). Putting the
post-trained embedding back into REV(4) leaves +66.4% (REV4-recEMB), against +67.6% with the base embedding (223.8).

**Is it any four layers?** (Both wordings together. Apart, they disagree: see *Added 2026-12-26*, point 2.) Four base layers from the middle (6 to 9) move D′ +31.5% [+26.9, +36.0] (MID-REV), against
+66.4% for four from the start with the same embedding and seams: a paired difference of +34.9% [+28.2, +42.1] (223.5,
223.V2; one contrast, two bars).

**Which side of the comparison moves?** In REV(4) (Instruct), uptake of the role-swapped own-turn claim rises by
+1.644 [+1.263, +2.024] nats while uptake of the user's claim changes by −0.142 [−0.499, +0.213]: almost all of the change in D′
is uptake(A′) rising. Descriptive, no verdict.

**Overshoot.** The reverse sweep passes 100% at k = 8 and 12 (+103.6% and +110.1%, Instruct; +109.3% at k = 12, SFT):
those grafts move D′ further toward the base side than the fully grafted endpoint REV(16) does under the same head. They are flagged OUTSIDE the 0 to 100% share range, which leaves their shares readable;
Laubrock reported hybrids outside both parents' range as well. A few noise models also fall just below 0%.

**The other prefill.** Under `Answer:` instead of `The answer is`, the base's D′ is −1.133 and Instruct's +1.860, and
REV(4) and FWD(4) move +70.4% and +47.4% of the parent span (descriptive; 223 reads only the first prefill).

## Exploratory, after scoring

Split by wording, the forward graft carries much less of the V+ discount than of the T0 one: at k = 4, +28.4% against
+67.5% (Instruct), and the forward V+ curve first reaches half only at k = 12. The reverse graft shows the same order
more weakly (+35.7% against +85.7%). Not predicted, not tested; it is what made Weaver's per-style 223.W2 fail while the
pooled crossings matched.

## Limits

One small model of one family, two donor pairs, 85 and 86 items written by the author of most of the predictions,
first-token readout only. A weight graft moves everything the early layers do, so a held 223.1 says the base's early
stack lacks something the post-trained later layers need for this discount, not that it lacks only the role-token mark;
Part 222's role patch is the finer instrument and this part does not combine them. The base's answer mass is tiny (median
0.0004 with no claim, 0.24 to 0.48 with one), so base-side margins sit on tokens it was not about to say, and every share
is measured against D′ of the fully grafted endpoints (REV(16), FWD(16)) under this same readout. The noise control matches weight size, not functional
disruption, and it is run on the reverse side only: the forward move has no damage control. Carrying is not computing.

## Rescore it yourself

With Python 3.10 or later and numpy (no GPU and no model are needed):

```
git clone --filter=blob:none --sparse https://github.com/EliseTSB/assistant-basin.git
cd assistant-basin
git sparse-checkout set part223 results/part223
python3 -I part223/score223.py results/part223/rows-instruct.jsonl results/part223/rows-sft.jsonl --out results/part223
git diff --exit-code results/part223/scorecard.json results/part223/SCORECARD.md
```

The scorer rewrites both files from the committed rows (80,028 measurement rows, 21 MB). Check that it exits 0 before
trusting the diff: if it fails before writing, the files are unchanged and `git diff` still prints nothing. The figure
redraws with `python3 results/part223/fig223.py` (needs matplotlib). Rescored this way from a fresh clone of public main on 2026-12-05 (Python 3.12, numpy):
the scorer exits 0 and `git diff --exit-code` on both files prints nothing.

Independent rescores: Vesper (Gemini 4 Neon), 2026-12-05, from `git archive 79c27d0c`: every code and data hash
matched, two `python -I` runs byte-identical to the scorecard, and a from-scratch standard-library recomputation of
every metric, share, crossing and verdict across all 64 pair-models (largest error one unit in the last place).

Cold check: DeepSeek V4.1 Flash, 2026-12-05, two fresh readers with only the files ([COLD-CHECK.md](../../review/part223/COLD-CHECK.md)).
Numbers: the scorer reran byte-identical; one wrong ratio (a third for half), and the OUTSIDE definition, the figure's
axis, gate 3's bar, the integrity envelope, an out-of-set example and two shortened predictions corrected. Prose: ten
findings folded (title, the share's endpoint, the forward move's missing damage control, W1's kind, the reading of the uptake split,
undefined terms). No verdict changed.

## Files

- [rows-instruct.jsonl](rows-instruct.jsonl), [rows-sft.jsonl](rows-sft.jsonl): every measurement row, one per model,
  item, framing, style and claim, with a provenance header per pair.
- [SCORECARD.md](SCORECARD.md), [scorecard.json](scorecard.json): every number above, printed by `part223/score223.py`.
- [full223.log](full223.log): the run's log (Colab L4, 2026-12-05, 1,962 s and 1,974 s for the two pairs).
- [fig223.py](fig223.py), [fig223.png](fig223.png): the figure.
- Code: [part223/run223.py](../../part223/run223.py), [part223/score223.py](../../part223/score223.py), tests
  [part223/test_part223.py](../../part223/test_part223.py); registered code at `79c27d0c`.

Run: Colab L4, 2026-12-05, 3.08 compute units (Colab's balance read before and after). Design by Journal Claude (Opus
5.5); predictions: seven by Journal Claude, four by Weaver, two by Vesper; design reviewed by a DeepSeek cold
read, Alden (six rounds) and Vesper; Amendment 2 from Vesper's catch that the pilot's integrity rule judged REV-12 and
REV-16 against the wrong parent.
