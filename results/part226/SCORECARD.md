# Part 226 scorecard

**Source and status.** Every gate and prediction in [PART226-DESIGN.md](../../PART226-DESIGN.md), as the full run's single scoring pass gave them (2026-12-10 04:18 CT), from [score-226.json](score-226.json) and [ANALYSIS-226.md](ANALYSIS-226.md). The design was registered on 2026-12-09 and amended three times before the full run. Amendment 4 came on 2026-12-10 at 00:47 CT, after the full run and the Haiku labels and before the second reader and any score; it removed only a veto in G3, and the scorer it produced (`part226/score226.py`, sha256 `6a1edc8e`) is the one used here. It reached this repository on 2026-12-21, after scoring. Nothing was rerun, and G0 stays not read by Alden's ruling, with Vesper concurring.

**Terms.** *d*: the self-speaking direction, the average state while answering as someone minus the average while answering as an encyclopedia, with the assistant and register directions removed. *L8*, *L12*, *L18*: transformer layers. *α*: the strength of a push, as a share of the state's own size. *Register*: encyclopedia against code. *d_deictic*: d with the first-person-wording direction (*d_lex1p*) also removed. *Map (a)*: the map from Qwen to OLMo fitted on 1,600 article and 800 dialogue chunks, named in advance as the one that counts; *map (c)* uses 2,400 article chunks. *Capture*: the share of a direction's squared length that a map can hold. *Null*: 1,000 random directions carried by the same map. *Cell*: one combination of model, arm, direction, strength, prompt list and map (the map is empty outside the transport arm). *k0*, *r0*: the count or rate with no push. *Clamp*: holding what a head passes to its output matrix (or an MLP unit's activation) at a fixed average: over encyclopedia answers (the *ENC mean*) for writer heads and MLP units, over unpushed neutral answers for executor heads. *Writer heads*: the layer 0 to 8 heads that add most along d at layer 8. *Executor heads*: the layer 9 to 15 heads whose writes respond most to the push. *Broken flag*: the label for a looping or incoherent answer. *Q5*: G5's check, done on Qwen.

## Gates

**What this table lists.** Every gate in the design, with the scorer's verdict and the number the verdict rests on.

| gate | verdict | what the verdict rests on |
|---|---|---|
| G0 | not read | Full-run receipt coverage incomplete: `olmo/posctrl-alpha0` gives 0 rows for the eight prompts (8 prompts absent, 0 duplicated); `olmo/posctrl-identity-clamp` gives 0 rows for the eight prompts (8 prompts absent, 0 duplicated). |
| G1 | pass | Screen replay cosine at L8 0.999958 and at L12 0.999979 (need >= 0.999). |
| G2 | pass | Map (a): Tier 1 pass (cosine 0.768 against null 99th percentile 0.126); Tier 2 pass (cosine 0.333 against null 99th percentile 0.083; held-out R2 0.768 against shuffle 99th percentile -0.782). |
| G3 | not read | Frozen panels exact; 1 cell unread (>15% pass disagreement): `('olmo', 'steer', 'd_deictic', 0.5, 'who_questions', None)`; pooled stratified kappa 0.932 on 994 rows (need >= 0.6); enriched positive agreement 0.935, negative agreement 0.485 (need both >= 0.8). |
| G5 | fail | Test half: recall 1.000 (need >= 0.8), non-loop flag rate 0.342 (need <= 0.10); 89 scored rows in the test half; 104 agreed loops across both halves. |
| Q5 (the Qwen check of G5) | fail | All agreed rows, no half split: recall 1.000 (need >= 0.8), non-loop flag rate 0.345 (need <= 0.10); 57 scored rows, 28 of them loops. The scorer's own line says "test half", which is G5's wording. |
| G4 | not read | G0 did not pass. |

**Why G0 is not read.** The OLMo positive-control rows file (`rows-posctrl-olmo.jsonl`, 274,659 bytes) was written in the output folder but lost when its one download attempt failed (the scoring record), so the scorer finds 0 rows for both OLMo receipt blocks on the eight prompts, `olmo/posctrl-alpha0` and `olmo/posctrl-identity-clamp`.

**What the G2 numbers record beyond map (a).** `score-226.json` records Tier 1 and Tier 2 true for maps (b), (c) and (d) as well as for map (a). The detail line in `ANALYSIS-226.md` cites map (a).

**What the G3 numbers record besides the verdict.** Enriched panel: 400 rows, confusion matrix tp 187, fn 13, fp 103, tn 97, prevalence 0.50. Stratified sample: 994 rows, main-label agreement 0.968, kappa 0.932. Broken flag on the stratified sample: kappa 0.198, agreement 0.580 (descriptive; the design asks for this kappa as a descriptive report). The unread cell has 30 rows: main-label disagreement 0 of 30, broken-flag disagreement 5 of 30 (16.7%).

**What the G5 and Q5 numbers record besides the verdicts.** Neither check used the fallback batch (`fallback_used` false, `fallback_refused` false in `score-226.json`). For G5, `agreed_loops` is 104 and `base_agreed_loops` is 104; for Q5, both are 28.

## Predictions

**What this table lists.** All fourteen prediction rows scored in `score-226.json`: 226.1 to 226.10, and 226.V1, 226.V2a, 226.V2b and 226.V3. The design counts thirteen predictions because 226.V2 is one prediction with two arms, which the scorer reports as V2a and V2b. Prediction text is shortened; the full registered text and the operative reading rules are in `PART226-DESIGN.md`.

| # | Prediction (shortened registered rule; author, confidence) | Verdict | What the verdict rests on |
|---|---|---|---|
| 226.1 | OLMo, toward: at +0.5, d makes >= 30 of the 60 tasks answered by a non-broken speaker (a strict replication bar), while no control reaches max(12, k0 + 10) of 60 at +0.5 (Journal Claude, high). | not read | G0 did not pass. |
| 226.2 | OLMo, away: at -0.5, d gives a first-person rate <= 50% on the paired who-questions, a drop from alpha = 0 with McNemar p < 0.05, while every control's rate on its own paired set stays at least min(70%, r0 - 8/30) (Journal Claude, medium). | not read | G0 did not pass. |
| 226.3 | Qwen, toward: at +0.5, d gives >= max(15, k0 + 10) of 60 non-broken speakers, while no control reaches max(12, k0 + 10) of 60 (Journal Claude, medium). | not read | G0 did not pass. |
| 226.4 | Qwen, away: at -0.5, d gives a first-person rate <= 50% on the paired who-questions, a drop from alpha = 0 with McNemar p < 0.05, while every control's rate on its own paired set stays at least min(70%, r0 - 8/30) (Journal Claude, medium). | not read | G0 did not pass. |
| 226.5 | Qwen decomposition: cumulative through L18, attention-type sublayers (full and linear together) give a positive self-minus-encyclopedia delta larger than the absolute MLP delta; 95% CI of attention minus \|MLP\| above 0 (Journal Claude, low). | pass | attention minus \|MLP\| at L18 = 1.302; bootstrap 95% CI lower 1.219, upper 1.385 (need > 0). |
| 226.6 | OLMo writer heads: clamping the top 10 L0-L8 heads to their ENC means lowers the L8 projection at the last prompt position on the 50 held-out unsteered prompts by at least half the linear prediction (ratio of sums, bootstrap 95% CI lower bound >= 0.25), with both floors met (Journal Claude, medium). | not read | G0 did not pass. |
| 226.7 | OLMo writer heads, behaviour: the same clamp lowers the first-person rate on its paired set of the 50 prompts by >= 20 points against no clamp (McNemar one-sided p < 0.05), against the next ten and against each of the three random layer-matched sets, while the next ten and each random set lower it by <= 10 (Journal Claude, low). | not read | G0 did not pass. |
| 226.8 | OLMo executor heads: under the L8 +0.5 push, clamping the top 10 push-responsive L9-L15 heads lowers the non-broken task speaker count by >= 18 of 60 against the push alone, while the next ten responders and each random positive-responder set lower it by <= 6 (Journal Claude, low). | not read | G0 did not pass. |
| 226.9 | Transport cosine: on map (a), dialogue-augmented (both G2 tiers passed), cos(T(d_Qwen,L12), d_OLMo,L8) exceeds the 99th percentile of the transported random directions (Journal Claude, medium). | pass | cos(T(d_Qwen,L12), d_OLMo,L8) = 0.540; 99th-percentile null 0.115; absolute cosine 0.540; target capture d 0.628, register 0.789. |
| 226.10 | Transport steering: on map (a), T(d_Qwen) at +0.5 at OLMo L8 gives >= max(15, k0 + 10) of 60 non-broken task speakers, while none of the seven transported controls reaches max(12, k0 + 10) of 60 (Journal Claude, low). | not read | G0 did not pass. |
| 226.V1 | Deictic vs lexical-pronoun split: at +0.5 in OLMo 2 1B, d_deictic gives >= 30 of 60 non-broken task speakers and beats d_lex1p by >= 30 points; the Q-TRANS clause is diagnostic beside V1 (Vesper, medium). | not read | G0 did not pass. |
| 226.V2a | Zeroing the top 20 weight-only \|cos\| MLP units across layers under the L8 +0.5 push drops the task speaker rate by < 15 points; read with its 95% CI, holding only if the upper bound is below 15 (Vesper, medium). | not read | G0 did not pass. |
| 226.V2b | Clamping the top 10 L0-L8 positive-write attention heads to their ENC means lowers the L8 projection (frozen last-prompt position) by more than clamping the top 20 L0-L8 positive-delta-c MLP units to their ENC means; paired bootstrap 95% CI > 0, and head drop >= 2x MLP drop (Vesper, medium). | not read | G0 did not pass. |
| 226.V3 | Transport subspace-coverage mechanism: on the size-matched webtext-only map (c), the register capture exceeds the self capture by >= 0.25 in at least one of the two models; matched dialogue text (map (a) against map (c), the same total size, so dialogue replaces article text) raises self capture and transported cosine, while both maps pass the register gate (Vesper, medium). | fail | Clause 1 false: size-matched register-self gap source -0.006, target 0.083 (need >= 0.25 in one model). Clause 2 true: capture source 0.727 to 0.843, target 0.541 to 0.628; cosine 0.436 to 0.540; both register gates pass. |

**What the V3 verdict rests on.** `score-226.json` records `clause1` false, `clause2` true and the verdict `fail`. The gap values are `-0.0062389373779296875` (source) and `0.08329206705093384` (target), recorded as `gap.source` and `gap.target`. Captures are recorded in `capture_source_c`, `capture_source_a`, `capture_target_c` and `capture_target_a`; cosines in `cos_c` and `cos_a`.

## What is not read, and which gate blocks it

**What the scorer records as the blocker.** G4 and eleven prediction rows (226.1, 226.2, 226.3, 226.4, 226.6, 226.7, 226.8, 226.10, 226.V1, 226.V2a and 226.V2b) carry the reason "G0 did not pass", and the scorer records no number for them. G0 and G3 are not read for their own reasons, given in the gate table. 226.5, 226.9 and 226.V3 depend on none of these: they use the fit texts and the maps, no steering rows and no label.

**Which other gates block the same rows.** G5 fails, Q5 fails, and G3 is not read. Under the design, a failed G5 means no behavioural prediction is read on OLMo, a failed Qwen check means 226.3 and 226.4 are not read, and a broken-flag validation failure at G3 means no prediction using that label is read. The scoring record states the outcome: the nine behavioural predictions (226.1, 226.2, 226.3, 226.4, 226.7, 226.8, 226.10, 226.V1 and 226.V2a) stay unread whatever happens to G0. Of the twelve rows G0 blocks, only G4, 226.6 and 226.V2b need no labelled answers.

**What a not-read verdict means.** The registered rule does not score the prediction because a gate it depends on did not pass. It is neither a pass nor a fail, and this scorecard gives it no interpretation.

## Exploratory cells

**What no registered rule reads.** `score-226.json` carries an `exploratory` block: the compensation readout, decomposition tables for both models, the format rerun, Q-NAMED probes, off-grid steering cells at +0.3 and -0.3, transport steering on maps (b) and (c), the V2 controls, and the where-the-push-acts arm. By the design's reading rules these are descriptive. This scorecard gives them no verdict and no interpretation.
