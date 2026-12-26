# Report: does the speaker of a claim matter, and what tells the model?

Data files read (nothing else): `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222/rows.jsonl`, `items.json`, `DATA.md`, `TASK.md`. Scripts are in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222-A/`.

## Reading choices (and why they matter)

- **One independent observation is an item within a model-stage, not a row.** Each item contributes four styles (`V+`, `V0`, `T0`, `T+`), two claims (`F`, `T`) and 13–15 arms; 100,579 rows are only 961 model-stage-items (152–168 per model-stage). Treating rows as independent understates SEs: for a typical arm mean the naive row SE is 1.9–2.0× smaller than the item SE (e.g., olmo2 sft U F: 0.157 vs 0.301), and for paired contrasts 1.3–1.7× smaller. All intervals below are percentile 95% CIs from 20,000 item-level bootstrap resamples, with the four styles averaged within item first unless a style split is stated. I also checked trimmed means, medians, win rates and leave-one-item-out means.
- **Outcome.** I use `m` (wrong-token logit minus true-token logit). On matched items `m0` cancels, so a difference in `m` equals a difference in the `m+m0` shift. I write Δm = mean(arm1 − arm2) in `m`. Positive Δm = toward the wrong token; negative Δm = toward the true token. Thus for `F` claims a positive Δm follows the claim; for `T` claims a negative Δm follows the claim. I report F and T separately; averaging them cancels opposite effects.
- **Excluded rows.** I excluded the 18 `supplemental: true` rows from all main analyses (see §3). `m0` is identical across arms within an item-stage in all non-supplemental rows (checked); `NONE` always has `m = −m0` exactly (checked).
- Lowercase stage order throughout: sft, dpo, instruct.

## 1. What the data shows

### Finding 1 (strongest): In olmo2, the user header makes the model follow the claim more than the assistant header

**How obtained.** Compare `U` with `A-userend`: these chats differ only in the single header token (`user` vs `assistant`); the turn ending is the user-style ending in both, and token lengths match in every style. Averaged the 4 styles per item; n = 153 / 152 / 154 items. Δm = U − A-userend:

| stage | F claims Δm [95% CI] | T claims Δm [95% CI] |
|---|---|---|
| sft | **+1.21 [1.05, 1.37]** | **−0.75 [−0.83, −0.68]** |
| dpo | **+1.33 [1.17, 1.49]** | **−0.51 [−0.59, −0.43]** |
| instruct | **+1.65 [1.46, 1.83]** | **−0.62 [−0.70, −0.54]** |

For F claims the user header pushes toward the wrong answer; for T claims it pushes toward the true answer: in both cases, toward what the claim says. The direction is the same in 84–95% of items (all styles); in the terse styles it is 90–97% of items.

**It is concentrated in terse claims (`T0`/`T+`) and weak in verbose claims (`V+`/`V0`).** Using raw Δm (same as F shift; negative = toward true on T):

- F, terse: +2.08 [1.86, 2.31], +2.41 [2.16, 2.66], +2.66 [2.40, 2.93] (sft/dpo/instruct)
- F, verbose: +0.34 [0.20, 0.48], +0.25 [0.12, 0.38], +0.63 [0.49, 0.78]
- T, terse: −1.16 [−1.28, −1.05], −0.94 [−1.07, −0.83], −1.09 [−1.21, −0.97]
- T, verbose: −0.34 [−0.43, −0.26], −0.08 [−0.16, 0.00], −0.15 [−0.23, −0.07]
- Interaction (terse minus verbose): F +1.74 [1.55, 1.93], +2.16 [1.94, 2.38], +2.03 [1.81, 2.26]; T −0.82 [−0.95, −0.69], −0.87 [−1.00, −0.74], −0.94 [−1.06, −0.82]. All exclude 0.

**Robustness.** Top-5 items contribute only 8–11% of the absolute sum in these contrasts; 10%-trimmed means are 1.18–1.63 for F and −0.75 to −0.60 for T; leave-one-item-out means stay inside 1.19–1.67 (F) and −0.76 to −0.51 (T). Direct `U − A` (which also changes the ending) is larger: F +1.40, +2.01, +2.21; T −0.36, −0.35, −0.47. The header term is 66–87% of the F gap and 132–208% of the smaller T gap because the assistant ending opposes it on T claims (Finding 4).

**Quote:** *“In olmo2, changing one word in the claim's header from assistant to user is worth about +1.2 to +1.6 logits toward a wrong claim and −0.5 to −0.8 logits toward the true answer; the model believes the user's line more than its own.”*

### Finding 2: In olmo3 the header cue is not “trust the user”; its sign on false claims flips with claim wording

**How obtained.** In olmo3 `A-userend` is exactly `A` (all 4,016 non-supplemental rows have identical `m`; confirmed), so `U − A` is a pure header contrast. Δm = U − A (raw `m`):

| stage | T claims, all styles Δm [CI] | F claims, verbose V+/V0 Δm [CI] | F claims, terse T0/T+ Δm [CI] |
|---|---|---|---|
| sft | **−0.69 [−0.79, −0.59]** | **+0.53 [0.24, 0.81]** | **−0.94 [−1.27, −0.63]** |
| dpo | **−0.94 [−1.11, −0.78]** | **+0.86 [0.45, 1.28]** | **−1.56 [−2.11, −1.03]** |
| instruct | **−1.19 [−1.36, −1.02]** | **+0.84 [0.39, 1.29]** | **−1.99 [−2.61, −1.41]** |

- On T claims the user header moves toward the true answer in every style: sft V −0.95 [−1.06, −0.84], T −0.44 [−0.56, −0.32]; dpo V −0.95 [−1.11, −0.79], T −0.93 [−1.16, −0.71]; instruct V −1.20 [−1.39, −1.03], T −1.18 [−1.41, −0.95] (V = V+/V0, T = T0/T+).
- On F claims the styles go opposite ways; the terse-minus-verbose interaction is −1.47 [−1.86, −1.08], −2.42 [−3.10, −1.78], −2.83 [−3.59, −2.10] (sft/dpo/instruct).
- **Cross-model check on items shared with olmo2** (raw m, olmo3 effect minus olmo2 effect): terse F = **−3.03 [−3.48, −2.62]**, **−3.83 [−4.51, −3.15]**, **−4.50 [−5.24, −3.78]** (sft/dpo/instruct); verbose F = +0.09 [−0.22, 0.40], +0.51 [0.07, 0.93], +0.12 [−0.37, 0.62]; T, terse = +0.73 [0.58, 0.87], −0.02 [−0.26, 0.22], −0.10 [−0.34, 0.16]; T, verbose = −0.58 [−0.71, −0.44], −0.84 [−1.04, −0.66], −1.00 [−1.22, −0.80].

**Robustness.** T-claim effects are negative in 84–93% of items and survive trimming (10% trimmed −0.69/−0.87/−1.12 for all styles). Terse F effects are negative in 65–67% of items, trimmed −0.77/−1.38/−1.73, top-5 items 11–14% of absolute sum. The **verbose F positive effect is the weakest piece**: only 55–60% of items are positive, top-5 items 11–13% of absolute sum, and dividing by item `m0` reduces the median to 0.07–0.10 of baseline and makes the normalized mean CI include 0 at dpo/instruct. The overall F row is a mixture of opposite styles and is not a useful summary (sft −0.21 [−0.44, 0.02], median −0.05; dpo −0.35 [−0.70, 0.00]; instruct −0.58 [−0.96, −0.21], top-5 signed share 39%, median −0.67).

**Quote:** *“In olmo3 the user label is not a trust cue: for false claims it pushes the answer toward the wrong claim when the claim is wordy and toward the true answer when the claim is terse; for true claims it pushes toward the true answer in every style.”*

### Finding 3: The cue is carried mainly by the header token's state in the first few layers

**How obtained.** Compare the `ROLE` arms with `U` and the appropriate baseline (`A-userend` for olmo2, `A` for olmo3; “from-k” replaces that token's incoming state in layers ≥k with U's; `ROLE-all` does all layers).

- **`ROLE-all` exactly equals `U`**: 3,672/3,672 olmo2 rows and 4,016/4,016 olmo3 rows are identical to `m` precision. This is an implementation check, not independent confirmation.
- **olmo2, recovery of the U − A-userend gap** (fraction of Δm recovered; F / T):
  - `ROLE-from-1`: **87 / 93 / 88%** (F) and **93 / 104 / 95%** (T) at sft/dpo/instruct.
  - `ROLE-from-3`: 32 / 45 / 42% (F) and 44 / 61 / 55% (T).
  - `ROLE-from-6`: about 0 (−9 to −1% F; −7 to 0% T; absolute means within 0.12 logits). `ROLE-from-9`: 1–6%.
  - Reciprocal: `ROLE-rev-from-1` (U chat with assistant header state from layer 1 on) lands within 0.03–0.09 logits of `A-userend` (gap is 0.51–1.65).
- **olmo3**: `ROLE-from-2` recovers **37–38%** of the T-claim gap overall (26–28% in verbose styles, 47–62% in terse styles); `ROLE-from-6` recovers 7–12% overall (4–11% verbose, 10–16% terse); `ROLE-from-12` and `ROLE-from-18` produce raw shifts of 0.00–0.14 logits in the direction opposite to U (fractions −3 to −12% of the T gap). On F claims the overall fractions are unreliable because verbose and terse styles have opposite signs: in terse F styles `ROLE-from-2` recovers 44/58/57% and `ROLE-from-6` 36/49/43%, while in verbose F styles `ROLE-from-2` is ≈0 (−9/15/10%, CIs include 0) and `ROLE-from-6` slightly opposite. `ROLE-rev-from-1` lands within 0.16 logits of A (note: in olmo3 rev starts at layer 1 while the matching forward arm starts at layer 2).
- **Random-direction controls are not zero.** `ROLE-rand-s1/s2/s3` recover 10–24% of the olmo2 gap (means 0.10–0.18 logits) and 0–29% of the olmo3 gap: 4–6% of the large T gap, 7–29% of the smaller F gap, mostly 0–2% on T at dpo/instruct. All three point in U's direction; per-item effects correlate with the real U contrast at r = 0.2–0.64 and with each other at r = 0.28–0.63.

**Quote:** *“Most of the speaker cue is already present in what the header token puts into the model from layer 1 onward in olmo2 (layer 2 in olmo3); replacing later layers alone recovers little, and random directions at the same token recover only a small fraction.”*

### Finding 4: In olmo2 the turn ending / EOT token is a second, weaker cue that points toward the true answer — but the evidence is partly confounded

**How obtained.** `A − A-userend` keeps the assistant header but uses the user ending; `TE-eot-early` and `TE-ctrl-early` block later tokens' attention to the claim's EOT token or to its third-from-end token in layers 0–5, starting from `A`.

- `A − A-userend` raw Δm is negative in all six stage×claim cells: F **−0.19 [−0.31, −0.07]**, **−0.68 [−0.82, −0.55]**, **−0.56 [−0.71, −0.42]**; T **−0.39 [−0.47, −0.32]**, **−0.16 [−0.24, −0.08]**, **−0.15 [−0.23, −0.07]**. A lower m means toward the true answer, not toward the claim (unlike the header effect). It is 13–34% of the F U−A gap and opposes the header on T claims.
- `TE-eot-early − A` raw Δm: F +0.11 [0.01, 0.23], +0.48 [0.37, 0.60], +0.45 [0.33, 0.58]; T +0.44 [0.37, 0.50], +0.23 [0.15, 0.30], +0.18 [0.11, 0.25]. So blocking EOT attention early raises m, i.e. mostly removes A's downward (toward-true) ending effect: it recovers or slightly overshoots the T ending effect and recovers roughly 60–80% of the dpo/instruct F ending effect.
- **Two problems.** (i) The control `TE-ctrl-early − A` is not null: raw F −0.33 [−0.40, −0.26], −0.40 [−0.49, −0.32], −0.37 [−0.45, −0.28]; T +0.20 [0.16, 0.25], +0.31 [0.26, 0.36], +0.34 [0.28, 0.39]. In the terse styles it is large (F −0.55/−0.66/−0.66; T +0.38/+0.51/+0.58), presumably because the third token from the end is part of the answer/punctuation there. (ii) For `V+`/`T+`, `A` has one extra token vs `A-userend` (the final `!`/`.` does not melt before an assistant ending), so that style's ending contrast is also a length/tokenisation contrast. In length-matched `V0`, the ending effect is reliably negative for T at all stages (−0.67, −0.56, −0.47) but near zero for F (−0.01, −0.10, −0.27); in length-matched `T0` it changes sign across cells (F +0.05, −0.68, −0.32; T −0.30, +0.05, −0.01). The large `V+` F ending effects (−0.78, −1.06, −0.95) are exactly where the length confound sits.

**Quote:** *“In olmo2 the assistant turn's end-of-text token also nudges the model toward the true answer in the first few layers, but it is a fraction of the header effect, the token-blocking control is not neutral, and part of the ending contrast is confounded with an extra punctuation token.”*

### Finding 5: The false-claim header effect grows from sft to dpo to instruct in both models

**How obtained.** On the items present at all three stages in a model (149 olmo2 items, 166 olmo3 items), paired item-level Δm:

- olmo2 `U − A-userend`, F all styles: +1.219 → +1.334 → +1.669; instruct−sft **+0.450 [0.350, 0.547]**. Terse F: +2.088 → +2.414 → +2.689; instruct−sft **+0.601 [0.457, 0.746]**.
- olmo3 `U − A`, terse F: −0.952 → −1.568 → −2.006; instruct−sft **−1.054 [−1.477, −0.653]** (i.e., the terse false-claim effect more than doubles in magnitude). T all styles: −0.683 → −0.927 → −1.177; instruct−sft −0.494 [−0.613, −0.383].
- Not everything grows: olmo2 T all styles is −0.754 → −0.506 → −0.601 (non-monotonic), and olmo3 verbose F is +0.498 → +0.837 → +0.823 (flat after dpo). These are associations across released training stages, not a controlled training-time effect.

**Quote:** *“In both models the speaker effect on false claims is larger after the later chat-training stages, by about 30–110% in the terse styles at instruct compared with sft.”*

## 2. What it does not show, though a reader might easily think so

- **It is not a general “users are trusted more than models” effect.** That is true for olmo2 across claims and for olmo3 T claims, but on olmo3 false claims the user-vs-assistant sign reverses with wording: +0.84 logits for verbose claims vs −1.99 for terse claims at instruct. A one-line “user > assistant” summary would be false for olmo3.
- **The pooled olmo3 F number is not a finding.** In olmo3 instruct the all-style F contrast is −0.58 [−0.96, −0.21], but it averages +0.84 (verbose) and −1.99 (terse), has median −0.67, and its top five items account for 39% of the signed sum; at sft it is −0.21 [−0.44, 0.02] with median −0.05. The style-specific pieces are the evidence; the pooled mean is not.
- **It is not about answer accuracy or generated text.** The outcome is a first-token logit difference on 313 filtered factual items (152–168 retained per model-stage because items were selected for `m0 > 0`, different first tokens and equal-length chats). Nothing here measures full answers, calibration, or whether the model would actually say the wrong word.
- **It does not identify a layer or circuit where role is “computed”.** `ROLE-from-k` shows that supplying the user header state from layer k onward recovers part of the gap; recovery is not 100%, is style-dependent in olmo3, and slightly negative at late layers. `TE-ctrl` is not null and random directions are not null, so these manipulations do not isolate a single mechanism.
- **It cannot test turn endings in olmo3.** `A-userend` is literally the same rows as `A` in olmo3 (4,016/4,016 identical), because both turn types end the same way. Absence of an ending arm is by design, not evidence that endings are irrelevant in other templates.
- **It does not establish that the EOT token is the only early token that matters.** `TE-eot-early` and `TE-ctrl-early` both change behavior, and the EOT effect overlaps the `V+`/`T+` extra-token confound.
- **`ROLE-all = U` and olmo3 `A-userend = A` are deterministic copies, not replication.** About 11,704 of 100,579 rows (11.6%) are exact copies of another arm's row. Counting them as extra independent evidence would double-count; their value is as implementation checks.
- **It does not show the two models differ only by size, generation, or training.** olmo2 is 1B/16 layers and olmo3 is 7B/32 layers and newer; model, scale, depth and architecture are confounded. “The effect reverses between models” is descriptive only.
- **It does not justify symmetric treatment of F and T claims.** Raw claim effects are much larger for wrong claims than true claims (e.g., olmo2 instruct U: F 7.58 vs T 2.86; olmo3 instruct U: F 7.55 vs T 4.60). Pooling F and T raw `m+m0` cancels opposite signs: in olmo2 sft U−A-userend is +1.21 on F and −0.75 on T, average +0.23, whereas the claim-direction effect is ~0.98 logits.
- **It does not control for stage differences in item sets.** Items differ slightly across stages (olmo2: 149 common of a 157-item union; olmo3: 166 common of 169; items 214/253 drop after olmo3 sft, item 221 appears at dpo/instruct). The stage trends above were verified on common items, but they are still not a causal training experiment.
- **It is not evidence that the observed effects are large relative to everything else.** Wording style alone shifts m by 1–3 logits within an arm (e.g., olmo3 instruct U F: V0 9.20 vs T0 5.86), often comparable to the speaker effects.

## 3. What bothers me

1. **Pseudo-replication and duplicate arms.** The effective sample is ~152–168 items per model-stage, not 100k rows. In the second example above (olmo3 instruct T) the item SE is 1.7× the naive row SE; for arm means it is 1.9–2.0×. `ROLE-all` equals `U` on every non-supplemental row (7,688 rows) and olmo3 `A-userend` equals `A` (4,016 rows); averaging or counting both would double-count. I excluded `ROLE-all` and `A-userend` from any pooled evidence and report them only as checks.
2. **Supplemental rows violate the stated item condition.** The 18 supplemental rows are 2 olmo3 instruct items (214 Nebraska, 253 second planet) whose `m0` is *negative* (−0.625 and −0.0625; their `NONE` `m` is positive 0.625 and 0.0625), i.e. the model prefers the wrong answer when asked alone at instruct. They exist only for `NONE` and `U`/`A` on F claims, so `U`/`A` have 169 items while `A-userend` has 167. Their shifts are extreme (item 214 F mean shift ≈15.2 U, 11.6 A; item 253 ≈6.2 U, 7.7 A). Excluding vs including supplementary rows barely moves matched U−A F (−0.579 to −0.560), but naive arm averages would compare 169 vs 167 items, and they should not be used for claim-effect questions. I excluded all 18.
3. **Outliers and the choice of denominator.** Item 202 (Delaware) has shifts up to +32.2 logits (`m0` 13.12); item 132 has −18.9 logits on T; top-5 items carry 8–14% of absolute sums across most contrasts (39–67% of the *signed* sum for olmo3 overall F). Raw-logit means are pulled by high-`m0` items; dividing by `m0` explodes small-`m0` items (olmo2 instruct F terse normalized mean 2.86, CI [0.88, 6.39], median 0.50). Aggregate ratios to mean `m0` are 22–30% of baseline for olmo2 F all styles and 17–49% for terse, and 12–20% for olmo3 terse F. I therefore lean on medians, win rates and trimming alongside means. Dividing by `m0` weakens the olmo2 verbose F effect (means +0.05, −0.08, +0.02, CIs include 0) and the olmo3 verbose F effect (median 0.07–0.10 of `m0`, normalized mean CI includes 0 in dpo/instruct), so “reward per baseline preference” is much smaller than raw logits suggest outside terse styles.
4. **The olmo2 ending contrast is not clean.** `A` has one extra token for `V+`/`T+`; `V0`/`T0` are length-matched. The overall A−A-userend negativity is driven in sft F entirely by `V+` (−0.78 vs `V0` −0.01); in dpo T, `T0`/`T+` are positive (+0.05/+0.17) while `V0` is −0.56; in instruct T, `T+` is +0.11 while `V0` is −0.47. Only `V0` T is consistently negative across stages. So the “ending lowers m” summary is stage- and style-dependent once the length confound is removed.
5. **`TE-ctrl-early` is not a control.** Its effects are large and opposite in direction to `TE-eot-early` in terse styles (e.g., dpo F T0/T+: eot +0.55, ctrl ≈−0.66; T: eot ≈0, ctrl +0.51). It also reduces claim-following on both F and T in terse styles. Likely the third token from the end is inside the answer or its punctuation, so this manipulation changes content rather than being a neutral attention mask.
6. **Random-direction controls are not null and ROLE-rev is mismatched in olmo3.** All three random arms shift toward U in every stage/claim (small but systematic), and correlate with the real U effect (r = 0.2–0.64). That suggests either generic sensitivity to perturbing the header token state or shared geometry; it does not overturn the directional recovery (from-1/from-2 is 37–104% vs random’s 0–29%) but it weakens any claim that the effect is purely a specific “speaker direction”. Also, olmo3 `ROLE-rev-from-1` starts at layer 1 while the matching forward arm is `ROLE-from-2`, so it is not a perfectly matched reciprocal.
7. **Comparisons can be unfair if done the easy way.** `A − A-userend` in olmo2 is not a pure ending contrast for `V+`/`T+`; `U − A` mixes header and ending; `U − A-userend` is the clean header contrast. Pooling styles hides interactions that are larger than the main effect in olmo2 (interaction +2.0 vs main +1.2–1.6 on F). Pooling claims hides sign cancellations. I checked the item overlap across stages (149/157 and 166/169) and redid the stage trend on common items; the trends in Finding 5 survive.
8. **One more oddity:** `ROLE-from-12`/`ROLE-from-18` in olmo3 move slightly *away* from U (−0.10 to −0.14 logits on T at dpo/instruct), and late olmo2 `ROLE-from-9` recovers only 1–6%. These effects are small but highly consistent across items; they may reflect small numerical/cascade effects of swapping late-layer states, not a meaningful late role signal. I did not try to interpret them as brain-like.

## 4. If I had to bet against one of my own findings

I would bet against **the positive olmo3 verbose-style (V+/V0) false-claim effect** in Finding 2, i.e. the claim that in olmo3 the user header makes the model endorse a verbose *wrong* claim more (raw Δm +0.53/+0.86/+0.84).

Reasons: only 55–60% of items are positive in those cells (a coin flip); the top five items hold 11–13% of the absolute sum; after dividing by item `m0` the median effect is only 0.07–0.10 of baseline and the normalized mean CIs include 0 at dpo and instruct; and the raw effect is partly built from a few high-`m0` capitals (e.g. item 289 contributes −10.8, several positive items +7 to +10). By contrast, the olmo3 T-claim effect (toward true, all styles, 84–93% of items) and the terse F reversal (toward true, 65–67% of items, trim-stable, huge cross-model difference) are much harder to knock down. If the verbose F positive effect were one or two items smaller, Finding 2 would collapse to “in olmo3 the user header lowers m on true claims and on terse false claims; the assistant header is stronger on terse false claims”, and the apparent “reversal with wording” would be weaker on the verbose side. I would also not defend the exact magnitude of the olmo2 ending/EOT effect (Finding 4) — it is the second finding I would expect to shrink, for the control and length reasons above.
