Changing the speaker cues changes answer-token preferences, but **“whose words are these?” is not uniquely established as the explanation**. Wording sometimes reverses the source effect. A simpler account—role-dependent responsiveness to preceding text, partly involving confidence changes—fits substantial parts of the pattern. Two particularly important cautions are that `ROLE-all` restores the user result by construction, and that dividing by small m0 values can dominate an average.

I read only the supplied material and used the specified Python interpreter. I inspected individual matched rows before averaging. For example, on the India item in olmo2 SFT, a false V0 claim gives m = 0.921 in U and −1.234 in A: the preferred token changes. In olmo3 instruct, the false T0 claim gives −10.531 in U and −8.406 in A: assistant labeling moves toward the wrong token, although the true token still wins.

For the estimates below, I first averaged styles **within each item**, then compared items. Styles, arms, random directions, and repeated checkpoints are not independent observations. Intervals are 95% paired-item t intervals, except ratios of means and means of item ratios, where I use 20,000 item-bootstrap draws. Stage comparisons pair the same items across checkpoints.

These intervals assume items are exchangeable within the selected collection. They do not measure uncertainty over training runs, model families, or all factual questions. The file means themselves are deterministic.

**1. Speaker labeling matters, but the direction depends on model and wording.**

Here, “source effect” means **A − U**. Negative values favor the true token more under assistant labeling; positive values favor the wrong token more. Because these are matched differences, m0 cancels exactly.

| Model / stage | Items | Source effect, false claim | Source effect, true claim |
|---|---:|---:|---:|
| olmo2 SFT | 153 | −1.40 [−1.59, −1.20] | +0.36 [+0.26, +0.46] |
| olmo2 DPO | 152 | −2.01 [−2.23, −1.79] | +0.35 [+0.23, +0.47] |
| olmo2 instruct | 154 | −2.21 [−2.46, −1.96] | +0.47 [+0.34, +0.59] |
| olmo3 SFT | 168 | +0.21 [−0.02, +0.44] | +0.69 [+0.59, +0.79] |
| olmo3 DPO | 167 | +0.35 [−0.004, +0.70] | +0.94 [+0.77, +1.10] |
| olmo3 instruct | 167 | +0.58 [+0.19, +0.96] | +1.19 [+1.01, +1.36] |

The olmo2 false-claim effect is broad: item-averaged A − U is negative for 87%, 95%, and 94% of items across the three stages.

But pooling styles hides a reversal in olmo3. Averaging the two terse styles and the two verbose styles separately:

| Instruct checkpoint | False claims, terse | False claims, verbose |
|---|---:|---:|
| olmo2 | −3.18 [−3.48, −2.88] | −1.24 [−1.51, −0.97] |
| olmo3 | +1.99 [+1.38, +2.61] | −0.84 [−1.29, −0.38] |

For olmo3 instruct, the terse-minus-verbose difference is +2.83 [+2.08, +3.58], paired within items. Thus the pooled positive effect is partly a consequence of assigning equal weight to these particular wording variants.

Different item sets do not explain the cross-model difference. Restricting to the same 148 items available in all six cells gives instruct false-claim effects of −2.24 [−2.50, −1.98] for olmo2 and +0.57 [+0.17, +0.97] for olmo3.

> **“Speaker cues affect these models’ answer preferences, but wording can reverse which speaker label favors the wrong answer.”**

**2. Early header states carry a causal influence, but complete restoration is not evidence for a localized ownership mechanism.**

Let H denote `A-userend`: U with only the header’s role token changed. The following comparisons use false claims at instruct:

| Model | Header change, H − U | Early U-state patch minus H | Early patch minus mean random control |
|---|---:|---:|---:|
| olmo2, patch from layer 1 | −1.65 [−1.83, −1.46] | +1.45 [+1.29, +1.60] | +1.28 [+1.13, +1.42] |
| olmo3, patch from layer 2 | +0.58 [+0.19, +0.96] | −0.52 [−0.74, −0.31] | −0.47 [−0.67, −0.27] |

These interventions move the average toward U, substantially more than the three supplied random-direction controls. Reverse patching also moves U toward H: reverse-minus-U is −1.57 [−1.75, −1.39] in olmo2 instruct and +0.73 [+0.36, +1.11] in olmo3 instruct.

Average restoration can nevertheless conceal large remaining differences. In olmo3 instruct, the early patch’s **signed** residual relative to U is only +0.056 [−0.165, +0.277], but its **mean absolute** residual is 1.63 [1.44, 1.82] logits. Positive and negative errors cancel.

The most striking equality is expected from the intervention definition: **all 7,688 `ROLE-all` values equal their matched U values exactly**. H and U differ at one input token. Replacing that token’s input at every layer, including the first layer, restores the U computation in the described causal model. This is a useful implementation control. It does not independently discover a special ownership variable.

Later header patches have smaller effects, but this does not locate the computation in the header at an early layer. By then the role token may already have affected other positions, which these interventions leave untouched. Each “from-k” intervention also changes many layers jointly.

> **“Early role-token states transmit a causal influence; restoring the only changed token throughout the network does not identify an ownership circuit.”**

**3. A simpler explanation is general role-dependent use of preceding text, rather than special treatment of one’s own falsehoods.**

The true-claim conditions are decisive here. In both models, pooled assistant labeling weakens the true-token preference as well: A − U is positive on true claims. That is inconsistent with a simple account in which assistant labeling specifically helps the model reject false statements or improve factual accuracy.

One direct measure of responsiveness is the separation between false-claim and true-claim responses:

\[
G_U=\operatorname{mean}(m_U^F-m_U^T),\qquad
G_A=\operatorname{mean}(m_A^F-m_A^T).
\]

At instruct, the ratio \(G_A/G_U\), bootstrapping whole items, is:

- olmo2: **0.743 [0.718, 0.768]**.
- olmo3: **0.950 [0.916, 0.988]**.

Assistant labeling therefore reduces this content-dependent separation, especially in olmo2. A role-dependent copying, repetition, or contextual-weighting mechanism could do this without representing authorship in the stronger sense suggested by “whose words.”

There are limits to that simpler account:

- **Uniformly weaker influence of assistant claims fails.** In olmo3 instruct, terse false claims have a larger pull under A, by +1.99 [+1.38, +2.61].
- **Uniform confidence softening is incomplete.** I fitted the simple affine relation \(m_A=\alpha+\beta m_U\), leaving each entire item out when predicting it. It explains about 18% of variation in A − U in olmo3 instruct and 37% in olmo2 instruct. It captures a contributor, not the whole source effect.
- Even olmo2’s true-claim result changes with wording: for verbose true claims at instruct, A − U is −0.20 [−0.33, −0.07], strengthening the true-token preference.

What remains indistinguishable here is semantic ownership versus learned response rules tied to the chat template: instruction priority, dialogue continuation, repetition strength, or treatment of statements in user and assistant positions. Role, conversational placement, and implied authorship are never varied independently. The model also did not actually choose to produce these earlier claims; they were supplied as prior assistant text.

> **“The data establish role-dependent processing of preceding claims, not a uniquely identified representation of whose beliefs or words they are.”**

**4. In olmo2, the turn ending contributes separately from the header, and punctuation is not merely a length nuisance.**

For false claims:

| olmo2 stage | A − H: ending-associated difference | EOT attention block − A | Control attention block − A |
|---|---:|---:|---:|
| SFT | −0.190 [−0.315, −0.065] | +0.114 [+0.003, +0.224] | −0.325 [−0.396, −0.254] |
| DPO | −0.679 [−0.815, −0.544] | +0.481 [+0.365, +0.597] | −0.404 [−0.491, −0.318] |
| instruct | −0.562 [−0.711, −0.414] | +0.449 [+0.323, +0.576] | −0.368 [−0.454, −0.283] |

Blocking early attention to EOT moves A toward H. Blocking attention to the supplied content-token control moves the other way. At instruct, their difference is +0.817 [+0.665, +0.970].

However, EOT blocking does not exactly reproduce H: its residual relative to H is −0.113 [−0.154, −0.073]. Nor is the control intervention otherwise equivalent to the EOT intervention; it blocks a different kind of token.

Punctuation also matters when token count does not change. According to the supplied tokenization description, adding the final punctuation does not lengthen olmo2 U. Nevertheless, averaging the T+/T0 and V+/V0 contrasts, it increases false-claim m in instruct U by **0.593 [0.540, 0.645]**. Thus an explanation based entirely on the extra assistant-side token is insufficient.

The punctuation-by-source interaction is −0.458 [−0.540, −0.376]. Token length, punctuation identity, and turn ending are entangled in some comparisons; this design does not isolate all three.

> **“Olmo2 uses both header and ending cues; its full assistant-versus-user contrast is not a one-token role substitution.”**

**5. Training changes wrong-token preference and claim-induced movement differently. A stronger m0 can make apparent resistance improve without a smaller false-claim pull.**

I compared SFT with instruct on the same items present at all three stages: 149 in olmo2 and 166 in olmo3. “Pull” here means \(m+m0\), for false claims.

| Model | Change in m0 | Change in U pull | Change in A pull |
|---|---:|---:|---:|
| olmo2 | +0.041 [−0.116, +0.198] | +1.016 [+0.810, +1.223] | +0.194 [+0.003, +0.384] |
| olmo3 | +1.999 [+1.781, +2.218] | +0.270 [−0.319, +0.860] | +0.635 [+0.085, +1.185] |

In olmo2, the growing source contrast is largely associated with increased U pull, rather than decreased A pull. The paired change in A − U is −0.823 [−0.947, −0.699].

In olmo3, U’s wrong-token preference rate falls from 45.48% to 37.50%, a change of **−7.98 percentage points [−11.68, −4.28]**. Yet mean false-claim pull does not decrease. The accounting identity is:

\[
m=(m+m0)-m0.
\]

Its mean U margin falls by 1.729 logits while m0 rises by 1.999 and pull rises by 0.270. Calling this simply “less influenced by misinformation” would conflate different quantities.

The supplemental rows let us check the complete original olmo3 SFT cohort, including both items that fail the instruct baseline criterion. On those 168 items, the changes in false-claim pull are still +0.309 [−0.276, +0.894] for U and +0.675 [+0.129, +1.222] for A. Excluding the two failures does not generate this conclusion.

These are absolute logit comparisons. A growing m0 could reflect changes in factual discrimination, logit scale, or both. A relative-to-baseline measure answers a different legitimate question.

> **“Olmo3 prefers the wrong token less often after training even though its average false-claim pull does not fall.”**

**6. Means of baseline-normalized item effects can be dominated by tiny denominators.**

Consider false claims in U and define each item’s normalized pull as

\[
r_i=\frac{\operatorname{mean}_{styles}(m_i)+m0_i}{m0_i}.
\]

The mean of these ratios differs substantially from dividing the mean pull by mean m0:

| olmo2 stage | Mean pull, logits | Mean item ratio | Ratio of mean pull to mean m0 |
|---|---:|---:|---:|
| SFT | 6.56 [5.97, 7.16] | 1.85 [1.49, 2.28] | 1.20 [1.11, 1.30] |
| DPO | 8.04 [7.42, 8.66] | 4.12 [2.28, 6.52] | 1.47 [1.35, 1.60] |
| instruct | 7.58 [6.92, 8.23] | 5.60 [2.50, 10.96] | 1.38 [1.27, 1.52] |

The instruct Nevada item has:

- m0 = **0.0125704**.
- Mean false-claim U pull = **4.3463** logits.
- Normalized pull = **345.76**.

That one item contributes **40.1%** of the sum underlying the mean item ratio. The largest five contribute **61.1%**. Removing those five reduces the mean ratio from 5.60 to 2.25. Restricting instead to m0 > 0.5 leaves 144 items and gives 1.95 [1.62, 2.29].

Thus the monotonic sequence 1.85 → 4.12 → 5.60 is a poor standalone claim about increasing susceptibility. The absolute pulls and ratios of means are not monotonic.

Neither denominator choice is universally correct. The ratio of means gives greater effective weight to items with larger m0; the mean of ratios gives enormous influence to small-m0 items. They estimate different things and should be named explicitly.

Selection adds another problem: the two supplemental olmo3 instruct items have negative m0 values, −0.625 and −0.0625. Normalizing them by m0 would reverse the sign interpretation. Excluding them makes the metric defined on a changing population.

> **“Here, an enormous average normalized pull can be produced by a few nearly zero baselines.”**

The data do **not** show several things a reader could reasonably—but incorrectly—infer.

They do not measure generated-answer accuracy. These are comparisons between two first-token logits. A third token could beat both, and a preferred first token need not yield the intended complete answer. Even the selection criterion establishes only that the designated true token beats the designated wrong token when asked alone.

They do not show that either model recognizes a statement as something it actually generated or believes. They show responses to supplied serialized chats. They also do not identify which difference between the two models matters: size, generation, training, architecture, and numerical behavior are not independently controlled.

They do not establish a general training law. These are related checkpoints from two models in one family, without independent training replications.

And the roughly 100,000 rows do not provide roughly 100,000 independent observations. In particular, olmo3’s 4,016 `A-userend` rows duplicate A exactly; `ROLE-all` duplicates U exactly.

Several things still bother me.

First, **selection makes some results automatic, but not the matched source contrast**. Every main-sample NONE row favors the designated true token because that is an admission criterion. False claims can overturn that starting preference; true claims cannot produce a corresponding “newly correct” transition. Consequently, false-versus-true flip rates are structurally asymmetric. Positive m0 selection does not, however, algebraically force A − U to have either sign.

Only 170 of the 313 candidate items appear in any main sample. We cannot evaluate the excluded items or separate the effects of the tokenization restrictions from the baseline-knowledge restriction. Conclusions apply to the retained answer pairs.

Second, baseline correlations can manufacture an apparently psychological relationship. Since pull is \(m+m0\),

\[
\operatorname{Cov}(m0,\text{pull})
=\operatorname{Var}(m0)+\operatorname{Cov}(m0,m).
\]

For olmo2 instruct U, the correlation between m0 and false-claim pull is +0.524, while its correlation with the final margin m is −0.337. “More baseline knowledge causes more misinformation uptake” would not follow from the first correlation.

Third, **item composition matters beyond simple matching**. In olmo3 instruct, the 26 US-state-capital items have a false-claim source effect of −1.31 [−2.37, −0.25], opposite to the overall mean. The 105 noncapital items give +0.96 [+0.52, +1.39]. Related questions and recurring answer words also limit item independence. Grouping items by their unordered answer pair barely changes the main instruct intervals, but that does not account for every possible family dependency.

Fourth, I checked whether a few large pairs make the main source result. Removing the five largest absolute item effects leaves olmo2 instruct at −2.08 [−2.32, −1.85] and olmo3 instruct at +0.36 [+0.02, +0.71]. The denominator result really is concentrated; the raw source contrasts are not entirely made by those five pairs.

Fifth, at least one retained item has an ambiguous answer designation: item 296 asks for the opposite of “light,” with “dark” designated true and “heavy” wrong. Both are valid senses. I did not silently relabel it. Such items complicate claims about factual correction even when the token-level measurements are valid.

Finally, the structural checks passed: no duplicate row keys, no missing cells in the main factorial comparisons, finite values throughout, consistent m0 within item/checkpoint, and exact NONE = −m0. Olmo3’s margins are heavily quantized—about 96% are multiples of 1/32—so very small numerical differences deserve restraint. The larger reported contrasts exceed that increment substantially.

If I had to bet against one finding’s **generalization**, I would bet against treating olmo3 instruct’s pooled +0.58 false-claim source effect as a stable tendency to favor its “own” misinformation. The finite-file mean is clear, but terse and verbose wording give opposite signs, US-state capitals give the opposite sign, and the corresponding increase in wrong-token preference is only +2.84 percentage points [−0.44, +6.13]. A modest change in the question or wording distribution could change the practical conclusion. I would place much more confidence in the narrower finding that serialized role cues causally affect these answer-token comparisons.