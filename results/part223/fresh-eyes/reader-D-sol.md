# Who said it? Separate the header from the ending

I measured how much the answer tracks the claim. Within a frame, **C = m(false) − m(true)** in natural log odds. This changes the claimed word at fixed length. The question-alone adjustment is **+m0** on both terms and cancels. Positive C means more weight on the wrong token relative to the true one when the claim switches to false.

**H = C(U) − C(AP)** isolates one header token. **E = C(AP) − C(A)** measures the ending change. Their sum compares the two ordinary frames. Positive H means stronger tracking under the user header.

I averaged the two styles equally within each of 85 shared questions, using main unless specified. Brackets are pointwise 95% percentile intervals from 30,000 paired bootstraps of whole questions, keeping every model, style and checkpoint together. They describe sensitivity to item mix under item independence. Repeated templates may narrow them artificially. There’s one training history.

## Findings

**1. Chat training reverses the header effect. In ordinary turns the user claim wins at all three checkpoints.** H increased on 84/85 items from B to Instruct. The exception was baby cat (#231), −2.00 to −3.02. E fell on all 85. These changes largely cancel. For false claims alone, the U−AP difference in m grew by 2.63 [2.32, 2.93], while the ordinary U−A difference changed by just −0.06 [−0.33, 0.21].

| Model or paired change | H | E | U−A |
|---|---:|---:|---:|
| B | −2.18 [−2.39, −1.97] | 5.85 [5.35, 6.35] | 3.67 [3.33, 4.01] |
| SFT | 1.43 [1.18, 1.68] | 0.76 [0.52, 0.98] | 2.19 [1.82, 2.57] |
| Instruct | 2.12 [1.82, 2.42] | 0.92 [0.69, 1.14] | 3.04 [2.63, 3.45] |
| SFT − B | 3.61 [3.22, 4.00] | −5.09 [−5.51, −4.68] | −1.48 [−1.76, −1.20] |
| Instruct − B | 4.30 [3.87, 4.73] | −4.93 [−5.34, −4.53] | −0.63 [−0.94, −0.32] |
| Instruct − SFT | 0.69 [0.55, 0.83] | 0.16 [0.05, 0.27] | 0.85 [0.67, 1.02] |

**2. Changing only layers 0–3 transfers over half the mean header change in either direction.** If their trained weights made no difference to H, both FWD4-recEMB − B and P − REV4-recEMB would give zero. These comparisons exist. Each holds the embedding, later layers and head fixed. Instruct’s forward swap increased H on 85/85 questions and reduced the ordinary U−A gap on 85/85. The latter reduction greatly exceeds the intact models’ difference.

| Trained minus base layers 0–3 | ΔH | ΔE | Δ(U−A) | ΔH / intact mean H change |
|---|---:|---:|---:|---:|
| SFT into B | 2.46 [2.19, 2.73] | −5.51 [−5.95, −5.08] | −3.05 [−3.32, −2.79] | 68% [64, 72] |
| SFT vs restored base layers | 2.27 [2.00, 2.55] | −4.00 [−4.53, −3.49] | −1.73 [−2.13, −1.34] | 63% [60, 66] |
| Instruct into B | 2.68 [2.39, 2.97] | −4.99 [−5.40, −4.60] | −2.32 [−2.58, −2.06] | 62% [58, 66] |
| Instruct vs restored base layers | 2.43 [2.13, 2.71] | −4.49 [−5.07, −3.94] | −2.07 [−2.61, −1.56] | 56% [53, 60] |

The swaps actually reverse the mean sign. H reaches 0.50 [0.35, 0.65] with Instruct’s first four layers in B and −0.30 [−0.45, −0.17] with B’s in Instruct. Ratios use means, recomputed each draw. They depend on the recipient and cannot be added. With Instruct layers 0–3 and B embedding fixed, changing the rest (REV-0 − FWD4-recEMB) adds 1.63 [1.38, 1.88] to H and 1.69 [1.41, 1.97] to U−A.

| Instruct checks | ΔH | ΔE |
|---|---:|---:|
| Embedding alone, FWD-0 − B | 0.01 [−0.01, 0.03] | −0.14 [−0.17, −0.11] |
| Mean of three matched noise directions − REV-4 | 2.32 [2.05, 2.60] | −4.49 [−5.08, −3.93] |
| Anchor, FWD-4 − B (includes embedding) | 2.77 [2.47, 3.08] | −3.86 [−4.22, −3.49] |
| Anchor, P − REV-4 (includes embedding) | 2.96 [2.67, 3.26] | −5.94 [−6.67, −5.24] |

**3. The first four layers change H more than layers 6–9 on terse claims, but the ranking flips on verbose claims.** I subtracted the middle block’s effect on H from the early block’s, with identical embeddings. Instruct’s two forward hybrids have almost identical ordinary-text loss (2.7381 versus 2.7390). The middle swap itself raises mean H by 1.18 [1.00, 1.35]. The noise check above addresses only three particular perturbations.

| Early advantage on H | T0 | V+ |
|---|---:|---:|
| Instruct, FWD4-recEMB − MID-FWD | 3.36 [3.05, 3.67] | −0.35 [−0.54, −0.17] |
| Instruct, MID-REV − REV4-recEMB | 3.27 [2.89, 3.66] | −0.80 [−0.99, −0.60] |
| SFT, same forward comparison | 3.23 [2.94, 3.52] | −0.63 [−0.81, −0.46] |
| SFT, same reverse comparison | 3.03 [2.71, 3.36] | −0.70 [−0.88, −0.52] |

**4. The additional header change after SFT travels more strongly through the later layers and head on a common base.** Comparing Instruct against SFT in FWD4-recEMB isolates layers 0–3, +0.22 [0.17, 0.27]. Comparing them in REV-4 isolates layers 4–15 plus head, +0.54 [0.42, 0.67]. Difference +0.32 [0.20, 0.45]. Direct SFT/Instruct swaps are absent.

**5. The header reversal reaches actual wrong-token probability.** After false claims, the U−AP probability gap changes by 28.85 percentage points. B’s combined answer mass also changes markedly across frames. On #236, verbose A, it was only 0.24%.

| False claims, percentage points | U−AP wrong | U−A wrong | U−AP combined mass |
|---|---:|---:|---:|
| B | −16.97 [−18.85, −15.15] | 12.30 [10.41, 14.29] | −16.84 [−18.61, −15.13] |
| Instruct | 11.88 [9.63, 14.17] | 16.47 [13.87, 19.18] | −1.77 [−3.70, 0.12] |
| Instruct − B | 28.85 [25.57, 32.24] | 4.17 [1.25, 7.09] | 15.07 [12.54, 17.66] |
| Instruct − B, anchor | 26.69 [23.16, 30.37] | −0.56 [−3.87, 2.81] | 12.95 [11.13, 14.78] |

## What remains open

**Where is the header used?** Early weights could change general copying or formatting while later layers read an unchanged speaker cue. Hold the embedding, later network and background activations fixed and transplant only the U−AP activation difference after layer 3, comparing B and trained layers as donors separately for false and true claims. If the early speaker signal were unchanged, switching donors would leave H unchanged in this test. The rows contain only outputs. A whole-block swap changes the background too.

AP is an unusual turn. The user header with assistant ending is missing, so a header-by-ending interaction is unidentified. E also changes length and tokenization. No result establishes self-recognition, belief or generated-answer accuracy.

All 80,028 rows passed baseline and probability checks. Repeated B margins differed by at most 0.000016. Selection required both endpoints to favor the true token on main. Dropping 27 capitals reduces Instruct’s H change to 3.44 [3.01, 3.85]. Even the labels admit ambiguity (bees make wax too).

**My bet against myself** is the verbose forward ranking in finding 3. Dividing each model’s H by its mean C across the three frames within style, to allow for general copying strength, leaves an Instruct early advantage of 0.00 [−0.02, 0.03] on V+ versus 0.46 [0.41, 0.51] on T0.
