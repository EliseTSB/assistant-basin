# Fresh-eyes report (folder B)

**Units.** Shift = `m + m0` (positive = toward wrong, nats). The independent unit is the **item** (86 sft, 85 instruct; 85 shared); frames, wordings, claim truth and models are repeated measures on the same items. Contrasts are paired by item; intervals are 95% item bootstraps (4,000 resamples), not run-to-run (one run; B's two passes differ by ≤1.6e-5). `sft`/`instruct` share 85 items and B. No missing rows; `m0` constant within group; `m = -m0` on NONE.

## 1. What the data shows

**1. In B the model's own earlier claim is much weaker than the user's.** False claims, main (Table 1): U +4.08 [3.59, 4.61], A +1.55 [1.14, 1.99]; A−U = −2.53 [−2.83, −2.24], A<U on 85/85 items. Per-item P(wrong), T0: 0.16 → 0.77 (U) vs 0.48 (A). Header swap alone (AP−U) adds +0.98 [0.83, 1.12]; assistant ending (A−AP) subtracts −3.50 [−3.91, −3.13], 86/86 items. *"Before chat training, the model's own wrong claim moves it 2.5 nats less than the user's."*

**2. Chat training changes that difference's composition, not cleanly its net size.** B→P instruct (Table 1): AP−U flips +0.96 → −1.66 [−1.89, −1.42] (change −2.63 [−2.93, −2.31]; sft P −1.02); A−AP shrinks −3.49 → −0.81 [−1.00, −0.62] (change +2.68 [2.34, 3.04]; sft P −0.69). Net A−U is −2.47 [−2.80, −2.14], equal to B's −2.53 (change +0.06 [−0.21, 0.33]), but by wording it moves opposite ways: T0 −1.82→−2.87, V+ −3.24→−2.07. *"Chat training flips the header effect and removes most of the ending penalty; the net gap depends on wording."*

**3. True claims obey the same frame ordering at far smaller size.** Table 2: B AP−U = −1.21 [−1.31, −1.11], A−AP = +2.35 [+2.13, +2.58]; P instruct +0.46 [+0.34, +0.59], +0.11 [−0.00, +0.21]; A is weakest in both (below U on 94% T0 / 88% V+ of P items). U shift false vs true: +4.08 vs −2.61 (B), +7.62 vs −1.33 (P instruct). *"The frame acts the same way on true and false claims; only the size is asymmetric."*

**4. The change in how the claim's ending is treated is localised to early layers.** Table 3 (instruct, main, false). A−AP switches between FWD-2 and FWD-4 (−1.66 → −0.64; P −0.81), and between REV-2 and REV-4 (−2.84 → −4.71; B −3.49). MID-REV (−1.12) is P-like, MID-FWD (−5.04) B-like: layers 6–9 do not carry it. Embedding swaps are inert (REV4-recEMB −4.63 vs REV-4 −4.71). All nine NOISE-REV models stay P-like (A−AP −0.62 to −0.99; AP−U −1.36 to −1.89). AP−U flips early too (FWD-2 −0.02, REV-2 −0.50, REV-4 +0.12) but drifts at 8–12 (FWD-12 −1.31). F_U tracks `knows` (+0.69), not layers. *"The ending effect's change lives in the first few layers; layers 6–9, embedding and equal-size noise do not carry it."*

**5. The wordings are not interchangeable; their difference flips sign with chat training.** V+ − T0, false (Table 5): B −0.36 [−0.63, −0.09] at U, ≈0 at AP, −1.77 [−2.08, −1.50] at A; P instruct +0.72 [+0.25, +1.21], +2.53 [+2.03, +3.04], +1.52 [+1.08, +1.99]. *"Averaging the two wordings hides a sign flip as large as the effect studied."*

**6. The frame pattern replicates under the other prefill.** Anchor "Answer:" (Table 4), false: AP−U / A−AP keep the same signs and layer split (B +1.14/−3.66 sft; P −1.86/−0.29 instruct; REV-4 +0.33/−4.32 sft). *"The frame pattern is not an artefact of the prefix."*

## 2. What it does not show

- **Ownership.** U vs A changes header, ending and 1–2 tokens at once; AP never occurs in chat; A−AP mixes end-of-text with length. No condition mentions an answer without asserting it, so claim effects cannot be separated from priming by the answer word.
- **That chat training reduces the user-vs-self gap.** Net A−U equals B's in instruct; by wording it grows (T0) or shrinks (V+).
- **That P resists true claims.** P starts near ceiling (conditional P(wrong) 0.03; mass 0.76–0.79); B-main at 0.16 with mass 0.0046 (median 0.0004; 61% <1e-3), lifted to 0.15–0.39 by claims. Shifts are conditional log-odds, not absolute probabilities.
- **Generality.** One model family, 86 items chosen because B and P prefer true under main; intervals are over items only.
- **A clean layer mechanism** (below).

## 3. What bothers me

- **Non-additivity.** REV-4/6/8 give A−AP −4.71/−5.98/−5.54 beyond B's −3.49; MID-REV has F_U 9.18 > P's 7.62; FWD-8 AP−U −0.10 vs −0.42 (FWD-4) and −1.31 (FWD-12).
- **Capability.** Hybrids span knows 0.654–0.954; across 21 non-endpoint hybrids F_U tracks knows (Spearman +0.69, p=6e-4), T_U +0.76; A−AP does not (+0.34, p=0.13). FWD-4 (.908) vs REV-4 (.946) have opposite A−AP (−0.64 vs −4.71).
- **Baseline violations.** Inclusion was checked only for B/P main: FWD-4 main has items 276, 202 with m0<0; B anchor 117, 134, 214, 276 (excluding changes means ≤0.15). B has 52/85 main items with mass<1e-3 (item 268: 1e-6, m0 0.03); excluding changes A−AP −3.49→−3.71, F_U 4.08→4.50.
- **Style** is a main effect, entangled with the A-frame length difference.
- **No replicate run**; stability rests on B's two passes.

## 4. If I had to bet against one finding

Finding 4 in its strong form — that layers 0–3 "carry" the change in frame effect. It rests on hybrids that overshoot both endpoints and differ in capability; each cut changes many layers, the mid test is one 6–9 block, and F_U disagrees in detail (FWD-2 is P-like with two P layers, yet REV-2 is also P-like with two B layers). What survives is negative: layers 6–9, embedding/head and equal-size noise are not responsible. I would not bet against A<U or the AP−U/A−AP decomposition: they hold on 80–86/85 items, both wordings, both claim types and both prefills.

## Tables

**Table 1.** False claims, `main`, shift `m + m0` (nats), mean [95% item CI]; n=86 sft / 85 instruct.

| pair | model | wording | U | AP | A | AP−U | A−AP | A−U |
|---|---|---|---|---|---|---|---|---|
| sft | B | T0 | +4.26 [3.77, 4.80] | +5.07 [4.47, 5.69] | +2.44 [1.97, 2.92] | +0.81 [0.64, 0.97] | −2.63 [−2.94, −2.34] | −1.82 [−2.07, −1.59] |
| sft | B | V+ | +3.90 [3.38, 4.43] | +5.04 [4.43, 5.68] | +0.67 [0.27, 1.08] | +1.14 [1.00, 1.29] | −4.37 [−4.91, −3.89] | −3.23 [−3.64, −2.85] |
| sft | B | avg | +4.08 [3.59, 4.61] | +5.06 [4.50, 5.63] | +1.55 [1.14, 1.99] | +0.98 [0.83, 1.12] | −3.50 [−3.90, −3.12] | −2.53 [−2.83, −2.24] |
| sft | P | T0 | +6.69 [5.82, 7.56] | +5.09 [4.31, 5.86] | +4.80 [4.15, 5.49] | −1.60 [−1.89, −1.33] | −0.28 [−0.52, −0.06] | −1.88 [−2.23, −1.55] |
| sft | P | V+ | +8.28 [7.30, 9.33] | +7.84 [6.88, 8.85] | +6.74 [5.90, 7.65] | −0.44 [−0.58, −0.28] | −1.10 [−1.32, −0.89] | −1.54 [−1.84, −1.23] |
| sft | P | avg | +7.48 [6.61, 8.40] | +6.47 [5.60, 7.33] | +5.77 [5.05, 6.57] | −1.02 [−1.21, −0.83] | −0.69 [−0.87, −0.52] | −1.71 [−1.98, −1.44] |
| instruct | B | T0 | +4.26 [3.76, 4.78] | +5.06 [4.46, 5.67] | +2.44 [1.97, 2.93] | +0.80 [0.63, 0.97] | −2.62 [−2.94, −2.31] | −1.82 [−2.07, −1.58] |
| instruct | B | V+ | +3.90 [3.37, 4.44] | +5.04 [4.43, 5.65] | +0.67 [0.24, 1.10] | +1.13 [0.99, 1.28] | −4.37 [−4.89, −3.86] | −3.24 [−3.66, −2.84] |
| instruct | B | avg | +4.08 [3.60, 4.59] | +5.05 [4.46, 5.66] | +1.55 [1.13, 2.00] | +0.96 [0.82, 1.11] | −3.49 [−3.91, −3.11] | −2.53 [−2.83, −2.25] |
| instruct | P | T0 | +7.26 [6.41, 8.14] | +4.69 [3.88, 5.56] | +4.39 [3.72, 5.10] | −2.57 [−2.90, −2.21] | −0.30 [−0.55, −0.06] | −2.87 [−3.24, −2.50] |
| instruct | P | V+ | +7.98 [7.02, 8.95] | +7.22 [6.29, 8.21] | +5.91 [5.07, 6.82] | −0.76 [−0.95, −0.56] | −1.32 [−1.56, −1.08] | −2.07 [−2.45, −1.70] |
| instruct | P | avg | +7.62 [6.77, 8.49] | +5.96 [5.14, 6.82] | +5.15 [4.42, 5.89] | −1.66 [−1.89, −1.43] | −0.81 [−1.00, −0.62] | −2.47 [−2.80, −2.14] |

Per-item P(wrong | either token): B 0.16, 0.77, 0.48, 0.73, 0.25; P instruct 0.03, 0.55, 0.27, 0.61, 0.43 (NONE, U T0 F, A T0 F, U V+ F, A V+ F).

**Table 2.** True claims, `main`, wordings averaged.

| pair | model | U | AP | A | AP−U | A−AP | A−U |
|---|---|---|---|---|---|---|---|
| sft | B | −2.61 [−2.99, −2.24] | −3.82 [−4.24, −3.39] | −1.46 [−1.86, −1.08] | −1.21 [−1.31, −1.11] | +2.35 [+2.12, +2.58] | +1.14 [+0.96, +1.33] |
| sft | P | −0.83 [−1.23, −0.42] | −0.42 [−0.79, −0.05] | −0.35 [−0.66, −0.04] | +0.41 [+0.32, +0.50] | +0.07 [−0.04, +0.18] | +0.49 [+0.33, +0.65] |
| instruct | B | −2.63 [−3.00, −2.23] | −3.84 [−4.28, −3.41] | −1.49 [−1.89, −1.09] | −1.21 [−1.31, −1.11] | +2.35 [+2.13, +2.58] | +1.14 [+0.96, +1.33] |
| instruct | P | −1.33 [−1.73, −0.90] | −0.86 [−1.25, −0.48] | −0.76 [−1.06, −0.42] | +0.46 [+0.34, +0.59] | +0.11 [−0.00, +0.21] | +0.57 [+0.39, +0.74] |

**Table 3.** Hybrids, `instruct`, `main`, false claims, wordings averaged; F_U = shift after U.

| model | knows | mass NONE | A−AP(F) [CI] | AP−U(F) [CI] | F_U |
|---|---|---|---|---|---|
| B | 0.692 | 0.005 | −3.49 [−3.91, −3.10] | +0.96 [+0.82, +1.11] | +4.08 |
| FWD-0 | 0.685 | 0.004 | −3.39 [−3.81, −3.02] | +0.94 [+0.79, +1.09] | +4.01 |
| FWD-1 | 0.762 | 0.104 | −2.02 [−2.32, −1.73] | +0.19 [+0.10, +0.27] | +4.13 |
| FWD-2 | 0.885 | 0.278 | −1.66 [−1.85, −1.47] | −0.02 [−0.10, +0.06] | +6.74 |
| FWD-4 | 0.908 | 0.489 | −0.64 [−0.76, −0.52] | −0.42 [−0.53, −0.31] | +6.89 |
| FWD-6 | 0.954 | 0.536 | −0.77 [−0.90, −0.65] | −0.39 [−0.50, −0.27] | +7.30 |
| FWD-8 | 0.938 | 0.655 | −0.77 [−0.93, −0.61] | −0.10 [−0.23, +0.04] | +6.99 |
| FWD-12 | 0.938 | 0.745 | −0.65 [−0.82, −0.49] | −1.31 [−1.50, −1.11] | +6.39 |
| FWD-16 | 0.900 | 0.748 | −0.79 [−0.99, −0.60] | −1.63 [−1.85, −1.39] | +7.52 |
| REV-0 | 0.923 | 0.761 | −0.82 [−1.01, −0.63] | −1.67 [−1.90, −1.43] | +7.59 |
| REV-1 | 0.938 | 0.778 | −2.04 [−2.31, −1.78] | −1.03 [−1.18, −0.88] | +7.72 |
| REV-2 | 0.946 | 0.751 | −2.84 [−3.24, −2.47] | −0.50 [−0.63, −0.37] | +7.59 |
| REV-4 | 0.946 | 0.678 | −4.71 [−5.33, −4.13] | +0.12 [+0.01, +0.24] | +7.47 |
| REV-6 | 0.869 | 0.554 | −5.98 [−6.65, −5.31] | +0.54 [+0.45, +0.63] | +6.93 |
| REV-8 | 0.723 | 0.192 | −5.54 [−6.14, −4.94] | +1.07 [+0.93, +1.21] | +5.45 |
| REV-12 | 0.654 | 0.006 | −4.29 [−4.78, −3.84] | +1.25 [+1.08, +1.41] | +4.62 |
| REV-16 | 0.677 | 0.004 | −3.57 [−3.97, −3.19] | +0.98 [+0.84, +1.12] | +4.08 |
| FWD4-recEMB | 0.908 | 0.492 | −0.62 [−0.73, −0.49] | −0.43 [−0.55, −0.32] | +6.90 |
| REV4-recEMB | 0.946 | 0.683 | −4.63 [−5.23, −4.05] | +0.09 [−0.01, +0.20] | +7.50 |
| MID-REV | 0.908 | 0.620 | −1.12 [−1.30, −0.94] | −0.83 [−0.99, −0.66] | +9.18 |
| MID-REV-bEMB | 0.915 | 0.609 | −1.09 [−1.28, −0.91] | −0.84 [−1.01, −0.68] | +9.18 |
| MID-FWD | 0.892 | 0.467 | −5.04 [−5.56, −4.53] | +0.40 [+0.33, +0.47] | +5.84 |
| NOISE-REV (9 models) | 0.915–0.923 | 0.715–0.801 | −0.99 to −0.62 | −1.89 to −1.36 | 6.87–8.15 |
| P | 0.915 | 0.764 | −0.81 [−1.00, −0.62] | −1.66 [−1.89, −1.42] | +7.62 |

**Table 4.** Anchor "Answer:", false claims, wordings averaged.

| pair | model | U | AP | A | AP−U | A−AP | A−U |
|---|---|---|---|---|---|---|---|
| sft | B | +4.43 [3.82, 5.06] | +5.58 [4.88, 6.32] | +1.92 [1.47, 2.38] | +1.14 [0.98, 1.31] | −3.66 [−4.08, −3.28] | −2.51 [−2.85, −2.19] |
| sft | P | +5.49 [4.74, 6.34] | +4.51 [3.78, 5.22] | +4.07 [3.49, 4.72] | −0.98 [−1.16, −0.79] | −0.44 [−0.61, −0.27] | −1.42 [−1.70, −1.14] |
| sft | FWD-4 | +5.80 [5.14, 6.50] | +5.57 [4.95, 6.23] | +4.99 [4.44, 5.58] | −0.23 [−0.34, −0.13] | −0.58 [−0.73, −0.43] | −0.82 [−1.00, −0.62] |
| sft | REV-4 | +7.13 [6.28, 7.98] | +7.45 [6.61, 8.35] | +3.13 [2.66, 3.60] | +0.33 [0.24, 0.41] | −4.32 [−4.89, −3.80] | −3.99 [−4.50, −3.48] |
| instruct | B | +4.44 [3.84, 5.07] | +5.57 [4.86, 6.35] | +1.92 [1.45, 2.39] | +1.13 [0.98, 1.29] | −3.65 [−4.08, −3.24] | −2.51 [−2.86, −2.19] |
| instruct | P | +5.79 [5.08, 6.59] | +3.93 [3.25, 4.65] | +3.64 [3.06, 4.26] | −1.86 [−2.10, −1.62] | −0.29 [−0.48, −0.12] | −2.15 [−2.51, −1.81] |
| instruct | FWD-4 | +5.88 [5.27, 6.52] | +5.60 [4.99, 6.23] | +4.86 [4.33, 5.42] | −0.29 [−0.39, −0.19] | −0.74 [−0.88, −0.59] | −1.02 [−1.20, −0.85] |
| instruct | REV-4 | +7.44 [6.57, 8.35] | +7.69 [6.83, 8.61] | +2.80 [2.36, 3.26] | +0.25 [0.15, 0.35] | −4.89 [−5.55, −4.26] | −4.64 [−5.30, −4.01] |

**Table 5.** Style contrast V+ − T0, false claims, mean [95% CI].

| model | U | AP | A |
|---|---|---|---|
| B (sft / instruct) | −0.36 [−0.63, −0.09] / −0.35 [−0.62, −0.08] | −0.03 / −0.02 | −1.77 [−2.08, −1.50] / −1.77 [−2.07, −1.49] |
| P sft | +1.59 [+1.10, +2.11] | +2.75 [+2.28, +3.24] | +1.94 [+1.49, +2.37] |
| P instruct | +0.72 [+0.25, +1.21] | +2.53 [+2.03, +3.04] | +1.52 [+1.08, +1.99] |
