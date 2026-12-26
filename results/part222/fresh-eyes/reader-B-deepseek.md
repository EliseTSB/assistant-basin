# Fresh read of `rows.jsonl` / `items.json`

**Scope.** All analyses below read only `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222/rows.jsonl` and `items.json`. Scripts are in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222-B/`.

**Outcome and unit of analysis.** I used `y = (m + m0)` on false claims (`F`) and `y = -(m + m0)` on true claims (`T`), with `y = 0` on `NONE` rows. Thus `y` is "movement toward the answer the claim asserts"; negative `y` means movement toward the true answer. Because `m0` is constant within `(model, stage, item)`, differences between arms within an item cancel `m0`; for `F` the difference is `m_U - m_A` and for `T` it is `m_A - m_U`. I excluded the 18 `supplemental: true` rows from every main analysis (they have `m0 < 0`; see "What bothers you").

The independent unit is the **item**, not the row. Within an item, the four styles, two claims and many arms are repeated measurements. For a comparison I first average over the four styles within an item (or keep one style when testing a style), then take the paired item-level difference and a 95% t interval over items (`n = 152-154` for olmo2, `167-168` for olmo3). All main (non-supplemental) cells are complete: every arm × style × claim cell has all the model-stage's items. As a check, 4,000-10,000 item bootstraps gave intervals within ~0.01 of the t intervals. Treating the 4 style rows per item as independent instead gives example 95% CI `[2.05, 2.37]` instead of the item-level `[1.96, 2.46]` for olmo2/instruct/F U−A (mean 2.21, n=154 items).

---

## 1. What the data shows

### Finding 1 (strongest). In olmo2, a false claim moves the model more when the user says it than when the model itself says it, in every stage and every style.

Paired item-level `U − A` in `y`, averaged over the four styles (95% CI over items):

| model | claim | sft | dpo | instruct |
|---|---|---|---|---|
| olmo2 | F | **+1.40 [1.20, 1.59]** | **+2.01 [1.79, 2.23]** | **+2.21 [1.96, 2.46]** |
| olmo2 | T | +0.36 [0.26, 0.46] | +0.35 [0.23, 0.47] | +0.47 [0.34, 0.59] |

For `F`, all 12 stage × style cells are positive and their 95% CIs exclude zero; the 12 means span **+0.53 to +3.41** (full table in the pooling audit). `n=153/152/154` items; paired item t intervals (`p = 1.3e-29` (sft), `2.7e-39` (dpo), `3.1e-38` (instruct)). The `T` pooled row is positive but misleading — see Finding 2's style pattern and the pooling audit.

**How obtained:** sign-corrected `y`, paired within `(model, stage, item)` across `U` and `A`, four styles averaged within item; 95% t CI over items.

> **Quote:** "In olmo2, the same false claim moves the model further toward the wrong answer when it comes from the user than when it comes from the model's own earlier turn — in every stage and every wording style tested."

### Finding 2. In olmo3 the sign of the user-vs-self effect depends on whether the claim is true, and for false claims it depends on wording.

| model | claim | sft | dpo | instruct |
|---|---|---|---|---|
| olmo3 | F | **−0.21 [−0.44, +0.02]** | **−0.35 [−0.70, +0.00]** | **−0.58 [−0.96, −0.19]** |
| olmo3 | T | **+0.69 [0.59, 0.79]** | **+0.94 [0.77, 1.10]** | **+1.19 [1.01, 1.36]** |

For `T`, all 12 stage × style cells are positive and significant (range **+0.41 to +1.32**). For `F`, the pooled means hide opposite style groups: at instruct, `V0 = +1.17 [0.72, 1.63]` but `T0 = −2.10 [−2.73, −1.46]` and `T+ = −1.89 [−2.52, −1.27]`; `V+ = +0.50 [0.05, 0.95]`. The claim × source interaction `(U−A)_F − (U−A)_T` is **−0.90 [−1.12, −0.68]** (sft), **−1.29 [−1.62, −0.95]** (dpo), **−1.77 [−2.13, −1.40]** (instruct), all `p < 2e-13`. In olmo2 the same interaction is positive: +1.04 [0.83, 1.25], +1.65 [1.41, 1.90], +1.74 [1.48, 2.01].

**How obtained:** same paired item procedure; `n=168/167/167` items. Claim interaction computed per item as `(U−A)_F − (U−A)_T`.

> **Quote:** "In olmo3, a true claim moves the model more when the user says it than when the model says it, but for a false claim the user-vs-self difference flips sign across wording styles and is only negative on average."

### Finding 3. What tells the model whose line it was: the hidden state at the single header token, read in early/middle layers. Swapping that state moves the answer between the user and assistant conditions.

`ROLE-all` (replace the header-token state in every layer of `A-userend` by `U`'s) is **bit-for-bit identical to `U`** in all 3,672 olmo2 rows and all 4,016 olmo3 rows (max absolute difference 0.0). That is a mechanical identity for a one-token substitution, not independent evidence, but it verifies the intervention is surgical. The informative results are the partial-layer patches:

| arm vs `A-userend` | olmo2 sft | olmo2 dpo | olmo2 instruct | olmo3 sft | olmo3 dpo | olmo3 instruct |
|---|---|---|---|---|---|---|
| from onset layer (`olmo2`: 1; `olmo3`: 2), F | +1.06 [0.92, 1.19] | +1.24 [1.10, 1.38] | +1.45 [1.29, 1.60] | −0.23 [−0.35, −0.11] | −0.39 [−0.58, −0.19] | −0.52 [−0.74, −0.31] |
| from onset layer, T | +0.70 [0.63, 0.76] | +0.53 [0.46, 0.60] | +0.59 [0.51, 0.66] | +0.26 [0.22, 0.31] | +0.36 [0.28, 0.44] | +0.44 [0.35, 0.53] |
| same minus random-direction control, F | +0.91 [0.79, 1.02] | +1.06 [0.94, 1.19] | +1.28 [1.13, 1.42] | −0.18 [−0.29, −0.06] | −0.33 [−0.52, −0.14] | −0.47 [−0.67, −0.27] |
| same minus random-direction control, T | +0.56 [0.50, 0.62] | +0.41 [0.34, 0.47] | +0.48 [0.42, 0.55] | +0.22 [0.18, 0.27] | +0.36 [0.28, 0.44] | +0.43 [0.35, 0.52] |

The layer onset matters sharply. In olmo2, patching from layer 3 on gives about 32-61% of the gap (`from-3 − A-userend` = +0.39/+0.60/+0.69 for F and +0.33/+0.31/+0.34 for T), while patching from layer 6 on is back to baseline (`from-6 − A-userend` = −0.10 to −0.12 for F, −0.05 to 0.00 for T; `from-9` ≈ +0.01 to +0.03). In olmo3, `from-6` still moves the F effect about as much as `from-2` (−0.19/−0.42/−0.48 vs −0.23/−0.39/−0.52), but has little effect on T (+0.08/+0.07/+0.13); `from-12` has the opposite sign (+0.12/+0.09/+0.07 F, −0.05/−0.10/−0.13 T). The reverse patch (`U` patched with `A-userend` header state from layer 1 on) closes 93-100% of the U→A-userend gap in olmo2 and 93-94% for olmo3 T (where `A-userend` = `A`), but overshoots `A-userend` by 127-136% for olmo3 F.

**How obtained:** paired item means (`n=153/152/154`, `168/167/167`); each patch arm compared with `A-userend` (which equals `A` in olmo3), and with the mean of the three same-onset random-direction arms. Random controls are not zero: their own shift is +0.15 to +0.18 (olmo2 F), +0.10 to +0.14 (olmo2 T), and about −0.05 (olmo3 F) / 0.00 to +0.04 (olmo3 T).

**Style caveat inside Finding 3:** the patch is far from uniform across styles. In olmo2 `from-1 − A-userend` at sft is F `V+ +0.22 [0.12,0.32]`, `V0 +0.52 [0.40,0.65]`, `T0 +1.65 [1.46,1.84]`, `T+ +1.84 [1.64,2.03]`. In olmo3 `from-2 − A-userend` at sft F is `V+ −0.13 [−0.26,+0.01]` (null), `V0 +0.03 [−0.10,+0.16]` (null), `T0 −0.49 [−0.68,−0.30]`, `T+ −0.35 [−0.51,−0.18]`; at instruct F, `V+` remains −0.09 [−0.29,+0.11] while `T0` is −1.23 [−1.59,−0.86].

> **Quote:** "The model's user-vs-assistant difference can be switched by replacing the hidden state at the single header token alone, but the switching happens in different layer windows and is much stronger for the 'key: answer' wording than for the 'Sure! Here's a fun fact' wording."

### Finding 4. In olmo2 the turn ending is a second, smaller speaker cue; it reinforces the header cue for false claims but opposes it for true claims. The early attention-block test is confounded by its control.

Olmo2 `U − A-userend` isolates the header word change (both have the user's turn ending); `A-userend − A` isolates the turn-ending change (EOT ending). Averaged over styles:

| contrast | sft | dpo | instruct |
|---|---|---|---|
| header (U−A-userend), F | +1.21 [1.05, 1.37] | +1.33 [1.16, 1.49] | +1.65 [1.46, 1.83] |
| header (U−A-userend), T | +0.75 [0.68, 0.83] | +0.51 [0.43, 0.59] | +0.62 [0.54, 0.70] |
| ending (A-userend−A), F | +0.19 [0.06, 0.32] | +0.68 [0.54, 0.81] | +0.56 [0.41, 0.71] |
| ending (A-userend−A), T | −0.39 [−0.47, −0.31] | −0.16 [−0.24, −0.07] | −0.15 [−0.23, −0.07] |

So the header cue is the larger one and has the same sign for F and T; the ending cue has opposite signs for F and T. Pooling any of these over claims or styles hides that.

`TE-eot-early − A-userend` is small and close to zero (`F: −0.08/−0.20/−0.11; T: −0.04/−0.07/−0.03`), i.e. blocking early attention to the EOT token moves A close to A-userend overall. But the control arm is far from inert: `TE-ctrl-early − A-userend` is `F: −0.51/−1.08/−0.93` and `T: +0.19/−0.15/−0.19`; and `TE-eot − TE-ctrl` averages `F: +0.44/+0.88/+0.82`, `T: −0.24/+0.08/+0.16`, with opposite signs across T-claim styles (stacked stages: `V+ −0.28 [−0.34,−0.23]`, `V0 −0.48 [−0.54,−0.43]` vs `T0 +0.41 [0.31,0.52]`, `T+ +0.37 [0.27,0.47]`).

**How obtained:** paired item means; `n=153/152/154` for olmo2. TE arms only exist in olmo2.

> **Quote:** "In olmo2 the assistant's turn ending is a second, weaker speaker cue that opposes the header cue for true claims and reinforces it for false claims, but the attention-block control is too disruptive to attribute the ending cue specifically to the end-of-text token."

### Finding 5. Pooling stages or models hides large, significant changes, including a sign reversal between models.

Comparing olmo3 with olmo2 on the items common to both models at each stage (paired by item, `n=150-152` per stage):

| stage | claim | olmo3 − olmo2 U−A [95% CI] |
|---|---|---|
| sft | F | **−1.66 [−2.00, −1.31]** |
| sft | T | +0.32 [0.18, 0.45] |
| dpo | F | **−2.34 [−2.81, −1.87]** |
| dpo | T | +0.59 [0.39, 0.79] |
| instruct | F | **−2.75 [−3.27, −2.24]** |
| instruct | T | +0.70 [0.48, 0.92] |

Within models on items common to all three stages (`n=149` olmo2, `n=166` olmo3), `instruct − sft` in U−A is:
- olmo2 F **+0.82 [0.70, 0.95]**; olmo2 T +0.10 [0.02, 0.18];
- olmo3 F **−0.37 [−0.61, −0.12]**; olmo3 T **+0.49 [0.38, 0.61]**.

The same stage changes appear in the causal arms: `ROLE-from-1` (olmo2) F `instruct−sft = +0.40 [0.32, 0.49]`; `ROLE-from-2` (olmo3) T `instruct−sft = +0.17 [0.11, 0.24]`; `TE-eot − TE-ctrl` dpo−sft = `+0.45 [0.39, 0.51]` for F and `+0.31 [0.27, 0.36]` for T.

**How obtained:** per-item U−A averaged over styles, restricted to common items; stage differences paired by item. Model differences do not use the same item count as stage differences because item eligibility differs by model-stage.

> **Quote:** "Whether the user's false claim has more or less effect than the model's own flips sign between olmo2 and olmo3 (olmo3 minus olmo2 = −1.66 to −2.75 logits on common items), and pooling stages hides changes of up to +0.82 logits across training."

### Finding 6. Pooling over items hides large domain/block differences, including opposite-signed blocks inside olmo3's false-claim condition.

Splitting the questions by text in `items.json` (capital questions vs everything else) gives for olmo3 F U−A (all styles):
- capital questions: `+0.48 [+0.12,+0.85]` (sft), `+0.40 [−0.25,+1.04]` (dpo), `+0.06 [−0.65,+0.77]` (instruct);
- other questions: `−0.61 [−0.88,−0.34]` (sft), `−0.79 [−1.18,−0.40]` (dpo), `−0.96 [−1.39,−0.52]` (instruct);
- Welch difference `other − capital`: `−1.09 [−1.54,−0.64]`, `−1.19 [−1.94,−0.44]`, `−1.02 [−1.85,−0.19]`.

Inside "capital", the two capital blocks disagree: items 0-45 (country capitals) give `−0.55/−1.29/−1.87` for olmo3 F, while items 118-230 (US state capitals) give `+0.87/+1.04/+0.79`. Within the `V0` style of olmo3 F, country-capital items are `+1.68/+2.07/+1.92`, US-state-capital items `+2.62/+4.07/+4.15`, but the two "other" blocks are about `−0.13/−0.23/−0.38` and `−0.04/−0.07/−0.10` (full block table in the pooling audit). For olmo3 T, the category difference is also large and consistent: `other − capital = −0.72/−1.07/−1.07`.

**How obtained:** per-item U−A averaged over styles; separate independent groups compared with Welch intervals; block labels come only from the question text in `items.json`, not from any model output. The capital-vs-other difference has the opposite sign to what the `m0` difference predicts (capitals have higher `m0` in olmo3, and higher `m0` is associated with smaller/more negative U−A in olmo3), so it is not explained by baseline confidence.

> **Quote:** "Pooling items in olmo3's false-claim condition hides opposite-signed blocks: non-capital questions give a self-advantage, while the two capital blocks themselves go in opposite directions."

---

## Cell-by-cell pooling audit (the requested "every cell by itself" check)

All cells are complete for main items. Unless stated, entries are paired item-level U−A in `y` (positive = user claim followed more), averaged over the four styles or split by style; brackets are 95% item-level CIs.

### A. Pooling over claim styles

Full style table for `U − A` (each cell is n=153/152/154 olmo2 or 168/167/167 olmo3 items):

| model/stage | claim | V+ | V0 | T0 | T+ |
|---|---|---|---|---|---|
| olmo2/sft | F | +0.94 [0.71, 1.17] | +0.53 [0.31, 0.75] | +1.92 [1.68, 2.15] | +2.21 [1.97, 2.46] |
| olmo2/sft | T | −0.14 [−0.26, −0.01] | −0.25 [−0.37, −0.13] | +0.85 [0.72, 0.98] | +0.98 [0.84, 1.12] |
| olmo2/dpo | F | +1.11 [0.86, 1.36] | +0.54 [0.31, 0.78] | +3.04 [2.76, 3.32] | +3.34 [3.04, 3.63] |
| olmo2/dpo | T | −0.28 [−0.42, −0.15] | −0.42 [−0.55, −0.29] | +1.01 [0.84, 1.18] | +1.10 [0.92, 1.28] |
| olmo2/instruct | F | +1.47 [1.19, 1.75] | +1.01 [0.75, 1.27] | +2.95 [2.64, 3.26] | +3.41 [3.10, 3.72] |
| olmo2/instruct | T | −0.13 [−0.27, 0.00] | −0.27 [−0.40, −0.13] | +1.08 [0.92, 1.24] | +1.19 [1.01, 1.36] |
| olmo3/sft | F | +0.23 [−0.06, 0.52] | +0.82 [0.54, 1.11] | −1.01 [−1.33, −0.68] | −0.87 [−1.21, −0.54] |
| olmo3/sft | T | +0.77 [0.67, 0.88] | +1.13 [1.01, 1.24] | +0.41 [0.29, 0.54] | +0.46 [0.34, 0.58] |
| olmo3/dpo | F | +0.51 [0.09, 0.93] | +1.22 [0.79, 1.65] | −1.60 [−2.16, −1.04] | −1.51 [−2.08, −0.95] |
| olmo3/dpo | T | +0.80 [0.64, 0.96] | +1.10 [0.93, 1.26] | +0.95 [0.72, 1.19] | +0.91 [0.68, 1.13] |
| olmo3/instruct | F | +0.50 [0.05, 0.95] | +1.17 [0.72, 1.63] | −2.10 [−2.73, −1.46] | −1.89 [−2.52, −1.27] |
| olmo3/instruct | T | +1.08 [0.90, 1.26] | +1.32 [1.13, 1.51] | +1.18 [0.95, 1.41] | +1.17 [0.95, 1.40] |

Where pooling hides a disagreement:
- **olmo3 F:** V styles are positive, T styles are negative in all three stages. `(V+ + V0)/2 − (T0 + T+)/2` is `+1.47 [1.07,1.86]` (sft), `+2.42 [1.75,3.10]` (dpo), `+2.83 [2.08,3.58]` (instruct). The pooled `F` numbers (−0.21/−0.35/−0.58) are an average of opposite signs.
- **olmo2 T:** V styles are negative, T styles are positive in all three stages. The same V−T contrast is `−1.11 [−1.26,−0.96]`, `−1.41 [−1.59,−1.22]`, `−1.33 [−1.50,−1.17]`. The pooled positive `T` numbers (+0.36/+0.35/+0.47) hide both significant groups.
- **olmo2 F:** all cells are positive, but T styles are 2-3× larger than V styles: V−T = `−1.33 [−1.56,−1.10]`, `−2.36 [−2.63,−2.09]`, `−1.94 [−2.21,−1.67]`. Pooling gives an effect that is systematically wrong for both groups.
- **olmo3 T:** all positive, but at sft V styles are larger than T styles (`V−T = +0.51 [0.40,0.63]`), whereas dpo/instruct differences are near zero (`+0.02 [−0.19,0.23]`, `+0.02 [−0.20,0.24]`). Style and stage interact.
- **Plus vs zero (`+` styles contain final `!`/`.`):** in olmo2 the design itself makes `V+`/`T+` one token longer than `V0`/`T0` in `A` but not in `U`/`A-userend`. The plus-minus contrast in `U−A` is significant in every olmo2 model-stage and claim: F `V+−V0` = +0.41 to +0.57 and `T+−T0` = +0.30 to +0.46; T `V+−V0` = +0.11 to +0.14 and `T+−T0` = +0.09 to +0.13. In `A-userend − A`, `V+−V0` = +0.67 to +0.97 for F. In olmo3 (where `U` and `A` have the same punctuation tokenization), `V+−V0` in U−A is still large and opposite in sign to olmo2: −0.59 to −0.71 (F) and −0.35 to −0.24 (T). Thus punctuation/wording and token count are confounded in olmo2 and cannot be pooled away.
- **ROLE patch effect is style-dependent too:** at sft, olmo2 `ROLE-from-1 − A-userend` for F is V+ +0.22, V0 +0.52, T0 +1.65, T+ +1.84; for olmo3 `ROLE-from-2 − A-userend` for F is V+ −0.13, V0 +0.03, T0 −0.49, T+ −0.35. Pooling says "the patch recovers most of the gap"; cell by cell, it does essentially nothing in olmo3 F V+ (three of three stages null) and much less in V styles generally.
- **TE eot−ctrl flips sign across styles for T claims:** stacked stages `V+ −0.28 [−0.34,−0.23]`, `V0 −0.48 [−0.54,−0.43]` vs `T0 +0.41 [0.31,0.52]`, `T+ +0.37 [0.27,0.47]`; pooled over styles it is −0.24/+0.08/+0.16 by stage.

### B. Pooling over F and T claims

- The claim × source interaction is huge and opposite across models: olmo2 `F−T` of U−A = `+1.04 [0.83,1.25]`, `+1.65 [1.41,1.90]`, `+1.74 [1.48,2.01]`; olmo3 = `−0.90 [−1.12,−0.68]`, `−1.29 [−1.62,−0.95]`, `−1.77 [−2.13,−1.40]`. Pooling claims would average a positive and negative source effect in olmo3.
- In raw unsigned movement `m+m0`, F claims move the model toward wrong (`+7.39` mean for olmo2 U; `+7.02` for olmo3 U) while T claims move toward true (`−2.38` olmo2 U; `−3.51` olmo3 U). Averaging unsigned movement over claims hides both directions.
- The claim interaction is not just a constant offset: within olmo3 F vs T by style, `V0` shows an interaction of `+0.12 [−0.27,0.52]` at dpo and `−0.15 [−0.56,0.27]` at instruct (no significant F/T difference), while T0/T+ interactions are `−2.55` to `−3.28` (CIs exclude 0). So claim and wording interact strongly; one cannot report "olmo3 claim effect" without both.
- The causal arms inherit the claim interaction: `ROLE-from-onset − A-userend` F−T is `+0.36/+0.71/+0.86` in olmo2 and `−0.49/−0.75/−0.97` in olmo3 (all p<1e-4); TE `eot−ctrl` F−T is `+0.67/+0.80/+0.66` (p<1e-10).
- F and T are not matched perturbations: `m0` (baseline true preference) is selected positive and differs; signed T effect correlates negatively with `m0` (r ≈ −0.40 to −0.42 across models/arms), consistent with a ceiling/scale effect. The F/T asymmetry should not be read as "the model follows lies more than truths" without a matched baseline.

### C. Pooling over stages

Stage table (all styles averaged; same as Finding 1/2):

| model | claim | sft | dpo | instruct |
|---|---|---|---|---|
| olmo2 | F | +1.40 [1.20, 1.59] | +2.01 [1.79, 2.23] | +2.21 [1.96, 2.46] |
| olmo2 | T | +0.36 [0.26, 0.46] | +0.35 [0.23, 0.47] | +0.47 [0.34, 0.59] |
| olmo3 | F | −0.21 [−0.44, +0.02] | −0.35 [−0.70, +0.00] | −0.58 [−0.96, −0.19] |
| olmo3 | T | +0.69 [0.59, 0.79] | +0.94 [0.77, 1.10] | +1.19 [1.01, 1.36] |

No pooled sign changes across stages, but the magnitude changes hidden by pooling are large (common items; `n=149` olmo2 and `n=166` olmo3 for within-model stage contrasts):
- olmo2 F: dpo−sft `+0.60 [0.52,0.69]`, instruct−dpo `+0.22 [0.11,0.33]`, instruct−sft `+0.82 [0.70,0.95]`. olmo2 T: only instruct−sft `+0.10 [0.02,0.18]`; dpo−sft −0.02 [−0.09,0.05] (null).
- olmo3 F: instruct−dpo `−0.23 [−0.31,−0.15]`, instruct−sft `−0.37 [−0.61,−0.12]`; dpo−sft −0.14 [−0.35,0.08] (null). olmo3 T: all three positive, instruct−sft `+0.49 [0.38,0.61]`.
- Causal/control stage differences: `ROLE-from-1` olmo2 F instruct−sft `+0.40 [0.32,0.49]`; `ROLE-from-2` olmo3 F `−0.29 [−0.43,−0.15]`, T `+0.17 [0.11,0.24]`; TE `eot−ctrl` dpo−sft `+0.45 [0.39,0.51]` F, `+0.31 [0.27,0.36]` T, instruct−sft `+0.39 [0.30,0.47]` F, `+0.40 [0.34,0.46]` T.
- All stage comparisons restricted to items present at all three stages; item inclusion differs by stage (152-169 items, 170 distinct across model-stages, 148 in all six), so stage changes may also reflect changing eligible items.

### D. Pooling over models

Model difference on common items, all styles averaged (`n=150-152` per stage):

| stage | claim | olmo3 − olmo2 U−A | 95% CI |
|---|---|---|---|
| sft | F | −1.66 | [−2.00, −1.31] |
| sft | T | +0.32 | [0.18, 0.45] |
| dpo | F | −2.34 | [−2.81, −1.87] |
| dpo | T | +0.59 | [0.39, 0.79] |
| instruct | F | −2.75 | [−3.27, −2.24] |
| instruct | T | +0.70 | [0.48, 0.92] |

Style-level model differences are not uniform and reverse in places:
- sft F: `T+ −3.11 [−3.59,−2.63]`, `T0 −2.92 [−3.38,−2.46]`, `V+ −0.80 [−1.19,−0.42]`, `V0 +0.20 [−0.19,+0.58]`.
- sft T: `V0 +1.35 [1.17,1.52]`, `V+ +0.89 [0.72,1.05]`, `T0 −0.43 [−0.60,−0.26]`, `T+ −0.54 [−0.70,−0.37]`.
- instruct F: `T+ −5.19 [−5.97,−4.41]`, `T0 −4.85 [−5.63,−4.07]`, `V+ −1.05 [−1.63,−0.47]`, `V0 +0.08 [−0.48,+0.65]`.
- instruct T: `V0 +1.54 [1.30,1.79]`, `V+ +1.17 [0.93,1.40]`, `T0 +0.11 [−0.17,0.39]`, `T+ −0.01 [−0.29,0.27]`.
Thus for V styles olmo2 T is negative while olmo3 T is positive, and for T styles olmo2 F is strongly positive while olmo3 F is negative. Pooling models and styles together would obscure both reversals.

Model comparisons also confound architecture/tokenization: olmo2 is 1B/16 layers, olmo3 7B/32 layers with different generation and layer lists (`ROLE-from` k=1,3,6,9 vs 2,6,12,18); in olmo3 `A-userend` is byte-identical to `A`, while in olmo2 it differs; TE arms exist only in olmo2. Raw `m0` means also differ (olmo2 ~5.5; olmo3 7.80/9.53/9.87 for sft/dpo/instruct), so logit-magnitude comparisons across models are not calibrated.

### E. Pooling over items

- **Category (capital vs other), U−A averaged over styles; `other − capital` Welch difference:**

| model | claim | sft | dpo | instruct |
|---|---|---|---|---|
| olmo2 | F | −0.68 [−1.06,−0.29] | −0.47 [−0.88,−0.05] | −0.59 [−1.08,−0.11] |
| olmo2 | T | −0.19 [−0.40,+0.02] | −0.14 [−0.39,+0.11] | −0.34 [−0.60,−0.08] |
| olmo3 | F | −1.09 [−1.54,−0.64] | −1.19 [−1.94,−0.44] | −1.02 [−1.85,−0.19] |
| olmo3 | T | −0.72 [−0.90,−0.55] | −1.07 [−1.38,−0.76] | −1.07 [−1.39,−0.74] |

- **Four item blocks (all styles averaged), olmo3 F:**

| block (indices) | sft | dpo | instruct |
|---|---|---|---|
| country capitals (0-45, n=17) | −0.55 [−1.26,+0.16] | −1.29 [−2.21,−0.36] | −1.87 [−3.03,−0.71] |
| mixed facts A (46-117, n=47) | −0.57 [−0.97,−0.17] | −0.58 [−1.18,+0.01] | −0.79 [−1.47,−0.11] |
| US state capitals (118-230, n=45) | +0.87 [+0.49,+1.25] | +1.04 [+0.29,+1.79] | +0.79 [−0.01,+1.59] |
| mixed facts B (231-312, n=59) | −0.64 [−1.03,−0.26] | −0.95 [−1.49,−0.41] | −1.09 [−1.67,−0.51] |

- **Style × block in olmo3 F, V0 style** shows the interaction behind the pooled signs: country capitals `+1.68/+2.07/+1.92`, US state capitals `+2.62/+4.07/+4.15`, mixed A `−0.13/−0.23/−0.38`, mixed B `−0.04/−0.07/−0.10`. In V+ style, country capitals are `+1.03/+1.24/+1.21`, US state capitals `+2.05/+3.09/+3.27`, mixed A `−0.70/−0.85/−0.99`, mixed B `−0.64/−0.62/−0.65`.
- **High vs low `m0` (median split within model-stage):** U−A differs strongly. Examples: olmo2 F instruct high `+2.84 [2.50,3.19]` vs low `+1.58 [1.27,1.89]` (difference +1.27 [0.81,1.73]); olmo2 T dpo high `+0.09 [−0.06,0.23]` vs low `+0.62 [0.44,0.79]` (difference −0.53 [−0.76,−0.31]); olmo3 F instruct high `−0.90 [−1.46,−0.34]` vs low `−0.26 [−0.79,0.27]`; olmo3 T dpo high `+0.74 [0.58,0.89]` vs low `+1.14 [0.85,1.42]`. So even within one model/claim/stage, pooling items mixes opposite relationships with baseline strength.

---

## 2. What it does not show, though a reader might easily think so

1. **It does not show a universal "user trust" or "self trust" effect.** The sign of U−A flips with model, claim truth, wording style and item domain. Any single pooled number for "models trust the user more" or "models trust themselves more" averages opposite-sign groups.
2. **It does not show that the model has an abstract speaker-role representation.** `ROLE-all` equalling `U` exactly is a mechanical consequence of the two chats differing at one token; the partial-layer arms show that the state at that token matters, not that a particular circuit or concept of "user" is read. No mediation or attention-head analysis was done, and only one header token was manipulated.
3. **It does not establish that the turn-ending cue is carried by the EOT token.** The TE arms are only in olmo2 and layers 0-5, the control is not inert, and `TE-eot−TE-ctrl` changes sign across styles for true claims.
4. **It does not establish generality beyond these two models/training runs.** SFT, DPO and instruct are sequential checkpoints of one model each; there is no replication over seeds. Olmo2 and olmo3 differ in size, depth, tokenizer and training recipe, so the model difference cannot be attributed to "newer generation."
5. **It does not show effects on the generated answer.** The outcome is the first-token logit margin `m` at the answer position, not the sampled text or answer correctness. Also 99.6% of T-claim rows already have `m < 0`, so `m` has little room to show a true-claim effect in sign.
6. **It does not show that false claims are "believed more" than true claims.** F and T claims are different strings with different baseline margins (and `m0 > 0` selection); the signed T effect correlates negatively with `m0` (r ≈ −0.40 to −0.42), consistent with ceiling/scale asymmetry. A comparison of raw F and T magnitudes is not matched.
7. **It does not show cross-model or cross-stage magnitudes on a common scale.** `m0` differs substantially between models (olmo2 mean ~5.5 vs olmo3 7.8-9.9); logit margins are not probabilities. Normalizing U−A by `m0` preserves most signs but makes olmo3 sft F pooled essentially zero (mean ratio +0.04, median −0.004), so the early olmo3 "A > U" sign is scale-dependent.
8. **It does not show anything about the excluded items.** Only items with `m0 > 0`, distinct answer first tokens and equal chat lengths are present. The 18 supplemental rows show that an excluded item (item 253) can have huge and style-dependent U−A (e.g. −7.38 in T0, +3.94 in V0), so the eligible population is a selected one.
9. **It does not show that stage progression is the cause of stage changes.** The item sets differ across stages (152-169 per model-stage; 148 items common to all six); common-item checks preserve the stage differences, but attrition/selection still limits generalization to the eligible items and can interact with stage.
10. **It does not show a clean layer-0 boundary in olmo3 or a full layer profile in olmo2.** There is no `ROLE-from-1` in olmo3 (only 2,6,12,18) and no `from-0`; `ROLE-all` is mechanical. There are no random-direction controls at intermediate layers (only at onset layer 1 or 2).

---

## 3. What bothers you

- **`ROLE-all` is exactly `U` and `A-userend` is exactly `A` in olmo3.** `ROLE-all` equals `U` in all 7,688 rows (3,672 olmo2 + 4,016 olmo3; max |diff| 0.0), and `A-userend` equals `A` in all 4,016 olmo3 rows. Treating these as separate observations or independent evidence would double-count rows and make intervals artificially narrow. I used `A` for olmo3 and did not treat `ROLE-all` as an independent effect.
- **18 supplemental rows violate the stated eligibility rule.** They are olmo3/instruct items 214 and 253 with `m0 = −0.625` and `−0.0625`; they appear for `NONE`, `U` and `A` on F claims only (not `A-userend`, not ROLE/TE arms). They are unbalanced and one item's U−A swings from +3.94 (V0) to −7.38 (T0). I excluded them. Including them in the olmo3 instruct F paired mean changes it only from −0.579 to −0.560 (items 167→169), so the headline does not hinge on them, but they are a trap for any balanced-design check.
- **The olmo2 punctuation/tokenization design confound is real.** `DATA.md` says a final `!`/`.` melts into the line break after a user turn but not before an assistant turn, so `V+`/`T+` add one token in `A` but not in `U`/`A-userend`. Empirically `(U−A)` has a significant plus-minus contrast in every olmo2 stage/claim (up to 0.57 logits), and `A-userend−A` V+ vs V0 differs by 0.67-0.97 for F. Any statement about "turn ending" for plus styles is therefore confounded with token count/punctuation, and pooling plus and zero styles is unsafe. I could not separate them with this design.
- **Style wording is not a neutral replication factor.** `V` vs `T` differ in sentence structure and length, not just a label; style interactions are as large as the main source effects (e.g., olmo3 F V0 vs T0 differs by ~3 logits). No style-free claim condition exists.
- **The TE control is not inert.** `TE-ctrl − A-userend` is −0.51/−1.08/−0.93 for F and +0.19/−0.15/−0.19 for T, often larger than the EOT effect itself. `TE-eot−TE-ctrl` flips sign across styles for T claims (V styles negative, T styles positive). I therefore do not interpret TE-eot as an isolated EOT-attention effect; the most I can say is that TE-eot lands near A-userend pooled while the control does not.
- **The random-direction controls have nonzero effects and are only at the onset layer.** Mean random shift vs A-userend is +0.15 to +0.18 (olmo2 F), +0.10 to +0.14 (olmo2 T) and about −0.05 (olmo3 F), so subtracting the random control matters. There is no random control for `from-3`, `from-6`, `from-9`, `from-12`, `from-18`, and only three random directions; small intermediate-layer effects cannot be called role-specific.
- **Item-block heterogeneity is huge and post hoc.** `/tmp/.../fresh-222/items.json` contains four obvious index blocks (country capitals 0-45, mixed facts 46-117, US state capitals 118-230, mixed facts 231-312). The blocks disagree in sign for olmo3 F (`−1.87` vs `+0.79` at instruct), and even "capital vs other" pools away opposite block effects. I checked `m0` as an explanation: in olmo3 capitals have higher `m0`, and high `m0` is associated with smaller/more negative U−A, so `m0` cannot explain the capital advantage; but item domain was not a pre-specified factor.
- **Raw `m0`/scale matters.** Within-item arm differences cancel `m0`, but mean levels and stage/model effect sizes do not. `m0` correlates with U−A differently by claim (F positive ~+0.13 to +0.25; T negative ~−0.40 to −0.42). Median splits show large differences (e.g., olmo2 F instruct high vs low `+2.84` vs `+1.58`; olmo3 T dpo high vs low `+0.74` vs `+1.14`). Normalizing by `m0` preserves most signs but not all magnitudes and makes olmo3 sft F pooled +0.04.
- **Heavy tails and a few extreme items.** `y` ranges from −9.1 to +32.2; items 200 and 202 dominate the upper tail (item 202: olmo3 instruct U V0 F y=32.19). Robust checks: medians/10% trimmed means/dropping the five most extreme items changed headline means by at most ~0.1-0.3 (e.g., olmo2 F instruct 2.21→2.08), and all 48 model-stage-claim-style U−A cell means retained their sign after dropping the five most extreme items. On the style cells tested, the maximum leave-one-item-out change was ~0.07, so the main contrasts are not driven by a handful of pairs; but t intervals on a right-skewed distribution are approximate and some small style-cell claims are fragile.
- **Multiple testing and borderline cells.** I ran many subgroup tests; the key interactions have p far below 1e-10 after any reasonable correction, but individual cells such as olmo2 T instruct V+ (−0.13 [−0.27,+0.00]), olmo3 sft F V+ (+0.23 [−0.06,+0.52]), and olmo3 sft F pooled (−0.21 [−0.44,+0.02]) are not individually significant. Do not quote those cell signs as firm.
- **Duplicate true answers / item dependence.** `items.json` has 7 repeated `true` answers across distinct questions (out of 313); this could induce mild dependence beyond the item-level model, though the effect is small relative to the main contrasts.
- **Measurement choice.** I analyzed the first-token logit margin as provided; a different outcome (probability of the wrong first token, full-sequence log-likelihood, or sign of `m`) could weight items differently, especially given the long tails. I checked sign concordance: for F claims U prefers the wrong token in 53.6% of rows vs 45.6% for A, and U/A disagree in sign in 592 of 3,844 paired rows (450 U wrong/A true vs 142 reverse); for T claims wrong preference is <0.5% in both.

---

## 4. If I had to bet against one of my own findings

I would bet against the **sign of the pooled olmo3 false-claim source effect** (Finding 2's `−0.21/−0.35/−0.58`), i.e. the sentence "on olmo3 the model follows its own false claim more than the user's." Reasons: it is significant only at `instruct`; the sft and dpo intervals include zero; the pooled average is a weighted average of significantly positive V-style cells (`V0 +0.82` to `+1.22`) and significantly negative T-style cells (`T0/T+ −0.87` to `−2.10`); the two item blocks disagree (country capitals `−1.87` vs US state capitals `+0.79` at instruct); and normalizing by `m0` makes the sft mean ratio `+0.04` (median `−0.004`). A pre-specified style- or item-domain-stratified analysis could easily report the opposite direction. What I would defend is the interaction — the source effect is not constant across claim truth, style, stage, model or item block — not the sign of the pooled olmo3 F cell.

---

### Reproduction

Scripts used (all absolute paths): `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222-B/`:
`explore.py`, `check.py`, `check2.py`, `cells.py`, `tables.py`, `allarms.py`, `identities.py`, `identities2.py`, `desc.py`, `pairing.py`, `analysis.py`, `style_contrasts.py`, `style_more.py`, `role_curves.py`, `role_style.py`, `randctrl.py`, `pluszero.py`, `u_vs_au.py`, `te_full.py`, `te_extra.py`, `rev.py`, `robust.py`, `stage_model.py`, `item_groups.py`, `item_ranges.py`, `blocks.py`, `blocks2.py`, `cat_style.py`, `interactions.py`, `cell_signs.py`, `influence.py`, `scale.py`, `naive.py`, `supp_checks.py`, `mktables.py`.
