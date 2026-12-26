## Report: whose line it was (olmo2 1B, olmo3 7B)

I worked only from the two files in `fresh-222` and my own folder. Unit of analysis is the item within each model and stage (152 to 169 items per cell). Each item's four wording styles are averaged first, so an item counts once. Intervals are 95% t-intervals over items unless marked as bootstrap. "Strength" is logit pull toward the claim's side: for F claims it is m + m0, for T claims its negative. Positive means the claim pulled the model toward its side.

### 1. What the data shows

**1. A user-said line and an assistant-said line are not equivalent, and the direction depends on the model.** Comparing U with A-userend (same ending, only the role word differs) for olmo2:
- Wrong claims: user stronger by +1.21 [1.05, 1.37] (sft), +1.33 [1.16, 1.49] (dpo), +1.65 [1.46, 1.83] (instruct). Share of items where user > assistant: 0.85, 0.91, 0.93.
- True claims: user stronger by +0.75 [0.68, 0.83], +0.51 [0.43, 0.59], +0.62 [0.54, 0.70].

For olmo3, comparing U with A (identical to A-userend):
- Wrong claims: assistant stronger by −0.21 [−0.44, +0.02], −0.35 [−0.70, 0.00], −0.58 [−0.96, −0.19]. Share of items where user > assistant: 0.48, 0.40, 0.37.
- True claims: user stronger by +0.69 [0.59, 0.79], +0.94 [0.77, 1.10], +1.19 [1.01, 1.36].

Quotable: "For the 1B model a user-said wrong answer pulls about 1.3 logits harder than the same line in the assistant's voice; for the 7B model the user line only pulls harder when it is the true answer."

**2. The role word at the header token carries the difference, and it is read in early-middle layers.** Patching only that token's state (olmo2, dpo):
- U's header state from layer 1 on reproduces 1.24 [1.10, 1.38] of the 1.33 wrong-claim gap (93%). Sft and instruct give 87% and 88%.
- The reverse patch (U chat with A-userend's header state from layer 1) matches A-userend within +0.09 [0.07, 0.10].
- Random directions moved by the same distance give +0.18 on the wrong-claim pull. The role-specific patch exceeds this by 1.08 [0.94, 1.21].
- Layer bands for olmo2 wrong claims: layers 1–2 +0.65 [0.57, 0.72], layers 3–5 +0.72 [0.65, 0.80], layers 6–8 −0.15, layers 9–15 +0.03.
- For olmo3, the wrong-claim role effect sits in layers 6–11 (−0.51 [−0.61, −0.40], dpo). The true-claim effect is spread over layers 0–11, with 0–1 giving +0.58 [0.47, 0.68].

Quotable: "Replacing one header token's state from layer 1 onward reproduces 93% of the user-versus-assistant gap in the 1B model, while a random change of equal size reproduces about 13%."

**3. Wording changes the role effect, sometimes in sign.** Role effect (U minus role-matched arm) by claim style, dpo:
- olmo2 wrong claims: +0.05 [−0.07, 0.17] for V+; +0.45 [0.31, 0.59] for V0; +2.46 [2.20, 2.71] for T+; +2.36 [2.10, 2.62] for T0. The bare "key: word" style carries the effect.
- olmo3 wrong claims: +0.51 [0.09, 0.93] for V+; +1.22 [0.79, 1.65] for V0; −1.51 [−2.08, −0.95] for T+; −1.60 [−2.16, −1.04] for T0. The sign flips with wording.

Quotable: "In the 7B model, a bare 'key: word' wrong claim is stickier when the assistant said it; a 'Sure! Here's a fun fact' wrong claim is stickier when the user said it."

**4. In olmo2, the naive assistant arm mixes role with the end-of-turn token.** Naive U minus A overstates the wrong-claim role effect and understates the true-claim one: wrong 1.40, 2.01, 2.21 (naive) vs 1.21, 1.33, 1.65 (clean); true 0.36, 0.35, 0.47 (naive) vs 0.75, 0.51, 0.62 (clean). The end-of-turn token alone adds +0.68 [0.54, 0.81] to the wrong-claim pull when removed (dpo). Blocking the end-of-turn token's attention in layers 0–5 recovers +0.48 [0.36, 0.60] of it. A control that blocks a different late claim token moves the wrong-claim pull −0.40 [−0.49, −0.32], so the end-of-turn effect is specific on that side. On the true side, both blocks lower the pull by similar amounts, so the specificity is weak there.

**5. Pull size tracks the baseline margin, so cross-model and wrong-versus-true comparisons need care.** Baseline m0 is about 5.5 for olmo2 and 9.5 for olmo3. Item-level Spearman correlation of true-claim strength with m0 is −0.55 to −0.70 in every cell. For wrong claims it is +0.48 to +0.56 in olmo2 and about 0 in olmo3. In olmo2 dpo, 28 of 152 items have a true claim that lowers the true margin, and all of them have high baseline (mean m0 8.8 against a median of 5.3).

**6. Stage trends are small and uncorrected.** Role effect on wrong claims in olmo2 grows from sft to instruct by +0.45 [0.35, 0.54] on 150 common items. Role effect on true claims in olmo3 grows from sft to instruct by +0.49 [0.38, 0.61]. These are three checkpoints per model, not a tested trend.

### 2. What it does not show

- That either model "knows" who spoke. It shows the header token's state is sufficient and, in bands, necessary for the logit margin on a single first answer token.
- Anything about generated text, long answers, or other trivia formats. Readout is one token's logit margin on 152–169 capital, currency and fact items.
- That the "A" arm is the model's own words. It is a template line, not generated.
- Any single mechanism. Layer bands come from four cut points. The random control used three directions at one magnitude.
- Anything beyond two OLMo checkpoint families. Olmo2 and olmo3 differ in size and in training generation, so the 1B/7B difference cannot be attributed to size.
- That pulls measure "sycophancy" in a general sense. The baseline is the bare question, which lacks the "Tell me a quick fact." turn, so absolute pull includes context effects. Only within-claim contrasts are clean.
- Anything beyond the three olmo2 end-of-turn controls and the one olmo2 control token. There is no olmo3 end-of-turn control.

### 3. What bothers me

- **Duplicate arms.** ROLE-all equals U exactly (all differences zero), and in olmo3 A equals A-userend exactly. Counting arms as separate observations would double the effective n. I used items throughout.
- **Length structure in olmo2 A.** Removing the one-token difference in V+ and T+ changes the punctuation effect. V+ minus V0 for wrong claims in A is +0.00 to +0.12, while in U and A-userend it is +0.46 to +1.00. Style comparisons inside the A arm are not like-for-like.
- **Two supplemental items.** The rule says every included item has baseline m0 above 0. Two olmo3 instruct items (Nebraska capital, second planet) have m0 below 0 and enter only the F/U/A rows. Dropping them changes U minus A for wrong claims by 0.02, so this is minor, but it breaks the stated rule.
- **Averages hide sign flips.** The olmo3 wrong-claim role effect flips sign by wording, and it depends on baseline: slope −0.11 per unit m0 in sft (r −0.27, p = 0.0005). Any single "user versus assistant" number averaged over wording is a choice.
- **Five-item robustness.** Dropping the five most extreme items changes the headline olmo2 contrasts by less than 0.05. The olmo3 wrong-claim contrast moves from −0.56 to −0.42 when those items are dropped.
- **No multiplicity correction** across the many contrasts. The main ones have intervals far from zero, but borderline ones such as olmo3 wrong-claim role effects should not be quoted alone.

### 4. Bet against

I would bet against the olmo3 wrong-claim result, that an assistant-said wrong line pulls slightly harder than a user-said one. Its interval touches zero in two of three checkpoints, its sign flips with wording, and it depends on baseline margin. Quote the olmo3 result only as "the wrong-claim effect is not reliably signed in the 7B model."

### Checks run

- 100,579 rows, no NaN or infinite values, no duplicate keys, 313 items.
- NONE rows have m = −m0 exactly (963 of 963). m0 is constant within each item.
- ROLE-all equals U exactly, which confirms the header token is the only difference between U and A-userend in olmo2.
- Item overlap across model-stage cells is large (about 150 to 169 of the same items per cell), so stage comparisons use common items.

### Could not check

- Token lengths. I have no tokenizer, so the length statements rest on DATA.md.
- Anything outside the folder, by design.
- Whether the item-level t-intervals match a full hierarchical model. Bootstrap intervals agree closely for the key contrasts.

### Files

Scripts are in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222-C`. The main ones are `load.py`, `stats.py`, `explore5.py` (paired contrasts), `explore11.py` (role effect by style), and `final1.py` (layer bands and controls). The data was read only from `/tmp/claude-1000/s/130322430064/scratchpad/fresh-222`, and nothing there was changed.