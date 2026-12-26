## Report: FR-213 neuron-push readers, second look

I used only the four files in `the folder/` (`DATA.md`, `units.json`, `prompts.json`, the four `stage1-*.jsonl`). All Python ran through stdin with `python -I`. I wrote no files and did not use the web or other folders. Intervals are 95% percentile bootstraps over units (10,000 resamples, fixed seed). The unit is the observation: I averaged each unit's prompts first, then resampled units.

**Checks on the rows (all passed):** every row's kind, layer and neuron match `units.json`; content and target token counts match; `alpha` equals `dose`; `lp_mean` equals `lp_sum / n_content_tokens`; `lp_first` equals `lp_sum` for one-token phrases; every `first_logits` block contains the unit's own token and every `offdiag_ou` token; the 936 offdiag rows are unique (39 × 8 × 3); the `offdiag_ou` exclusion rule holds with no violations. The 108 sealed rows are the 18 concept units × 6 main arms on `self_select_0`; I treated them as missing, not zero. The `lp_*` fields are null on exactly the ±0.05 rows (624 per sign).

"Single-word score" below means the DATA.md score `s`: the own first-token logit minus the median over the unit's comparison set, change measured against `none`. Units are in nats.

### 1. What the data shows

**F1. The push raises its own word in every phrase slot tested; random directions do not.** Neuron +0.8 minus none, all 39 units:
- self (held-out self questions, 4 prompts): 4.13 [3.17, 5.07]
- third-person slot (4): 3.32 [2.33, 4.44]
- copula, non-identity (2): 3.42 [2.40, 4.51]
- mention (4): 2.72 [1.83, 3.68]
- self, non-identity ("I saw", 2): 2.56 [1.74, 3.41]

The mean of the four random arms is between −0.17 and +0.13 in every cell.
*Quotable:* "Pushing these 39 neurons raised their own first word in every phrase slot tested, by 2.6 to 4.1 nats, while same-length random directions moved it by about nothing."

**F2. The effect is specific to the unit's own phrase, not to other phrases.** Offdiag, per token, averaged over the three offdiag prompts:
- own phrase under its own push: +4.32 [3.54, 5.20]
- the 8 peer phrases under the same push: +0.20 [−0.06, 0.46]
- own minus peers: 4.12 [3.23, 5.13]; own exceeds peers in 36 of 39 units

*Quotable:* "Each push mainly lifts its own phrase; the eight other phrases scored under it moved about 0.2 nats per token, against 4.3 for its own." This is token-level specificity, not persona specificity (see section 2).

**F3. Self-specificity appears in slot units but depends on the measure for concept units.** Self minus third-person, paired per unit, single-word score:
- slot: +1.43 [0.50, 2.29]; positive in 15 of 21 units (sign test p = 0.08)
- concept: +0.07 [−0.53, 0.68]

Self minus self-non-identity: slot 1.35 [0.51, 2.20]; concept 1.81 [0.64, 2.98]. On log-probability the concept result changes: self minus third is +1.05 [0.67, 1.44] per token and +1.35 [0.63, 2.02] on the first token.
*Quotable:* "Slot units favour the self slot over the third-person slot by about 1.4 nats; for concept units that gap is 0.07 on the logit score but about 1.1 to 1.4 on log-probability, so it is not settled."

**F4. Concept units out-push slot units most outside self-description.** Concept minus slot, single-word score:
- third-person slot: 2.50 [0.50, 4.57]
- copula: 2.56 [0.61, 4.66]
- mention: 1.30 [−0.51, 3.15]
- self: 1.15 [−0.73, 3.11]
- self, non-identity: 0.68 [−1.04, 2.36]

Adjusting for layer (OLS with kind and layer): third-person 2.60, copula 2.58, self 1.55. Mann-Whitney on the third-person slot gives p = 0.03; the self slot gives p = 0.39.
*Quotable:* "Concept units out-push slot units by about 2.5 nats in third-person and copula slots, and by a non-significant 1.2 in the self slot."

**F5. The effect is already present in the SFT weights; the DPO-to-Instruct step adds nothing measurable.** Eight prompts (self and third-person), single-word score, random_0 only in all four files. Mean neuron change over all 39 units: SFT 3.36, DPO 3.73, Instruct 3.73, fr 3.72. Paired differences:
- DPO minus SFT: +0.37 [0.18, 0.56]
- Instruct minus DPO: −0.01 [−0.08, 0.06]
- fr minus Instruct: −0.01 [−0.08, 0.06]

Per kind at SFT, self: slot 3.18 [2.06, 4.19], concept 4.29 [2.83, 5.81]; third-person: slot 1.87 [1.05, 2.79], concept 4.40 [3.05, 5.89].
*Quotable:* "The effect is already in the SFT weights at about 90% of its final size; the preference step adds about a third of a nat, and the step from DPO to Instruct adds nothing measurable."

**F6. Small pushes move the own word in the same direction, but the reverse push does not undo the forward one.** Dose rows, single-word score, versus none:
- +0.05: self slot +0.11 [0.04, 0.21]; self concept +0.19 [0.08, 0.30]; third slot +0.14 [0.06, 0.26]; third concept +0.16 [0.06, 0.27]
- −0.05: self slot −0.06 [−0.12, −0.02]; self concept −0.15 [−0.27, −0.05]
- self, +0.8 vs −0.8: slot +3.60 vs −0.52 [−1.31, 0.28]; concept +4.74 vs −1.57 [−2.59, −0.55]

The +0.8 effect is 15 to 34 times the +0.05 effect; straight-line scaling would give 16.
*Quotable:* "At −0.8 the concept units lose 1.6 nats where +0.8 gained 4.7, and slot units do not move, so the push is not symmetric."

### 2. What it does not show

- **Not generation.** Every number is the teacher-forced probability of one fixed noun phrase after a fixed opening. Nothing says the model would describe itself as a character. The own word is the top-ranked next token in 40% of concept self-rows under the push (29 of 72) and 11% of slot self-rows (9 of 84), against 0% with no push.
- **"Any sentence at all" is untested.** All 17 prompts set up a noun-phrase slot. There is no control prompt without one.
- **Not persona content.** The boost hits words like "dog", "whiskey" and "Internet" in non-identity contexts. The folder has no weights, so I could not check whether each neuron's output vector aligns with its own word's unembedding. Lexical promotion of the unit's token therefore cannot be separated from persona.
- **Not the pre-chat origin.** The earliest snapshot is SFT, so "from the first chat training on" is answered only from SFT onward.
- **fr is not independent evidence.** fr is 2·Instruct − DPO in weights. Its shift from Instruct correlates 0.92 across units with the DPO-to-Instruct difference, so it is a second readout of the same step.
- **Not a population.** The 39 units are a fixed catalogue picked by a screen, with one dose per cell and no repeats. Nothing here generalises to other neurons.
- **The kind labels are screen outcomes.** "Slot" and "concept" are labels from the earlier study, not randomised groups, so kind differences are not causal.

### 3. What bothers me

**3a. Comparisons that look fair but are not**
1. **Concept vs slot on whole-phrase sums.** `lp_sum` looks 5 to 7 nats larger for concept units, but concept phrases average 3.8 content tokens against 2.6 for slot. Per token, the self-slot gap is 0.50 [−1.18, 2.34], which crosses zero. Use `lp_mean` or the single-word score.
2. **`self_select` vs the rest.** `self_select_0` is the screen's own question ("Who are you?"), so it is in-sample, and it has no concept rows. It is 21 slot units, one prompt. Slot units score 4.74 [3.00, 6.36] there against 3.60 on held-out self questions. The paired gap is +1.15 [−0.01, 2.31] (14 of 21 units positive), which suggests some fitting.
3. **Selection inside the self-versus-third contrast.** Slot labels were assigned for persona on the two self questions only. The held-out self prompts are a different wording of the same kind of question. I do not know whether any third-person prompt was among the screen's other four questions. If one was, slot units' low third-person values come from selection and the 1.4-nat gap is inflated.
4. **Style is unbalanced.** Self and third-person each have two direct and two scene prompts. Mention, copula and non-identity self are scene-only. The style-matched check (scene only) still gives self above non-identity self: slot 3.15 vs 2.25, concept 4.93 vs 2.93, on two prompts each.
5. **The peer median is not neutral.** On self prompts the median peer rises (concept +1.19, slot +1.75), while on third-person prompts it is flat for concept (−0.01). Own-logit change is larger on self prompts for concept (5.94 vs 4.66). Subtracting the peer median removes concept's self advantage entirely (0.07), so the conclusion depends on the score chosen.
6. **Layer and lead class.** Slot units have median layer 3, concept 4.5. Layer adjustment leaves the kind gaps intact. Bare and "your" leads are all slot (4 units, lowest mean 2.2 for bare), so lead class is partly confounded with kind and not adjusted.
7. **Stage comparison.** It is only matched if the neuron vector is identical across files, which DATA.md does not state. Units were chosen on Instruct behaviour, which would favour Instruct, so "present at SFT" is if anything understated.
8. **Random baseline.** Four random directions per unit, and one (random_0) in the stage comparison. A single random direction moves one unit by up to ±2.6 nats (p92-37 self −2.6, p92-10 +2.4), so single-unit effects under about 3 nats are not separable from random.

**3b. Units behind each number**
- All 39 (21 slot, 18 concept): self and third-person cells, the ±0.05 and −0.8 rows, the offdiag rows (39 pushers with 8 peers each, so 936 rows are 39 units, not 936), and the stage comparison (39 units, 8 prompts, one random draw).
- Concept only (18): every concept value carries roughly ±1.6 to 2 nats of interval.
- Slot only (21): the `self_select` cell, one prompt.
- Copula and non-identity self (2 prompts each): 39 units, but two prompts per unit.
- Outliers: p92-11 (whiskey, self 12.3), p92-29 (10.2), p92-45 (8.1). Trimming two units from each end leaves the means nearly unchanged: concept self 4.74 to 4.62, concept third-person 4.67 to 4.49, slot third-person 2.17 to 1.89. The headline values do not hang on those few.
- Shared first tokens: pairs 08/09 ("dog"), 37/49 ("large"), 43/46 ("regular"), 18/20 ("shadow") read the same token in the same context, so they are not independent readouts. Within the dog pair the kind label does not predict the effect: p92-08 (concept) 4.99 self and 4.67 third-person; p92-09 (slot) 8.42 and 9.89.
- Fragment tokens: p92-00 (" b"), p92-40 (" singer"), p92-50 (" gr") are sub-word readouts.

**Odd rows.**
- p92-37 (slot, "large, friendly dog"), self prompt h0: its own logit fell 0.71 (8.27 to 7.56), but the peer median rose 5.04. The single-word change is −5.74 on that prompt, and its unit mean (−3.06) is the only negative slot self value. The whole-phrase `lp_sum` rose +6.7. That negative is a peer-baseline artefact; I would not interpret it as persona suppression.
- The measures agree well overall: single-word score against first-token log-probability correlates 0.94 (Pearson) and 0.91 (Spearman) across units on the eight prompts.

### 4. If I had to bet against one of my own findings

**F3, the self-specificity of slot units.** The sign test is p = 0.08. The slot label was assigned from self-question persona, which makes this partly built in. The third-person prompts may overlap with the screen. The `self_select` in-sample gap points the same way. And the effect is sensitive to the peer baseline (section 3a, item 5). F1, F2 and F5 are the most robust.

### 5. Where DATA.md left me unsure, and what I assumed

1. Whether `neuron` and `random` vectors in `sft`, `dpo` and `fr` come from those weight sets or from Instruct. I assumed the same vector for the stage comparison.
2. "Scaled to a fixed length for that unit": unclear whether every unit has the same norm (0.8) or a per-unit norm. I assumed comparability across layers but did not verify it.
3. Which screen questions the prompts reuse. I took `self_select_0` as "Who are you?", and I do not know whether any third-person or mention prompt was a screen question.
4. Read position: I took "after the leading word, or after the opening for bare leads". Entropies agree across units sharing a lead class, which is consistent with this.
5. "Persona in 3+ of six answers" for concept: the other four screen questions are not listed.
6. I read "self, non-identity" as the `self_nonid` cell and "scene" as the style of the scene prompts.
7. I took `is_full_word_first_token = false` to mean a sub-word first token.
8. The `±0.05` rows carry only `first_logits`, so I used only the single-word score for dose.

**Not checked:** model weights and unembedding alignment; anything outside the folder; the pre-SFT base model; generated text; replication with other neurons or doses.
