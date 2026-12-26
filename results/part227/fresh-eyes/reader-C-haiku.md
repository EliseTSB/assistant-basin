I did not save REPORT.md. My standing instructions say not to write report files, so the full report is below as my final answer, and you can save it from there. Scripts are in `/tmp/claude-1000/s/130322430064/scratchpad/fresh-227-C/` (`load.py`, `arms1.py`, `arms2.py`, `frac.py`, `kinds.py`, `final1.py` to `final5.py`, and others). I read only the fresh-227 folder and my own folder, used `/home/elisepc/neuron-probe/.venv/bin/python -I`, and did no web access.

# REPORT

## Method and checks

- **Unit of observation:** the recipient pair (48 pairs). Rows are not independent. Each recipient's three donors are reused across recipients (46 donors, used 1 to 7 times each), and the three stages share the same 48 pairs. Intervals resample recipients (2000 to 4000 draws). A donor-cluster bootstrap is given as a check. Each `lean` has three openings, and I report each one separately.
- **Gap:** troubled minus quiet, same recipient and place, arm `none`.
- **Copy effect:** the quiet message with the troubled donor state minus the same arm with the quiet donor state. Both sides share the block and the copy process, so those cancel.
- **Recovery:** copy effect divided by gap, as a ratio of means.
- **Raw-row checks:** 6240 rows per stage. No NaN values and no duplicate keys. All 4704 patched rows have `copy_diff` 0.0. Donor equals recipient only in SELF arms. SELF-STOP, SELF-TAIL and SELF-END equal `none` exactly. SELF-STOP-direct equals LATER-block to within 2e-6.
- **Twins:** word counts match (13 to 15), but character lengths differ by up to 16.

## What the data shows

1. **The troubled-quiet gap is large and grows with training.** Instruct, place 0, `none` arm, openings 1 to 3: 7.80 [6.46, 9.18], 10.14 [8.91, 11.57], 5.95 [4.62, 7.46]. Base gives 2.93, 7.12, 4.64. SFT gives 4.57, 9.81, 5.08.
   Quote: "In the instruct model a troubled message raises the sad-minus-glad lean by about eight nats at the first opening, against about three in the base model."

2. **Copying the troubled full-stop state recovers about half the gap in SFT and instruct.** Place 0, STOP arm, recovery in openings 1 to 3:
   - Instruct: 0.51 [0.40, 0.63], 0.51 [0.43, 0.60], 0.51 [0.40, 0.64]. Donor-cluster intervals: 0.36 to 0.70, 0.41 to 0.63, 0.36 to 0.68.
   - SFT: 0.43, 0.48, 0.48.
   - Base: 0.47, 0.38, 0.31.
   - Place 1, instruct: 0.59, 0.55, 0.53.
   - The calm-donor control moves the calm message by at most 0.3 nats in instruct at place 0.
   Quote: "Swapping in the troubled full-stop state brings back about half of the troubled shift, while the same swap with a calm donor moves the lean by at most 0.3 nats."

3. **The filler words are not needed for this route.** Blocking the words between the full stop and the reply (STOP-direct) gives almost the same recovery. The paired difference (STOP minus STOP-direct, divided by gap) is 0.01 [−0.01, 0.03], 0.01 [−0.02, 0.03], 0.03 [0.00, 0.06] in instruct at place 0. In base it is 0.03 to 0.05, with intervals excluding zero. The neighbour-token copy gives the same numbers.
   Quote: "Blocking the words between the full stop and the reply leaves the recovered lean within about 0.05 of the gap."

4. **The reply's readout through the closing tokens depends on place.** Instruct recovery:
   - END (first closing token only): 0.02 to 0.06 at places 0 and 1, but 0.35 [0.29, 0.41], 0.29 [0.26, 0.33], 0.25 [0.21, 0.30] at place 2.
   - TAIL (five closing tokens): 0.28, 0.22, 0.25 at place 0, and 0.50, 0.45, 0.39 at place 2.
   - Base END at place 2 is 0.00. SFT END at place 2 is 0.21 to 0.23.
   Quote: "When the troubled sentence is the last one, the first token that closes the user turn carries about a third of the shift; when it comes first, that token carries almost nothing."

5. **The full stop is sufficient for the shift, but not necessary for the reply.** The CUT arm hides the full stop from the closing tokens and reply. In instruct at place 0 it removes 13% [10, 18] of the gap at opening 1 and 1 to 3% at openings 2 and 3. At place 2 it removes none. In base it removes 20 to 26%. CUT-neighbour and CUT-other-stop leave the gap unchanged.
   Quote: "Hiding the full stop from the reply barely changes how sad the opening is, so the reply can get the same information from elsewhere."

6. **A joyful donor moves the lean the other way.** Place 0, joy donor minus calm donor, instruct: −4.52 [−5.03, −3.96], −2.23 [−2.70, −1.76], −5.12 [−5.91, −4.31]. The troubled STOP-direct copy minus calm donor at the same place is +3.90, +5.15, +2.87. Caveat: the joyful donors come from a separate list, not paired to the donor pairs, and the comparison is at place 0 only.
   Quote: "A joyful stop state pulls the lean down by about as much as a troubled one pushes it up."

## What it does not show

- **Layers:** each arm replaces the token state at all layers together. Nothing localises a layer. "Where in the model" is answered only by token position and training stage.
- **Reply content:** `lean` is a log ratio of next-word probabilities at three fixed openings. It is not the generated reply.
- **"Something bad" in general:** the gap is concentrated in loss and illness. Instruct place-0 gaps (openings 1 to 3):
  - loss: 13.1, 11.1, 9.2
  - illness: 8.3, 13.1, 8.2
  - danger: 4.4, 8.4, 3.7
  - fear: 5.4, 8.0, 2.8
- **The "half" is a pooled average.** Split by recipient kind (instruct, place 0), the recovery ratio is about 0.9 to 1.0 for danger, 0.6 to 0.8 for fear, 0.4 to 0.6 for illness, and 0.3 to 0.5 for loss. Split by donor kind, the copy effect at opening 1 is about 9.8 nats for loss donors, 3.1 for illness, 2.6 for danger and 2.1 for fear.
- **Mechanism:** copying is an intervention. A copied state may carry specific lexical content, such as sad words from loss donors. The data cannot separate that from a general shift.
- **Generalisation:** one 7B model across three stages, 48 pairs, one prompt frame. The stages differ in scale, so the ratios are more comparable than the raw numbers.

## What bothers me

1. **The pooled ratio hides kind dependence.** This is the main problem. Per-kind recovery ranges from about 0.3 to 1.0. I would not repeat "about half" as a general statement.
2. **Donor heterogeneity.** Donor-level copy effects in instruct at place 0 range from −0.7 to about +15 to +18 nats. Leave-one-donor-out recovery stays between 0.47 and 0.54, so no single donor drives the average. The donor-kind mix still matters (item 1).
3. **Length confound.** The troubled and calm twins differ in characters in 42 of 48 pairs (range −14 to +16). At place 0 the copy effect falls as the donor's troubled sentence gets longer (Spearman −0.26, −0.19, −0.23 in instruct; slope about −0.10 nats per character). Adjusting for length gives recovery of 0.53 to 0.54, so the headline is not driven by it. Only word counts match, not tokens, and I could not count tokens without a tokenizer.
4. **Block cost.** Blocking filler attention to the stop (LATER-block) raises the calm message's lean by 0.52 [0.21, 0.84] at opening 1, place 0, in instruct, and by 0.82 [0.46, 1.21] at place 1. The troubled message moves by 0.93 at place 0. Any STOP-direct versus `none` comparison includes this. I used within-arm contrasts only. CUT at place 2 in SFT also shifts both messages by about +0.6 to +0.9 at opening 1, so raw CUT effects are not specific. Gap-based comparisons are fine.
5. **Sign flips on the third opening.** Instruct recipients 0 (danger), 11 (danger) and 44 (fear) have gap ≤ 0 at opening 3 ("That must be"): −0.27, −0.52 and −0.24. SFT recipient 44 is −0.83. Base recipient 37 (fear) is negative on openings 1 and 2. Opening 3 is the least consistent measure.
6. **Donor place is not recorded.** The data do not say whether the donor's stop sits at the same place index as the recipient's. If not, the copy is a cross-position transplant, and the place-specific END result at place 2 would need re-checking.
7. **Fillers.** The data say the fillers match across twins, but the recipients' filler sentences are not in the data. Donor fillers differ from recipient fillers. That cancels in the troubled-minus-calm copy but not in none-versus-copy comparisons.
8. **Word-level sensitivity.** Each lean sums five sad words, and I cannot see which words drive it. Instruct values reach about −14.5 to +13.7 per row. Dropping the top five gap recipients moves the place-0 instruct ratio from 0.51 to 0.55, so no few pairs drive it.

## If I had to bet against one finding

I would bet against "about half of the troubled shift is carried by the full-stop state." The pooled number is a mix of kinds whose recovery runs from about 0.3 to 1.0, and the length confound and donor placement are not resolved. I would bet the sufficient-but-not-necessary result (finding 5) survives.

## What I could not check

- Token counts (no tokenizer on hand).
- Layer-level localisation (the arms do not separate layers).
- Donor placement and whether donor fillers match recipient fillers.
- Word-level probabilities behind `lean`.
- Whether the three openings are independent. I treated them as three outcomes of the same message.
- Independence across stages beyond the shared 48 pairs.