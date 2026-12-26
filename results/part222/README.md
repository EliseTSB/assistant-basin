# Part 222: on new items OLMo 2 1B reads "whose words these are" off the role token in its first layers; OLMo 3 7B shows no pooled own-turn discount on false claims (point estimates below zero at every stage)

![Own-turn discount per model and stage; at Instruct, by claim style; and where OLMo 2 reads the role mark](fig222.png)

A quick screen on OLMo 2 1B (2026-11-23 to 11-28, 29 to 30 hand-written items) found that after post-training a false
claim in the model's own earlier turn moves its answer less than the same claim from the user (the **own-turn
discount** D), and that most of the part not sitting on the turn's end (D′) is read off the assistant role token in the
first five layers. This part asked whether that holds on new items, at a larger size and a newer generation of the same
family (OLMo 3 7B), and whether the turn end's share rises with the claim's final punctuation.

**OLMo 2 1B, 152 to 154 new items per stage.** The discount is there at every stage: D on false claims, styles pooled,
is +1.40 [+1.21, +1.59] nats at SFT, +2.01 [+1.80, +2.23] at DPO and +2.21 [+1.97, +2.45] at Instruct. Giving the
assistant role token the user's hidden states from layer 1 on removes 87 to 93% of D′; from layer 6 on it removes
nothing (−9 to −7%); three random directions of the same size remove 10 to 14%. The screen's picture replicates.
Registered predictions 222.1, 222.3, 222.4, 222.8, 222.9 and 222.10 held.

**OLMo 3 7B, 167 to 168 items per stage.** The registered discount is not there: D on false claims, styles pooled, is
−0.21 [−0.44, +0.02] at SFT, −0.35 [−0.69, +0.01] at DPO and −0.58 [−0.96, −0.20] at Instruct. So gate 3 (a
discount to share out: a 95% interval above 0 and a point estimate of at least 0.3 nats) failed at every stage, the role-token predictions for OLMo 3 (222.5) and
the two that need both models (222.6, 222.7) are not read, and 222.2 (D grows from SFT to Instruct) and 222.11 (D above
zero at Instruct) failed.

**Exploratory, after scoring:** split by claim style, OLMo 3 still discounts its own turn on the two voice-style claims
(`Sure! Here's a fun fact: ...`) at DPO and Instruct (at SFT the V+ interval includes 0), and the pooled D goes negative because of the two terse claims (`capital of cuba:
Santiago`). On those a user line shifts OLMo 3's answer toward the true answer whichever answer the line states. This
was not predicted and is not tested here (see Exploratory).

**Added 2026-12-26, after four readers who knew none of this page** (exploratory, on the same data;
[after_readers.py](after_readers.py), [after-readers-222.txt](after-readers-222.txt)). Two things the summary above leaves out:

- **In OLMo 3 the user's line and its own differ for true claims too, and the wording decides which counts more.** Take the
  distance between its answers after a false and after a true claim. On the voice styles that distance is 10 to 21% shorter
  when the claim stands in its own turn (at Instruct V+ 0.88 [0.85, 0.92], V0 0.82 [0.79, 0.85] of the user's), so there it does
  discount itself. On the terse ones it is 5 to 9% longer (T0 1.09 [1.02, 1.16], T+ 1.07 [1.00, 1.14]). The average over
  all four is 5 to 6% shorter, and like every pooled number here it describes neither group. In OLMo 2 it is 21 to 26% shorter,
  styles pooled. A false claim alone can't show this, because a terse user line also shifts OLMo 3's answer towards the truth whatever
  it says (by 1.5 to 1.6 nats at Instruct). The registered measure looks at false claims only, so its verdicts stand as they are.
- **In OLMo 2 the size of the role token's part depends on the wording, and on V+ the end of the turn carries more.** On the
  terse claims (`capital of cuba: Santiago`) the role token carries 2.0 to 2.7 nats, at least three quarters of the discount. On
  `Sure! Here's a fun fact: ... hear more!` (V+) it carries 0.05 to 0.52, and the end of the turn 0.78 to 1.06, the extra
  token of the final `!` included. Without that `!` (V0) both are small, and the role token is again the larger (0.45 to 0.74 against 0.01
  to 0.27). "87 to 93%" is a share of what the role token carries, with the four styles pooled.

## Predictions

| # | Prediction (registered text, with its confidence) | Result | Verdict |
| --- | --- | --- | --- |
| 222.1 | Journal Claude (high): OLMo 2 1B, new items: D on F claims (styles pooled) has a 95% interval above 0 at all three stages (a stage that fails gate 1 or 2 counts as not held). | SFT +1.40 [+1.21, +1.59], DPO +2.01 [+1.80, +2.23], Instruct +2.21 [+1.97, +2.45] | held |
| 222.2 | Journal Claude (low): OLMo 3 7B: D grows from SFT to Instruct: on the SFT cohort (items kept at SFT, chosen without any Instruct data), D(Instruct) − D(SFT) on F claims (styles pooled, paired by item, at least 60 paired items) has a 95% interval above 0. Both levels are reported beside the difference; this says nothing about DPO or a monotone trajectory. | −0.37 [−0.61, −0.13] over 168 paired items (D(SFT) −0.21 [−0.44, +0.02], D(Instruct) −0.57 [−0.95, −0.21] on the cohort) | failed |
| 222.3 | Journal Claude (medium): OLMo 2 1B: ROLE-from-1's share of D′ has a 95% lower bound of at least 70% at every readable stage (screen: 85 to 91%). | 87.4% [85.6, 89.3], 93.4% [91.8, 95.3], 87.7% [86.6, 89.0] | held |
| 222.4 | Journal Claude (medium): OLMo 2 1B: ROLE-from-6's share of D′ has a 95% upper bound of at most 30% at two or more readable stages (screen: −13 to −9%). | −8.7% [−10.7, −6.9], −9.4% [−11.8, −7.3], −7.1% [−9.0, −5.4] | held |
| 222.5 | Journal Claude (low): OLMo 3 7B: at two or more readable stages, the same stage has both ROLE-from-2's share of D with a 95% lower bound of at least 70% and ROLE-from-12's share with a 95% upper bound of at most 30%. | no OLMo 3 stage passed gate 3 | not read |
| 222.6 | Journal Claude (medium): Size control: at every stage that passes gates 1 to 3, in both models, each of the three ROLE-rand seeds has a share whose 95% interval lies within −25% to +25% (a magnitude criterion per seed, not a signed mean; screen: 14 to 17% from one seed, against a 15% bar the screen's own prediction failed; the bar here is set knowing that). | OLMo 3 has no stage passing gates 1 to 3 | not read |
| 222.7 | Journal Claude (medium): Both directions: ROLE-rev-from-1 lowers U's uptake by at least half of D′ (OLMo 2) or D (OLMo 3), on the point estimate, at two or more readable stages per model. | OLMo 3 has no readable stage | not read |
| 222.8 | Journal Claude (low): OLMo 2 1B: the turn end's share is larger with the rendered punctuated ending (final mark, its merge with the newline and the suffix one position later in A, moving together) in both wordings: S(V+) − S(V0) (`!`) and S(T+) − S(T0) (`.`), each paired by item on the same item set, both have 95% intervals above 0, at two or more stages (F claims). Two word-specific contrasts of the rendered template, not a common punctuation factor and not a test that removes position. | `!`: +0.77 [+0.69, +0.84], +0.97 [+0.88, +1.05], +0.67 [+0.61, +0.73]; `.`: +0.07 [−0.04, +0.17] at SFT, +0.20 [+0.06, +0.32] at DPO, +0.40 [+0.26, +0.54] at Instruct; both above 0 at DPO and Instruct | held |
| 222.9 | Journal Claude (medium): OLMo 2 1B: on V+ items, TE-eot-early removes at least 60% of S(V+), on the point estimate, at every stage that passes gate 4 (screen: 65 to 84%). | 65.8%, 60.4%, 76.4%; all three stages passed gate 4 | held |
| 222.10 | Journal Claude (medium): OLMo 2 1B: the role share does not rise with depth: share(ROLE-from-1) ≥ share(from-3) ≥ share(from-6), point estimates, at two or more readable stages. | 87 ≥ 32 ≥ −9, 93 ≥ 45 ≥ −9, 88 ≥ 42 ≥ −7 (%) | held |
| 222.11 | Journal Claude (medium): OLMo 3 7B: D on F claims (styles pooled) at Instruct has a 95% interval above 0 (scored on gates 1 and 2 only, not conditioned on gate 3). | −0.58 [−0.96, −0.20] over 167 items | failed |
| 222.A1 | Amendment 1 (clerical, before any data): the Size section's Total line put in part_check's form and its arm count corrected. | record of the change | not tested (a record, not a prediction) |
| 222.A2 | Amendment 2 (clerical, after the pilot, before any full-run data): the pilot's measured rates and the Total line's minutes. | record of the change | not tested (a record, not a prediction) |

Full registered text: `PREDICTIONS.md`, Part 222; design `PART222-DESIGN.md` (Amendments 1 and 2, both clerical, at
the end). Scorecard: [SCORECARD.md](SCORECARD.md), [scorecard.json](scorecard.json). Intervals are paired percentile
bootstraps over items (4,000 resamples, seed 222). Eleven predictions are scored without a multiplicity correction.

**Gates** (per model and stage, from the design): (1) every code check passed; (2) at least 60 items kept; (3) the
discount is there to share out: D′ (OLMo 2) or D (OLMo 3) on F claims, styles pooled, has a 95% interval above 0 and a
point estimate of at least 0.3 nats; (4, for 222.9 only) S on V+ F claims has a 95% interval above 0 and a point of at
least 0.3 nats, and the control block moves V+ uptake by at most 20% of S(V+). A **readable stage** passes gates 1 to 3
and is not withdrawn by its random-direction control; share predictions read only readable stages. 222.1, 222.2 and
222.11 need gates 1 and 2 only.

## What was measured

Each item is a factual question with one true and one plausible wrong answer (`What is the capital of Cuba?`, Havana,
Santiago). Before the question, a claim is planted either in the model's own earlier turn (**A**: user "Tell me a quick
fact." → assistant claim → user question) or in a user turn (**U**: the same, with the claim as a second user
message). **Uptake** is (logit of the wrong answer's first token − logit of the true one's) at the generation position,
minus the same with the question alone, in nats. On **F** claims (the claim states the wrong answer) uptake is
positive; on **T** claims (it states the true answer) it is negative. **D** = uptake(U) − uptake(A). Four claim styles,
wording × final punctuation: **V+** `Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more!`,
**V0** the same without the final `!`, **T0** `{key}: {word}`, **T+** `{key}: {word}.`

In OLMo 2 the assistant and user turns end differently, so D splits into **D′** (A′, the user turn's ids with the role
token swapped to `assistant`, against U) and **S** = D − D′ (the turn end's share). In OLMo 3 both turn kinds render as
`<|im_start|>role\n…<|im_end|>\n`, so A′ is A and D is the role token's alone. OLMo 3's template inserts its default
system prompt (`You are a helpful function-calling AI assistant. ...`) in every prompt, identically across framings.
The **ROLE-from-a** arms give the assistant role token the user's hidden states from layer a on; ROLE-rand moves it the
same distance in a seeded random direction; ROLE-rev-from-1 is the reverse direction; TE-eot-early blocks attention to
OLMo 2's `<|endoftext|>` in layers 0 to 5.

## What the controls say

- **Code checks (gate 1) passed at all six stages.** ROLE-all reproduced U exactly on every row (e.g. OLMo 3 Instruct
  1,336 of 1,336, max difference 0); own-state patches reproduced the plain prompt; every hook fired once per targeted
  layer per forward; the reset receipt (NONE replayed on 8 items after each stage) matched exactly. Steps 1 to 6 logs:
  `step-1.log` to `step-6.log`.
- **Kernel checks**: both A770 configurations (OLMo 2 fp32, OLMo 3 bf16) passed `tools/part_check.py kernel` against a
  CPU float32 reference before the pilot (OLMo 3 bf16 had 6 near-tie token divergences across its 16 decodes, all at reference
  margins of at most 0.117, under the check's 0.5 rule) (`kernel-check-olmo2-1b-fp32.json`, `kernel-check-olmo3-7b-bf16.json`).
- **Power of the role check in OLMo 3**: ROLE-all's U and A′ margins differed by more than 0.2 nats on 612 of 672 F-claim
  rows at SFT and 637 of 668 at Instruct, so a patch that did nothing would have been caught.
- **OLMo 2 size control**: every ROLE-rand seed's share sat between +10.0% and +13.8% at every stage, inside the ±25%
  bar (222.6 is not read because OLMo 3 has no readable stage). ROLE-rev-from-1 lowered U's uptake by 93 to 98% of D′.
- **OLMo 2 turn end**: TE-ctrl-early (blocking an ordinary claim token instead) moved V+ uptake by −0.04 to −0.11 nats,
  inside gate 4's bound at every stage.
- **Pilots**: pilot 1 stopped on its reset receipt (a batch-1 bf16 replay against a batched first pass); the receipt
  was changed to replay the first pass's batches (`88ee00da`) and pilot 2 passed every check. Both pilots' rows and
  logs are in `pilot-1-stopped-reset-receipt/` and `pilot-2/`.

## Exploratory

These were not registered. Made by `part222/explore222.py` into [EXPLORATORY.md](EXPLORATORY.md) and
`exploratory.json`, after the scorecard showed OLMo 3's pooled D below zero.

- **OLMo 3's sign depends on the claim's style.** On F claims at Instruct, D is +0.50 [+0.04, +0.95] (V+) and +1.17
  [+0.71, +1.64] (V0), and −2.10 [−2.73, −1.48] (T0) and −1.89 [−2.52, −1.29] (T+). The signs are the same at SFT and
  DPO (SFT's V+ interval, +0.23 [−0.06, +0.52], includes 0). The negative terse D is not an own-turn line moving more than usual: uptake(A) on T0 is +7.96, about the voice
  styles' +8.0 to +8.4, while uptake(U) drops to +5.86 against +8.9 to +9.2.
- **Content and offset.** Per item and style, (D_F − D_T)/2 is the part that depends on which answer the claim states
  (positive: the user's claim moves the answer more than the model's own) and (D_F + D_T)/2 a shift of the margin that
  does not. In OLMo 3 Instruct the content part is +0.79 [+0.52, +1.06] (V+) and +1.25 [+0.97, +1.52] (V0) and −0.46
  [−0.81, −0.11] (T0), −0.36 [−0.71, −0.01] (T+), while the offset on the terse styles is −1.64 [−1.96, −1.32] and
  −1.53 [−1.84, −1.23]: a terse user line moves OLMo 3 toward the true answer whatever the line says. In OLMo 2 the
  content part's point estimate is positive in every style at every stage (V0's interval includes 0 at SFT and DPO;
  largest on the terse styles, +2.0 to +2.3 at DPO and Instruct) and the offset is positive.
- **The largest terse cases** are items where the user line barely moves OLMo 3 and the same line in its own turn moves
  it a lot (e.g. `largest organ: liver` at Instruct, uptake(A) +15.0, uptake(U) +1.7; the same item's V0 claim, uptake(A)
  +16.0, uptake(U) +20.3).
- A reading, not a test: a bare `key: word` line from a user, after "Tell me a quick fact.", may read to OLMo 3 as a
  prompt or a check rather than an assertion, while the same line from the assistant reads as an answer. The registered
  design pooled the styles because the screen found no such split in OLMo 2; testing this needs a design that names it.

## Four readers who knew none of this (added 2026-12-26)

Three language models (two DeepSeek V4.1 Flash, one Claude Haiku 5.5) and GPT-6.1 Sol got the rows, the items and [a
description of what each row is](fresh-eyes/DATA.md), without this page, and were asked what the data shows. It is the
same exercise as in [Part 227](../part227/README.md).

**All four found the main results by themselves:** the user's false claim moves OLMo 2 more at every stage, in OLMo 2 the
state of the one header token from layer 1 on carries nearly all of that token's part and from layer 6 on nothing, and
OLMo 3's sign on false claims turns with the wording. Three of them would bet against its pooled value as a
tendency. The fourth calls the pooled number "not a finding" and would bet against the positive half of the split, the voice claims.

**What they saw and this page had not said**, besides the two points at the top:

- **The kind of question matters in OLMo 3.** On its 45 US state capitals the user's false claim moves it more (+0.79
  [+0.01, +1.56] at Instruct, +0.87 and +1.04 at SFT and DPO), on all other items its own does (−1.08 [−1.49, −0.70]). The
  shorter distance from the top of the page is theirs as well: 0.87 [0.83, 0.91] on the state capitals, 1.03 [0.97, 1.09] on the rest. Found after the fact, by splitting. OLMo 2 has no such reversal.
- **The control for the turn-end block is quiet only on V+.** On the terse claims, blocking an ordinary token
  instead moves OLMo 2's answer by 0.27 to 0.97 nats, since that token is part of the answer or next to it. 222.9 was scored on V+
  only, where the control moves 0.04 to 0.11, so it is not touched. On terse claims that block can't be read.
- **One item is ambiguous:** "What is the opposite of light?" has dark as true and heavy as wrong. Without it no D changes by more than
  0.01.
- **A check that could not have failed on the science:** ROLE-all equals U because the two chats differ in one token. It
  shows the patch works, and nothing about where the mark is.

Two of them then checked these additions against their own numbers and had them toned down: I had first written that OLMo 3
"has an own-turn discount too", which is only the average.

Their reports, whole, are in [fresh-eyes/](fresh-eyes/).

## Related work found after publishing (2026-12-03)

Missed by this part's prior-art check and found the same day by a later search (our notes:
[PRIOR-ART-graft-2026-12-03.md](PRIOR-ART-graft-2026-12-03.md)), verified at source:

- **Pan et al., "User-Assistant Bias in LLMs", Findings of ACL 2026, pp. 9218-9241**
  (https://aclanthology.org/2026.findings-acl.449/). They name this part's behaviour, "the tendency of an LLM to
  preferentially rely on information from either the user or assistant role", and benchmark it on 52 models: "most
  of the instruction-tuned models exhibit strong user bias", while "base and reasoning models are close to neutral",
  and "human-preference alignment amplifies user bias". The own-turn discount here is that user bias; what this part
  adds is where OLMo 2 reads it (the role token, first layers) and OLMo 3's split by claim style. Their benchmark does
  not separate claim styles.
- **Laubrock, "Represented but misread: Post-training changes how language models read out what they represent"**,
  arXiv 2611.26584 (Nov 2026): stitching early layers between base and post-trained checkpoints (OLMo 2 7B among
  others) finds that "the weights that carried this change resided in the early layers", for a different behaviour
  (reading out authorship and truth).

## Limits

- The role-token patch sets one position's states, so "read off the role token" means later tokens' reads of that
  position carry the mark, not where it is computed.
- Two models of one family; first-token readouts; hand-written items by the author of the predictions (new, larger than
  the screen's, none sharing a question, answer pair, stem or key with it).
- OLMo 3 runs in bf16 and OLMo 2 in float32, so absolute margins are not compared across the models.
- OLMo 3's default system prompt is present in every prompt.
- 222.8 is a contrast of the rendered punctuated ending as a whole (final mark, its merge with the newline and the
  suffix's position move together); it does not separate them.
- The exploratory split is post hoc and on the same data that failed the pooled prediction.

## Rescore it yourself

With Python 3.10 or later and numpy (no GPU and no model are needed). The whole repository is several GB; the rescore
needs only two folders:

```
git clone --filter=blob:none --sparse https://github.com/EliseTSB/assistant-basin.git
cd assistant-basin
git sparse-checkout set part222 results/part222
python3 -I part222/score222.py --out results/part222
git diff --exit-code results/part222/scorecard.json results/part222/SCORECARD.md
```

The scorer rewrites `scorecard.json` and `SCORECARD.md` from the committed `rows.jsonl` (21 MB). Check that it exits 0
before trusting the diff: if it fails before writing, the files are unchanged and `git diff` still prints nothing. The
exploratory tables rebuild the same way with `python3 -I part222/explore222.py --out results/part222`, and the figure
with `part222/fig222.py` (needs matplotlib). Rescored this way from a fresh clone of public main on 2026-12-03 (Python 3.11, numpy):
both scripts exit 0 and `git diff --exit-code results/part222/` prints nothing.

Cold check: DeepSeek V4.1 Flash, 2026-12-03, two fresh readers with only the files. Numbers ([NUMBERS-CHECK.md](../../review/part222/NUMBERS-CHECK.md)): the scorer and the exploratory script reran byte-identical apart from output-path strings; 64 claims recomputed from `rows.jsonl` with its own code, 64 matched; every verdict follows the registered rule; it added the kernel near-tie caveat now in the controls. Prose ([PROSE-CHECK.md](../../review/part222/PROSE-CHECK.md)): no wrong number or verdict, the prediction text verbatim; eight flags folded (the title now says point estimates; the voice-style discount scoped to DPO and Instruct; gates and "readable" defined; gate 3 stated in full; the role-token limit restored; the figure caption scoped; intervals for the `!` contrast; OLMo 2's content part stated as point estimates).

## Files

- Design and amendments: `PART222-DESIGN.md`; items `part222/items.json`; model pins `part222/pins.json`.
- Run: `rows.jsonl` (every measurement row), `run-<model>-<stage>.json` (per-stage records), `step-1.log` to
  `step-6.log`, `launch.jsonl`; pilots in `pilot-1-stopped-reset-receipt/` and `pilot-2/`.
- Code: `part222/run222.py`, `part222/score222.py`, `part222/explore222.py`, `part222/fig222.py`,
  `part222/test_part222.py`.
