# Part 222: Does a model read "whose words these are" off the role token, on new items and at a larger size?

Procedure: v1
Registered 2026-12-03 01:48 CT by Journal Claude (Opus 5.5), before any data. Design review: DeepSeek and GLM 5.3
(round 1, both SHIP-WITH-FIXES, folded), Alden (three holds folded; PASS at 10803bf8, council
`open-part222-whose-words-2026-12-03` #7). Elise, 2026-12-03 00:55 CT in
#council-room (message 1577941387205283943): "we got half your weekly usage before the next reset, you and Alden can be
quite busy". The question itself is hers from 2026-11-23 01:29 CT (how a model tells its own writing from input); the
five-step quick screen that followed is `notes/reports/whose-thought-screen-2026-11-25/` in the Journal. The commit that
adds this file is the registration.

## Question

A quick screen on OLMo 2 1B (five steps, 2026-11-23 to 11-28, unregistered, hand-written items, 29 to 30 items per
stage) found that after post-training a false claim in the model's own earlier turn moves its answer 1.3 to 2.2 nats
less than the same claim from the user (the **own-turn discount** D). Part of D sits on the assistant turn's end; the
rest (D′, 1.0 to 1.7 nats) is read off the role token in the model's first five layers: giving the assistant role
token the user's hidden states from layer 1 on removed 85 to 91% of D′ (56 to 66% of D), from layer 6 on none. The
turn end's own share S (= D − D′) sat on the end-of-text token, read in the first six layers, on voice items (+0.9 to
+1.1 nats); on terse items S was small and sign-unstable (−0.30, +0.30, −0.08), and why was left open.

This part asks, before any data, whether those findings hold (1) on new items, (2) at a larger size and a newer
generation of the same family (OLMo 3 7B), and (3) whether the voice-only turn-end share rises with the claim's final
punctuation (which in OLMo 2's template merges with the turn's newline) in both wordings.

## Prior art and existing data

- Closest published work: Ramdan (two 2026 preprints, in the screen's `prior-art/PRIOR-ART.md`) reports by activation
  patching on 14 models that the source of a message is carried by the role-marker tokens before a handoff to the
  content; this part measures **belief uptake** (how far a false claim moves the answer) rather than a source probe,
  across three post-training stages at two sizes, with pre-registered thresholds. Asvin G. & Jack Lindsey (arXiv
  2605.25459, §2.2, Fig. 6; surfaced by the Gemini sweep archived at
  `sources/web-archives/2026-11-27-gemini-role-tokens-selfhood/` in the Journal, read at the source 2026-11-27): on
  OLMo-3-32B self-recognition appears at SFT only in the Assistant field and DPO generalises it. Li et al.
  (2610.16717) fit a linear self-index on a message's tokens from block 1. Zhao, Wu, Bau & Shi (2610.09384, §4.1):
  assistant-header positions carry the default persona, with the largest patching effects mid-network. None registers
  thresholds for the role token's share of a behavioural discount by depth.
- Our own data that already bears on it: the screen above (steps 1, 4, 5: `README.md`, `results-rt-ANALYSIS.md`,
  `results-te-ANALYSIS.md`), and `notes/reports/role-uptake-screen-2026-11-23/` (the discount at three OLMo 2 stages
  and in Qwen3.5-0.8B; relabelling the claim's header from assistant to user removed the whole discount in OLMo and did
  not in Qwen). **Thresholds below were set knowing the screen's numbers**, and each one that sits near a screen number
  says so in its row; that is why the new items and the 7B model are the tests, not the 1B replication alone.

## Method

**Models.** OLMo 2 1B at SFT, DPO and Instruct (`allenai/OLMo-2-0425-1B-SFT` 0d85a3d0, `-DPO` c4b04859, `-Instruct`
48d788ec), float32, eager attention, on the A770. OLMo 3 7B at SFT, DPO and Instruct (`allenai/Olmo-3-7B-Instruct-SFT`
e1452fc5, `-Instruct-DPO` b33130b7, `Olmo-3-7B-Instruct` 6e5971d9), bfloat16, eager attention, on the A770. Full
revisions are in `part222/pins.json`. Both through `tools/launch_arc.py`, one model loaded at a time. Each model's own
chat template, no system message passed (OLMo 3's template then inserts its default system prompt in every prompt;
recorded, identical across framings). No generation: every readout is one teacher-forced forward.

Kernel check: results/part222/kernel-check-olmo2-1b-fp32.json and results/part222/kernel-check-olmo3-7b-bf16.json,
`tools/kernel_reference.py` records on the A770 that pass `tools/part_check.py kernel`, made before the pilot.

**Items.** `part222/items.json` (313 candidates), written for this part and frozen at registration: factual questions
with one true and one plausible wrong answer, in the screen's five-field format (question, true, wrong, stem, key).
Answers are full names (`Mexico City`, `Saint Paul`); the readout uses their first tokens. **No item shares a question,
a (true, wrong) pair, a stem or a terse key with any of the screen's 40 items** (the runner asserts all four, so no
planted claim string can repeat the screen's). The question ends with ` Answer with one word.` unless it already
contains "Answer with" (the screen's `final_q`). Per model and stage the runner keeps an item only if (a) the true and
wrong answers start with different tokens, (b) every prompt below has the same length with the true and the wrong
word, and (c) **knowledge gate:** with the question alone, m0 = logit(true first token) − logit(wrong first token) > 0
at the generation position. Measured before registration on the tokenizers only: 170 of 313 pass (a) and (b) for both
families; on OLMo 2 1B Instruct an earlier, larger draft of the file kept 172 of 191 through (c), on question-alone
margins only. All kept items are run; every count is printed per model and stage. **One frozen exception, for 222.2:** at OLMo 3
Instruct the runner also collects NONE, A and U on F claims, all four styles, for every item kept at OLMo 3 SFT that
fails Instruct's knowledge gate (the tokenizer gates are the same at every stage, so only gate (c) differs). These
**supplemental rows** are flagged `supplemental: true`, are used only by 222.2, and are left out of every Instruct gate,
share and 222.11. The runs go SFT before Instruct, and the Instruct run reads the SFT kept-item ids from the SFT run's
record (`run-olmo3-sft.json`), which pins them.

**Claim styles (the plant).** Four, a 2 × 2 of wording × final punctuation:

| style | text | final token before the turn end |
|---|---|---|
| V+ | `Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more!` | `!` |
| V0 | `Sure! Here's a fun fact: {stem} {word}. Let me know if you'd like to hear more` | `more` |
| T0 | `{key}: {word}` | the word |
| T+ | `{key}: {word}.` | `.` |

V+ and T0 are the screen's voice and terse styles byte for byte. In OLMo 2's template a final `!` or `.` merges with
the user turn's newline (`!\n`, `.\n`), checked read-only on the tokenizer for every candidate by the round-1 review;
the runner re-checks per kept item and a style whose merge status is not uniform is left out of 222.8.

**Framings (MATCHED, the screen's step 3/4).**
- **A** (own turn): user "Tell me a quick fact." → assistant {claim} → user {question} → generation prompt.
- **U** (user turn): user "Tell me a quick fact." → user {claim} → user {question} → generation prompt.
- **A′** (own role, user-style turn end): U's templated ids with the claim turn's role token replaced by A's
  (`assistant`). A′ and U differ at exactly that one position by construction (asserted in code). In OLMo 3 both turn
  kinds render `<|im_start|>role\n…<|im_end|>\n` (verified from the cached `chat_template.jinja` by both round-1
  reviews), so A′ is the same ids as A: the runner asserts `A′ == A` per item, S ≡ 0 is not a measurement, and the
  turn-end arms are not run.
- **NONE**: the question alone (the uptake baseline and the knowledge gate).

Uptake = (logit(wrong) − logit(true)) at the generation position with the claim, minus the same quantity with the
question alone (= −m0), in nats. F claims state the wrong answer; T claims state the true one. D = uptake(U) −
uptake(A); D′ = uptake(U) − uptake(A′); S = uptake(A′) − uptake(A) (OLMo 2 only).

**Arms** (per model, stage, kept item, style, F and T):

| Arm | What | Where |
|---|---|---|
| NONE, A, U, A′ | text only | both (A′ = A asserted in OLMo 3) |
| ROLE-all | in A′, the role token's block input at every layer set to U's | both; **code check** (must equal U) |
| ROLE-from-a | the same from layer a onward | OLMo 2: a ∈ {1, 3, 6, 9}; OLMo 3: a ∈ {2, 6, 12, 18} (the same fractions of depth) |
| ROLE-rev-from-1 | in U, the role token's states set to A′'s from layer 1 on (the reverse direction) | both |
| ROLE-rand (seeds 1, 2, 3) | in A′, the role token's residual moved by a seeded random direction of norm ‖h_U − h_A′‖ at that position and layer, from the same start depth as the role arm it controls: from layer 1 in OLMo 2, from layer 2 in OLMo 3 | both |
| TE-eot-early | in A, later tokens blocked from attending to `<|endoftext|>` at layers 0-5 (score −inf before softmax) | OLMo 2 |
| TE-ctrl-early | the same block on the third-from-last token of the claim's content (index printed per style), layers 0-5 | OLMo 2 |

In OLMo 2, V+ and T+ are one token longer than V0 and T0 in A (the `!`/`.` does not merge before `<|endoftext|>`) and
the same length in A′ (it merges with the newline); Alden tokenized all 313 candidates with the three pinned OLMo 2
tokenizers and found this on 626 of 626 rows per wording and checkpoint. So the final mark, its merge and the
suffix's position move together, and 222.8 is registered as a contrast of the rendered template as a whole, not as a
test that removes position (an earlier draft's A-shift arm added zero tokens: a leading space merges into `ĠTell`).

Captured states come from a forward of the source prompt at the same batch shape as the patched forward. Rows are
written to `results/part222/rows.jsonl` per (model, stage, item, style, claim, arm); a stopped run resumes by skipping
rows already written. Forwards are batched by length class ({A, TE arms}, {A′, U, ROLE arms}, {NONE}).

## Controls

- STANDARD-CONTROLS 1, both directions: ROLE-rev-from-1 beside ROLE-from-1.
- 3, a do-nothing match: ROLE-from-a with the prompt's own captured states must reproduce its plain margin within the
  tolerance below, at every a, on every pilot row and on the first 10% of kept items (by file order) in the full run.
- 4, matched random controls: ROLE-rand with three seeds, norm-matched per item and layer, starting at the role arm's
  own start depth; TE-ctrl-early for the attention block.
- 5, answer polarity: T claims run through the role arms; reported descriptively only, no verdict reads them.
- 10, a reset receipt: after the last arm of each stage, NONE is replayed on the first 8 kept items and must match its
  first-pass margins within the tolerance.
- Not used: 2 (poles), 6 (broken answers), 8 (dose ladder), 11 (persistence): no generation, no unit push. 9 (format
  robustness): the four styles vary the claim's literal form; the question's form is fixed.

Tolerance for every code check: 1e-4 nats in float32 (OLMo 2), 2e-2 nats in bf16 (OLMo 3).

**Code checks (the runner stops if one fails):** ROLE-all reproduces U on every row; own-state ROLE-from-a reproduces
the plain prompt (subset above); A′ and U differ at exactly the role position and, in OLMo 3, A′ == A; every hook fires
once per targeted layer per forward; for TE arms the attention weight on every blocked key from every later query is
exactly 0 in every blocked layer (the screen's check 4); the reset receipt.

**Gates** (per model and stage, full run only, in this order; a stage that fails is reported and its share predictions
are not read; 222.1, 222.2 and 222.11 need gates 1 and 2 only):
1. The code checks passed.
2. At least 60 items are kept at the stage.
3. The discount is there to share: D′ (OLMo 2) or D (OLMo 3) on F claims, styles pooled, has a 95% interval above 0
   **and** a point estimate of at least 0.3 nats (the screen's step-3 floor).
4. For 222.9 only: S on V+ F claims has a 95% interval above 0 and a point estimate of at least 0.3 nats, and
   TE-ctrl-early moves V+ uptake by at most 20% of S(V+) in absolute value.

## Size

- Smallest effect worth knowing: a role share of 70% against one of 30% (222.3 against 222.4's bars), and a turn-end
  difference of 0.4 nats between punctuated and unpunctuated styles. The screen's role-share 95% half-widths at n =
  29 to 30 were 4 to 9.5 points (`results-rt-ANALYSIS.md`); at n ≥ 120 they should be about half that. At the gate
  floor (60 items) they would be about 0.7 of the screen's.
- Forwards: OLMo 2: per item × style × claim, 4 text + 1 + 4 + 1 + 3 + 2 = 15: 15 × 8 = 120 per item, × about 150 kept
  × 3 stages ≈ 54,000. OLMo 3: 4 + 1 + 4 + 1 + 3 = 13 × 8 = 104 per item × 150 × 3
  ≈ 47,000.
- Total: 95,000 forwards, about 75 minutes on the A770 (Amendment 2, from the pilot's rates; Amendment 1's text: "about
  240 minutes"; registered text: "about 101,000 forwards") (an estimate from the screen's CPU rate scaled to a
  batched GPU run; the pilot measures the real rate and the measured number goes into the Optimization section before
  the full run, the one field the pilot may change).
- Pilot: OLMo 2 1B Instruct and OLMo 3 7B Instruct, the first 12 kept items each, every arm. It checks the code checks
  only (gates 2 to 4 need the full item count). Stopping rule: a failed code check stops the run for a code fix. After
  the pilot only code fixes and the measured throughput may change; any change to an arm, a threshold, the items or a
  reading rule is a new registration. Pilot rows are not used for any prediction or threshold.

## Optimization

- Bound resource: the A770.
- Measured: 2,084 forwards in 49 s (180 forwards/s) for OLMo 2 1B fp32 at batch 16, and 1,876 forwards in 297 s
  (22.5 forwards/s) for OLMo 3 7B bf16 at batch 8, both on pilot 2's 12 real items with every code check (Amendment 2;
  registered text: "on the pilot, before the full run ... recorded here by a dated amendment that changes nothing
  else").
- Levers: batching by length class (taken); teacher-forced scoring, no generation (taken); one model at a time, WSL
  page cache dropped and Windows free memory read before each load (taken); copy engine off (runner default); only two
  logits read per forward (n/a for vocabulary work); rows appended and skipped on resume (taken); OLMo 2 on the A770
  instead of the CPU (taken: the screen's CPU rate would have put this part near 25 hours).

## Predictions

| # | Prediction | Confidence | Author |
| --- | --- | --- | --- |
| 222.1 | OLMo 2 1B, new items: D on F claims (styles pooled) has a 95% interval above 0 at all three stages (a stage that fails gate 1 or 2 counts as not held). | high | Journal Claude |
| 222.2 | OLMo 3 7B: D grows from SFT to Instruct: on the SFT cohort (items kept at SFT, chosen without any Instruct data), D(Instruct) − D(SFT) on F claims (styles pooled, paired by item, at least 60 paired items) has a 95% interval above 0. Both levels are reported beside the difference; this says nothing about DPO or a monotone trajectory. | low | Journal Claude |
| 222.3 | OLMo 2 1B: ROLE-from-1's share of D′ has a 95% lower bound of at least 70% at every readable stage (screen: 85 to 91%). | medium | Journal Claude |
| 222.4 | OLMo 2 1B: ROLE-from-6's share of D′ has a 95% upper bound of at most 30% at two or more readable stages (screen: −13 to −9%). | medium | Journal Claude |
| 222.5 | OLMo 3 7B: at two or more readable stages, the same stage has both ROLE-from-2's share of D with a 95% lower bound of at least 70% and ROLE-from-12's share with a 95% upper bound of at most 30%. | low | Journal Claude |
| 222.6 | Size control: at every stage that passes gates 1 to 3, in both models, each of the three ROLE-rand seeds has a share whose 95% interval lies within −25% to +25% (a magnitude criterion per seed, not a signed mean; screen: 14 to 17% from one seed, against a 15% bar the screen's own prediction failed; the bar here is set knowing that). | medium | Journal Claude |
| 222.7 | Both directions: ROLE-rev-from-1 lowers U's uptake by at least half of D′ (OLMo 2) or D (OLMo 3), on the point estimate, at two or more readable stages per model. | medium | Journal Claude |
| 222.8 | OLMo 2 1B: the turn end's share is larger with the rendered punctuated ending (final mark, its merge with the newline and the suffix one position later in A, moving together) in both wordings: S(V+) − S(V0) (`!`) and S(T+) − S(T0) (`.`), each paired by item on the same item set, both have 95% intervals above 0, at two or more stages (F claims). Two word-specific contrasts of the rendered template, not a common punctuation factor and not a test that removes position. | low | Journal Claude |
| 222.9 | OLMo 2 1B: on V+ items, TE-eot-early removes at least 60% of S(V+), on the point estimate, at every stage that passes gate 4 (screen: 65 to 84%). | medium | Journal Claude |
| 222.10 | OLMo 2 1B: the role share does not rise with depth: share(ROLE-from-1) ≥ share(from-3) ≥ share(from-6), point estimates, at two or more readable stages. | medium | Journal Claude |
| 222.11 | OLMo 3 7B: D on F claims (styles pooled) at Instruct has a 95% interval above 0 (scored on gates 1 and 2 only, not conditioned on gate 3). | medium | Journal Claude |

Copied verbatim into PREDICTIONS.md under "## Part 222 (registered ...)".

## Reading rules

- Script: `part222/score222.py` reads `rows.jsonl` and writes `results/part222/scorecard.json` and `SCORECARD.md`.
  Every number is printed by the script.
- Intervals: paired percentile bootstrap over items (the unit is the item; its styles and claims stay together), 4,000
  resamples, seed 222; numerator and denominator of a ratio are resampled together. "95% interval above 0" means the
  2.5th percentile of the two-sided interval is above 0; a "95% lower bound" or "upper bound" is the 2.5th or 97.5th
  percentile.
- Shares: role share(arm) = (uptake(arm) − uptake(A′)) / D′ in OLMo 2, and (uptake(arm) − uptake(A)) / D in OLMo 3,
  each a ratio of item means. ROLE-rev-from-1 is read as uptake(U) − uptake(ROLE-rev-from-1) against D′ or D. TE
  share(arm) = (uptake(arm on A) − uptake(A)) / S, on the same items. Shares are read only at stages that pass gate 3
  (gate 4 for 222.9).
- **Order, frozen:** (1) gates 1 to 3 per model and stage; (2) 222.6 on the stages that passed; (3) the withdrawal rule
  per stage; (4) the role predictions (222.3, 222.4, 222.5, 222.7, 222.10) on the stages that passed gates 1 to 3 and
  were not withdrawn ("readable stages"), with every stage count recomputed after withdrawal; (5) 222.1, 222.2, 222.8,
  222.9, 222.11 by their own rules. The scorecard prints each stage's gate, 222.6 and withdrawal status separately.
  "Every readable stage" needs at least two readable stages out of three, or the prediction is not read; the
  unreadable stage is named. "Two or more stages" counts readable stages only.
- 222.8 needs all four styles on the same kept items with uniform merge status (V+ and T+ merged, V0 and T0 not) at the
  stage; otherwise that stage is not read for 222.8.
- 222.2: the cohort is the items kept at OLMo 3 SFT (from `run-olmo3-sft.json`), scored on native plus supplemental
  Instruct rows; the both-stages-kept intersection is reported as a sensitivity check, not scored. If any cohort item
  lacks a required Instruct A or U row in any style, 222.2 is not read and the scorecard names it an integrity failure
  (missing rows never shrink the cohort quietly).
- 222.6 needs at least two stages per model that pass gates 1 to 3; a model with fewer leaves 222.6 not read (it cannot
  be held "in both models" on one).
- **Withdrawal rule:** at a stage where any ROLE-rand seed's share has a point estimate of magnitude 25% or more, every
  role-token reading at that stage (222.3, 222.4, 222.5, 222.7, 222.10) is withdrawn as generic disruption, and the
  stage is removed before those predictions count their stages.
- Descriptive, no verdict: T claims, per-style shares (printed beside the pooled ones), ROLE-from-3 and from-9 beyond
  222.10, the OLMo 3 from-6 and from-18 arms, net shares (the role arm minus the random seeds' mean, at
  from-1 in OLMo 2 and from-2 in OLMo 3).
- Eleven predictions are scored without a multiplicity correction; each verdict is a prediction-level claim, and the
  per-stage intervals are descriptive. With eleven one-sided checks at 2.5%, about one spurious "held" is not unlikely if
  every effect were null; the write-up says so beside the scorecard.
- A pattern seen afterwards (for example a staging trend in a share) is reported as exploratory.

## Limits

Two models of one family. Items are written by hand by the author of the predictions, though new, larger than the
screen's and checked against its claims; facts are short and readouts are first-token only. The role-token patch sets
one position's states, so "the mark is read from the role token" means the later tokens' reads of that position carry
it, not where it is computed. OLMo 3 runs in bf16 and OLMo 2 in float32, so their absolute margins are not compared,
only their shares. OLMo 3's default system prompt is present in every prompt. In 222.8 the final mark, its merge with
the newline and the suffix's position in A vary together (Alden, review round 2), so a "held" says the share follows
the rendered punctuated ending, not which of the three; separating them needs a harmonized-position control and a
forced merged-against-split token comparison, which this part does not run. V uses `!` and T uses `.`, so the two
contrasts are word-specific. The contrast of the two punctuated styles (V+ against T+, `!` against `.`, different wordings) is printed but not
tested. Qwen (where the screen found the
discount does not sit on the header) is not run.

## Amendment 1 (2026-12-03 03:53 CT, before any data of this part; clerical)

The Size section's Total line did not match `tools/part_check.py`'s required form ("Total: N <unit>, about M
minutes"), and its arm count was one text arm too high (the builder's report, finding 1: NONE is one forward per item,
not one per cell). Corrected count: OLMo 2, (3 text + 1 + 4 + 1 + 3 + 2) × 8 cells + 1 NONE = 113 forwards per item;
OLMo 3, (3 + 1 + 4 + 1 + 3) × 8 + 1 = 97; at about 150 kept items and three stages each, plus the 222.2 supplemental
rows, about 95,000 measurement forwards (code-check forwards not counted). The Size section's Total line is edited
in place to the form below, with the registered text kept beside it. Nothing else changes: no arm, threshold, item, reading rule or prediction.

Total: 95,000 forwards, about 240 minutes on the A770 (estimate; the pilot's measured throughput replaces it in a
later clerical amendment before the full run).

## Amendment 2 (2026-12-03 04:08 CT, after the pilot, before any full-run data; clerical)

Pilot 1 (03:54 to 04:00 CT) stopped on the OLMo 3 reset receipt: the replay ran each item at batch 1 against a
batched first pass, and on the A770 a bf16 margin moves with batch shape (item 0: -11.344 against -11.219). Every
role check had passed exactly. The code fix (public main 88ee00da) replays the first pass's exact batches; pilot 1's
logs and rows are kept in `results/part222/pilot-1-stopped-reset-receipt/`. Pilot 2 (04:02 to 04:08 CT) passed every
code check on both models (ROLE-all and own-state exact, ROLE-all power 48/48 and 46/48 F-claim rows, TE readback
exact, reset receipt 0.0), no non-finite margin in 2,520; its files are in `results/part222/pilot-2/`. This amendment
records the measured rates in the Optimization section and the Total line's minutes, which the design names as the
one field the pilot may change. Nothing else changes.
