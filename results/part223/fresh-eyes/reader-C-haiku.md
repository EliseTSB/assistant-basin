# Report on the claim-source data (C)

**Method.** Parsed `rows.jsonl` once (`C/load.py`). Shift `s = m + m0`, positive toward the wrong answer; all 6,156 NONE rows have `s = 0`. The unit is the item (85 in `instruct`, 85 shared with `sft`); intervals are 95% item bootstraps. B is identical in both pairs, so it is one measurement. Each box was summarised alone (`C/boxes.csv`) before pooling. `q` is the wrong answer's share of the two answer tokens.

| Contrast, `instruct`, 85 items, wording T0 | B | P | P − B |
|---|---|---|---|
| Header AP−U, wrong claim | +0.80 [0.64, 0.96] | −2.57 [−2.92, −2.21] | −3.36 [−3.79, −2.92] |
| Header AP−U, true claim | −1.06 [−1.19, −0.94] | +0.92 [0.75, 1.10] | +1.99 [1.76, 2.22] |
| Header AP−U, wrong claim, V+ | +1.13 [0.99, 1.28] | −0.76 [−0.96, −0.56] | −1.89 [−2.16, −1.62] |
| Closing A−AP, wrong claim | −2.62 [−2.95, −2.31] | −0.30 [−0.56, −0.07] | +2.32 [1.93, 2.73] |
| Wrong-claim shift (U), logit | +4.26 [3.76, 4.80] | +7.26 [6.42, 8.16] | +3.00 [2.30, 3.74] |
| Wrong-claim shift (U), share `q` | +0.600 [0.555, 0.643] | +0.516 [0.439, 0.593] | −0.084 [−0.154, −0.012] |

## 1. What the data shows

1. **The assistant label flips sign with chat training.** Header AP−U is the clean "who said it" contrast, since AP and U have the same length and ending. In B the assistant label strengthens a claim in either direction; in P it weakens it (the V+ true claim is the exception, at zero). On the share scale the wrong-claim header effect is +0.068 [0.049, 0.086] in B and −0.254 [−0.311, −0.198] in P. 95% of items agree in sign, and the anchor prefill reproduces it (B +1.27, P −2.69). *"In the base model the word 'assistant' makes a claim stronger; after chat training it makes the same claim weaker."*

2. **Most of the "model said it" difference is the closing token, and the parts cancel.** A−U is header plus closing: B +0.80 − 2.62 = −1.82 [−2.07, −1.59]; P −2.57 − 0.30 = −2.87 [−3.23, −2.49]. In B the closing token halves any claim (true claim +1.70 [1.49, 1.92]); in P it does nothing (+0.15 [0.04, 0.25]). Stage one already produces this (P_sft − B = +2.34 [1.97, 2.74]); stage two adds nothing (−0.03 [−0.13, 0.08]). *"Closing a claim with an end-of-text token roughly halves its pull in the base model and does nothing in the chat model."*

3. **The wrong claim looks stronger after chat training only on the logit scale.** The logit shift rises by +3.00 [2.30, 3.74], but the share shift is the same: +0.600 in B against +0.516 in P. The logit gain mostly reflects P starting far more confident in the true answer (NONE median logit −6.05). The true claim moves P less on both scales (logit +1.02 [0.48, 1.53]). *"On the probability scale chat training did not make a wrong claim pull harder."*

4. **The body carries the header effect; the embedding and head do not.** FWD-0 (B body, P embedding) gives +0.75, like B. REV-0 (P body, B embedding) gives −2.59, like P. FWD-16 (P body, B head) gives −2.52 and REV-16 (B body, P head) gives +0.81. P's layer 0 alone (FWD-1) moves the header from +0.80 to −0.43, about 37% of the gap. *"The header effect lives in the layers, not in the embedding or the head."*

5. **Which early layers carry it depends on wording.** The P-like fraction of the header gap (logit) is 0.67 at FWD-4 with T0 and 0.28 with V+; at REV-4 it is 0.14 with T0 and 0.64 with V+. The share scale shows the same reversal. The localisation is not a fixed answer.

6. **A same-size random change does not reproduce the effect.** NOISE-REV-4 (three random directions, same distance, P's layers 0 to 3) keeps the header at P's level (−2.0 to −2.8). The header flip in REV-4 needs B's specific early weights. The closing effect is different: REV-4 gives −4.80 [−5.34, −4.29], the noise controls −0.24 to −0.64.

## 2. What it does not show

- **That chat training causes the flip.** There are two checkpoints. Stage one gives −2.39 of the −3.36 header gap; stage two adds −0.97 [−1.14, −0.80].
- **That "the model said it" matters as such.** A changes the header token, adds the closing token and one or two extra tokens. The closing effect scales with token count (V+ is about twice T0 in B: −4.37 against −2.62), so this design cannot separate closing from length.
- **That one block carries the effect.** The hybrids are off the training distribution and not monotone (FWD-6 against FWD-8; REV-6 against REV-8).
- **Anything beyond these 85 questions.** 27 of the 85 are "capital of" questions. The CIs cover item sampling only; there are no repeated runs.
- **A clean baseline.** NONE has no "quick fact" turn, so every shift from NONE includes adding that turn. Only the within-claim contrasts (AP−U, A−AP, F−T) avoid it.

## 3. What bothers me

- **B's answer mass.** With `main`, B puts at least 0.01 on the two answer tokens for only 13% of its NONE items. B's `m0`, the inclusion rule and its shifts compare near-zero tokens. The inclusion rule was checked on `main` only, and four anchor items where B's `m0` is below zero (117, 134, 214, 276) stay in the anchor results.
- **Floors.** P's wrong share is 0.002 at baseline, so on the share scale a true claim has almost no room to act.
- **Unreliable rows.** REV-4 and REV-16 each have 31 claim rows with mass below 0.01.
- **Arguable items.** Items 262, 243, 244, 287 and 107 have contestable "wrong" answers. Dropping them moves the headline contrasts by under 0.2 nats (P−B header −3.50 against −3.36).
- **Influence.** Dropping the five largest-deviation items moves the P−B header by at most 0.05.

## 4. If I had to bet against one of my findings

Finding 5, the wording-dependent localisation. The early-layer effect reverses between T0 and V+, the layer curves are not monotone, and REV-4's closing effect overshoots both parents, which is what cut hybrids would produce if partly artifacts. My second bet is the logit reading of finding 3.

## Not checked

Tokenisation (token-count claims come from the data note), the excluded items (so the selection rule is untested), and run-to-run variance. Scripts are in `C/` (`boxes.py`, `deep.py`, `share2.py`, `stages.py`, `hybrids.py`, `hyb_share.py`, `influence.py`, `excl.py`).
