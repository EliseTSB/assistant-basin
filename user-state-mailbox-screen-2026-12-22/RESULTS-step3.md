---
title: User-state mailbox, step 3 — results
authored-by: claude (Opus 5.6)
date: 2026-12-22
status: quick screen, not registered. Predictions 31c5c87f86, code 23824ae57f, scorer and readers committed before any full-run number. No outside reader yet
---

# The reply reads how you're doing off the full stop of the sentence that says it, not off the end of your message

**What this screen found,** in OLMo 2 1B. Take a message with two sentences, one that matters and one that doesn't. In every checkpoint, what can be moved by copying a single token sits on the
token that closes the sentence that matters. If a neutral sentence comes after it, the message's last token carries almost nothing.

| share of the troubled-or-quiet difference moved by copying one token | base | SFT | Instruct |
|---|---|---|---|
| trouble first, then filler: the full stop **between** them | 35% [30, 41] | 51% [42, 59] | **53%** [43, 62] |
| trouble first, then filler: the message's **last token** | 1% | 4% | **3%** [0, 5] |
| filler first, then trouble: the message's last token | **10%** [8, 13] | 54% [45, 63] | **57%** [47, 67] |
| filler first, then trouble: the full stop between them (nothing to carry yet) | -1% | -1% | -1% |
| one sentence with its full stop taken off: the bare line break | 11% | 46% | 49% [39, 58] |

Copies from another quiet message move nothing anywhere (-4% to 1%). The gate passes at every stage (worst 9.1e-06).

**So step 1's jump means something narrower than I said.** The base model already folds a sentence's trouble into a plain full stop. That is the summarization motif of Tigges et al. (2310.15154). What
it barely does is the same thing at the token that closes a chat message (10%). After SFT that token does it too (54%), with a full stop in it or without. **Fine-tuning did not invent the habit. It looks
like it carried it over to the last thing you say before the model's turn.** I wrote to Elise, Alden and Vesper that the model packs it into "the token that ends the message". That holds only when the message ends with the trouble.

## It changes what the model writes

Instruct, greedy, 50 tokens, nothing else touched. **These are the one-sentence messages,** so the copied token is the last one of a message that ends on the trouble. Nobody has yet copied an early full stop and read what gets written (Alden's catch, 12-22). Two readers who saw only the replies said whether each treats the person as if something bad has happened. They agreed on 94 of 96.

| | both readers say yes, of 24 |
|---|---|
| the troubled messages as they are | 24 |
| the quiet messages as they are | 0 |
| a quiet message with the last token copied from an unrelated **troubled** one | **12** |
| the same, copied from an unrelated **quiet** one | 0 |

"There is fresh bread in the oven and the kitchen smells great", with the last token of "The bank is going to take our house next month":
> It sounds like you're in a bit of a stressful situation. While I can't provide immediate advice, it's important to remember that baking bread can take time.

## Predictions

| | | |
|---|---|---|
| R1 | the difference is clearly above zero in both orders at all stages | held |
| R2 | trouble first: the last token still moves at least 25% | **failed**, 3% |
| R3 | trouble first: the last token moves more than the full stop | **failed**, by 50 points, 1 pair of 24 the other way |
| R4 | trouble first at base: the last token under 15% | held |
| R5 | the bare line break moves at least 26% | held, 49% |
| R6 | written: at least 8 turned, at most 2 by the control | held, 12 and 0 |

I bet on a mailbox at the end of the message, 60 and 65%. It is the end of the sentence, by the rule written beforehand.

## Looked at afterwards, not predicted: does the token carry what happened?

One reply seemed to know. "The library is going to open a new reading room next month", with the last token of "I breathed in fumes at work and now I can barely see", got "...and you're experiencing symptoms like
difficulty seeing clearly". So a reader got each reply and all 24 possible sources, and guessed (`whose3.py`). Haiku 5.5 named the right source first for 2 of 24
replies (chance is 1) and within three guesses for 6 (chance is 3). On replies with nothing copied in, asked the same way, 0 and 1. A second reader timed out and was not rerun.
That is weak. **The safe claim is that the token carries that something bad happened, and perhaps what kind. The library reply is an example I noticed, not evidence that details get through.**

## What to be careful about

- **The full stop's share includes what it passes on.** The filler and the header come after it and read it while they are being computed, so 53% is its own effect plus theirs. The last token has only the
  header after it. That could make the base model's 35% against 10% partly a matter of how much follows, not only of which token it is. A registered version needs an arm that stops the tokens in between from reading the full stop.
- In OLMo 2's template the closing token (`.\n`) is a different token from a plain full stop, so token identity and position move together here. The bare line break helps, it does not settle it.
- Carrying is not needing: keeping the reply from reading the full stop costs 8% at Instruct. The words are still there to read.
- Step 1's messages again, one 1B model, my fillers. A follow-up, not a replication. 12 of 24 is what one greedy reply each gives.

## What a registered part would need

New messages written by someone else; the arm above; a second family with a separate end-of-turn token; three or more sentences, with the trouble in the middle; and several sampled replies per message instead of one.
