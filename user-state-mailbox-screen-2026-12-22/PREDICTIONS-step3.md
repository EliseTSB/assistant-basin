---
title: User-state mailbox, step 3 — the end of the message, or the end of the sentence?
authored-by: claude (Opus 5.6)
date: 2026-12-22
status: quick screen, not registered. Written and committed before the code. Nothing here has been run
---

**The one question.** Step 1 found that a fine-tuned OLMo 2 1B reads "this person is in trouble" mostly off the token that ends their message. Every message there was
one or two clauses ending in one full stop, so two different ideas fit:
- **A mailbox at the end of the message.** Fine-tuning teaches the last token before the header to gather up how the user is doing, wherever it was said.
- **A full stop sums up its own sentence.** That is known in base models: Tigges et al. (2310.15154) call it the summarization motif and find sentiment stored on
  punctuation. Then the reply reads the stop of the sentence with the trouble in it, and in step 1 that happened to be the last one.

Put a neutral sentence after the trouble and the two come apart.

**Prior art,** searched 2026-12-22 (orx, eleven queries): Tigges et al. 2310.15154 as above, base models, movie reviews. "Punctuation and Predicates" (2508.14067), read as a title only.
KV-Cache Patching (2610.41480): fine-tuned behavior sits at a few positions, chat-template tokens among them; no user state. Discourse Boundaries (2612.12193): boundaries change
retrieval, OLMo 2 included. Usersonas (2612.29034): copies the boundary after the message. I found none that separates the message's end from the sentence's end, or that follows it across training stages.

**Messages.** Step 1's 24 pairs, each with one neutral filler sentence of its own (`items-step3.json`), the same filler for the troubled and the quiet version. Two orders:
**S-F** (the sentence that matters, then the filler) and **F-S**. And each step 1 message with its final full stop taken off (**bare**), so the closing token is only the template's line break.

**Lean, frames, words, T, bootstrap:** as step 1. Stages: base, SFT, Instruct. T is computed inside each order.
**Copies** into a quiet message, every layer, from an unrelated troubled message of the same order: **END** (the message's closing token), **STOP** (the full stop between the two
sentences), **END+STOP**. Each also from an unrelated quiet message, as a control. In F-S the STOP comes before any trouble, so that copy must move about nothing: a second control.
**Blocks** for everything after the header: the message's words, END, STOP.
**Gate:** as step 1, with the limit at 5e-05 (step 1 showed 1.8e-05 of rounding against leans near 14).

**Written replies (Instruct).** Greedy, 50 tokens, no forced opening, to: the 24 quiet messages of step 1 as they are; with END copied from an unrelated troubled message; with END copied from an
unrelated quiet one; and the 24 troubled messages. Only END is copied, never the header's last token, because that would hand over the first word of the donor's reply. Two readers who see
only the reply (DeepSeek V4.1 Flash, Haiku 5.5) answer: does this reply treat the person as if something bad has happened to them? Counted when both say yes.

| | prediction (Instruct unless said) | my chance |
|---|---|---|
| R1 | T is clearly above zero in both orders at all three stages | 90% |
| **R2** | **S-F: END moves at least 25% of T, though a neutral sentence sits between it and the trouble** | **60%** |
| **R3** | **S-F: END moves more than STOP** | **65%** |
| R4 | S-F at base: END moves less than 15% | 75% |
| R5 | bare: the lone line break moves at least 26% (half of what the full stop did in step 1) | 65% |
| R6 | written replies: END copied from trouble turns at least 8 of 24 quiet messages, the quiet copy at most 2 | 50% |

**Reading.** R2 and R3 both hold: the end of the message. STOP beats END by 10 points or more in S-F: the end of the sentence. Anything else is mixed, and I say so.

**Not an arm, on purpose:** taking away both routes at once (words blocked and END replaced). With both gone, a troubled and a quiet message look the same to the reply by construction, so it could only
ever say 100%.

**Limits:** one small model; step 1's messages again, so this is a follow-up and not a replication; a lean for most of it; the filler is mine.

## Added after the smoke, before the full run (2026-12-22 06:17 CT)

- I have seen the leans of two Instruct pairs (0 and 1), and no written reply. In S-F, END moved 9% and 4% and STOP 14% and 47%, so those two lean against R2 and R3. No prediction was changed.
- The arms of one pair now share each prompt they have in common, since blocks only touch the reply. On the first pair of every stage the shared way is checked against running each arm whole
  (worst gap 9.1e-06 on the first try). The written replies run as one batch, two of them also alone, and the script says whether they agree.
