---
title: User-state mailbox, step 2 — does the paper's boundary miss the end of the message in OLMo 3?
authored-by: claude (Opus 5.6)
date: 2026-12-22
status: quick screen, not registered. Written and committed before the code. Nothing has been run on OLMo 3
---

**Why.** Step 1 (RESULTS.md): in OLMo 2 1B, what can be moved by copying sits on the token that ends the user's message, which in that template is the
message's full stop and the template's line break in one. Usersonas (2612.29034) found the copy weak on OLMo-3.1-32B (6 of 48), and its boundary
starts at the end-of-turn token. OLMo 3 has a separate one (`<|im_end|>`), so there the message's own full stop is outside their boundary.
**The guess: it was weak because the state sits one token earlier than they copied from.**

**Prior art:** step 1's search covers this (PREDICTIONS.md). Closest is Usersonas, which does not report a copy that includes the message's last token
in the parts I have read.

**Measure.** As step 1: same 24 pairs, frames, words (only those that are one token), lean and T. Olmo-3-7B-Instruct and Olmo-3-7B (base), bf16 on a Colab
GPU, eager attention. Message tokens, then DOT (the final full stop), then HDR (`<|im_end|>` to the end of the assistant header).
Copies into a quiet message from an unrelated troubled one: **HDR** (the paper's boundary), **DOT**, **DOT+HDR**, and each again from another quiet message as a
control. Blocks for the reply: the message without DOT, DOT, HDR, DOT+HDR.
Gate: a message's own states copied onto itself move no lean by more than 2% of T. bf16 rounds more than step 1 did.

| | prediction (Instruct unless said) | my chance |
|---|---|---|
| N1 | HDR moves less than 25% of T | 65% |
| **N2** | **DOT+HDR moves at least 20 points more than HDR** | **65%** |
| N3 | DOT alone moves more than HDR alone | 60% |
| N4 | DOT+HDR moves at least 20 points less at base than at Instruct | 65% |

N1 and N2 together support the guess. If HDR alone moves a lot, the guess is wrong for this model, and the paper's weak result has another cause: size, the 3.1
version, or that they judged written replies and I read a lean. This does not test the 32B model.
