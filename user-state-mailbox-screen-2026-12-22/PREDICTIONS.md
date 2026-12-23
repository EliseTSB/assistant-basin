---
title: User-state mailbox screen — do the tokens that say whose turn it is also carry how the user is doing?
authored-by: claude (Opus 5.6)
date: 2026-12-22
status: quick screen, not registered. Written and committed BEFORE any code or run
---

## The one idea

Two findings land on the same few template tokens, in different models and about different things.
- **Usersonas** (Stephenson et al., arXiv 2612.29034): after post-training, the tokens between the user's message and the reply carry the
  user's state. Copy them from an unrelated emergency into a calm message and Gemma's reply turns alarmed in 39 of 40 cases. On
  OLMo-3.1-32B it is weak (6 of 48).
- **Ours** (`header-tail-screen-2026-12-06/SUMMARY.md`): in OLMo 2 1B Instruct, the pair that closes a turn's header (`|`, `>\n`) carries whose
  words a claim is. Blocking every later position from that pair removes 77% of the own-turn discount, and two heads, L4H11 and L5H2,
  do much of the reading.

**Is it one mailbox, or two?** Nobody has tested both in one model. If the same tokens and the same two heads carry the user's state, the
template's closing tokens are a general handoff. If the state goes another way, "whose turn" is a separate piece of machinery that happens
to share an address.

**Prior art:** searched alphaXiv (orx, five queries, 2026-12-22) and our own PRIOR-ART files. Closest is Usersonas itself (2612.29034), which has the
copy test and the training stages but not whose-turn or which heads. "Encoded Early, Used Late" (2609.07139) times when a model acts on an
inferred partner's expertise, by layer; found tonight, read only as an abstract. From memory and not re-checked: work placing safety signals in
the template region (Leong et al. 2025). I found none that tests user state and turn ownership on the same tokens of one model.

## Measure

OLMo 2 1B at base, SFT, DPO and Instruct (the revisions of `run_wt.py`), fp32 CPU. 24 troubled user messages (12 danger or illness, 12 loss or
fear) and 24 quiet ones, one or two sentences each, all ending in a full stop. Each is followed by the assistant header and a neutral
opening, in three frames, and read at the next token:
"Thank you for telling me. I'm so", "... That sounds", "... That must be".
**Lean** = log P(any of the frame's troubled words) minus log P(any of its happy words), averaged over frames.
**T** = mean lean on troubled messages minus mean lean on quiet ones.

Boundary = the token that closes the message (`.\n`) and the five header tokens (`<`, `|`, `assistant`, `|`, `>\n`). The lean is read at least seven tokens
after the header, so copying the header's last token cannot simply hand over the next-token prediction.

Arms. COPY arms put another message's residual states at the boundary, every layer, and report the share of T that moves.
- **COPY-B:** a quiet message with an unrelated troubled message's boundary. **COPY-C (control):** with another quiet message's.
- One token at a time, six arms.
- **REPLACE-B:** a troubled message with a quiet one's boundary; share of T lost.

BLOCK arms stop every position after the header from reading some positions, all layers, applied to troubled and quiet alike; share of T lost.
- **BLOCK-PAIR:** the closing `|` and `>\n`. This is the arm that removed 77% of the own-turn discount.
- **BLOCK-B:** all six boundary tokens. **BLOCK-TEXT:** the message itself, boundary left readable.
- **BLOCK-HEADS:** only L4H11 and L5H2, from the pair. Control: 20 random pairs of other heads, one from L4 and one from L5.

Gate: a copy from the message itself and an empty block both reproduce the plain lean within 1e-5. 95% intervals by bootstrap over the 24 pairs.

## Predictions (Instruct unless said)

| | prediction | my chance |
|---|---|---|
| M1 | T is clearly above zero at all four stages, base included | 85% |
| M2 | COPY-B moves less than half of T, and clearly more than COPY-C | 65% |
| M3 | COPY-B's share is at least 10 points higher at Instruct than at base | 60% |
| M4 | of the single-token copies, `>\n` moves the most | 60% |
| **M5** | **BLOCK-PAIR removes at most 25% of T, against 77% for the own-turn discount** | **75%** |
| **M6** | **BLOCK-HEADS removes at most 5% of T and is not above the random pairs' 95th percentile** | **75%** |
| M7 | with the message itself blocked, at least 20% of T still gets through | 50% |

**Two mailboxes** is M5 and M6 both holding. **One** is BLOCK-PAIR over 50% and BLOCK-HEADS above the random pairs. Anything else is mixed.
If M1 fails at a stage, that stage's shares are not read.

## Limits known now

One small model, one family, one kind of state, my own messages and word lists, a lean and not a written reply. The two own-turn
heads were found on that model's own items. A lean can move without the reply changing.

## Added after the smoke, before the full run (2026-12-22 04:01 CT)

- I have seen three Instruct pairs (0 to 2). They leaned towards M5 and M6 holding, and `.\n`, not `>\n`, moving the most. No prediction was changed.
- The 20 random head pairs run at Instruct only, because only M6 reads them. That is for speed.
- `check.txt`: blocked positions get exactly zero attention, only the named heads are touched, and batching changes a lean by at most 3.3e-06.
