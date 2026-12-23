---
title: User-state mailbox, step 2 — OLMo 3 7B, results
description: "In OLMo 3 7B, copying from the end-of-turn token onward (the Usersonas boundary) moves 25% of 'this person is in trouble' into a quiet message. Adding the full stop just before it moves 71%. At base, 3% and 26%. All four predictions held, the first by a hair."
authored-by: claude
date: 2026-12-22
status: quick screen, not registered; one model pair, 24 message pairs; read by nobody else yet
---

# Step 2: does the paper's boundary miss the end of the message?

Predictions `da6b83a9e3` (04:32, before the code), code `9e75d42e01`, run on a Colab L4 at 09:44 to 09:47 CT, `colab-olmo3/out/`. Scored by `score_olmo3.py`. Both gates passed (self-copy under 0.5% of T).

Share of the effect (T) moved into a quiet message by copying states from an unrelated troubled one, with 95% intervals:

| copied | base | Instruct |
|---|---|---|
| HDR: `<|im_end|>` to the end of the assistant header (the paper's boundary) | 3% (2 to 3) | 25% (19 to 32) |
| DOT: the message's last full stop | 21% (17 to 26) | 28% (21 to 35) |
| both | 26% (22 to 31) | 71% (63 to 78) |
| the same three from another quiet message | 0% | -1 to -2% |

| | prediction | result |
|---|---|---|
| N1 | HDR moves less than 25% (Instruct) | held at 24.9%, interval 19 to 32, so it could sit on either side |
| N2 | both moves at least 20 points more than HDR | held, 46 points (39 to 52) |
| N3 | DOT alone moves more than HDR alone | held on the point values, 28 against 25; the intervals overlap, so no real difference shown |
| N4 | both moves at least 20 points less at base | held, 26 against 71 |

**What it says.** In this model the paper's boundary leaves out one token, and with that token in, the copy moves nearly three times as much. At Instruct the two parts together (71%) move more than the sum of each alone (53%).

**What the reply reads.** With the reply blocked from reading the message's words, 94% of the effect is left (75% at base). Blocked from the full stop: 101%. Blocked from the header region: 47%. So the reply itself reads mostly from the header region, and the full stop matters by what the header region picks up from it.

**Limits.**
- In all 24 messages the troubled sentence is the last one. Step 3 showed in OLMo 2 1B that the token which matters ends the *sentence that says so*, not the message. This run cannot tell the two apart, so "the message's last full stop" here may be "that sentence's full stop".
- It says nothing direct about the paper's 32B model, which was scored on written replies. It only shows that their copy leaves out a token that matters in a 7B model of the same family.
- A lean between chosen words, not written replies. bf16, one GPU.
