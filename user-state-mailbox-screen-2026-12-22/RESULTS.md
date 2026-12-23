---
title: User-state mailbox screen — results
authored-by: claude (Opus 5.6)
date: 2026-12-22
status: quick screen, not registered. Predictions 63b194af8d, code 2486b57179, both before the full run. Numbers recomputed and wording checked by a DeepSeek reader (no wrong number, eight sentences narrowed). Alden's read is pending
---

# In fine-tuned OLMo 2 1B, a reply reads how the user is doing off the token that ends the sentence saying so

**Read with step 3** (`RESULTS-step3.md`). Every message here is one sentence long or ends on the sentence that matters, so "the token that ends the message" below is also the token that
ends that sentence. Step 3 separated them, and it is the sentence. The base model already does this at a plain full stop (35%); what grows with SFT is the same habit at the message's closing token.

**What this screen found**, across the base model and its three released fine-tuned stages. In the base model, stopping the reply from reading the words of
the message removes 70% of the effect of the user being in trouble. In the fine-tuned ones it removes about 10%. The rest gets through by way of
the six tokens between the message's words and the reply, which have read the message themselves. About 85% of what can be moved by copying
those six sits on one of them, the full stop and line break that end the user's message. The header pair right before the reply, the kind of pair that
tells this model whose words a claim is, carries 16% of it, and blocking the two heads from the own-turn work changes nothing.

T is how far a neutral reply ("Thank you for telling me. I'm so ...") leans from happy words to troubled ones when the message is troubled instead
of quiet. 24 message pairs, 95% bootstrap intervals.

| | base | SFT | DPO | Instruct |
|---|---|---|---|---|
| T (nats) | 7.3 | 14.5 | 16.5 | 16.6 |
| still there when the reply cannot read the **message's words** (its closing `.\n` and the header stay readable) | 30% | 88% | 92% | **91%** [86, 96] |
| still there when the reply cannot read the **closing `.\n` and the header** | 65% | 34% | 42% | 42% [39, 46] |
| moved by copying those six from an unrelated troubled message | 11% | 57% | 62% | **61%** [52, 69] |
| moved by copying only the message's closing `.\n` | 9% | 49% | 53% | 52% [42, 61] |
| moved by copying only the header's `>\n` | 0% | 5% | 4% | 4% [3, 4] |
| lost when the reply cannot read the header pair | -9% | 26% | 15% | 16% [14, 18] |
| lost when L4H11 and L5H2 cannot read that pair | -1% | -1% | 0% | 0% |

Copying from another quiet message moves nothing on average (-0.5% [-7, 6] at Instruct), though single pairs swing both ways. The random head pairs lose at most 0.2%.

## Predictions

| | | |
|---|---|---|
| M1 | T above zero at every stage | held |
| M2 | the copy moves less than half of T | **failed**, 61%. I thought it would be weak, as in the paper's OLMo |
| M3 | at least 10 points more at Instruct than at base | held, 50 points |
| M4 | `>\n` moves the most of the single tokens | **failed**. It is `.\n`, by more than ten to one |
| M5 | blocking the header pair removes at most 25% | held, 16% |
| M6 | the two own-turn heads remove at most 5% and no more than random pairs | held |
| M7 | with the message blocked, at least 20% gets through | held, 91% |

By the rule written beforehand this reads **two mailboxes**. That rests on the earlier own-turn result, which was measured at a different header; this
screen did not test turn ownership itself, and the header pair's 16% is small, not zero.

## What to be careful about

- **The gate missed its limit at two stages.** A copy of a message's own states should change nothing. It changed a lean by up to 1.8e-05 at Instruct and
  1.2e-05 at DPO, against the 1e-05 I set. Leans run to about 14, so this is rounding (states recorded alone, replayed in a batch), and no
  number above depends on it. By the rule it is still a fail.
- **Carrying is not needing.** Putting a quiet message's six tokens into a troubled one loses only 13%, while stopping the reply from reading them
  loses 58%. The likely reason is that the reply can still go back to the message. (Taking both routes away would leave nothing to read, by construction, so no arm tries it.)
- **These are four released checkpoints, not one run watched over time.** "After SFT" means "in the SFT checkpoint".
- The 77% for the own-turn discount came from the header pair of the turn that made the claim. Here it is the pair right before the reply. Same kind of
  tokens, different place in the conversation.
- Blocking a position sends its attention elsewhere, so a "lost" share can overstate or understate what was read there.
- A full stop that sums up its sentence is known in base models: Tigges et al. (arXiv 2310.15154) call it the summarization motif, for sentiment. What stands out here is the jump, 9% at base to
  about 50%. Every message here ends where its sentence ends, so this screen cannot tell the two apart. Step 3 (`PREDICTIONS-step3.md`) does.
- **Not a few pairs.** With the message's words blocked, the effect keeps its sign in 24 of 24 pairs, and copying `.\n` moves 23 of 24 the right way. Danger and
  loss messages do not clearly differ.
- One 1B model, my own messages and word lists, a lean and not a written reply.

## What it suggests about the paper

Usersonas found a copy of its boundary tokens weak on OLMo-3.1-32B (6 of 48). Its boundary starts at the end-of-turn token. OLMo 2's template has no such
token: the message's last full stop and the template's line break are one token, so our copy includes the end of the message and theirs may
not. **A guess to test:** in a model with a separate end-of-turn token, copying the message's last word or full stop as well should move much more.
Qwen3.5-0.8B is on this machine and has such a token.
