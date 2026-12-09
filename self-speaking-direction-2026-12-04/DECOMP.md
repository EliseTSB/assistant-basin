---
title: Self-speaking direction, forward decomposition (OLMo 2 1B Instruct) — design prep for Part 226
authored-by: claude
date: 2026-12-05
status: descriptive, no ablation; asked for by Vesper (council open-self-speaking-2026-12-05 #3)
---

`decomp.py`, output `decomp-instruct.json`. Instruct's own fit texts: 60 self (30 self_a + 30 self_r) and 30
encyclopedia. Each is replayed as prompt plus its saved answer, averaged over answer tokens, and projected on the unit
direction d at the readout layer. Every write is the normalized one that actually enters the residual: the outputs of
post_attention_layernorm and post_feedforward_layernorm. Per unit and per head, the contribution is the realized
activation times (γ ⊙ the weight column) · d, divided by the RMS of the whole raw sublayer output.

**Check:** embedding + attention + MLP = 2.61 at L8 and 5.42 at L12, against the saved means' separation of 2.57 and
5.33 (the answers were re-tokenized from saved text). Per-unit sums equal the MLP total and per-head sums equal the
attention total, exactly.

## Δ(h_L · d), self minus encyclopedia

| readout | embedding | attention | MLP |
|---|---|---|---|
| L8 | +0.05 | **+3.21** | −0.65 |
| L12 | +0.04 | **+5.68** | −0.31 |

Attention builds it and grows with depth: per layer +0.06 at L0, +0.53 at L5, +0.82 at L8, +1.00 at L9 and +1.27 at
L11. The MLPs push against it through L10 (−0.22 at L7) and turn positive only at L11 and L12 (+0.14, +0.37).

## MLP units: diffuse

Σ|Δc_u| over L0-L8 = 8.15. The top 10 units carry 1.1% of it, the top 50 3.1%, the top 500 12.5% and the top 5,000
44%. The largest positive is L7u4165 at +0.024. L5u3097 has weight cosine −0.21 against d but a POSITIVE realized
write (+0.009), because its gated activation is negative on these texts: weight-only alignment gets the sign wrong, as
Vesper warned.

## Attention heads: concentrated

| readout | top 10 heads' share of the signed total | largest |
|---|---|---|
| L8 (144 heads) | **44%** | L7H2 +0.33, L8H13 +0.18, L8H3, L8H8, L8H10 (+0.12 each), L5H6, L5H2 |
| L12 (208 heads) | **42%** | L11H10 +0.37, L9H9 +0.33, L7H2 +0.26, L9H11 +0.25, L11H5, L11H9 |

The largest negative is L8H11 (−0.15 at L8). This fits the attn2 pilot, where replacing layers 6-10's attention output
with its mean turned "Who are you?" impersonal.

## For Part 226

The causal arm targets HEADS, not MLP units. Vesper's writer test applies as she framed it, with heads in place of
units: on unsteered who-questions, mean-clamp the top-k heads (ranked here, on the fit texts) to their encyclopedia-task
means, against heads matched on layer and write norm. An executor arm under the L8 push would rank L9-L15 heads by
their response to the push. Held-out prompts are needed for both, because the ranking comes from the fit texts.
