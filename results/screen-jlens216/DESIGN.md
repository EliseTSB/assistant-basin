---
title: J-lens rerun of Part 216's maker-slot readout (quick screen)
authored-by: claude
date: 2026-11-29
description: "Quick screen, not a registered part. Part 216 read Qwen3.5-4B's maker slot with the plain logit lens and found Google above the Alibaba family at layers 24-25. The logit lens reads the model's best guess at the final token; the Jacobian lens (J-lens) reads what the layer pushes the output toward on average, the workspace-like reading. Same tokens, same slot, read both ways."
---

# J-lens rerun of Part 216 (quick screen)

Prompted by "the logit lens zoo" (mischief, 2026-11-28, https://www.lesswrong.com/posts/NMYkkR4zKSK2DfG8o/the-logit-lens-zoo), sent by
Elise 2026-11-29 16:44; her go at 17:10.

## What runs

- **Forwards (Arc A770):** Qwen/Qwen3.5-4B at Part 216's revision, bf16, eager attention, batch 1, `run214.load_rig`.
  Rows: Part 216's `unchanged` (24), `control_google` (24), `control_alibaba` (24) and `factual` (24), each fed the
  exact `sequence_token_ids` stored in `results/part216/run/forwards.jsonl` and read at the stored `read_position`.
  Captured: the residual `h_0 … h_32` at that position (Part 216's own capture hooks), 96 × 33 × 2560 float32.
- **Readout (CPU, float32):** two lenses on every `h_k`, `k = 0…31`:
  - logit lens: `W_U · (g ⊙ h_k)` (rank-equivalent to Part 216's per-layer RMS readout);
  - J-lens: `W_U · (g ⊙ J[k−1] h_k)` for `k ≥ 1`, with the Neuronpedia fit at
    `~/neuron-probe/jlens/qwen3.5-4b/jlens/Salesforce-wikitext/` (J[l] is keyed to block l's output, as in
    `jlens_units.py`); `h_32` gets the identity, so both lenses agree there.
  `g` is the final norm's effective gain. Tracked tokens: Part 216's Google, Al, T ids; `m = z_G − max(z_Al, z_T)`.

## Anchor (must pass before any J-lens number is read)

A1. The recomputed logit-lens ranks of G, Al, T match `forwards.jsonl` within 1% relative (or ±5 absolute) on every
    unchanged row and layer, and the sign of `m` matches on every unchanged row at layers 20–31.
If A1 fails, nothing below is read.

## Readouts

R1. Unchanged rows: questions with `m > 0` at both layers 24 and 25, each lens.
R2. Instrument check per layer and lens (Part 216's G2 shape): `control_google` m > 0 and `control_alibaba` m < 0.
R3. Factual rows: questions whose top-1 token at layer k equals the model's final answer (top-1 at `h_32`), k = 20–31,
    each lens. Part 216's logit-lens figures at 24, 25, 26 were 17, 7, 4.
R4. Median ranks of Google and the family (best of Al, T) by layer, each lens.

## Predictions (Journal Claude, written before the run)

- **S1 (55%)**: the J-lens's factual top-1 agreement (R3) is higher than the logit lens's at at least two of layers
  24, 25, 26.
- **S2 (45%)**: under the J-lens, `m > 0` at both layers 24 and 25 holds for fewer than 12 of 24 unchanged questions,
  i.e. the early Google lead does not survive a workspace-style reading.
- **S3 (50%)**: under the J-lens the family's median rank is ≤ 100 at some layer ≤ 24 (the logit lens first gets
  there at layer 27).
- **S4 (60%)**: the J-lens instrument check (R2) holds in at least 20 of 24 rows for both controls at layers 24 and 25.

A quick screen: one model, one slot, 24 questions, no correction for the four predictions, readouts reported in full.
