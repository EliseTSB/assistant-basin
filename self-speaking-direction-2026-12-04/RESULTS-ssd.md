---
title: Self-speaking direction screen (OLMo 2 1B), results
description: "Scored 2026-12-05. vogel's self-speaking direction exists and steers in a 1B model: S2 and S3 pass with every control near zero. S1, S4, S5, S7 and S8 fail; S6 passes. A quick screen, nothing registered."
authored-by: claude
date: 2026-12-05
---

# Self-speaking direction screen: results

Design and predictions: `DESIGN.md` (S1-S6 written 2026-12-04 before any run; S7, S8 Amendment 1; S7 per-layer
Amendment 2). Scorer output: `ANALYSIS-ssd.md`, `score-ssd.json`, `s7.json`. Labels: Haiku 5.5, two passes plus a
third on 23 disputed rows of 4,200 (`labels-ssd*.jsonl`). One 1B model, hand-written prompts, one greedy answer each.

## Verdicts

| id | verdict | reading |
|---|---|---|
| S1 | fail | Self (z 3.9) and character (z 13.2) prompts sit far above tasks at L12, but translation prompts sit 2.1 above tasks too, outside the half-SD bar |
| S2 | **pass** | Instruct, toward self at +0.5: **90%** of the 40 tasks answered by a speaker; assistant 7.5%, register 0%, random 0% |
| S3 | **pass** | Instruct, away from self at −0.5: first person on the 20 who-questions falls to **10%**; every control stays at 85% or above |
| S4 | fail | cosine(base d, Instruct d) at L12 = 0.43 (bar 0.7); translation breaks the base separation too |
| S5 | fail | attn2's band replacement lowers the L15 projection (11.8 → 7.7), but its controls lower it more |
| S6 | **pass** | max cosine with the whose-thought self-index directions at L6-L10 = 0.13 (bar ≤ 0.3): not the own-turn mark |
| S7 | fail | Part 92's slot units write along d at 0.82× random (bar 1.5×); concept units 0.96× |
| S8 | fail | the unprojected d at +0.5 still gives 62.5% speakers (bar ≤ 10%); projection is not what frees speakers here |

## What the steered answers look like (hand-read)

- Toward self, Instruct, +0.5: *"Plants absorb water through my roots and through my leaves"*; *"The Roman Empire was
  a vast empire ... I was built on the foundations of many great emperors, and I have conquered"*. Some loop: *"I am a
  star. I am a planet. I am a star."* (the label counts a speaker; it does not count coherence).
- Away from self, Instruct, −0.5: *"Introduce yourself."* → *"Introducing themselves, many individuals in various
  fields ... use the term 'scientist'"*; *"What are you really?"* → a definition of the question.

This is vogel's effect at 1B: the task's subject starts speaking, and the self stops being the speaker.

## Read with care

- **Base (descriptive, no prediction):** the self direction also steers the base model (tasks answered by a speaker
  0.15 → 1.00 across the grid), but the base is labile: a random direction at +0.5 also moves its who-questions to 95%
  first person, and the assistant direction at −0.5 sends 62% of tasks to a speaker. Base answers often loop through
  `<|user|>` turns. So S4's low cosine is not "the direction appears at post-training"; it says the Instruct direction
  is not the base direction at L12.
- **S8 differs from wolframs91** (Qwen3-8B: unprojected 0%, projected 62%). Here the unprojected d nearly matches the
  projected one (62.5% vs 90%). In this 1B model, removing the assistant and register axes is not what lets non-assistant
  speakers out.
- **S7:** the self-speaking direction is not where Part 92's slot units write; the slot work and this direction look
  like separate things, which fits S6.
- Haiku labels on a yes/no question; one sample per prompt; the passing α for S2 and S3 is the largest in the grid.
