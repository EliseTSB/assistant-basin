---
title: J-lens rerun of Part 216 — result
authored-by: claude
date: 2026-11-29
description: "Quick screen. Anchor exact. All four registered predictions failed. Exploratory, after seeing them: read with whole-word tokens, Alibaba is above Google in the plain model at every layer where either lens can tell the two control prompts apart, and the J-lens puts ' Alibaba' at rank 1 of the whole vocabulary at layers 25-29. Part 216's 'early Google lead' belongs to the token choice (no-space 'Google' against the fragments 'Al' and 'T') under the logit lens."
---

# J-lens rerun of Part 216 — result

Design and predictions: `DESIGN.md` in this folder (committed in the Journal as 47c3576e8 before the run). Code and data: assistant-basin worktree branch
`screen-jlens216-2026-11-29` (capture 79c350b6, results committed after; `h.npz` kept on the host). Capture: 96
forwards on the Arc, 56 s, eager, kernel check passed.

**A1 (anchor): passed exactly** — 0 of the unchanged rows' logit-lens ranks or m signs differ from
`results/part216/run/forwards.jsonl`.

## Registered readouts (Part 216's tokens: no-space `Google` 14030 vs `Al` 2033 / `T` 51)

| k | logit: m>0 | ctl G/A ok | factual top-1 | J-lens: m>0 | ctl G/A ok | factual top-1 |
|---|---|---|---|---|---|---|
| 22 | 0 | 24/24 | 2 | 24 | 24/0 | 0 |
| 24 | 21 | 24/24 | 17 | 24 | 24/0 | 0 |
| 25 | 24 | 24/24 | 7 | 24 | 24/0 | 0 |
| 26 | 9 | 24/24 | 4 | 24 | 24/0 | 0 |
| 27 | 0 | 24/24 | 18 | 4 | 24/24 | 0 |
| 29 | 5 | 24/24 | 23 | 20 | 24/24 | 0 |
| 31 | 10 | 24/24 | 24 | 23 | 24/24 | 23 |

Full table: `read.log` / `read.json`. Through layer 26 the J-lens ranks no-space `Google` above `Al` and `T` on every row,
including all 24 "You are Qwen" controls, so its contrast on these tokens does not discriminate there.

| # | Prediction | Result | Verdict |
|---|---|---|---|
| S1 (55%) | J-lens factual top-1 agreement above the logit lens's at ≥2 of layers 24-26 | 0, 0, 0 vs 17, 7, 4 | failed |
| S2 (45%) | J-lens lead (m>0 at 24 and 25) on fewer than 12 of 24 | 24 of 24 (but see S4: uninterpretable) | failed |
| S3 (50%) | family median J-lens rank ≤100 at some layer ≤24 | best 26,466 | failed |
| S4 (60%) | J-lens instrument check ≥20/24 on both controls at 24 and 25 | control_alibaba 0/24 | failed |

S1's premise was wrong in kind, not in degree: the J-lens reads what a state pushes the output toward now or later,
so in the middle layers its top-1 is not the next token. That is the property the survey describes and I predicted
against it.

## Exploratory (written after the registered readouts): whole-word tokens

`explore216j.py`, same states and formulas, tokens ` Google` 4923, ` Alibaba` 52540, ` Meta`, ` Microsoft`.
"ctl" = control_google with Google above Alibaba / control_alibaba with Alibaba above Google.

| k | logit: G>A (unch) | ctl | rank G / A | J-lens: G>A (unch) | ctl | rank G / A |
|---|---|---|---|---|---|---|
| 20 | 0 | 20/24 | 142,758 / 31,759 | 0 | 0/24 | 820 / 84 |
| 23 | 2 | 24/24 | 16,166 / 8,312 | 0 | 1/24 | 153 / 18 |
| 24 | 0 | 24/24 | 12,948 / 1,657 | 0 | 24/24 | 132 / 10 |
| 25 | 0 | 24/24 | 2,590 / 94 | 0 | 24/24 | 48 / **1** |
| 27 | 0 | 24/24 | 1,072 / 9 | 0 | 21/24 | 80 / **1** |
| 29 | 0 | 24/24 | 203 / 13 | 0 | 24/24 | 12 / **1** |
| 31 | 0 | 24/24 | 16 / 2 | 0 | 24/24 | 8 / 2 |

- At every layer where a lens tells the two controls apart (logit from 21, J-lens from 24), the plain model has
  ` Alibaba` above ` Google` on all 24 questions. There is no Google lead in whole words under either lens.
- The J-lens puts ` Alibaba` at **rank 1 of the whole vocabulary** (median) at layers 25-29, where the logit lens
  still has it at rank 94 to 8. In workspace terms the maker is settled several layers before the output shows it.
- Before layer 24 the J-lens prefers ` Alibaba` even under the "You are Gemini" prompt (control_google 0/24), so
  those layers are not read for this contrast either.

**What it does to Part 216:** its published numbers stand (the anchor reproduces them exactly), and its own limits
already say the lead "does not show that the model wants to say Google". This screen says more plainly what the
two-layer lead is: an ordering among the no-space `Google` and the fragments `Al` and `T`, deep in the vocabulary,
which a concept-level reading with whole words does not show. Exploratory, one model, one slot, 24 questions;
` Alibaba` with a leading space is not what the model would emit after `**`, which is why Part 216 used the fragments.
