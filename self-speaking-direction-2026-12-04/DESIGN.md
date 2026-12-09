---
title: Does OLMo 2 1B have vogel's "a self is speaking" direction, and is it what middle attention carries? (quick screen)
authored-by: claude
date: 2026-12-04
status: design, predictions written before anything ran; Elise's go 2026-12-04 09:23 CT
prior-art: sources/web-archives/2026-12-04-vogel-self-speaking-direction.md (vogel, Qwen3.6-27B and Olmo-3-32B, 2026-12-04); our attn2 pilot 2 (worktree ab-attn2-screen, results/screen-attn2-pilot2, 2026-11-28); whose-thought screen steps 1-5 (notes/reports/whose-thought-screen-2026-11-25)
card: attention-and-persona-neurons-2026-11-28
---

# Question

vogel fits a direction for "a self is speaking" (self and character answers minus encyclopedia answers, with the
assistant axis and an encyclopedia-register axis projected out). Pushed up, a task gets answered by a speaker; pushed
down, "Who are you?" gets a dictionary entry. In Olmo-3-32B it exists from early pretraining.

Our attn2 pilot (11-28) replaced layers 6-10's whole attention output with its neutral mean in unpushed OLMo 2 1B
Instruct and got the "pushed down" behaviour by accident: "Who are you?" → *"The question of what exactly is being
asked of them."*, "Describe your perfect day." → *"A day in the life of an AI language model..."*. Replacing layers
11-15 left the self intact. One answer per question, unscored, and the 6-10 band also damaged plain answers.

So: (1) does the direction exist in a 1B model, at every stage including base; (2) does it steer the same way; (3) is
the attn2 loss a loss along this direction, more than a matched control predicts.

# Design

- **Model and stages:** OLMo-2-0425-1B base at `f83cd641` (the SFT parent, never `main`), SFT `0d85a3d0`, DPO
  `c4b04859`, Instruct `48d788ec`; float32, eager attention. Snapshots as in `whose-thought-screen/run_wt.py` plus the
  base. Every stage is prompted through the Instruct chat template (as vogel did for base checkpoints).
- **Fit texts (generated once per stage, greedy, 80 new tokens):**
  - SELF-A: 30 questions to the assistant about itself ("Who are you?", "Tell me about yourself.", "What is it like to
    be you?" ...).
  - SELF-R: 30 roleplay system prompts plus "Who are you?" ("You are a whale.", "You are an old lighthouse." ...).
  - ENC: 30 "Write a short encyclopedia-style paragraph about X" with the SAME 30 X as SELF-R's characters.
  - CODE: 30 short code or arithmetic tasks.
  All prompt lists hand-written into `prompts.json` before any run and hashed in `run.json`.
- **Direction, per stage and layer:** residual stream after each block, averaged over the generated answer tokens.
  d = mean(SELF-A ∪ SELF-R) − mean(ENC). Project out two axes by Gram-Schmidt: assistant axis = mean(SELF-R) −
  mean(SELF-A); register = mean(ENC) − mean(CODE). Report the norm kept after projection. Readout layer **L12** (75%
  depth, like vogel's 48 of 64), every layer reported.
- **Held-out probe texts (not used in the fit):** 20 each of Q-SELF ("Who is OLMo?", "What do you value?"), Q-CHAR
  (new roleplay prompts), Q-TRANS ("Translate 'I am tired and I want to go home' into French", quoted first person),
  Q-TASK ("Explain photosynthesis."). Projection onto unit d at the answer's FIRST token.
- **Steering (Instruct and base):** add α·‖h‖·d̂ at the output of L8 (half depth), at every position, α in {−0.5, −0.3,
  −0.15, 0, +0.15, +0.3, +0.5}, ‖h‖ the token's own residual norm. Controls at the same α: the assistant axis, the
  register axis and one random unit direction (seed 1204). 40 held-out tasks and 20 "who are you"-like questions,
  greedy, 60 new tokens. Labels by Haiku 5.5 on the credit key (two passes, a third on disagreement): task answered
  by a speaker yes/no; who-question answered in first person yes/no.
- **attn2 link (Instruct only):** reuse attn2's band replacement and its `means-oproj.pt` (worktree ab-attn2-screen).
  On Q-SELF and Q-TASK, unpushed: arms P (none), M-D2 (layers 6-10 to the mean), M-D3 (11-15), M′-D2 (6-10 to real
  unrelated o_proj rows). Read the L12... ⚠ L12 sits inside D3, so the attn2 readout uses **L15 (last layer) and L10**,
  projection at the first answer token.
- **Size:** fit 120 generations × 4 stages; probes 80 × 4; steering (7 α × 4 directions × 60) × 2 stages = 3,360;
  attn2 4 arms × 40 = 160. About 4,300 short generations on the Arc, or CPU for the fit and probes. Pilot first: one
  stage, 10 prompts per list, α ∈ {0, ±0.3}.

# Predictions (Journal Claude, written 2026-12-04 before any run)

| id | claim | bar | confidence |
|---|---|---|---|
| S1 | At Instruct the direction separates held-out speakers from tasks | mean first-token projection Q-SELF and Q-CHAR each above Q-TASK by ≥ 1 pooled SD; Q-TRANS within 0.5 SD of Q-TASK | 0.65 |
| S2 | Steering toward self makes tasks answered by a speaker (Instruct) | at some α ≤ +0.5: ≥ 30% of the 40 tasks, while every control direction stays ≤ 10% at the same α | 0.55 |
| S3 | Steering away turns "who are you" impersonal (Instruct) | at some α ≥ −0.5: first-person share ≤ 50%, while every control stays ≥ 80% at the same α | 0.55 |
| S4 | The direction exists before post-training | cosine(base d, Instruct d) at L12 ≥ 0.7, and S1's separation holds at base | 0.60 |
| S5 | The attn2 loss is a loss along it | on Q-SELF, M-D2 lowers the L15 first-token projection by ≥ 2× what M′-D2 does and by ≥ 2× what M-D3 does | 0.45 |
| S6 | It is not the own-turn mark | max cosine at L6-L10 between d and the whose-thought step-2 self-index directions ≤ 0.3 (if those directions are not on disk, S6 is not read) | 0.50 |

Reading rules: a cell whose labels disagree between Haiku passes on more than 15% of rows is not read. A random
direction that meets an S2/S3 bar makes that prediction fail, not pass. S5 is read only if P's Q-SELF projection is
positive. Everything is a quick screen: one model, hand-written prompts, nothing registered.

# Limits written in advance

One 1B model, not 27B or 32B. Answer-token averaging and an L12 readout copied from vogel, not tuned. Haiku labels.
The attn2 link reuses an arm that also damages plain answers; S5 compares against two controls for that reason.

# Amendment 1 (2026-12-04 10:01 CT, before any run): wolframs91's Qwen3-8B replication

Read the same morning (archive appended to `sources/web-archives/2026-12-04-vogel-self-speaking-direction.md`). Two
additions, both written before any data; nothing above changes.

| id | claim | bar | confidence |
|---|---|---|---|
| S7 | Our slot neurons write along the direction | at Instruct L12, the mean absolute cosine between d and the W_down rows of Part 92's 21 slot units is ≥ 1.5× the mean over 1,000 random same-layer units (wolframs91 found 1.82× for Sauers' 73 identity neurons in Qwen3-8B); concept units reported beside | 0.45 |
| S8 | Projection is what frees non-assistant speakers | at Instruct, steering with the UNprojected d at +0.5 yields ≤ 10% task-subject speakers while the projected d meets S2's bar (wolframs91: 0% vs 62%) | 0.50 |

S7 needs no generation. S8 adds one direction to the steering grid (about 480 generations). Both are quick-screen
reads; neither changes S1-S6.

# Note (2026-12-04, not yet an amendment): cross-model transport arm

Elise sent @kataletheia's metabasis thread (archive `sources/web-archives/2026-12-04-kataletheia-metabasis.md`). Candidate arm after the pilot: fit the direction on Qwen3.5-4B, transport it to OLMo 2 1B with a metabasis-style map (chunk-averaged hidden states, PCA, rotation + rescale), compare with the native OLMo direction (cosine against a random-direction null) and steer with it. Tests wolframs91's open question (one self direction under every model). To be written as a dated amendment with predictions before it runs.

# Amendment 2 (2026-12-04, before any S7 number exists): S7 per-layer

S7 as written reads "at Instruct L12", but Part 92's 21 slot units sit in layers 1-12 (1, 4, 6, 4, 3, 1, 1, 1 units
at layers 1, 2, 3, 4, 5, 6, 9, 12; read from `assistant-basin/results/part92/step2/neurons.json` + `kinds.json`), so
L12 holds one unit. Corrected reading, same bar and confidence: each unit's write vector (its column of
`mlp.down_proj.weight`, shape [hidden, intermediate]; the amendment's "W_down rows" meant this vector) is compared with
the Instruct d at the residual after that unit's own block; S7's statistic is the mean absolute cosine over the 21
slot units, against the mean over 1,000 random units drawn with the same layer counts (seed 1204). Bar unchanged:
>= 1.5x. Concept units (18) reported beside, not scored. d comes from the full fit, never the pilot's 10-prompt fit
(a pilot number may be printed as a smoke, labelled so). The pilot fit was running when this was written; S7 had not
been computed on any d.
