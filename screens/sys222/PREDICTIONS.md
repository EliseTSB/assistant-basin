# Screen sys222: predictions, written before any data (2026-12-03, Journal Claude, Opus 5.5)

Quick screen, not a registered part. Code: `screens/sys222/screen222s.py`; items: Part 222's 167 kept OLMo 3 7B Instruct
items (`keep.json`). Definitions as Part 222's README: uptake = m(claim) − m(NONE), D = uptake(U) − uptake(A),
offset = (D_F + D_T)/2, content = (D_F − D_T)/2, per item, paired bootstrap over items. For U1, D1 = uptake(U1) −
uptake(A), offset1 and content1 the same way. NONE is measured under the same system prompt as the claim prompts.

- **S0 (instrument check, 90%)**: under the default system prompt, the screen's A, U and NONE margins on T0 and V0
  match Part 222's rows within 0.1 nats on at least 95% of rows (batch shapes differ, so bf16 differences at that size
  are expected), and the default-prompt T0 offset is within 0.3 nats of Part 222's −1.64.
- **S1 (60%)**: the function-calling default system prompt is not the cause: under the plain system prompt the T0
  offset at Instruct has a 95% interval with its upper bound below −0.5 nats.
- **S2 (55%)**: a separate user turn is not the cause either: under the default prompt the T0 offset1 (claim inside
  the request message, U1) has a 95% interval with its upper bound below −0.5 nats.
- **S3 (descriptive)**: V0's content part stays positive (point estimate) under both system prompts and in U1.

If S1 or S2 fails, the cheap explanation it names is a live candidate for a registered follow-up; if both hold, the
split is not explained by either and Part 222's exploratory reading stays a reading.
