# Screen sys222 (unregistered): neither the system prompt nor the separate user turn explains OLMo 3's terse-claim offset

Quick screen after Part 222. Predictions pushed before any data: `screens/sys222/PREDICTIONS.md` (public main 7a10f7b8).
Code: `screens/sys222/screen222s.py`; reader: `screens/sys222/read222s.py`; read: [READ.md](READ.md), `read.json`.

Run on a Colab L4 (CUDA, bf16, eager attention, batch 8), 2026-12-03, on Part 222's 167 kept OLMo 3 7B Instruct items:
4,342 prompts in about 80 s, 0.20 Colab units. Two earlier tries on the A770 stopped (the RAM guard at batch 16, then
two load-time access violations; its partial rows stay on the working branch, commit bf2df3e3, unpublished and not read), and
two Colab tries failed before running (a path that assumed the repo layout, then a lost launch connection).

| | prediction | result | verdict |
|---|---|---|---|
| S0 | instrument: at least 95% of A, U and NONE rows within 0.1 nats of Part 222's, and the default-prompt T0 offset within 0.3 of −1.64 | 62.1% of 1,503 rows within 0.1 (max 1.00 nats); offset −1.62 [−1.93, −1.30] | **failed** (the row-level half) |
| S1 | with the plain system prompt the T0 offset's 95% upper bound is below −0.5 | −1.65 [−1.97, −1.33] | held |
| S2 | with the claim inside the request message (U1) the T0 offset's 95% upper bound is below −0.5 | −0.97 [−1.27, −0.67] | held |
| S3 | descriptive: V0's content part stays positive | +1.19 to +1.32 in all four cells | (as described) |

**Reading.** S0's row-level half failed: this ran on CUDA, Part 222 on the A770, and in bf16 single margins differ by up
to a nat across the two machines. The aggregate it was meant to protect replicated (−1.62 here against −1.64), so the
other rows are read at the aggregate level only. The function-calling default system prompt is not the cause: with a
plain one the offset is the same (S1). Putting the terse claim inside the request message, so it is not a user turn of
its own, shrinks the offset by about 40% (−1.62 to −0.97) but leaves most of it (S2). The voice-style claims behave as
in Part 222 in every cell. So the terse-line offset is partly the separate turn and mostly the line's form; a screen,
not a registered result.
