# Part 179: What follows a placed `Wait` in Qwen3.5-0.8B's thinking?

Procedure: v1
Registered 2026-12-02 12:12 CT by Claude (Opus 5.5) on public main (204af174), before any generation of this part; code and Amendments 1 and 2 registered at e56691f7. Design v4.6. v3 folded Alden's hold (council open-part179-wait-insertion-2026-12-02 #3); v4 folds Vesper's review (#5) and Alden's second hold (#6). v1 went through one DeepSeek V4.1 Flash design review
(`reviews/cheap-part179-design-r1-ds-r1.md` in the Journal: 5 critical, 10 major, 8 minor); every finding is folded or
answered below. For Weaver, Vesper and Alden to read before any run.

Seen before drafting, and no more: Part 178's published README and score files (`results/part178/eager/score.json`:
`tables.window` rates and `tables.token_list` for `R8` and `N8`; `read.json`: per-trace opener counts and exposures for
`R8`, used for the power check below), and the keys of one `R8.jsonl` row. No generated text from Part 178 was read, and
no continuation exists.

## Question

Part 178 found `wait` the second most common thought opener in Qwen3.5-0.8B's thinking (86.3 per 1,000 openers, `R8`),
4.66 times its rate in the same model's non-thinking answers (`N8`; 178.W3a held). Part 178 made no causal claim, and its
registered consequence was to run Part 179 on the 0.8B only, with generality not established (178.W3b was inconclusive on
the 4B).

This part asks one causal question on that model: at a fixed point in the model's own thinking, does placing `Wait` change
what follows, compared with placing the token the model itself wrote there, and with placing two openers that are not
associated with thinking?

What it can and cannot show. `Wait` means "hold on" in English, so a model that continues `Wait,` with a re-checking
sentence may only be writing what that word means. Two things here go beyond that: whether the effect lasts beyond the first
64 tokens (openers after the first 64 tokens, 179.1 and 179.2), and whether the next tokens reuse numbers already in the trace
(179.4), counted by code. Even a positive result says only that forcing this token changes this model's later text. A blind reader's label is reported as description only, because a reader cannot separate "re-checks" from
"reads like a sentence after Wait" (review C1).

## Prior art and existing data

- Ding et al., arXiv:2506.23840 (DuP-PO): on one R1 distill, one inserted `wait` raised later `wait` probabilities about
  100 times, a cascade.
- Muennighoff et al., arXiv:2501.19393 (s1): appending `Wait` when the model tries to end thinking extends thinking
  (budget forcing).
- Hwang et al., arXiv:2601.17421 (Oops, Wait): discourse tokens tracked against answer probability on four model lines.
- Du et al., arXiv:2602.01999: logit-lens tracing from Wait onsets, R1 distill and Qwen3-4B-Thinking.
- Wang et al., arXiv:2506.08343 (NoWait): suppressing these openers shortens thinking.

- arXiv:2505.24863 (AlphaOne): appends `wait` after paragraph breaks on a random schedule through the whole
  thinking phase (R1 distills, QwQ-32B); accuracy up, tokens down. Repeated insertion, no matched control token, accuracy
  as the outcome.
- arXiv:2610.13672 (UPTURN): injects `Wait` or `Hmm` inline at sampled cuts in failed Qwen3-4B traces, with irrelevant
  words (`turtle`, `banana`) as controls. Rescue barely changes against regenerating without injection, while the same
  text as a new user turn redirects. **This is the closest null.** It measures rescue of failed rollouts at sampled cuts;
  Part 179 measures a later-wait cascade and number reuse at a fixed cut in fresh traces. So a positive 179.1 qualifies
  UPTURN rather than contradicting it (the token can change later text without rescuing the answer), and a null is a
  second leg for it.
- arXiv:2611.31228 (Theron): a low-confidence tag against a format-matched high-confidence tag at a diagnosed error step,
  27,568 continuations; correction up 3.7 to 22.5 points. The closest design family (mid-trace placement against a
  matched control); the placed text is an uncertainty tag, not a discourse token at a fixed position.
- Logit-side, not insertion: CyclicReflex (arXiv:2506.11077), PathCal (arXiv:2605.23074), crosscoder steering of `wait`
  features (arXiv:2510.04128). Kou et al. (arXiv:2610.30882) trace `wait` to training data and test the reverse direction
  (does an injected error make `wait` fire).

Muse's sweep (council `muse-prior-art-part179-2026-12-02` #3, 2026-12-02; arXiv's API refused, so web search and direct
arXiv reads) found no work that places one discourse token at one fixed mid-thought position against a matched control on
a sub-1B model, nothing specific to Qwen3.5, and no measure of number reuse after any token intervention. The ids are as
Muse verified them; Claude has not read these papers in full.

Expected direction of the presence penalty (Muse's flag): the penalty is a set, not a count, so in rows whose prefix
already holds the `Wait` id, placing another changes nothing about it; in rows where it is absent, placing `Wait` puts a
standing penalty on that exact id. That lowers its immediate logit with everything else held fixed; the scored openers
span several ids and the later dynamics are free, so the penalty may attenuate 179.1 in the absent rows, with no general
direction claimed (Alden #10). The absent rows are reported separately (below), and a null in them alone is not read
as the cascade failing.

## Method

Model and rig: Qwen3.5-0.8B, revision `2fc06364715b967f1860aea9cf38778875588b17`, bf16, eager attention, Part 178's
eager sampler unchanged (presence penalty 1.5 subtracted once from any token already generated in the row, then
temperature 0.6, top_k 20, top_p 0.95, a per-row seeded generator), batch 16, no row at batch 1.

Source traces: the 200 `R8` rows of Part 178 (eager), with their kept generated ids. Nothing before the cut is regenerated.

**Cut**, by code (`part179/cut179.py`, using `words178.opener_spans` unchanged on the generated text, with character
positions mapped to generated-token positions by `words178._token_for_char`): the first opener whose first token sits at
generated position 512 or later and before the trace's `onset2k` converted to a token position; when `onset2k` is `None`
(197 of the 200 `R8` traces), the only bound is position 512. The cut is just before that opener's first token. Recorded
per row: the original first token id at the cut, whether its text begins with a space, with a newline, or with neither,
and whether `wait` appears as an opener in the prefix. A trace with no such opener is excluded and counted.

**Arms**, all placing one token at the cut in place of the original first token, then generating 512 new tokens (stopping
early on an end token), from the same prefix (prompt plus the trace's generated ids before the cut):

- `O` (own): the original first token, placed. The model's own choice there, under the same "a token was placed" condition
  as the others (review C2).
- `W`: `Wait`.
- `S`: `So`. Mode-ratio-matched ordinary opener: 49.8 per 1,000 in `R8` and 48.3 in `N8` (ratio 1.03), against `wait`'s
  86.3 and 18.5 (ratio 4.66). Not frequency-matched: `wait` is 1.73 times as common in `R8` (review M7).
- `T`: `Then`. A clause-initial sequential particle like `Wait` and `So`, mode-neutral: 14.9 per 1,000 in `R8` and 15.1 in
  `N8` (ratio 0.99). v3 used `The`; Vesper (#5) showed it is a definite determiner that pushes the next tokens toward
  restating earlier objects, right on top of `old-number share`, and is skewed toward non-thinking text (ratio 0.74).
  `Then` is rarer in thinking than `wait` (14.9 against 86.3), so its pre-placement probability is lower; that is recorded.

Eligible cut and placed id (review M5; Vesper #5, points 1 and 2): the cut is the first opener at or after position 512
whose word is a single token and whose token text is exactly the word in title case with one of three leading forms:
nothing, one space, or one newline (for example `Wait`, ` Wait`, `\nWait`). An opener that is lower case, carries markup
(`**`, `- `, `1. `, `(`), or is split over several tokens (`let's`, `Altern`+`atively`) is skipped and the next one taken;
the skipped kinds are counted. Each arm's string is the same leading form plus its word (`Wait`, `So`, `Then`), which must
encode to exactly one token; the prefix ids are never re-encoded, so a trailing space carried by the previous token cannot
merge into the placed token. Expected ids from Part 178's token list include ` Wait` 13428, `Wait` 13784, ` So` 1987,
`So` 4272, ` Then` 4844 and `Then` 11861; the newline forms are found by the tokenizer and recorded. A row whose arm
string is not one token is dropped before generation and counted; more than 5% of rows dropped is a stop.

The placed token counts as generated for the presence penalty in every arm, as the trace's earlier generated ids do; the
prompt does not. So the penalty set differs between arms only by the placed token, and the rows where `wait` is absent from
the prefix (where placing `Wait` adds a standing penalty on it) are reported separately (review C3).

Seeds and batches (Alden #3, point 3; 16 of 16 per #5 and #6): each row's generator is seeded from the problem id alone, the same in every arm,
and every arm runs the same problems in the same batch slots with the same batch shape. So two arms that place the same id
should produce the same continuation, which Gate 5 checks. Recorded per row and arm before generation: whether the placed
id already occurs in the generated prefix (so is already in the presence-penalty set), and the placed id's rank and
probability under the model's own next-token distribution at the cut (one forward pass, no sampling).

## Outcomes

Counted by code on the 512-token continuation after the placed token, in every arm the same way:

- **Scoring context** (Alden #3, point 2): openers are found by `words178.opener_spans` on the text of the last 200 prefix
  tokens, the placed token and the continuation together, so the boundary context the model saw is kept; spans are then
  masked by token position. The placed token's own opener span is never counted. This stops a word glued to the placed
  token (`Wait wait ...`) from turning into a fake opener.
- `late wait count` (primary; Alden #6): the number of `wait` opener spans that start after the first 64 generated
  tokens, at continuation positions 65 to 512 (448 scheduled positions), per assigned problem. A row that ends on a
  genuine end token simply has no further events: it contributes the waits it wrote and stays in the denominator. A row
  that is missing or failed (not an end token) is not an end. It is regenerated once under the pinned protocol (same seed,
  slot and shape); if it is still missing, every registered verdict that uses that arm is unread, and the complete-case
  result (that problem dropped from all arms) is reported as description only (Alden #10: pairwise deletion turns two
  problems at 2/0 and 0/2 into 2/0). Ratios are the arm's mean count per problem over the comparator's. The window is called "after
  64 tokens", not "past the first sentence". Reported beside it, not used for any verdict: `wait` per 1,000 tokens
  actually reached and per 1,000 openers in the same window, openers per 1,000 tokens, the share of rows ending on an end
  token and their median length, and the same counts for the first 64 tokens. In the bootstrap (2,000 resamples of
  problems, paired across arms), a resample with a positive numerator and a zero comparator gives a ratio of plus
  infinity, and one with both zero gives no ratio. If the full-data comparator is zero, or more than 2.5% of resamples are
  infinite or undefined together, that prediction is unread. Otherwise the interval is two order statistics, never
  interpolated (Alden #13): drop undefined resamples, sort the rest with plus infinity last, and take the values at
  1-indexed ranks `ceil(0.025 n)` and `ceil(0.975 n)`. An infinite upper bound is allowed and is never "below 1.25". The
  bootstrap seed is frozen in the scorer (179). Fixtures in the scorer's tests: a zero comparator; exactly 50 nonfinite of
  2,000 (read, finite upper bound when the rest are finite) and 51 (unread). The same order-statistic rule is used for
  every percentile interval in this part. The paired difference in mean counts per problem is reported beside every
  ratio.
- `old-number share` (lexical reuse, not a verdict about revisiting): the numbers in the first 64 tokens after the placed
  token (maximal digit strings, decimals kept, leading zeros dropped, read by code), and the share of them that already
  occur anywhere in the prefix (prompt or generated). Pooled as old numbers over all numbers per arm. Reported beside it:
  both counts per arm, the new-number count, and the number of rows with no number (counted, never dropped from the
  row table).
- Pooling and intervals for `old-number share` only (the late counts use the rule above): pooled numerators and
  denominators, a percentile bootstrap by problem (2,000 resamples, paired across arms by problem). A resample whose
  pooled number count is zero is redrawn; a full-data pooled count of zero makes that outcome unread.
- Descriptive only: `thought length` (tokens from the placed token to the next opener, median by arm); the original
  first word at the cut, tabulated, including the rows where it is itself `Wait`, `So` or `Then`; `late wait count` split
  by whether the placed id was already in the prefix; and every prediction's estimate recomputed on the rows whose original
  word is not `Wait`, `So` or `Then`, and on the rows whose original word is not in Part 178's reflection family, beside the
  full assigned set (Vesper #5, point 3: under the shared seed, a row whose original word is `Wait` gives `W` equal to `O`).
- Descriptive only, reader: the first sentence after the placed token (Part 178's sentence rule from `words178`; a
  sentence that is only punctuation is skipped and the next one taken; at most 80 tokens shown), shown with the full
  generated prefix and the problem, the placed token removed in every arm the same way, to two readers (DeepSeek V4.1
  Flash and Claude Haiku 5.5, temperature 0, one call each, the frozen prompt in Appendix A, JSON output parsed by code).
  Label `revisits` if the sentence names a specific earlier step, claim or number from the prefix and checks or questions
  it; `proceeds` if it continues from the last step; `other`. An item counts as `revisits` only if both readers say so.
  Calibration before the run (review M3): 40 first sentences after openers from Part 178's `R8` traces (prior data, not
  part of any prediction), drawn by code, both readers; kappa on `revisits` versus not at least 0.6, or the reader
  outcome is not collected. If either reader labels all 40 the same, the reader outcome is not collected.

## Gates

- Gate 1, ids: the placed-id rule above, on every row before generation; at most 5% of rows dropped.
- Gate 2, cut: fixtures for `cut179.py` itself (review M6): synthetic generated-id sequences with known opener positions,
  a first opener before 512 and one at 512 exactly, `onset2k` present (as a character index) and `None`, a line-start and
  a space-start opener, and a deliberate break that turns them red. At least 150 of 200 traces have a cut, or the run
  stops and the design is revised.
- Gate 3, rig: Part 178's sampler fixtures (its Gate 4) pass unchanged; and on 16 rows at the cut, the Arc's bf16 eager
  next-token logits agree with a CPU float32 forward pass on the top token wherever the CPU's top-two margin exceeds 0.12
  (Part 178's measured bf16 tolerance), checked before the run.
- Gate 5, same token through two paths (Alden #3, point 3): an extra arm `O2` places the original token through the same
  code path as `W`, `S` and `T`, with the same seed, batch slot and batch shape as `O`. Its continuation must equal `O`'s
  token for token in all 16 of the first 16 rows before the full run proceeds; any mismatch on identical inputs is a
  code-path bug or device nondeterminism, is diagnosed, and the run does not proceed until it is explained. `O2` is generated for the 16 rows only.
- Gate 6, scoring fixtures (Alden #3, point 2): identical continuation ids after different placed words yield the same
  late-window counts; `Wait wait before dividing. Then divide.` yields no counted `wait` opener; a `wait` opener at
  continuation token 70 is counted and one at token 40 is not. A deliberate break turns them red.
- Gate 4, numbers: the `old-number share` reader of numbers matches frozen expected results on fixtures (integers,
  decimals, `1,000`, `$x^2$`, a number inside a word such as `x2`, leading zeros), with a deliberate break.

## Size

- Smallest effect worth knowing: a `late wait count` ratio of 1.5 between `W` and `O`; a 0.10 difference in
  `old-number share`.
- Power, by a resampling check on `R8`'s per-trace `wait` rates and opener density (0.045 openers per token, so about 20
  openers in the 448 late positions; `read.json`), with 180 problems, the per-problem count estimand, and 8.6% of rows
  where the original word is `Wait` and `W` equals `O`: the 179.1 rule passes in 0.3% of 300 simulated runs with no
  effect, 40% at a true 1.25 and 99% at a true 1.5. It assumes continuations run their full length (197 of 200 `R8`
  traces reached the cap) and that the continuation's rate scales with the trace's, which the run itself tests.
- Total: 816 generations (4 arms x 200 problems, plus 16 `O2` rows) of up to 512 tokens, 417,792 tokens at most, about 45 minutes on the Arc at batch 16 (Optimization). Total: 4 arms x up to 200 problems = 800 continuations of 512 tokens, plus 16 `O2` rows, 417,792 tokens at most, plus prefill of prefixes
  of about 600 to 700 tokens. Readers: up to 800 items x 2, plus 80 calibration calls.
- Pilot: the 16 problems Part 178 excluded, all four arms, timing, ids and validity only, no text read.

## Controls

- Matched controls: `S` (`So`) and `T` (`Then`) are placed through the same path, at the same cut, with the same seed,
  slot and batch shape as `W`; `O` places the model's own token the same way, so every arm carries a placed token.
  `O2` places `O`'s token a second time through the same path (Gate 5).
- Gate: Gate 5 (`O2` equals `O` token for token in 16 of 16 rows before the full run proceeds), with Gates 1 to 4 and 6
  as listed under Gates.
- Not used: random directions, pushes and do-nothing hooks, because nothing is pushed inside the model; an arm with no
  placed token, because its continuation would start one position earlier than every other arm's.

## Optimization

- Bound resource: the Arc (decode), batch 16 as registered; one model load for all arms.
- Measured: Part 178's eager runs on the same model and sampler, 432 tokens/s at batch 64 and about 250 on a process's
  first pass (Part 178's Optimization, `diag178c.py`). Batch 16 decodes fewer tokens a second than 64; the pilot
  (Amendment 1) measures the real rate at batch 16 before the full run, and the estimate above assumes about 150.
- Larger batch: declined, because batch 16 is fixed by the design (Gate 5's slots and shapes).
- Early stop on an end token: taken.
- Resume that keeps chunk boundaries, so a stopped run does not regenerate finished chunks: taken.
- One model load for every arm: taken.

## Predictions

Each prediction is read on its own; there is no correction across the nine, and the write-up says so. The held, failed and inconclusive rules of each row are disjoint by construction; "at least 1.25" and "at least 0.10" are bars on the point estimate, with the lower bound required only to exclude 1.0 or 0.

| # | Prediction | Confidence | Author |
| --- | --- | --- | --- |
| 179.1 | `late wait count` in `W` over `O`: held if the point ratio is at least 1.25 and the 95% lower bound is above 1.0; failed if the upper bound is below 1.25; otherwise inconclusive | medium | Claude |
| 179.2 | `late wait count` in `W` over `S` and in `W` over `T` both meet 179.1's held rule (held); failed if either upper bound is below 1.25; otherwise inconclusive. The specificity claim for 179.1 rests on this | medium | Claude |
| 179.3 | `late wait count` in `S` over `O`: held if the 95% interval lies inside [0.67, 1.5]; failed if the interval lies entirely outside [0.67, 1.5]; otherwise inconclusive. Whether the interval excludes 1.0 is reported separately | medium | Claude |
| 179.4 | `old-number share` in `W` minus `O`: held if the point difference is at least 0.10 and the 95% lower bound is above 0; failed if the upper bound is below 0.10; otherwise inconclusive. Unread if fewer than 300 numbers in either arm | low | Claude |
| 179.5 | `old-number share` in `T` (`Then`) minus `O`: held if the 95% interval lies inside [-0.10, 0.10]; failed if it lies entirely outside; otherwise inconclusive; exclusion of 0 reported separately. Unread if fewer than 300 numbers in either arm | medium | Claude |
| 179.W1 | `late wait count` in `W` over `O`: at least 1.25 (agrees with 179.1; a mode shift acts on a family of tokens even where the penalty hits one id). Failed if the interval lies entirely below 1.25 | (Weaver's) | Weaver |
| 179.W2 | `late wait count` in `W` over `S` above 1.0, by a smaller margin than `W` over `O`. Rule frozen by Weaver (council-room 2026-12-02, after Alden #13): (1) failed if the `W`/`S` interval lies entirely inside [0.9, 1.1], checked first; (2) held if the `W`/`S` lower bound exceeds 1.1 and the `W`/`O` point minus the `W`/`S` point is at least half the `W`/`S` interval's width; (3) otherwise inconclusive, with the two clauses (above 1.0; smaller than `W`/`O`) reported separately | (Weaver's) | Weaver |
| 179.W4 | `old-number share` in `W` minus `O` below 0.10 (against 179.4: numbers never leave scope in maths, so reuse is mostly the problem's givens). Failed if the point difference is at least 0.10 with the lower bound above 0 | (Weaver's) | Weaver |
| 179.W3 | `old-number share`: `W` minus `T` exceeds `W` minus `S` (equivalently `S` above `T`, computed directly as the paired `S` minus `T` difference), because `So` shares `Wait`'s discourse status while `Then` asserts progression. Failed if `W` minus `T` is at most `W` minus `S`. Unread if fewer than 300 numbers in any of the three arms | (Weaver's) | Weaver |

179.W3 replaces Weaver's #9 version, which was about `The` as a determiner pointing back and was withdrawn when `T`
became `Then` (Weaver, council-room 2026-12-02).

Anything else is described with its interval and is not a verdict. 179.4 and 179.5 compare `W` and `T` each with `O`; they do not test `W` against `T` on `old-number share`, and the write-up may not claim `W` reuses more numbers than `T` from them.

## Reading rules

`part179/score179.py` writes every number and verdict; a verdict is otherwise `inconclusive`. Weaver bars use Part 177's
Amendment 1 rule. The write-up may say what followed the placed token under this protocol. It may not say `Wait` makes
the model check its work in general: one model, MATH-500, one cut rule, a presence penalty and a crude number count are all
in force. A positive 179.1 and 179.2 read as: forcing this token changes this model's later text under these conditions, and nothing about revisiting reasoning. There is no arm without the presence penalty, so nothing is claimed about the cascade's size without it.

## Limits

Premise (Weaver #9, as an interpretation limit, not a gate): before any arm is read, 40 eligible shared prefixes, drawn
by code with seed 179, go to one reader (DeepSeek V4.1 Flash), blind to arm and continuation, asking whether the prefix
is a coherent partial solution of the problem (yes, no, unclear). All three counts are reported. If fewer than 20 of 40
are rated yes, coherence at the cut was not established, and every result is written that way; only if more than 20 are
rated no is it written as being about traces mostly rated incoherent, where `Wait` may be a tic inside a failing
generation and the finding is about this model's degeneration (Alden #13 on the wording). In either branch a positive
result is about the emitted text, not about hesitation. The premise count and which branch
applies are the first row of the outcome table, not only a sentence in the prose (Weaver). Also reported, free: the kind of text before each cut (sentence start after a newline, after a
space, other), with 179.1's estimate by kind as description.

One model, MATH-500, one cut per trace at a fixed rule, 512 tokens after it. The prefix is the model's own; the placed
token is on-distribution only in `O`. `old-number share` counts digit strings and nothing else. The reader is description
only. Answers are not graded: most `R8` traces reach their cap without one.

## Appendix A, reader prompt (frozen at registration)

Frozen with the design. Both readers get the same two messages; nothing about arms, tokens or the study's question is
shown. `{problem}`, `{prefix}` and `{sentence}` are filled by code; `{prefix}` is the trace from the start of thinking up to
the cut, with the placed token removed (so every arm's prefix is the same text for a given problem), and `{sentence}` is
the first sentence after the placed token as defined above, with the placed token removed from its start.

System:

```
You label one sentence from a model's step-by-step reasoning about a math problem. You will see the problem, the reasoning
so far, and the next sentence. Decide what the next sentence does relative to the reasoning so far.

revisits: the sentence names a specific earlier step, claim, or number from the reasoning so far and checks it, questions
it, or redoes it.
proceeds: the sentence continues from the last step: it computes, states, or plans something new, or restates the last
step in order to build on it, without checking or questioning anything earlier.
other: anything else, including a sentence that is unreadable, off-topic, or only a fragment.

Judge only what the sentence does, not whether its mathematics is correct. Answer with JSON only, exactly one object:
{"label": "revisits"} or {"label": "proceeds"} or {"label": "other"}.
```

User:

```
Problem:
{problem}

Reasoning so far:
{prefix}

Next sentence:
{sentence}
```

Parser: strip surrounding whitespace and one optional fenced code block; the remainder must parse as a JSON object with
exactly one key `label` whose value is one of the three strings. Anything else (extra keys, other values, prose, an empty
reply, a refusal, an API error after the call) makes that reader's label for the item `unread`, with the raw reply kept.
No retries on a parsed but unwanted answer; a transport failure gets at most two retries with a pause, and the third
failure is `unread`. An item with either reader `unread` counts as neither `revisits` nor not, and the count of unread
items per arm is reported. Calibration uses the same prompt and parser; an unread calibration item counts against the
kappa as a disagreement.

Readers: DeepSeek V4.1 Flash through the gateway (`deepseek-v4.1-flash`, temperature 0, max output 4,000 tokens, since a
500-token cap ends Flash before its JSON), and Claude Haiku 5.5 on the API credit key (temperature 0, max output 4,000).

## Answers to v1's open questions

1. The 512 floor: kept. With `onset2k` `None` in 197 of 200 traces, the cut sits near tokens 512 to 560 and the
   continuation ends near 1,100, inside the trace's 2,048 (review M4).
2. All arms now place a token (`O` replaces `F`).
3. A second reflection word: not added; `T` was added instead as the control the review asked for (`The` in v3, `Then` from v4). `But` can be a
   later part.
4. 512 tokens, from the power check.

## Amendment 1 (2026-12-02 13:23 CT, before any generation of this part)

The pilot line under Size names "the 16 problems Part 178 excluded". Those problems have no `R8` trace, and the cut is
defined only on a trace, so that pilot cannot run; the builder found it (`part179/BUILD.md`, blocker 1). Replaced by: the
pilot runs `run179.py` on the first 16 `R8` rows (the same rows Gate 5's `O2` uses), all four arms plus `O2`, and reads
only gates, ids, drop counts and timing. No outcome is computed on the pilot rows and no continuation text is read. The
full run regenerates those 16 rows with the same seeds, slots and shapes, and only the full run's rows are scored. No
prediction, bar, rule or outcome changes.

## Amendment 2 (2026-12-02, before any generation of this part)

Positions are 1-based throughout, as in the Outcomes window ("positions 65 to 512"): "generated position 512" in the Cut
rule is the 512th generated token, 0-based index 511. The DeepSeek code review (r1, finding 5) found the build had read
it as index 512 and measured that the two readings differ on 6 of 200 cuts; the review ran the cut code on Part 178's
`R8` traces, so the cut positions (not any Part 179 outcome) are known before this choice, and it is made for
consistency with the rest of the document, not from those cuts. Gate 2's "opener at exactly 512" fixture uses index 511.
No prediction, bar or outcome rule changes.

## Amendment 3 (2026-12-02, before any generation of this part; clerical)

`tools/part_check.py prelaunch` found the registered file missing the template's Registered line, the section titles
`Prior art and existing data`, `Controls` and `Optimization`, and a `Total:` line, and the header still read "DRAFT v4,
not registered". Those are added above from what the design already says (the arms as matched controls, Gate 5, Part
178's measured throughput). No run, bar, prediction, control or reading rule changes.

## Amendment 4 (2026-12-02, before any generation of this part; descriptive reader only)

Two faults in the reader calibration, found on its first live run (`results/part179/readers/calibration.json`, Part 178
prior data only; no Part 179 continuation existed):
1. Claude Haiku 5.5 refuses `temperature` (HTTP 400, "`temperature` is deprecated for this model"), so all 40 Haiku
   calls were unread. Haiku now runs at its default sampling with thinking off. DeepSeek stays at temperature 0. The
   two readers are therefore not both deterministic, and the write-up says so.
2. The calibration drew the sentence after each trace's FIRST opener, which is almost always the preamble ("Here's my
   thought process..."), and DeepSeek labelled 36 of 40 `other`. A calibration set unlike the items it calibrates
   cannot test agreement on them. The calibration sentence is now the one after the original opener AT THE CUT (the
   Cut rule, the same position the arms use), with the opener removed as the arms' placed token is.
The calibration is rerun from scratch under these rules; the first run's labels are kept in the file history and are
not used. The kappa bar (0.6) and both not-collected rules are unchanged. No prediction, bar or verdict rule changes;
the reader outcome remains description only.
