# Part 179 build: cut, runner, scorer and tests against the registered design

**Fold r1 (2026-12-02).** This build was folded into the DeepSeek code review
(`Journal/reviews/cheap-part179-code-ds-r1.md`, 11 findings). `FOLD-R1.md` records each
finding, what changed, the tests and the one-line sabotage that turns each test red. The
registered v4.6 hash below is unchanged; the worktree file now also carries Amendments 1
and 2, and both hashes are recorded in `run_summary.json` and `score.json` at run time.
The suite is now **69 passed**.

Design read whole: `PART179-DESIGN.md` v4.6, 26,102 bytes, SHA-256
`28d4e9c6c9236864ef8560b0334d724117b7d0db60a72363b1dd127f524192d1` (the registered
hash). Amendments 1 and 2 were added after that registration and change no rule
(Amendment 2 fixes the 1-based position convention). The design was not edited by this
build. The Worktree is branch `part179-design-2026-12-02`.

This build does not generate anything on real traces. No real trace text was read beyond
the first row needed to learn the JSONL schema; no cut, count or other outcome was
computed on the real R8 file. The only real-weight artefact used is the cached Qwen3.5-0.8B
**config and tokenizer** for the CPU smoke; no weight tensor was loaded from the cache.

## What was built

| file | role |
| --- | --- |
| `part179/cut179.py` | Cut and Eligible-cut rules; per-row cut record and skipped-kind counts; arm-string tokenisation (Gate 1). Pure text/token code, no torch import. |
| `part179/run179.py` | Builds arms O, W, S, T and, for the first 16 rows, O2; places one token at the cut; pre-generation rank/probability records; 512-token generation with Part 178's eager sampler; Gates 1, 2, 3, 4, 5 as stopping checks; JSONL one row per (problem, arm); `--device`, `--limit`, `--out` CLI; resume and one retry for failed batches. |
| `part179/score179.py` | Every outcome and every prediction 179.1–179.5 and 179.W1–W4; late wait count with the 200-token scoring context; Gate 4 number reader; paired problem bootstrap (seed 179, 2,000 resamples) with the order-statistic rule; zero-comparator and 2.5%-nonfinite unread rules; lexical redraw rule; descriptive tables and subset estimates; premise row first. |
| `part179/reader179.py` | The premise drawer (seed 179, 40 shared prefixes, blind to arm and continuation), the frozen Appendix A prompt and parser, the calibration draw and kappa, the two-reader outcome, and the DeepSeek/Haiku transports with retry and key handling (fold r1; no real call is made in this fold). |
| `part179/test_part179.py` | 69 pytest cases: Gate 2 cut fixtures, Gate 4 number fixtures, Gate 6 scoring fixtures, bootstrap fixtures, every prediction rule on both sides of every bar, sabotage tests, the fold's guard and reader tests, and a tiny-model CPU smoke through cut → run → score. |
| `part179/__init__.py` | package marker. |
| `part179/BUILD.md` | this file. |
| `part179/FOLD-R1.md` | the round-1 code-review fold: each finding, the change, the tests, the sabotage table. |

### Reuse from Part 178 (no copy-paste-modify)

- `words178.opener_spans`, `words178._token_for_char`, `words178.token_offsets`,
  `words178.onset2k` are imported and used unchanged.
- `run178.OrderedCpuSampler`, `run178._filtered_topk_from_seen_mask`,
  `run178._padded_inputs`, `run178._generation_config_and_eos`, `run178._prompt_ids`,
  `run178.gate4_sampler_fixtures`, `run178._write_batch`, `run178._read_jsonl`,
  `run178.NonFiniteLogitsError` and all pinned sampler constants are imported unchanged.
- `problems178.json` supplies the 200 MATH-500 problems by id, so the prompt for each R8
  trace is reconstructed with `run178._prompt_ids` and checked against the trace's
  `prompt_ids_sha256` before generation.

The one wrapper: the design requires the trace's earlier generated ids **and** the placed
token to be in the presence-penalty set while the prompt is not. Part 178's sampler seeds
an empty seen mask and only adds each token from the second generation step, so a placed
token that is the last input token would not be penalised. `run179.PlacedCpuSampler`
subclasses `OrderedCpuSampler` and only pre-fills `seen_mask` on the first call; the
penalty, temperature, top-k, top-p, per-row generator and inverse-CDF code are inherited
unchanged. `run179._generate_batch` is the corresponding thin mirror of
`run178._generate_batch`'s generate call and completion trimming, because that helper
constructs `OrderedCpuSampler` itself and accepts no processor. Nothing in either differs
from Part 178's arithmetic.

The pinned arm token ids were verified against the cached real tokenizer:

```
'Wait' [13784]       ' Wait' [13428]       '\nWait' [198, 13784]
'So' [4272]          ' So' [1987]          '\nSo' [198, 4272]
'Then' [11861]       ' Then' [4844]        '\nThen' [198, 11861]
```

All six space/none forms are one token, matching the design's expected ids. No
single-token newline-leading form exists in this tokenizer: a row whose original first
token text began with a newline would have arm strings encoding to two tokens and would be
dropped and counted by Gate 1, as the design says.

## Design ambiguities and the reading chosen

Every item below is a place where the design is silent or two readings are possible. The
choice is stated in the code comments too. Verdicts are kept conservative: where a reading
could make a verdict easier to hold, the other reading was taken.

### Cut (`cut179.py`)

1. **"generated position 512"** is 1-based, as Amendment 2 fixes it: the 512th generated
   token, 0-based index 511 (`cut179.CUT_FLOOR = 511`). The cut index equals that token
   index; the prefix is `generated_ids[:cut]` (plus the reconstructed prompt). The Cut and
   Eligible-cut paragraphs are one rule: scan openers in text order; the first at index
   ≥511 and before `onset2k` that meets the eligibility test is the cut. Ineligible
   openers at/after the floor are skipped and counted by kind; openers before the floor
   are counted separately as `before_floor`. (Gate 2's "opener at exactly 512" fixture is
   index 511 and "one before" is index 510.)
2. **`onset2k` is not stored in R8 rows.** It is computed exactly as Part 178 computed it,
   `words178.onset2k(text, tokenizer, kept_ids=visible_ids)` (first 2,048 tokens, last 40
   candidate lines censored), and its `char_index` is converted to a token index with
   `words178._token_for_char`. An opener whose first token is at or after that token index
   stops the scan: no later opener can be before the onset. If the onset token is before
   512 there is no cut.
3. **Trailing end token.** Part 178 kept the stopping token in `generated_ids` and removed
   it from `generated_text`. The build removes a trailing `end_token_ids` member when
   `finish_reason == "end-of-turn"` before decoding, so positions and text agree; a
   non-trailing end id is left alone.
4. **"whether `wait` appears as an opener in the prefix"** is recorded three ways:
   `wait_opener_in_prefix` on the full prefix (prompt + generated before the cut, the
   design's "prefix" in the Arms paragraph), `wait_opener_in_generated_prefix` on the
   trace's own text, and `wait_opener_in_prompt`. The presence-penalty split uses the
   exact placed **id** in the generated prefix (`placed_id_in_prefix`), which is what the
   design's expected-direction paragraph and descriptive split need.
5. **Title case** is `str.istitle()`, the same classification `words178.token_list` uses.
   `Wait`, `Let's`, `A` qualify; `WAIT`, `wait`, `OK` do not.
6. **Markup** is detected as non-whitespace characters between the opener span's
   `marker_start` and its word start. This catches the design's `**`, `- `, `1. ` and `(`
   even though `opener_spans` strips them.
7. **Single token** means the word's character span overlaps exactly one token. The
   token's own decoded text must equal the word, space+word, or newline+word; otherwise
   the opener is skipped as `token_text_mismatch`.
8. **Leading form** is a property of the original first token's own text, not of the
   preceding character. A line-start opener normally has token text `Wait` ("none"), a
   mid-line opener ` Wait` ("space"). `cut_kind` separately records the character before
   the word (newline / space / start / other), as the Limits section asks.
9. **Gate 1 denominator** is the number of traces with an eligible cut (prepared plus
   dropped). Exactly 5% dropped is allowed (`> 5%` stops), matching "at most 5%".
10. **Gate 2 yield** (150 of 200) is applied only when 200 traces are loaded. With
    `--limit` or a smoke it is recorded as not applicable; zero cuts always stops. The
    summary also records `limit`, `traces` and `registered_run`, and the scorer refuses a
    run whose Gate 2 is not applicable or whose trace count is below 200 (fold r1,
    finding 1): a pilot can no longer be scored as if it were the full run.

### Runner (`run179.py`)

11. **Seed.** "From the problem id alone" is implemented as
    `SHA-256(json.dumps([problem_id], separators=(",",":")))[:8] mod (2**63-1)`, the same
    hash form as Part 178's `row_seed` with the set name removed. Identical in every arm.
12. **Presence-penalty set** = the trace's generated ids before the cut + the placed token
    + every generated token; the prompt does not enter. O2 uses the same set.
13. **O and O2.** Every arm, O included, places exactly one token through the same code
    path. O2 is a second run of O for the first 16 rows with the same seed, slot and batch
    shape. Gate 5 therefore tests determinism on identical inputs, which is exactly the
    failure mode the design names ("a code-path bug or device nondeterminism").
14. **Rank and probability** are from the raw next-token distribution at the cut: one
    batched forward pass per row over the prefix, no penalty, temperature, top-k or top-p.
    Rank is 1 + the number of vocabulary ids with a strictly greater logit (ties share the
    best rank); probability is the float32 softmax of the raw logits. O2 records O's values.
15. **Batching.** Fixed chunks of 16 in R8 file order; every arm uses the same chunks and
    slots. A lone final row gets a discarded companion (Part 178's no-batch-1 rule),
    identical across arms. O2 is the first `min(16, N)` assigned rows in the same first
    batch shape.
16. **Missing/failed rows.** A generation exception is retried once for the whole chunk
    with the same seed, slot and shape; a second failure writes an error row. The scorer
    marks every prediction that uses that arm `unread`. A row missing from the file is
    regenerated by a rerun because fixed chunk boundaries are kept; the scorer still
    treats it as unread if absent. The complete-case estimate is reported as description
    only, per the design.
17. **Dtype/rig.** bf16 with `attn_implementation="eager"` on the Arc (`--device xpu`,
    the registered rig); float32 on CPU so the smoke runs. `--dtype` can force either.
    The design's bf16 pin is a statement about the real run; the CPU smoke is a code-path
    proof, not a result.
18. **Gate 3** compares the device model's last-position argmax with a CPU float32 copy on
    the first 16 rows, wherever the CPU top-two logit margin exceeds 0.12. On a CPU-only
    run the comparison is degenerate (same weights, same dtype unless bf16 is forced); the
    test `test_gate3_bf16_against_float32_reference` exercises a real bf16-vs-float32
    comparison on CPU. The gate runs before any generation; a failure stops and writes the
    summary. With `gates=False` it is recorded `{"passed": null, "skipped": true}` (fold
    r1, finding 8), and `score179.gates_ok` refuses it: a skipped gate is not a passed
    gate.
19. **Gate 4** is Part 178's sampler fixture set, called unchanged.
20. **Gate 5** runs before the full run (fold r1, finding 2): O and O2 are generated on the
    first 16 prepared rows, in the slots and chunk they would have in the full run, and
    checked; only when they match does the rest of O and W/S/T run. A fully completed
    chunk is never regenerated, so the 16 O rows are reused. Any mismatch or missing O2
    row stops the run after the summary is written, with no W/S/T row in `arms.jsonl`.

### Scorer (`score179.py`)

21. **Late window** is continuation token indices 64–511 (1-based positions 65–512). A
    trailing end token is not a continuation token. An early-ended row stays in the
    denominator and contributes the waits it wrote.
22. **Scoring context.** Last 200 prefix ids (the full prompt+generated prefix) + the
    placed id + the visible continuation. `opener_spans` runs on the decoded text;
    each span start is mapped to a context token index with `_token_for_char`;
    `cont_index = token_index − len(prefix_tail) − 1`. Only `cont_index ≥ 0` is a
    continuation opener; the placed token's own span has `cont_index = −1` and is never
    counted. This is what stops `Wait wait ...` from producing a fake opener.
23. **Thought length** is the first opener's `cont_index + 1` (tokens from the placed
    token to the opener's first token, counting that token); rows with no later opener
    are excluded and the median is reported per arm.
24. **Number reader.** Maximal digit runs; a decimal point between digits is kept
    (`3.5`), comma-grouped thousands are one number with commas removed (`1,000` →
    `1000`), leading zeros are dropped from the integer part (`007` → `7`, `0` → `0`),
    the fraction is kept as written (`3.50` stays `3.50`). Digits inside a word (`x2`) and
    in math (`$x^2$`) count; a trailing sentence period is allowed (`the answer is 3.`).
    A digit run glued to a preceding decimal point (the `5` in `.5`, or the pieces of a
    malformed `12.34.56`) is not a separate number. The design says only "maximal digit
    strings, decimals kept, leading zeros dropped", so the comma and edge readings are
    choices; they are frozen in the Gate 4 fixtures.
25. **Old number** = a continuation number whose normalized string occurs anywhere in the
    normalized numbers of the full prefix (prompt or generated). Occurrences count
    individually.
26. **Old-number share** is pooled old / pooled numbers per arm; rows with no numbers stay
    in the table and are counted in `rows_without_number`.
27. **Ratio bootstrap.** Problems are resampled with replacement, paired across arms
    (identical draw indices); the statistic is mean arm count / mean comparator count. A
    resample with a positive numerator and a zero comparator is `+inf`; both zero is
    undefined. Full-data comparator mean zero → unread. More than 2.5% of the 2,000
    resamples infinite or undefined (i.e. 51 or more) → unread; exactly 50 is read.
    Otherwise the interval is the values at 1-indexed ranks `ceil(0.025 n)` and
    `ceil(0.975 n)` of the remaining resamples, `+inf` sorted last and undefined dropped;
    `n` is the number of remaining resamples. The paired difference in mean counts is
    reported beside every ratio.
28. **Share bootstrap.** Paired problem resampling of pooled shares. A replicate with a
    zero pooled number count in either arm is redrawn (up to 1,000 attempts); full-data
    pooled zero → unread. Exhausted redraws are undefined and the same 2.5% rule is
    applied; the design states the redraw rule but not a nonfinite rule for shares, so
    this is the conservative extension.
29. **Every percentile interval** in the part uses the same order-statistic rule (never
    interpolated).
30. **Prediction rules**, exactly as implemented and unit-tested:
    - 179.1 and 179.W1: held iff point ≥ 1.25 and lower > 1.0; failed iff upper < 1.25;
      else inconclusive. (Part 177 Amendment 1: the bar is on the point estimate, the
      lower bound must exclude 1.0, `failed` is the stated falsifier.)
    - 179.2: held iff both W/S and W/T meet 179.1's held rule; failed iff either upper
      < 1.25; else inconclusive.
    - 179.3: held iff the interval lies inside [0.67, 1.5]; failed iff entirely outside;
      else inconclusive; exclusion of 1.0 reported.
    - 179.4: unread if either arm has fewer than 300 numbers; held iff point ≥ 0.10 and
      lower > 0; failed iff upper < 0.10; else inconclusive.
    - 179.5: unread if T or O has fewer than 300 numbers; held iff the interval lies
      inside [−0.10, 0.10]; failed iff entirely outside; else inconclusive; exclusion of
      0 reported.
    - 179.W2: step 1 failed iff the W/S interval lies entirely inside [0.9, 1.1], checked
      first; step 2 held iff the W/S lower bound > 1.1 and (W/O point − W/S point) ≥ half
      the W/S interval width; step 3 otherwise inconclusive. The raw gap, width and the
      two clauses are reported. A zero-width W/S interval with W/O equal to W/S is held
      (Alden's fixture).
    - 179.W3: computed directly as the paired S−T difference (equivalently
      W−T minus W−S); unread if fewer than 300 numbers in any of W, S, T; held iff point
      > 0 and lower > 0; failed iff the point is ≤ 0 (the stated falsifier); else
      inconclusive.
    - 179.W4: the design states no unread rule, so the same 300-number gate as 179.4 is
      applied to W and O (conservative); held iff point < 0.10 and upper < 0.10; failed
      iff point ≥ 0.10 and lower > 0; else inconclusive.
31. **Missing/failed/duplicate arm rows.** Every prediction using that arm is unread; the
    complete-case estimate (problem dropped from all involved arms) is description only.
32. **Gates in the score.** If the run summary is missing or any of Gate 1, 2, 3, 4, 5 is
    not recorded as passed, every prediction is unread. The summary must also describe the
    registered run: `traces ≥ 200`, every pinned generation field at its registered value
    (the model and revision `2fc06364…`, `max_new_tokens` 512, batch 16, dtype bf16, eager
    attention, presence penalty 1.5, temperature 0.6, top-k 20, top-p 0.95), and either
    Gate 2 applicable-and-passed or an explicit `registered_run: true`. Otherwise all nine
    are unread (fold r1 finding 1). Fold r2 F1 closes the config half: a 200-trace run with
    a 64-token cap, batch 4, fp32 or sdpa is not the registered run and scores nine
    `unread`, whatever its `registered_run` flag says.
33. **Premise row.** The labels file is a JSON list (or `{"labels"/"items"/"rows": [...]}`)
    of `yes`/`no`/`unclear` strings or objects with a `label` key. Unknown values are
    counted as `unknown`, not coerced. Branch: `yes ≥ 20` established; else `no > 20`
    mostly incoherent; else not established. The 20/40 thresholds stay fixed even if the
    file has a different count (the design fixes 40). An absent file makes the first
    outcome row say `not run`.
34. **Infinite bounds** are serialized as the string `"Infinity"` (Part 165's convention);
    internally they are floats and are never called "below" a bar. The fold's test writes a
    real +inf bound through the writer, asserts the raw text has no unquoted `Infinity`
    literal and parses it with a rejecting `parse_constant` (finding 3).
35. **No crash can produce held**: prediction construction is wrapped; a failure yields
    unread for all nine.
36. **Design provenance** (finding 7): `score.json` carries `design.sha256` (registered
    v4.6) and `design.current_sha256` (the worktree file, computed at run time), plus
    `amended`.
37. **Resume** (finding 9; r2 F5): a row is reused only when its `config_fingerprint`
    (model, revision, `max_new_tokens`, batch, design hash, dtype, device class and
    attention implementation) matches; any valid row under another fingerprint stops the
    resume with an error rather than mixing configs. `dtype` and `device` are required
    arguments of `config_fingerprint`, and a device index (`xpu:0` vs `xpu:1`) is not part
    of its class.
38. **The "Wait absent from the prefix" split** (finding 10) uses W's placed-id flag alone,
    named `W_over_O_when_wait_absent_from_prefix`; it is not the W∩O intersection.
39. **`thought_length`** (finding 11) is stated in every arm outcome row:
    `cont_index + 1` from the placed token, rows with no later opener excluded and counted
    in `thought_length_rows`.
40. **Reader outcome** (finding 6): `score179 --reader-outcome` reports
    `reader179.py`'s file, or `not collected` when the file is absent, calibration failed,
    or the file is unreadable. A malformed premise or reader file degrades only its own row
    (`detail: "unreadable file: …"`), never the nine verdicts (r2 F4); `write_json` writes
    atomically so an interrupted reader stage cannot leave a half-written file. The premise
    row consumes `reader179.py`'s `premise.json` through `--premise-labels`.
41. **Reader stage** (r2 F2/F3/F6): `reader179.py --stage all` passes the inner calibration
    decision, so the two-reader outcome is collected exactly when calibration passed and
    says `not collected` with the reason when it did not. A missing or rejected key (no
    key, 401/403, any other 4xx, or a `ReaderConfigError`) is unread at once with the real
    reason and never the key; only a transport failure (no status) or 429/5xx gets the two
    retries. The outcome stage keeps one item per (problem, arm), skipping failed/invalid
    rows and counting both kinds in `skipped_rows`.

## Tests

Command (from the worktree root):

```
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part179/test_part179.py -q -p no:cacheprovider
```

Recorded result after fold r2: **84 passed** (64 test functions; the parametrised 179.1/W1,
179.3 and off-config guard cases bring the count to 84). Groups:

- Gate 2 cut: 7 tests (all frozen fixtures, before/at 512 with Amendment 2's index 511,
  onset as a character index and None, line/space start, skipped kinds, cut-trace record,
  trailing end-token handling).
- Gate 4 numbers: 3 tests (frozen cases, leading-zero sabotage, comma sabotage).
- Gate 6 scoring: 7 tests (identical ids after different placed words, the `Wait wait ...`
  fixture, opener at 70 vs 40, the position-65 boundary, the upper position-512 edge,
  placed-span sabotage, window-end sabotage).
- Bootstrap/order statistics: 10 tests (ranks 25/975, zero comparator, exactly 50
  nonfinite read with a finite upper, 51 infinite unread, 51 undefined unread, paired
  ratio and share identity, threshold sabotage, +inf upper allowed, redraw, full-data
  zero).
- Prediction rules: 10 test functions covering every bar on both sides, plus the 179.1
  boundary sabotage and the W2 strict-gap sabotage.
- Scorer and synthetic run: 13 test functions (premise row first and missing-arm unread,
  premise branch, strict JSON with a real +inf bound, the pilot/short-run guard, the
  off-config registered-run guard with 11 cases, duplicate-row unread, both design hashes,
  the thought-length convention, W's own "Wait absent" split, malformed optional files,
  reader outcome or not collected, plus the smoke's score assertions).
- Reader179: 9 tests (the frozen Appendix A prompt, the parser, transport retries,
  missing key / 4xx no-retry, `--stage all` calibration gating, premise blindness and seed,
  the calibration draw and kappa rules, the two-reader count, failed/duplicate row
  handling).
- Tiny model: 6 tests (full smoke, Gate 3 bf16-vs-float32, one-retry regeneration,
  presence-penalty pre-seeding, Gate 5 before the full run, `gates=False` on Gate 3).

The two deliberate-sabotage fixtures inside the test file (`load_mutated`) execute a
one-line-changed copy of the module and assert the gate fixture turns red. The table below
is a second, source-level sabotage run: each change was written to the real file, the
named test was run, the source was restored from an in-memory copy, and
`part179/__pycache__` was cleared **before** the run and after the restore. All commands
below were run from the worktree root with
`/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest ... -p no:cacheprovider`.

| gate | one-line sabotage | test run | recorded result |
| --- | --- | --- | --- |
| Gate 2 (cut) | `cut179.py`: `if token_index < int(floor):` → `<=` | `test_gate2_all_frozen_cut_fixtures` | red: `('opener at exactly 512', {'cut': None, ...}); assert None == 511` (Amendment 2) |
| Gate 4 (numbers) | `score179.py`: `values.append(raw.lstrip("0") or "0")` → `values.append(raw)` | `test_gate4_number_fixtures` | red: `assert ['007'] == ['7']` |
| Gate 6 (scoring) | `score179.py`: placed-span mask `0 <= event["cont_index"]` → `-1 <=` | `test_gate6_wait_wait_fixture_counts_no_wait_opener` | red: `assert (1 == 0)` (the placed `Wait` became a counted opener) |
| bootstrap | `score179.py`: `NONFINITE_LIMIT = 0.025` → `0.03` | `test_bootstrap_51_nonfinite_of_2000_is_unread` | red: `- unread / + read` |
| 179.W2 | `score179.py`: `(point_wo - point_ws) >= 0.5 * width` → `>` | `test_rule_w2_three_steps_and_alden_tie` | red: `assert 'inconclusive' == 'held'` (Alden tie) |
| 179.1 | `score179.py`: `point >= 1.25 and lower > 1.0` → `lower >= 1.0` | `test_rule_179_1_and_w1` | red: `- inconclusive / + held` on the boundary cases |

All six runs failed exactly at the named assertion and all six sources were restored; the
final full-suite run was **51 passed** after the restores. Fold r1 re-ran the same six
sabotages on the folded code (all six still red) and added 19 source-level sabotage runs,
one per new test; all 19 turned their named test red, and that table is in `FOLD-R1.md`.
Fold r2 added 7 source-level runs for its six findings (both halves of F6); all 7 turned
their named test red, that table is in `FOLD-R2.md`, and the final full-suite run after
all restores is **84 passed**.

## Tiny-model CPU smoke

`test_tiny_qwen35_smoke_cut_run_score_and_gate5` loads the cached real Qwen3.5-0.8B
**tokenizer and config** (no weights), builds a 32.0M-parameter randomly initialised
`Qwen3_5ForConditionalGeneration` from a shrunken `text_config`
(4 layers, hidden 64, 4 heads, alternating linear/full attention, vocab 248,077, tied
embeddings) and a 1-layer shrunken vision tower, then runs four synthetic R8-like traces
of 544–580 generated tokens whose first eligible opener is at generated positions
540/552/564/576, all four arms plus O2, four new tokens per row, on CPU float32.

Recorded output (`-s`):

```
SMOKE {"assigned": 4, "cuts": 4, "gates": {"gate1_placed_ids": true, "gate2_cut_yield": true,
"gate3_bf16_vs_cpu": true, "gate5_same_token": true, "sampler_fixtures": true},
"outcome_rows": 6, "placed_ids": {"smoke-0": {"O": 4844, "O2": 4844, "S": 1987, "T": 4844, "W": 13428},
"smoke-1": {"O": 13428, "O2": 13428, "S": 1987, "T": 4844, "W": 13428},
"smoke-2": {"O": 1987, "O2": 1987, "S": 1987, "T": 4844, "W": 13428},
"smoke-3": {"O": 30022, "O2": 30022, "S": 1987, "T": 4844, "W": 13428}},
"premise": "not run",
"verdicts": {"179.1": "unread", "179.2": "unread", "179.3": "unread", "179.4": "unread",
"179.5": "unread", "179.W1": "unread", "179.W2": "unread", "179.W3": "unread", "179.W4": "unread"}}
1 passed
```

The test asserts, besides the exit code: every trace has a cut; each arm's recorded
`placed_id` is the tokenizer's id for that arm string with the row's leading form
(` Wait` 13428, ` So` 1987, ` Then` 4844); O and O2 place the original id; O2's
`generated_ids` equal O's token for token (Gate 5); the row whose original word is
`then` gives O and T identical continuations under the shared seed, and likewise for the
`wait`/`so` rows (the design's reason for reporting those rows separately); every row has
a rank ≥ 1 and a probability in [0,1]; the score's first outcome row is the premise row
and all nine verdicts are `unread` because a 4-trace smoke is not the registered run
(fold r1, finding 1) and four-token continuations cannot establish a bar. Gate 3 on the
smoke is the degenerate CPU float32-vs-float32 path; the separate
`test_gate3_bf16_against_float32_reference` runs the real comparison with a bf16 copy and
a float32 reference on random logits spread past the 0.12 margin, with at least one
confident row and agreement on all of them.

## Exact commands

```
cd /home/elisepc/green/worktrees/ab-part179-design-2026-12-02

# 1. The whole test suite (51 passed).
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part179/test_part179.py -q -p no:cacheprovider

# 2. The tiny-model smoke, with its printed summary.
/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest \
    part179/test_part179.py::test_tiny_qwen35_smoke_cut_run_score_and_gate5 -q -s -p no:cacheprovider

# 3. Small real-rig pilot: the first 16 R8 traces, all arms and O2, ids/validity only.
#    (No text is printed by the runner; it writes ids and metadata.)
/home/elisepc/neuron-probe/.venv/bin/python -I part179/run179.py \
    --device xpu --limit 16 --out results/part179/pilot

# 4. The registered run (200 R8 traces, batch 16, 512 new tokens).
/home/elisepc/neuron-probe/.venv/bin/python -I part179/run179.py \
    --device xpu --out results/part179/eager

# 5. Score it. Point --tokenizer at the cached 0.8B snapshot used for the run.
/home/elisepc/neuron-probe/.venv/bin/python -I part179/score179.py \
    --run results/part179/eager --out results/part179/eager/score.json \
    --tokenizer /mnt/e/neuron-probe/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17
```

`--limit N` keeps the first N traces in file order and marks Gate 2's 150-of-200 yield
check not applicable; without `--limit` the runner loads all 200 and applies it. The
runner writes `arms.jsonl` (one row per problem and arm, with `prefix_ids`, placed id,
rank, probability and generated ids) and `run_summary.json` (counts, skipped kinds, gates,
config, the registered-run flag and both design hashes); the scorer reads both. A
`--limit` run, and any run recording fewer than 200 traces, scores nine `unread`.

Reader stages (fold r1; no real call is made in this build):

```
# 6. Premise check, calibration, then the 800-item reader outcome (live readers; keys from
#    OPENCODE_GO_API_KEY and ~/.anthropic-credits.env).  --dry-run writes the draws only.
/home/elisepc/neuron-probe/.venv/bin/python -I part179/reader179.py \
    --stage all --run results/part179/eager --out results/part179/readers \
    --tokenizer /mnt/e/neuron-probe/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17

# 7. Score with the premise labels and reader outcome (or omit either; score.json says
#    "not run" / "not collected").
/home/elisepc/neuron-probe/.venv/bin/python -I part179/score179.py \
    --run results/part179/eager --out results/part179/eager/score.json \
    --premise-labels results/part179/readers/premise.json \
    --reader-outcome results/part179/readers/reader_outcome.json
```

### Pilot note

The original Size line ("the 16 problems Part 178 excluded") could not run: the cut is
defined only on a trace, and those problems have no R8 trace. Amendment 1 replaces it with
the first 16 R8 rows, which Command 3 runs with all four arms plus O2; the full run
regenerates none of them (Gate 5's O rows are reused) and only the full run's rows are
scored.

## What was not done

- No real generation, no real cut, no outcome computed on the real R8 traces.
- No real weights were loaded: only the cached tokenizer/config for the smoke.
- No real reader call: `reader179.py` is built and tested with stubbed transports only.
  The premise row, the calibration and the two-reader outcome are wired into `score179.py`
  and are reported as `not run` / `not collected` until the live stages are run.
- No commit, no edit to the design, no edit outside `part179/`.
