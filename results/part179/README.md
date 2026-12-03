# Part 179: Placing `Wait` mid-thought does not raise later `wait`s in Qwen3.5-0.8B

At a fixed cut in 200 of Qwen3.5-0.8B's own MATH-500 thinking traces, we placed one token and let the model continue for 512
tokens. The model wrote about as many later `wait` openers after a placed `Wait` as after its own word at that point
(ratio 0.96, 95% interval 0.85 to 1.08), and as after `So` or `Then`. The share of numbers in the next 64 tokens that
already appear in the prefix (the problem statement or the generated trace before the cut) was 0.93 to 0.96 in every
arm. Both of my main predictions failed. Weaver's
prediction that number reuse would not move held.

~~~text
late wait openers per problem (after the first 64 generated tokens), by placed token
O  1.630  ██████████████████████████████   (the model's own word at the cut)
W  1.565  █████████████████████████████    (Wait)
S  1.515  ████████████████████████████     (So)
T  1.550  █████████████████████████████    (Then)
~~~

The bars use a shared scale. Source: `readme_numbers.py` over `score.json`, `outcome_table[outcome = late wait count].late_wait_mean_per_problem`.

Scope: one model (Qwen3.5-0.8B, revision `2fc06364`), MATH-500, one cut per trace at a fixed rule, a presence penalty of
1.5 in every arm, `eager` attention on the Arc A770 in bf16. Design: [PART179-DESIGN.md](../../PART179-DESIGN.md)
(v4.6, Amendments 1 to 4, all registered before any generation).

## Premise first

Before any arm was read, DeepSeek V4.1 Flash rated 40 shared prefixes (drawn with seed 179), blind to arm and
continuation: is this a coherent partial solution of the problem? **37 yes, 3 no, 0 unclear.** By the registered rule
(at least 20 yes), coherence at the cut is established. Source: `readers/premise.json`; `score.json`, `premise`.

## Predictions

| # | Registered prediction | Result | Verdict |
| --- | --- | --- | --- |
| 179.1 | `late wait count` in `W` over `O`: held if the point ratio is at least 1.25 and the 95% lower bound is above 1.0; failed if the upper bound is below 1.25 (medium) | 0.960; 0.851 to 1.076 | failed |
| 179.2 | `W` over `S` and `W` over `T` both meet 179.1's held rule; failed if either upper bound is below 1.25 (medium) | `W`/`S` 1.033 (0.901 to 1.194); `W`/`T` 1.010 (0.881 to 1.151) | failed |
| 179.3 | `late wait count` in `S` over `O`: held if the interval lies inside [0.67, 1.5] (medium) | 0.929; 0.821 to 1.045. The interval includes 1.0 | held |
| 179.4 | `old-number share` in `W` minus `O`: held if the point difference is at least 0.10 with the lower bound above 0; failed if the upper bound is below 0.10 (low) | +0.015; −0.011 to 0.039 | failed |
| 179.5 | `old-number share` in `T` minus `O`: held if the interval lies inside [−0.10, 0.10] (medium) | −0.001; −0.020 to 0.017. The interval includes 0 | held |
| 179.W1 | Weaver: `W` over `O` at least 1.25; failed if the interval lies entirely below 1.25 | 0.960; 0.851 to 1.076 | failed |
| 179.W2 | Weaver: `W` over `S` above 1.0 by a smaller margin than `W` over `O`. Frozen rule: failed if the `W`/`S` interval lies inside [0.9, 1.1] (checked first); held if its lower bound exceeds 1.1 and the `W`/`O` point minus the `W`/`S` point is at least half the `W`/`S` interval width; otherwise inconclusive | `W`/`S` 1.033 (0.901 to 1.194); `W`/`O` 0.960 | inconclusive |
| 179.W3 | Weaver: `old-number share`, `S` minus `T` above 0. Failed if it is at most 0 | −0.009; −0.030 to 0.012 | failed |
| 179.W4 | Weaver: `old-number share` in `W` minus `O` below 0.10. Failed if at least 0.10 with the lower bound above 0 | +0.015; −0.011 to 0.039 | held |
| 179.A1 | Amendment 1: the pilot uses the first 16 `R8` rows and is read for gates, ids, drops and timing only | record of the change | not tested (a record, not a prediction) |
| 179.A2 | Amendment 2: positions are 1-based, so the cut floor "generated position 512" is 0-based index 511 | record of the change | not tested (a record, not a prediction) |
| 179.A3 | Amendment 3: clerical; adds the template's sections from what the design already states | record of the change | not tested (a record, not a prediction) |
| 179.A4 | Amendment 4: Haiku 5.5 runs without `temperature`; the calibration sentence is the one at the cut, not the preamble | record of the change | not tested (a record, not a prediction) |

Source for this table: `score.json`, `predictions.<id>.verdict` and `.estimate`, printed by `readme_numbers.py`. Ratios
are each arm's mean count per problem over the comparator's; intervals are 2,000 paired bootstrap resamples over
problems (seed 179), order statistics as registered. 179.W2 is inconclusive, not failed, because the `W`/`S` interval's
upper bound (1.194) lies outside [0.9, 1.1], so the first step does not fire. Its point estimate does not support it
either: `W`/`O` is below `W`/`S`, which is the opposite of "a smaller margin than `W` over `O`".

## The arms

| Arm | Placed token | Late `wait` total | Late waits per problem | `wait` in the first 64 tokens | Old-number share (old / all) |
| --- | --- | ---: | ---: | ---: | ---: |
| `O` | the model's own word | 326 | 1.630 | 33 | 0.944 (1,185 / 1,255) |
| `W` | `Wait` | 313 | 1.565 | 19 | 0.959 (1,100 / 1,147) |
| `S` | `So` | 303 | 1.515 | 35 | 0.934 (1,173 / 1,256) |
| `T` | `Then` | 310 | 1.550 | 45 | 0.943 (1,191 / 1,263) |

Source: `readme_numbers.json`, `arms`. 200 problems per arm; `O`'s 200 are 184 main rows plus the 16 rows of the Gate 5
head. In 12 of 200 rows the model's own word at the cut was itself `wait`, so `O` and `W` place the same token there
(`score.json`, `descriptives.original_word`).

The first-64 column is description, not a verdict. After a placed `Wait`, the model writes fewer `wait`s in the next 64
tokens (19 against 33 to 45), which fits the presence penalty: the placed token counts as generated in every arm, so it
puts a penalty on its own id at once. I did not test that reading.

## What the presence penalty does to the read

The design expected the penalty to matter most where the trace had not yet used the `Wait` id (Muse's flag). Splitting
by whether the placed id already occurs in the generated prefix (description, from `score.json`,
`descriptives.late_wait_by_placed_id_in_prefix`):

| Arm | id already in prefix: n, late waits per problem | id absent: n, late waits per problem |
| --- | --- | --- |
| `W` | 171, 1.690 | 29, 0.828 |
| `O` | 60, 1.667 | 140, 1.614 |
| `S` | 127, 1.614 | 73, 1.342 |
| `T` | 31, 1.645 | 169, 1.533 |

The 29 `W` rows with no earlier `Wait` write about half as many late `wait`s. Those are also the traces that had not used
`wait` before the cut, so the split mixes the penalty with the trace's own habit, and there is no arm without the penalty.
This is not a verdict, and the design says a null in the absent rows alone is not read as the cascade failing.

## Reading rules applied

Under these conditions, forcing `Wait` at the cut did not raise how often this model writes `wait` openers in its next
448 scheduled positions by the registered 25% bar, compared with its own word, `So` or `Then` (`W`/`O` 0.96, 0.85 to
1.08: an increase of up to about 8% is not ruled out). It also did not move how many of the next 64 tokens' numbers are
already in the prefix (prompt or generated trace) by the registered 0.10 bar. The design forbids reading any of this as being about whether the model checks its work; the
measures are counts of a word and of digit strings. Nothing is claimed about what happens without the presence penalty,
and nothing about other models (Part 178's 4B result was inconclusive).

Hand reading (my own, of 3 problems drawn with seed 5, all four arms): every continuation reads as an ordinary next step.
After `Wait` the next sentence often re-checks the previous line (`Wait, $8+7 = 15$. Correct.`), and the other arms often
reach a `wait` of their own within a few lines (`So $x$ goes from ... (wait, no, ...)`). That is an impression from 12
continuations, not a measurement.

## Gates and run

All gates passed (`full/run_summary.json`, `gates`): 200 cuts from 200 traces (Gate 2 required 150), 0 placed ids dropped
(Gate 1), Part 178's sampler fixtures passed and the Arc's top token matched a float32 CPU reference on 16 of 16 confident
rows (Gate 3), and `O2` matched `O` token for token on 16 of 16 rows (Gate 5). Gates 4 (number reader) and 6 (scoring
context and window) are fixtures with deliberate breaks in `part179/test_part179.py`; 84 tests passed on the scored code
on 2026-12-02 (85 after the post-run kappa correction below). The pilot (16 rows, `pilot/`) was read for gates, ids, drops and timing only (Amendment 1). The
full run took 3,646 s; the design is recorded as amended (live SHA-256 `1475171b…`, registered v4.6 `28d4e9c6…`).

The pilot's `run_summary.json` records the design as unamended. That run did not copy the design file to the GPU job
folder, so the runner fell back to the registered hash. The full run copied it and records the live hash.

Reader outcome: not collected. On the registered split (`revisits` versus not), the two readers (DeepSeek V4.1 Flash
and Haiku 5.5) agreed on 32 of 40 calibration sentences, kappa 0.560 against a bar of 0.60
(`readers/calibration-kappa-corrected.json`). Amendment 4 records why the first calibration run was rerun.

**Correction after the run (cold check r1, finding 1).** The calibration run itself recorded kappa 0.286
(`readers/calibration.json`): `cohen_kappa` counted exact three-label agreement (27 of 40) against an expected agreement
computed on the binary split, so neither the registered statistic nor a three-category kappa. It was fixed in
`part179/reader179.py` with a test that goes red on the old code, and the kappa was recomputed from the stored labels by
`readers/kappa_corrected.py`, with no reader called. The decision is the same either way: 0.560 is below 0.60, so the
reader outcome is not collected.

## Rescore it yourself

The scorer needs Python 3.10 or later and `transformers` (it decodes token ids with Qwen3.5-0.8B's tokenizer, which it
downloads from Hugging Face at the pinned revision `2fc06364715b967f1860aea9cf38778875588b17`; no model weights, no GPU).
The whole repository is several GB, so check out only what the scorer imports:

```
git clone --filter=blob:none --sparse https://github.com/EliseTSB/assistant-basin.git
cd assistant-basin
git sparse-checkout set part177 part178 part179 results/part179
pip install transformers
python3 -I part179/score179.py --run results/part179/full --premise-labels results/part179/readers/premise.json --out results/part179/score.json
git diff --exit-code results/part179/score.json
```

Check that the scorer exits 0 before trusting the diff: if it fails before writing, `score.json` is unchanged and `git
diff` still prints nothing. `git diff --exit-code` prints nothing and exits 0 when your `score.json` is byte-identical
to the published one. I ran exactly this in a fresh sparse clone on 2026-12-02. The first try failed on the missing
`part177` folder (now in the list above), and the second differed only in one field, the design file's absolute path.
The scorer now records that path relative to the repository root, and `score.json` was regenerated with no other change.

## Files

- `full/arms.jsonl`, `full/run_summary.json`: every generation and the run's gates.
- `pilot/`: the 16-row pilot.
- `score.json`: every number and verdict, from `part179/score179.py`.
- `readers/premise.json`, `readers/calibration.json`: the premise labels and the reader calibration.
- `readme_numbers.py`, `readme_numbers.json`: the numbers in this README.

Cold check: DeepSeek V4.1 Flash (cheap-review, fresh reader with only the repo files), 2026-12-02, SHIP-WITH-FIXES with four findings, all folded in the commit that adds this line: the calibration kappa miscomputed (corrected to 0.560, decision unchanged); "old numbers" described as from the trace when the measure counts the whole prefix; the old-number range 0.93, not 0.94, at its low end; the reading sentence stronger than the failed rule. It recomputed every other number and re-applied all nine rules without a difference.
