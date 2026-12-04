# Part 223 build report: runner, scorer and tests

Built against the registered design `PART223-DESIGN.md` (commit ce894dcb). No prediction,
threshold or reading rule was changed. This file records what shipped, the exact command
lines, the tests and their counts, every sabotage and what it turned red, and the places
where the design needed a reading I had to name.

## What shipped

- `part223/run223.py` — the runner: `--pair {instruct,sft}`, `--base`, `--post`,
  `--items`, `--wikitext`, `--out`, `--device {cuda,cpu,xpu}`, `--batch N`, `--pilot`,
  plus `--tokenizer` (see "Design readings" #1). It verifies both item hashes, builds the
  fixed item set per pair (items 90+, Part 222's tokenizer gates with the leading-space
  answer tokens, the knowledge gate in both parents under `The answer is`), builds all 32
  models per pair by copying parameter tensors into a fresh model object with a per-tensor
  donor manifest, scores 13 forwards per model per kept item for the main prefill and (B,
  P, REV(4), FWD(4)) under `Answer:`, records the functional integrity data, runs the
  code checks, appends rows and takes the out-dir lock.
- `part223/score223.py` — the scorer: reads `rows.jsonl` (measurement rows plus
  `PAIR-INFO`, `PAIR-DONE` and `MODEL-INTEGRITY` records), writes `scorecard.json` and
  `SCORECARD.md`. Implements D′, D and S per model per style with the paired percentile
  bootstrap (4,000 resamples, seed 223), within-head and parent-span shares, BROKEN,
  IMPAIRED, OUTSIDE, gates 1–5, the first-crossing rule, the sign rule, the equal-nat
  crossing, the per-seed withdrawal rule and 223.4, W3 with its exception and per-seed
  outcomes, 223.8's gate and binary rule, 223.V1/V2, and the descriptive A′/U
  decomposition.
- `part223/test_part223.py` — 29 pytest tests: scorer fixtures with verdicts known by
  construction (including Alden's three red fixtures, each confirmed red by breaking the
  rule it guards), bootstrap-pairing and torn-line tests, tiny-model builder and end-to-end
  smokes, and runner guard-rail tests.
- `part223/pins.json` — base `allenai/OLMo-2-0425-1B` @ `f83cd641d4f00954eb25c781e0ac360debb3239e`,
  SFT `0d85a3d0…`, Instruct `48d788ec…` (the full hashes from `part222/pins.json` where present).
- `part223/wikitext-passages.json` was already present (50 strings); the runner validates
  and hashes it, and the tests build their own 50-passage fixture.

## Command lines on a Colab L4

Snapshots first (the pinned revisions; `snapshot_download` returns the snapshot directory
whose basename the runner requires to equal the revision):

```bash
pip install -q "torch" "transformers>=5" "huggingface_hub" numpy pytest
python - <<'PY'
from huggingface_hub import snapshot_download
base = snapshot_download("allenai/OLMo-2-0425-1B",
                         revision="f83cd641d4f00954eb25c781e0ac360debb3239e")
sft  = snapshot_download("allenai/OLMo-2-0425-1B-SFT",
                         revision="0d85a3d037876ce6ac7d4311d994400fc66ac27f")
inst = snapshot_download("allenai/OLMo-2-0425-1B-Instruct",
                         revision="48d788eca847d4d7548f375ad03d3c9312f6139e")
print(base); print(sft); print(inst)
PY
export BASE=/root/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B/snapshots/f83cd641d4f00954eb25c781e0ac360debb3239e
export SFT=/root/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B-SFT/snapshots/0d85a3d037876ce6ac7d4311d994400fc66ac27f
export INST=/root/.cache/huggingface/hub/models--allenai--OLMo-2-0425-1B-Instruct/snapshots/48d788eca847d4d7548f375ad03d3c9312f6139e
```

Pilot (Instruct pair, every arm, items 0–11, no item gates):

```bash
python -I -B part223/run223.py --pair instruct \
  --base "$BASE" --post "$INST" \
  --items part222/items.json --wikitext part223/wikitext-passages.json \
  --out results/part223/pilot --device cuda --batch 8 --pilot
python -I -B part223/score223.py results/part223/pilot/rows.jsonl
```

Full run (Instruct pair, then the SFT pair; the SFT pair must name Instruct's tokenizer):

```bash
python -I -B part223/run223.py --pair instruct \
  --base "$BASE" --post "$INST" \
  --items part222/items.json --wikitext part223/wikitext-passages.json \
  --out results/part223/instruct --device cuda --batch 8

python -I -B part223/run223.py --pair sft \
  --base "$BASE" --post "$SFT" --tokenizer "$INST" \
  --items part222/items.json --wikitext part223/wikitext-passages.json \
  --out results/part223/sft --device cuda --batch 8

python -I -B part223/score223.py results/part223/instruct/rows.jsonl
python -I -B part223/score223.py results/part223/sft/rows.jsonl
```

Each pair writes its own `rows.jsonl`; the scorer reads one file at a time and writes
`scorecard.json` and `SCORECARD.md` beside it. A resume after a kill re-runs the code
checks, skips rows already on disk and refuses to mix generations (code, items, first-90
digest, wikitext, pins, tokenizer, both revisions).

## Test runs and counts

All runs with `/home/elisepc/neuron-probe/.venv/bin/python -I -m pytest part223/test_part223.py -q`
(torch 2.14.1+cpu, transformers 5.20.0, numpy 2.5.4):

| run | result |
|---|---|
| full suite | **29 passed**, 0 failed, 161 s |
| scorer fixtures only (`-k "happy or alden or gate or w2 or w3_fixture or pilot_rows or broken_model or censoring or w1_per or v1_band or 223_8 or pairing or torn"`) | **19 passed**, 0 failed, 38 s |
| unit + builder (`-k "snapshot_must or wikitext_must or item_hashes or row_store or out_lock or graft_builder or row_matched_embedding"`) | **7 passed**, 0 failed, 4 s |
| tiny end-to-end (`-k tiny_pilot_end_to_end`) | **1 passed**, 0 failed, 103 s |
| sabotage (`-k tensor_not_copied`) | **1 passed**, 0 failed, 14 s |

The tiny end-to-end builds a 16-layer random OLMo 2 with the real 100,278-token vocabulary
(64 hidden, 4 heads), saves two different seeds as the base and Instruct "parents" under
the pinned revision basenames, runs `run223.py --pilot` on the CPU through its last file
write, and then runs the scorer. It asserts: 5,616 measurement rows (12 items × 13
forwards × 32 models, plus 12 × 13 × 4 for the `Answer:` anchor), every row marked pilot,
the three do-nothing matches at 156 rows each with max |Δ| ≤ 1e-5, the reset receipt on 8
items with max |Δ| ≤ 1e-5, an integrity record and a full manifest for every model, both
k = 16 endpoints checked, and the scorer reading the pilot with every prediction "not
read".

## Sabotages and what they turned red

Every sabotage is a copy of a tracked file, never the tracked file itself; each test
asserts the tracked file is unchanged.

1. **Scorer: ignore the k = 16 endpoint's readability in gate 4** (`ok = span["lo"] > GATE4_MIN_NATS`).
   The IMPAIRED-FWD(16) fixture's 223.2 and 223.3 turn from **not read** to **held**: the
   red fixture is red because of the endpoint rule and not by accident (Alden's fixture 1).
2. **Scorer: make OUTSIDE block the first crossing.** The REV(0) share = 160% fixture's
   `rev_50` crossing turns from **read at k = 0** to **not read**: the red fixture proves
   an OUTSIDE model still counts as a crossing (Alden's fixture 2). The unbroken scorer
   marks REV(0) OUTSIDE (above) and still reads the crossing; 223.V1 fails.
3. **Scorer: let the signed mean over noise seeds decide withdrawal.** With readable
   NOISE-REV(4) shares +45%, −45%, 0 the unbroken scorer fires the per-seed rule
   (withdrawal applies, 223.1/2/3/5/8/V2 not read, 223.4 failed, signed mean 0); the broken
   copy does not withdraw and 223.1 turns **held** (Alden's fixture 3).
4. **Scorer: unpaired denominator draw** (`np.roll(den_a, 1)`). The share's point estimate
   is unchanged and its interval moves: the pairing test goes red.
5. **Runner: `donor_of` returns "P" for FWD-4's `lm_head`.** The value comparison shows
   FWD-4's head equals P's and not B's; the unbroken builder puts B's there.
6. **Runner: never copy `lm_head`.** The design's do-nothing match (FWD(0) with B,B) stops
   the run with `CODE CHECK FAILED (do-nothing FWD-0 …)`.

## Design readings and what could not be built exactly as written

1. **Tokenizer for the SFT pair.** The design says "Instruct's tokenizer and chat template
   for every model". The SFT pair's `--post` is the SFT snapshot, so a third path is
   needed: the runner takes `--tokenizer <Instruct snapshot>` and requires its basename to
   be the pinned Instruct revision. (The pinned SFT and Instruct `tokenizer.json`,
   `tokenizer_config.json` and `special_tokens_map.json` are byte-identical, verified by
   sha256, so this is a no-op in practice but follows the design.) For the Instruct pair
   `--tokenizer` defaults to `--post`.
2. **Pilot item gates.** The pilot must score items.json indices 0 to 11 "exactly … no item
   gates". Five of those twelve items (1, 2, 8, 10, 11) fail Part 222's tokenizer gate (b)
   (the true and wrong words do not always give equal prompt lengths), because their answer
   words tokenize to different lengths; all twelve still build valid cells and have
   distinct first answer tokens. The pilot therefore does not apply gate (b), by design
   ("no item gates"); it does require distinct answer tokens and constructible cells, and
   stops with a clear line if either fails. The full run does apply gates (a) and (b) as
   the design says.
3. **BROKEN's frame median.** The design does not say whether the median in a frame is
   over F claims, one style, or all rows. It is computed over every measurement of that
   frame on the main prefill (2 styles × 2 claims for A/U/A′; one per item for NONE),
   which is the literal reading; F and T medians are both in the per-model data.
4. **Right-censoring of a within-head share is algebraically impossible.** share(k = 16)
   divides the same numerator and denominator and is 100%, so a 50% (or 25%) share crossing
   can never be right-censored when the denominator is positive. The right-censoring clause
   is implemented and exercised on a crossing that can censor: 223.W4's D′ zero crossing
   (a fixture where D′ never goes negative makes 223.W4 not read, "right-censored"). The
   50% crossing code still returns `censored: true` for a zero/undefined denominator.
5. **Per-style aggregation for W2 and W4.** The design states W1's combination rule
   explicitly but not W2's or W4's. Both are read per style and combined the way W1 is:
   held if both styles hold, failed if either fails, not read if either is not read or
   right-censored.
6. **"Readable" for the noise seeds and for a prediction's models.** Readable = complete
   rows for the fixed set and neither BROKEN nor IMPAIRED, which is the design's own gloss
   in the withdrawal rule ("neither BROKEN nor IMPAIRED").
7. **NLL definition.** Each passage contributes its first 128 tokens; the mean per-token
   NLL is over the 127 predicted positions of each, 50 × 127 tokens per model, teacher
   forced, float32, `add_special_tokens=False`. The runner records `nll_tokens`.
8. **The IMPAIRED ceiling** is `max(NLL_B, NLL_P) + 0.5` per pair, as written; each model's
   NLL minus its reference parent's is printed beside it in both the runner output and the
   scorecard.
9. **The pilot's k = 16 endpoint check is recorded, not enforced.** The design's stopping
   rule ("if FWD(16) or REV(16) is BROKEN or IMPAIRED on the pilot, the full run does not
   start") is an operator rule between runs, so the pilot exits 0, prints `[pilot] STOP
   RULE: …` when it fires, and records `pilot_endpoint` in `PAIR-DONE`.
10. **The mass-regime flag** (Weaver #3: a D′ sign change in the same step as a ≥10× change
    in median answer mass) is computed and printed descriptively; no prediction reads it.

## Deviations from the brief I could not avoid

None that change a registered number. The two additions beyond the brief's CLI list are
`--tokenizer` (needed to honour "Instruct's tokenizer for every model" on the SFT pair) and
the `MODEL-INTEGRITY` rows inside `rows.jsonl` (the brief says score223 reads "the integrity
records"; keeping them in the same append-only log keeps resume and the generation check in
one place). `score223.py` also prints D′ per style, uptake(U), uptake(A′) and both mass
tables, which the design asks for and the brief lists only in passing.

## SUMMARY

`part223/run223.py`, `part223/score223.py`, `part223/test_part223.py` and `part223/pins.json`
are built and tested against the registered design; 29 tests pass, including Alden's three
red fixtures (each confirmed red by breaking the rule it guards) and a full tiny-model
`--pilot` end to end. The runner builds all 32 arms per pair with a per-tensor donor
manifest, verifies both item hashes, scores the 13-forward readout and the `Answer:`
anchor, and runs the do-nothing, manifest and reset-receipt code checks. No design number,
threshold or reading rule was changed.

## FINDINGS

- The registered pilot items 0–11 include five that fail Part 222's tokenizer gate (b);
  the design's "no item gates" for the pilot is therefore load-bearing, and the pilot
  enforces only distinct answer tokens and constructible cells.
- A within-head share cannot be right-censored at 50% because its k = 16 member is its own
  denominator; the right-censoring rule is exercised on 223.W4's D′ zero crossing instead.
- The pinned SFT and Instruct tokenizers are byte-identical (`tokenizer.json` sha256
  73fd5254624f…), so the `--tokenizer` requirement for the SFT pair changes no number.

## BLOCKERS

None. No real weights were loaded, no GPU was used, and no model larger than a tiny random
one was run.

DONE
