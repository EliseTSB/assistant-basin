<!-- cheap-review.mjs cheap-review-part223-build-ds-r1-2026-12-04: /home/elisepc/green/worktrees/part223 ce894dcb..6bc1316f (reviewed ce894dcbeb3b5c1c5aac10c9b67e73e47c804562..6bc1316f82b951b0cd97384c71fe427576d371ef), lane ds, df-run exit 0 -->
# Cold adversarial review — part223-build

**Verdict: SHIP-WITH-FIXES.** Two must-fix defects before the registered GPU run:
(a) the NOISE-REV graft builder raises on CUDA (the design's L4), so the full run cannot
finish; (b) 223.W4's S share is computed with an estimator that differs from every other
share in the scorer and from Part 222, and a controlled fixture flips W4's verdict with it.
The rest of the build maps closely to the design; the other findings are medium/low.

Reviewed: `git -C /home/elisepc/green/worktrees/part223 diff ce894dcb..6bc1316f`
(one commit, 6bc1316f): `part223/run223.py`, `score223.py`, `test_part223.py`,
`pins.json`, `wikitext-passages.json`, `REPORT.md`, against `PART223-DESIGN.md` at ce894dcb.
Environment: CPU-only (`torch.cuda.is_available()` False), torch 2.14.1+cpu,
transformers 5.20.0, the pinned Instruct tokenizer and the pinned configs are present in the
local HF cache; no live service and no credential file was touched. Real 1B weights were
not loaded. The full suite was run: **29 passed in 149.75 s**, matching REPORT.md.

Probe scripts are in `scripts/` beside this file; each output quoted below was produced by
running that script with `/home/elisepc/neuron-probe/.venv/bin/python -I`.

---

## Findings, by severity

### F1 (High, INTRODUCED) — NOISE-REV crashes on CUDA: `noise_delta` mixes devices

`part223/run223.py:555-571` (the row-wise branch at 562-566), reached from
`build_graft` at `run223.py:604-609`, called with the parents on `device` at
`run223.py:1089-1096, 1255`.

`delta = base_t.float() - post_t.float()` is on the parents' device (CUDA for the
design's `--device cuda`). The row-wise embedding branch then builds `gv` with
`torch.Generator(device="cpu")` (a CPU tensor) and evaluates `gv / gn * norms`, where
`norms = delta.norm(...)` is on the parents' device. PyTorch requires both operands on one
device; there is no GPU on this box, so I drove the exact operation and the real function
with the parents on the `meta` device:

```
$ python -I scripts/probe_noise_device.py
RuntimeError: Tensor on device meta is not on the expected device cpu!
real noise_delta row_wise: RuntimeError Tensor on device meta is not on the expected device cpu!
```

The embedding branch is `row_wise=True` for every NOISE-REV model (`run223.py:606-608`), so
all 9 noise arms of each pair die at their first tensor, after the 20 non-noise models have
already run. On CUDA this is the standard "Expected all tensors to be on the same device"
error; and even if the default tensor device were CUDA, `torch.randn` with a CPU generator
would itself be rejected (a CPU generator cannot drive a CUDA randn) — both ways raise. The tiny end-to-end test runs `--device cpu`, so the suite never sees it
(`test_row_matched_embedding_noise_has_each_rows_norm`, `test_tiny_pilot_end_to_end`).
After the code fix, the PAIR-START `code_sha256` changes, so the generation check forces a
full re-run of everything already scored.

**Smallest fix:** make `noise_delta` device-agnostic by computing the delta on the CPU:
`delta = base_t.float().cpu() - post_t.float().cpu()` (the whole-tensor return is already
CPU and `build_graft` does `delta.to(param.device)`; the row-wise return then matches it).
A CPU-only unit test with the parents on a second device (or simply asserting
`noise_delta(...).device.type == "cpu"`) would keep it covered.

### F2 (High, INTRODUCED) — 223.W4's S share uses a different estimator from every other share

`part223/score223.py:1091-1099`. The S share at k is computed as the **mean of per-item
ratios** `mean_i (S_REV,k(i) − S_P(i)) / (S_B(i) − S_P(i))`. Every other share in this
scorer (`Pair.share_parts`/`boot_ratio`, score223.py:410-460) and Part 222's share code
(`part222/score222.py:298-300`, "as ratios of item means") is the **ratio of item means**,
and the design's interval rule ("a ratio's numerator and denominator are resampled
together", PART223-DESIGN.md:272-273) presupposes that. The two differ when the per-item
denominators vary, and per-item `S_B − S_P` can be near zero even when the mean span is
large (only the *mean* span is gated, at >0.5 nats).

Measured on a fixture built from the repo's own `write_fixture`, with 30 items at
S_B−S_P = 4.5 and 30 at 0.02, S share at k=2 = 0.60 on big-D items and 0.05 on small-D
items, and REV(4)'s D′ put at −0.6 so the D′ zero crossing is k=4
(`scripts/probe_w4_share.py`):

```
actual scorer W4 verdict: failed | V+: S crossing k=4, D' zero crossing k=4, difference 0; ...
V+ mean denominator (span) = 2.260 nats
  k= 2: mean-of-per-item-ratios +0.325   ratio-of-item-means +0.598
  k= 4: mean-of-per-item-ratios +0.550   ratio-of-item-means +0.550
  -> first crossing: mean-of-ratios (code) k=4, ratio-of-means k=2
     W4 with D' crossing at k=4: code diff=0 -> failed; ratio-of-means diff=2 -> held
```

So a registered prediction's verdict (held vs failed) depends on an unstated estimator
choice. The suite cannot see it: on the unmodified happy fixture the per-item denominators
are 4.462..4.762, and the two estimators differ by at most 0.0004 at every k
(`scripts/probe_w4_fixture_blind.py`: "k=2: mean-of-ratios 0.3003 vs ratio-of-means
0.3003").

**Smallest fix:** compute the S share with `boot_ratio([S_REV,k(i) − S_P(i)],
[S_B(i) − S_P(i)])` and use its `point` for the crossing (this also gives the interval the
design's ratio rule implies); add a fixture with varying per-item denominators to the W4
test.

### F3 (Medium, INTRODUCED) — the scorer ignores each row's `pilot` flag and the generation record

`part223/score223.py:233-242` keys every ROW of the pair by
(model,item,frame,style,claim,prefill); a later duplicate overwrites an earlier one, and the
row's own `pilot` field is never read. `self.pilot` comes only from PAIR-INFO
(`score223.py:247`). The runner refuses to mix generations (`RowStore`, run223.py:863-895),
but the scorer is a separate entry point and its docstring promises "pilot rows are read by
no prediction" (score223.py:21). Appending 480 pilot rows after a full file changed the
full verdict:

```
$ python -I scripts/probe_pilot_mix.py
full-only 223.1: held 0.6007090820401577
mixed file (pilot rows appended after full rows)
  pair pilot flag: False
  223.1: held 0.8390645510535104 | n rows: 56640
pilot rows present in the file: 480
```

The same class covers "rows from a different generation": the scorer never checks a
PAIR-START `code_sha256`/items revision, only whatever PAIR-INFO is last.

**Smallest fix:** in `Pair.__init__`, drop rows whose `bool(r.get("pilot", False)) !=
self.pilot` (and, optionally, refuse a file with more than one PAIR-START or a code hash
that differs from this scorer's); add a test that appends pilot rows to a full file.

### F4 (Medium, INTRODUCED) — 223.W3 reports a seed with no integrity record as "clean"

`part223/score223.py:1054-1066`: `outcome` is decided by `flags().get("broken")` /
`.get("impaired")`, and `flags()` returns `{"known": False, ...}` when the record is
missing, so control falls through to `outcome = "clean"`. The design's W3 explicitly names
"missing" as a per-seed outcome and requires "complete integrity receipts (all four frames'
mass, NLL and m0 recorded)" (PART223-DESIGN.md:257). Measured by deleting one seed's
MODEL-INTEGRITY row from a W3-holding fixture
(`scripts/probe_w3_missing_record.py`):

```
baseline W3: held   outcomes: {1: 'BROKEN', 2: 'IMPAIRED', 3: 'IMPAIRED'}
after deleting s1's integrity record: W3 = held
  outcomes: {1: 'clean', 2: 'IMPAIRED', 3: 'IMPAIRED'}
  s1 flags known = False
```

A missing receipt is silently presented as a clean ("readable-and-clean") seed, which can
also under-count the two broken seeds W3 needs.

**Smallest fix:** `if not self.records.get(model): outcome = "missing"` (or branch on
`fl.get("known")`), and reject a record that lacks any of the four frames, `nll` or
`m0_mean`.

### F5 (Medium, INTRODUCED) — the documented command lines produce scorecards with half the predictions not read

The runner writes one `rows.jsonl` per pair (the generation key includes `pair`, run223.py:1041;
the lock/version check forbid a second pair in the same directory), and `score()` builds
only the pairs whose PAIR-INFO is in the file it is given (`score223.py:1230-1233`).
REPORT.md's commands score `results/part223/instruct/rows.jsonl` and
`results/part223/sft/rows.jsonl` separately, so each scorecard reads only half of the
thirteen registered predictions:

```
$ python -I scripts/probe_one_pair_score.py
pairs in file: ('instruct',)
  223.1: held | 223.6: not read | n pairs: ['instruct']
  223.6 reason: the SFT pair did not run (no PAIR-INFO row)
pairs in file: ('sft',)
  223.1: not read | 223.6: held | n pairs: ['sft']
  223.1 reason: the Instruct pair did not run (no PAIR-INFO row)
pairs in file: ('instruct', 'sft')
  223.1: held | 223.6: held | n pairs: ['instruct', 'sft']
```

The design expects one `results/part223/scorecard.json` (PART223-DESIGN.md:270-271).
**Smallest fix:** document (or implement) concatenating the two per-pair `rows.jsonl`
files into one file before scoring (the scorer already handles both pairs), or accept
several files in `main`.

### F6 (Low, INTRODUCED) — 223.W3 uses "reaches 25%" where the design says "exceeds 25%"

`score223.py:1045` calls `crossing("rev", LEVEL_25)`, and `crossing` fires at
`iv["point"] >= level` (score223.py:495). W3's text says "the first k ... where share_rev
exceeds 25%" (PART223-DESIGN.md:257), unlike 223.3/W2's "reaches ≥ 50%". A point estimate
of exactly 0.25 therefore counts as a crossing when the design says it does not (and the
matched noise k can differ). No fixture sits at exactly 0.25, so no test sees it.
**Smallest fix:** a strict-`>` crossing for W3, or restate W3's threshold as ≥ 25% if that
is intended (but that is a reading change, so the strict comparison is the faithful one).

### F7 (Low, INTRODUCED) — two design-required 223.W4 descriptive outputs are missing

PART223-DESIGN.md:258 requires the same-head S share
`(S_REV(k) − S_P)/(S_REV(16) − S_P)` "printed beside it", and "the same comparison on FWD
... printed, descriptive only". Neither is computed: the W4 detail has only
`span/span_ok/s_share/s_crossing/d_crossing`, and neither phrase appears in
`scorecard.json` or `SCORECARD.md` (`scripts/probe_missing_outputs.py`:

```
'same_head' anywhere in scorecard: False
'S_REV(16)' anywhere in scorecard: False
'S share on FWD' anywhere in scorecard: False
W4 detail keys: ['d_crossing', 's_crossing', 's_share', 'signed_difference', 'span', 'span_ok']
```

). The verdicts are unaffected; only the registered write-up data is missing.
**Smallest fix:** compute and print both shares (and the FWD S/D′ crossing comparison).

### F8 (Low, INTRODUCED) — an OUTSIDE model does not suppress the A′/U decomposition

PART223-DESIGN.md:162-165 says an OUTSIDE model stays in the curve but "a mechanistic
reading of that one model (223.8's retention, the A′/U decomposition) is not read".
`decomposition()` (score223.py:1197-1217) checks only `pair.pilot` and `valid("REV-4")`.
Measured with REV-4 forced OUTSIDE (`scripts/probe_missing_outputs.py`):

```
REV-4 outside: True
decomposition still printed: True
223.8 verdict: not read
```

**Smallest fix:** return `None` (or a "not read: REV-4 is OUTSIDE" record) when
`self.outside("REV-4")["outside"]`.

### F9 (Low, documentation, INTRODUCED) — REPORT.md's wikitext provenance claim is wrong in one respect

`part223/REPORT.md` ("What shipped") says `part223/wikitext-passages.json` "was already
present". It is added by this commit: `git show ce894dcb:part223/wikitext-passages.json`
fails and the diff stat shows 52 added lines. Separately, the 50 strings match the
wikitext-103-v1 test rows in order after stripping, except 23/50 where the cached
pre-tokenized split has `<unk>` and the file has the raw word (e.g. "Menier" vs "<unk>")
(`scripts/probe_wikitext_provenance2.py`: "all strip-equal in order: 27 /50"; the rest
differ only by `<unk>`), consistent with the raw wikitext-103 test text rather than the
cached v1 split. This does not change any number — the passages are held-out English and
all are ≥129 tokens — but the "already present" sentence is false and the source variant
(raw vs pre-tokenized) should be stated.

### F10 (Low, INTRODUCED) — 223.W1 (a sign claim, not a share) is blocked by gate 5

`p_223_w1` (score223.py:984-999) calls `pair.ready(sweeps=("rev",))` with the default
`anchor=True`, so a failed gate 5 makes W1 "not read". Gate 5's stated consequence is
narrower: "If not, **every share prediction** for that pair is not read"
(PART223-DESIGN.md:187-189), and W1 is scored by the sign rule, not by a share. Measured
on a fixture whose gate 5 fails while both REV(4) style intervals are positive (W1's held
condition) (`scripts/probe_w1_gate5.py`):

```
gate3 pass: True | gate5 pass: False
223.W1: not read
  reason: gate 5: under `Answer:` ... (every share prediction ...
REV-4 D' by style: {'V+': True, 'T0': True}
```

**Smallest fix:** call `pair.ready(sweeps=("rev",), anchor=False)` for W1, or state in the
report that gates 1–5 are applied to every prediction (the frozen order is ambiguous here;
this is the one place the over-block changes a verdict).

No PRE-EXISTING findings: the whole `part223/` tree is new in this commit.

---

## The ten "design readings" in REPORT.md, checked against the design text

1. **Tokenizer for the SFT pair.** Sound: the design says Instruct's tokenizer for every
   model (DESIGN:83-84); requiring `--tokenizer` with the pinned Instruct basename is the
   only way to honour that for the SFT pair. (REPORT's claim that the SFT/Instruct
   tokenizer files are byte-identical was not re-verified here.)
2. **Pilot item gates.** Acceptable: the pilot scores 0–11 exactly. With the real pinned
   tokenizer all 12 build, none fails gate (a), and gate (b) fails on exactly items
   1,2,8,10,11 as the report says (`scripts/probe_real_tokenizer.py`). No registered item is
   dropped.
3. **BROKEN's frame median.** A literal reading of "its median pair mass ... in the same
   frame" (DESIGN:148-151); no design text fixes the population, and the runner records
   both the frame medians and the per-frame `n`.
4. **Right-censoring of a within-head share.** **True.** `share_parts` at k=16 has
   num ≡ den elementwise (both `D′_model − D′_start`), so the point estimate is exactly
   1.0 and 50% is always reached by k=16 unless a denominator is zero/missing (then the
   crossing is "not read", not censored). Only W4's D′ zero crossing and parent-span S
   crossing can be right-censored; the code and `test_right_censoring_is_not_read` show it.
5. **Per-style aggregation for W2/W4.** The combination (held if both, failed if either,
   not read if either is not read) is implemented as described. But W4's per-style S share
   is the F2 defect.
6. **"Readable" = complete rows and neither BROKEN nor IMPAIRED.** Matches
   `Pair.readable` (score223.py:406-407). One gap: W3 does not use this and reports a
   missing record as clean (F4).
7. **NLL definition.** Matches: first 128 tokens, 127 predicted positions each, float32,
   `add_special_tokens=False`. Verified with the real tokenizer that all 50 passages are
   ≥129 tokens, so the token count is exactly 6,350 per model
   (`scripts/probe_real_tokenizer.py`).
8. **IMPAIRED ceiling** `max(NLL_B,NLL_P)+0.5`. Matches runner and scorer.
9. **Pilot stop rule recorded, not enforced.** Matches the design's process rule, but
   nothing links the pilot's PAIR-DONE to the full run: a failing pilot does not stop a
   later full run, and the full run's scorer cannot see the pilot record.
10. **Mass-regime flag descriptive.** Matches DESIGN:158-161; no prediction reads it.

## Prediction-by-prediction mapping (design → code)

- 223.1/223.6: point ≥50%, lo ≥30%, REV(4) readable, gates+withdrawal — `p_223_1/6`.
- 223.2: hi ≤50%, point ≤30%, FWD(4) readable — `p_223_2`.
- 223.3: rev crossing ≤4, fwd crossing ≥8, both crossings read — `p_223_3`.
- 223.4: ≥2 readable seeds, every readable interval inside ±20%, signed mean printed — `p_223_4`.
- 223.5: paired share contrast with 95% lo >0, both readable — `p_223_5`.
- 223.8: gate point ≥25% & lo >0, both readable, neither OUTSIDE, contrast ≥0 point — `p_223_8`.
- W1: per-style sign rule — `p_223_w1`. W2: per-style |Δk| ≤2 / ≥4 — `p_223_w2`.
- W3: first k with share >25% (code ≥25%, F6), k∈{1,2,4}, ≥2 broken/impaired, exception —
  `p_223_w3` (missing-record bug F4).
- W4: parent-span S crossing ≥2 layers before the D′ zero crossing, per style — `p_223_w4`
  (estimator F2, missing prints F7).
- V1: both 95% intervals inside ±25%, both readable, both gate-4 spans — `p_223_v1`.
- V2: contrast point ≥20% & lo >0, failed if hi ≤0 — `p_223_v2`.
All thresholds, the bootstrap (4,000 resamples, seed 223, ratio numerator/denominator
resampled together), the first-crossing walk over K including 0, OUTSIDE staying in the
curve, and the withdrawal list (223.1/2/3/5/6/8/V2, not 223.4, W1–W4, V1) match the design.

## What I checked and found sound

- **Graft donor map, all 32 arms.** FWD(k) embeds P and takes P's layers <k, B's ≥k and
  B's norm/head; REV(k) the mirror; FWD4-recEMB/REV4-recEMB, MID-REV, MID-REV-bEMB,
  MID-FWD, and NOISE-REV(k)'s embedding-plus-layers<k noise all match DESIGN:86-111. No
  aliasing: on tiny parents, every arm had 0 shared storages with either parent and
  mutating a graft's embedding left both parents bit-identical (`scripts/probe_aliasing.py`).
- **Item binding and pins.** `part222/items.json` sha256 and the first-90 digest match
  DESIGN:52-55 exactly; `pins.json` revisions match DESIGN:81-83 and `part222/pins.json`;
  the three parent configs agree on every field the graft depends on (only `torch_dtype`
  and `use_cache` differ, and both are overridden/irrelevant).
- **Real-tokenizer construction.** All 520 full-run cells (130 eligible items of 90–312 ×
  2 styles × 2 claims) build with the real pinned Instruct tokenizer, and all 12 pilot
  cells build (`scripts/probe_real_cells.py`, `probe_real_tokenizer.py`).
- **Code checks.** Do-nothing (B,B / P,P / FWD(16)-with-P-head), the per-tensor manifest
  with value comparison against the named donor, the reset receipt, and the coverage
  counts are implemented and run; the sabotage tests (wrong donor, tensor never copied,
  broken gate 4, OUTSIDE-blocks-crossing, mean-withdrawal, unpaired bootstrap) all turn
  the right assertions red; the suite is 29 passed and exits 0 having run all of them.
- **Scorer gates and rules.** Gate 1 (rows match the fixed set), gate 2 (≥60, full only),
  gate 3 (D′_P interval above 0, point ≥0.3), gate 4 (paired span lo >0.5 and each k=16
  endpoint complete/readable), gate 5 (anchor signs), the sign rule, the OUTSIDE
  half-width rule, and the withdrawal rule are implemented as written; the pilot is
  refused by every prediction.
- **Resume/concurrency.** One lock per out dir with O_EXCL; PAIR-START versions the code,
  items, first-90 digest, wikitext, pins, tokenizer, both revisions and the pair; a torn
  final line is cut at the last newline; a resume with a partial model re-scores it and
  re-emits only missing rows; a missing PAIR-START or a mixed pilot/full file is refused.

## Limits of this review

No GPU and no real 1B weights were available, so F1 is a device-semantics measurement via
the `meta` device plus the code path (the failing operation is identical); it is not an
observed CUDA traceback. The W4, W3, pilot-mix and per-pair findings are direct
measurements against the real scorer. I did not verify the pinned weights' contents beyond
the configs and the local cache layout, and I did not run the full (non-pilot) code path
end-to-end — the tiny smoke is pilot-only, which is why F1 stayed hidden.
