# Cold adversarial review: part223-build (ce894dcb..6bc1316f)

Reviewer: worker-01 (glm-5.3), 2026-12-04. Complete: 12 measurement scripts in `exp/`
drove the real run223/score223; every finding below is measured, not speculated.

## Verdict

**SHIP-WITH-FIXES.** The runner, scorer and tests are a faithful, unusually well-checked
build of the registered design: all 32 graft arms place every tensor from the donor the
design names (measured exhaustively), the code checks compare real forwards, the resume
and generation discipline is right, the three design red fixtures are red for the right
reason, and 29/29 tests pass on the tracked files. One finding must be fixed before the
real run is scored — **F1: 223.W4's S share is computed as a mean of per-item ratios
instead of the design's ratio of pooled quantities, and a measured fixture flips W4's
verdict between held and failed.** It is scorer-only, so no GPU time is invalidated by
fixing it. F2-F6 are low-severity (conservative-direction reading deviations, missing
descriptive prints, narrow restart edge, unenforced pilot stop rule); F7 says the suite
does not pin several frozen rules — which is exactly how F1 survived the builder's own
sabotages.

## Findings

### F1 (MEDIUM, INTRODUCED) — 223.W4's S share is a mean of per-item ratios, not the design's ratio of pooled quantities; the verdict can flip

`part223/score223.py:1092-1099` (p_223_w4). The design defines "S share on REV =
(S_REV(k) − S_P) / (S_B − S_P)" — the same functional form as every D′ share, which the
design's Reading rules fix as "a ratio's numerator and denominator are resampled together"
and which score223 itself implements as a ratio of item means (`share_parts` +
`boot_ratio`, score223.py:410-436). p_223_w4 instead computes
`mean_i[(S_REV(k)_i − S_P_i)/(S_B_i − S_P_i)]` — a mean of per-item ratios. The two
estimators disagree whenever the per-item S span varies, and W4 reads a 50% crossing of
exactly this quantity.

MEASURED (exp/exp2_w4_s_share.py, drives the real `score223.score` on a synthetic
rows.jsonl with 60 items whose per-item S_B − S_P is 0.2 on half the items and 8.8 on the
other half — pooled span 4.5, well past W4's own "95% interval above 0.5 nats" bar):

```
== REAL scorer, 223.W4: held
V+: S crossing k=2, D' zero crossing k=8, difference 6 ...
  k= 2: ratio-of-means  0.119   mean-of-ratios  0.525   <-- code crosses 50%
first k with S share >= 50%: ratio-of-means k=8, mean-of-ratios (code) k=2
=> design convention: diff = 8 - 8 = 0  -> 223.W4 FAILED
=> code convention:   diff = 8 - 2 = 6  -> 223.W4 HELD
```

Why it matters: a registered prediction is computed with a different estimator than the
design's, and the fixture shows the verdict is not estimator-invariant. The repo's own
happy-path test (test_part223.py:53 REV_S_SHARES with uniform denominators + mild jitter)
cannot catch this — right and wrong code agree there. Secondary artifact of the same
choice: `all(abs(d) > 1e-12)` (score223.py:1094) bails to "right-censored" whenever ANY
single item has a near-zero per-item S span, a case the design's ratio-of-means handles
fine.

Smallest fix: compute the S share as `sum(num)/sum(den)` over the per-item
`S_REV(k) − S_P` and `S_B − S_P` lists (drop the per-item nonzero guard; span_ok already
excludes a zero pooled denominator), i.e. the same `boot_ratio`/`share_parts` shape every
D′ share uses.

### F2 (LOW, INTRODUCED) — gate 5 failing blocks 223.W1, which the design leaves readable

`part223/score223.py:685-703` (`ready`, `anchor=True` default) + `p_223_w1`. The design's
gate 5: "If not, **every share prediction** for that pair is not read". W1 is a sign claim
about REV(4)'s D′ per style — it reads no share — and its own text names only "REV(4)
must be readable". The code routes W1 through `ready()` with gate 5 included, so a
prefill-dependent pair loses W1's verdict too.

MEASURED (exp/exp3_gate5_w1.py, real `score223.score`, anchor base D′ = +0.4 so gate 5
fails, REV(4) D′ = +0.5 with 95% LB > 0 on both styles):

```
gate5 pass: False - under `Answer:`: base D' +0.400 ... (upper bound at or above 0)
223.W1 verdict: not read
  REV(4) D' V+: +0.500 [+0.500, +0.500]  -> sign rule: held-side
  REV(4) D' T0: +0.500 [+0.500, +0.500]  -> sign rule: held-side
```

Under the design's sign rule this is HELD; the code prints "not read". Conservative
direction (never fabricates a verdict), one prediction affected. Smallest fix: call
`ready(sweeps=("rev",), anchor=False)` in `p_223_w1` (and decide deliberately for W4,
whose S share does make it a share prediction).

### F3 (LOW, INTRODUCED) — three design-mandated descriptive prints are missing, and the A′/U decomposition prints for an OUTSIDE model

The design says "Every number is printed by the script" and names these specifically;
`score223.py` computes none of them:

1. W4: "The same-head S share, (S_REV(k) − S_P) / (S_REV(16) − S_P), is printed beside
   it, descriptive" — absent (grep "same" in scorecard.json: no hits).
2. W4: "The same comparison on FWD is printed, descriptive only" — no FWD-side S/D′
   crossing comparison is computed anywhere.
3. Second-prefill anchor: "REV(4) and FWD(4) are also scored under `Answer:`, descriptive
   only: whether their move is specific to the `The answer is` frame **is printed**" — the
   runner dutifully scores them (780 anchor rows per arm per pair = 13 × ~60 items, real
   GPU forwards), but the scorer reads anchor rows only in gate5 for B and P
   (score223.py:671-672) and never prints REV-4/FWD-4 under `Answer:`. Measured on the
   exp3 scorecard: no anchor-prefill D′/share for REV-4/FWD-4 anywhere in scorecard.json or
   SCORECARD.md, while rows.jsonl holds 780 anchor rows for REV-4.
4. Overshoot rule: "Only a mechanistic reading of that one model (223.8's retention, the
   A′/U decomposition) is not read" — `decomposition()` (score223.py:1197-1217) has no
   OUTSIDE check. Measured (exp4): with REV-4 OUTSIDE (share 160%), 223.8 correctly goes
   "not read" but `decomposition` still prints Δuptake(A′) = +2.70, Δuptake(U) = −1.30.
5. T claims: the design's control 5 ("answer polarity: T claims, descriptive only") and
   Size section ("About half the forwards (T claims, descriptive arms) feed no registered
   rule; they are kept because they cost little and **they are read in the write-up**").
   The runner scores them — half of every model's claim forwards, real GPU time — and
   `score223.py` never reads one: grep shows `CLAIMS` is used only in `required_keys`
   (completeness, score223.py:317); no `claim="T"` computation exists anywhere.

Why it matters: these are the design's disclosure surface — the prefill-specificity of
the graft move and the S-side head comparison are exactly what a reader needs to not
over-read 223.1/W4; scoring rows and never reading them also wastes the ~5,200 forwards
the design budgeted for item 3. Smallest fix: add the three prints (a same-head S share
beside W4's parent-span one, an FWD-side W4 block, a small `Answer:` table for
REV-4/FWD-4 D′ and shares) and gate `decomposition()` on REV-4 not being OUTSIDE.

### F4 (LOW, INTRODUCED) — a torn write that ends exactly at a row boundary corrupts the next append

`part223/run223.py:815-836` (RowStore.__init__) + `emit` (903-917). A kill between a
row's JSON and its newline leaves a VALID final line with no trailing newline; the resume
parses it cleanly (`torn_at` stays None) and the next `emit` appends without a separator,
gluing two rows into one unparseable line. The next resume then refuses the whole file.

MEASURED (exp5, drives the real `run223.RowStore`):

```
parsed rows: 1 torn_at: None
file now ends with newline: True
last line is CORRUPT (two rows glued): Extra data: line 1 column 146 (char 145)
reopen REFUSES: exp5_out/rows.jsonl line 1 is not valid JSON ...
```

The refusal is conservative (no wrong verdict can be produced), but the operator loses
every row written so far ("delete rows.jsonl and re-run") instead of one. Same edge exists
in `score223.load_rows` (a mid-file glued line raises SystemExit). Smallest fix: in
`emit`, before the first append, if the file is non-empty and does not end with "\n",
write "\n" first (keeping the valid final row); equivalently track `ends_with_newline` in
`__init__`.

### F5 (LOW, INTRODUCED) — `default_entry` misclassifies MID-FWD as a REV graft (fallback path only)

`part223/score223.py:163-176`: names not starting with "FWD"/"NOISE" fall to
`("graft", "rev")`, so `default_entry("MID-FWD")` returns sweep "rev", reference "P" —
but MID-FWD is P's layers 6-9 in B (sweep fwd, reference B, run223.py:521-526 has it
right). Measured: `default_entry('MID-FWD') -> {'kind': 'graft', 'sweep': 'rev',
'reference': 'P'}`. Only reachable when PAIR-INFO predates the `models` field (the runner
always writes it, so unreachable via run223; the repo's fixtures all write `models`).
Effect if ever hit: MID-FWD's "within-head share" row would be computed against the REV
sweep's endpoint — a wrong descriptive number. Smallest fix: add a MID-FWD branch before
the else.

### F6 (LOW, INTRODUCED) — the pilot's k = 16 stopping rule is printed, never enforced

`part223/run223.py:1309-1315`: when FWD(16) or REV(16) is BROKEN/IMPAIRED on the pilot the
runner prints "[pilot] STOP RULE: … the full run does not start" and records
`pilot_endpoint` in PAIR-DONE, then exits 0. The design's Size section: "if FWD(16) or
REV(16) is BROKEN or IMPAIRED on the pilot, the full run does not start". Nothing stops a
full run started afterwards (different command, different out-dir; no marker is checked),
so the rule depends entirely on an operator reading the log. REPORT.md reading #9
discloses this. Smallest fix: exit non-zero when the stop rule fires (a Colab cell or
pipeline then halts), or have the full run refuse to start unless a sibling pilot
PAIR-DONE shows clean endpoints.

### F7 (LOW, INTRODUCED — the tests, not the scorer) — three frozen rules and five threshold clauses are unpinned by the suite

The suite pins verdicts on fixture values, not the rules that produce them. Measured with
shadow copies of the whole suite (exp/shadow, tracked files untouched), full 29-test run
each time:

- **S1**: swap p_223_w4's S share to the design's ratio-of-means → **29 passed**. The
  suite cannot see F1 at all — the happy fixture's uniform per-item S spans make right
  and wrong code agree (test_part223.py:53 `REV_S_SHARES` + uniform `den`).
- **S2**: delete the first-crossing blockers (the frozen "an earlier unreadable model
  cannot be skipped to certify a later crossing" rule, in both `crossing()` and
  `dprime_zero_crossing`) → **29 passed**. No test ever places a BROKEN/IMPAIRED model at
  a k BEFORE a later crossing (test_alden_1's IMPAIRED endpoint is caught by gate 4, not
  by the blockers). The shipped code implements the rule correctly (verified by reading
  and by exp7); only the test is missing.
- **S3**: delete the withdrawal's "fewer than two readable seeds" clause → **29 passed**.
  The shipped code implements it (exp7 case 2: two BROKEN seeds → every listed prediction
  "not read", 223.4 "failed"); no test covers it.
- **S4**: loosen five design thresholds at once — 223.1/223.6's 95% LB ≥ 30% clause,
  223.2's point ≤ 30% clause, W2's 3-layer inconclusive zone, 223.4's ±20% band → ±25%,
  V1's ±25% band → ±30% → **29 passed**. The fixtures' shares (0.60, 0.20, tight
  intervals; noise ±45%; V1 shares ±0.10/0.60) cannot distinguish any of these clauses
  from their loosened forms.

Why it matters: these are exactly the frozen reading rules the design says the red
fixtures must guard. A future edit to score223.py could silently drop any of them and the
suite would stay green — that is how F1 survived the builder's own six sabotages. Smallest
fix: one fixture per clause — e.g. a 223.1 case with point 55% but 95% LB 25% (must fail),
a 223.2 case with hi 40% but point 35% (must fail), a W2 difference of exactly 3
(inconclusive), a noise seed at +22% (223.4 holds, no withdrawal), a V1 share at +27%
(inconclusive), a BROKEN REV-2 with the crossing at k=4 (223.3/W2/W3 not read), and a
two-BROKEN-seeds withdrawal case.

---

## What I checked and found sound

- **All 13 predictions against the design text** (Q1): 223.1 (point ≥ 50%, 95% LB ≥ 30%),
  223.2 (95% UB ≤ 50%, point ≤ 30%), 223.3 (rev crossing ≤ 4, fwd crossing ≥ 8, both
  crossings readable or not read), 223.4 (≥ 2 readable seeds, every readable seed's
  interval inside ±20%, signed mean printed descriptive), 223.5 (paired contrast, 95%
  interval above 0), 223.6 (SFT pair, same bars as 223.1), 223.8 (gate: point ≥ 25% with
  LB > 0; binary point rule ≥ 0; not read on gate fail or either model OUTSIDE), W1
  (per-style sign rule: held both LB > 0, failed either UB < 0), W2 (per style, ≤ 2 layers
  held, ≥ 4 failed, 3 inconclusive; combined like W1), W3 (crossing readable, k ∈
  {1,2,4}, ≥ 2 of 3 seeds BROKEN/IMPAIRED, per-seed outcomes printed, flags-not-blocker
  exception), V1 (both readable, both sweeps' gate 4, intervals wholly inside/outside
  ±25%, inconclusive middle), V2 (point ≥ 20% and LB > 0 held, UB ≤ 0 failed). Thresholds
  0.3/0.5/30%/50%/20%/25%, gates 1-5, the withdrawal list and its per-seed + <2-readable
  clauses, the first-crossing walk order, OUTSIDE-keeps-crossing, and the frozen
  integrity→gates→shares→verdict order all match the design. Deviations found: F1 (W4's
  estimator), F2 (gate 5's scope).
- **Q2, builder reading #4 — TRUE.** share(16) divides per-item numerator and denominator
  lists that are elementwise identical, so it is exactly 100% whenever the denominator is
  defined, and gate 4 (95% span LB > 0.5) guarantees a positive pooled denominator; a
  within-head 50%/25% crossing therefore cannot right-censor under a readable sweep. The
  code still handles the undefined-denominator case, and censoring is exercised where it
  can genuinely happen (W4's parent-span S crossing and D′ zero crossing — repo test
  `test_right_censoring_is_not_read` plus my fixtures).
- **Q3, grafting — measured exhaustively (exp9).** All 32 arms × 179 tensors match an
  independently written donor table from the design text; no graft tensor shares storage
  with a parent; mutating a graft does not leak into either parent; the embedding noise is
  row-matched (each row's move = that row's ‖E_B − E_P‖, repo test to 1e-5) and other
  tensors Frobenius-matched, with zero-dose tensors (‖B−P‖ = 0) correctly left at P.
  `tie_word_embeddings` is refused, so embedding and head always have separable donors.
- **Q4, nothing passes vacuously.** The do-nothing matches and the reset receipt compare
  real forwards with a coverage check (0 compared rows is a failure); PAIR-DONE is written
  only after every model's rows and integrity record; the scorer's gate 1 re-verifies
  completeness and refuses rows outside the fixed set; a file without PAIR-DONE scores
  every prediction "not read"; the theoretical kept = 0 run is blocked by gate 2.
- **Q5, no leakage across runs.** The runner refuses pilot/full mixing, any VERSION_KEYS
  mismatch (code, items, first-90, wikitext, pins, tokenizer, both revisions, pair) and a
  PAIR-INFO kept-set mismatch on resume; the scorer reads one file, and a pilot file
  scores all 13 predictions "not read" (measured); a missing SFT pair is reported
  honestly. W3's "missing" seed label and a record-less "clean" label are unreachable for
  finished runs (gate 1 blocks first) — conservative, not exploitable.
- **Q6, the suite is real.** 29/29 pass in 168 s on the tracked files (REPORT claims 29 /
  161 s); the three design red fixtures each fail for the named reason and each turns
  green only when its guard is deliberately broken; the bootstrap-pairing and torn-line
  tests bite; the tiny end-to-end runs the real CLI end to end (5,616 rows asserted) and
  the sabotages write copies, never the tracked files (asserted). The gaps are F7.
- **Part 222 conventions, byte-for-byte** (read against part222/run222.py): plant, final_q,
  msgs, find_content_span, find_role_pos, build_cell with the single-position A′
  assertion, uptake = m + m0, knowledge gate m < 0 in both parents under the prefill, and
  gates (a)/(b) with the design's leading-space answer tokens.
- **Bindings measured.** items.json sha256 and the first-90 digest both match the design
  (313 items); all three pinned revisions exist as real snapshots in the local HF cache;
  SFT and Instruct tokenizer files are byte-identical (sha256 73fd5254…), so reading #1's
  `--tokenizer` requirement changes no number; the pilot items 0-11 all have distinct
  answer tokens (the pinned pilot is runnable) and exactly items 1, 2, 8, 10, 11 fail
  gate (b) — REPORT reading #2's claim is exact.
- **Wikitext passages.** All 50 reach ≥ 128 tokens under Instruct's tokenizer (min 129),
  so the runner's missing "reaches 128" check is not currently load-bearing (the file is
  also sha-pinned into the generation record). Provenance: 27/50 match the
  `<unk>`-replaced wikitext-103 test parquet exactly at the "first lines reaching 128
  tokens" positions, differing only where the parquet has `<unk>` and the file has the
  literal rare word — consistent with the same recipe on the raw variant. The IMPAIRED
  ceiling is relative, so the variant choice moves all models together.
- **One design-text estimate off, code correct:** gates (a)+(b) pass 130 of items 90-312
  under the registered leading-space readout (the design's Size section says 132 "by the
  DeepSeek review's count"). Informational, not a defect.
- **Bootstrap.** 4,000 resamples, seed 223, percentile method, numerator and denominator
  drawn together (an unpaired break moves the interval — repo test); reusing seed 223 for
  every quantity is deterministic and does not invalidate any single interval.
- **Withdrawal scope measured:** fired withdrawal leaves W1-W4 readable (the design's list)
  and is per-pair (an Instruct-pair withdrawal leaves 223.6 alone); the <2-readable clause
  and 223.8's gate-fail and OUTSIDE paths all behave as written (exp7).
- **Concurrency/restart:** O_EXCL out-dir lock (second runner refused, tested); resume
  skips complete models, re-scores partial ones, re-runs the code checks; a torn mid-row
  line is cut before the next append (F4 is only the row-boundary edge); the parents are
  re-scored on resume so the reset receipt still compares against a clean first pass.
- **REPORT.md's checkable claims held up:** test counts and runtime, 156-row do-nothing
  coverage, the 5,616-row arithmetic, byte-identical tokenizers, the 5-of-12 pilot gate (b)
  failures, and the six sabotages doing what their table says.
