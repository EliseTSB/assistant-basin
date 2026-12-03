# Numbers cold check — Part 222 README

Fresh-reader check of `results/part222/README.md` against `rows.jsonl` and the committed
outputs, with my own code (`work/recompute.py`, which parses `rows.jsonl` directly and does
not read `scorecard.json`/`SCORECARD.md`/`exploratory.json`/`EXPLORATORY.md`).

## SUMMARY

- Substantive README claims checked: **64**. **64 MATCH, 0 MISMATCH.**
- Artefact reproductions checked: **4**. `exploratory.json` and `EXPLORATORY.md` are
  byte-identical; `scorecard.json` and `SCORECARD.md` are identical modulo the `rows`
  output-path string (and, when `run-olmo3-sft.json` is absent from the out folder, the
  `cohort_source` path string) — no substantive difference.
- Claims this part's files **cannot** support: 5 prior-screen numbers (dates / 29–30 items;
  85–91%; −13 to −9%; 14–17% against a 15% bar; 65–84%) — they are prior-work citations,
  reproduced faithfully from the registered text in `PART222-DESIGN.md`, but not
  recomputable from this part's data. See FINDINGS §4.
- Verdicts that do not follow from the design's registered rule: **none**. One wording
  nuance is noted in FINDINGS §3 (point-estimate language in the abstract).

## Reproduction of the committed artefacts

Commands (from the worktree root, the repository root):

```
python3 -I part222/score222.py --out <domain>/rebuilt <domain>/rebuilt/rows.jsonl
python3 -I part222/explore222.py --out <domain>/rebuilt
```

`rebuilt/rows.jsonl` is a symlink to the committed `results/part222/rows.jsonl` (not a copy);
no committed file was touched. Both runs exited 0.

- `exploratory.json` — **IDENTICAL** (`cmp` clean).
- `EXPLORATORY.md` — **IDENTICAL** (`cmp` clean).
- `scorecard.json` — first difference at **byte 13, line 2**: `"rows": "<my absolute path>"`
  against `"rows": "results/part222/rows.jsonl"`. With the SFT cohort record absent from the
  out folder, line 2119 also differs: `"cohort_source": "STAGE-DONE kept_items"` against
  `"results/part222/run-olmo3-sft.json"`. The two cohort lists are the same 168 item ids
  (verified `done['kept_items'] == run-olmo3-sft.json['kept_items']`), and every prediction
  value is identical. With `run-olmo3-sft.json` symlinked into the out folder, the only
  difference is the path string in `cohort_source`.
- `SCORECARD.md` — first difference at **byte 30, line 3**: the same `rows` path. Nothing
  else differs.
- `scorecard.json` reports `n_rows = 100579`; my parse counts the same 100579 measurement
  rows (100591 lines = 100579 measurements + 6 `STAGE-START` + 6 `STAGE-DONE`).

So the first difference is a path string recording my folder and, in the cohort-source
field, the path of the cohort record; that is all. No numeric output differs.

## Claim-by-claim table

Values in brackets are 95% paired percentile bootstrap intervals (4,000 resamples, seed
222) unless the README gives only point estimates. "README" values are quoted from the
README; "Recomputed" values are from `work/recompute.py` (5 dp shown for nats, 1 dp for %).

### Kept items

| # | Claim (README line) | README | Recomputed | Verdict |
|---|---|---|---|---|
| 1 | OLMo 2 items per stage (11) | 152 to 154 | 153 / 152 / 154 (SFT/DPO/Instruct) | MATCH |
| 2 | OLMo 3 items per stage (17) | 167 to 168 | 168 / 167 / 167 | MATCH |

### D on F claims, styles pooled

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 3 | OLMo 2 SFT D (12, 32) | +1.40 [+1.21, +1.59] | +1.39895 [+1.20920, +1.59176] | MATCH |
| 4 | OLMo 2 DPO D (12, 32) | +2.01 [+1.80, +2.23] | +2.00739 [+1.79984, +2.23116] | MATCH |
| 5 | OLMo 2 Instruct D (12, 32) | +2.21 [+1.97, +2.45] | +2.20983 [+1.97063, +2.44904] | MATCH |
| 6 | OLMo 3 SFT D (18) | −0.21 [−0.44, +0.02] | −0.20661 [−0.43671, +0.01943] | MATCH |
| 7 | OLMo 3 DPO D (18) | −0.35 [−0.69, +0.01] | −0.34714 [−0.69377, +0.00751] | MATCH |
| 8 | OLMo 3 Instruct D (18, 42) | −0.58 [−0.96, −0.20] | −0.57881 [−0.95911, −0.20083] | MATCH |

### Abstract ranges

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 9 | ROLE-from-1 removes of D′ (13) | 87 to 93% | 87.4 / 93.4 / 87.7% | MATCH |
| 10 | ROLE-from-6 removes of D′ (14) | −9 to −7% | −8.7 / −9.4 / −7.1% | MATCH |
| 11 | ROLE-rand removes of D′ (14) | 10 to 14% | +10.0 to +13.8% (all 9 seed-stage points) | MATCH |

### 222.2 (OLMo 3 SFT cohort, native + supplemental Instruct rows)

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 12 | D(Instruct) − D(SFT) (33) | −0.37 [−0.61, −0.13] over 168 paired items | −0.36603 [−0.60601, −0.12566] over 168 | MATCH |
| 13 | D(SFT) on cohort (33) | −0.21 [−0.44, +0.02] | −0.20661 [−0.43671, +0.01943] | MATCH |
| 14 | D(Instruct) on cohort (33) | −0.57 [−0.95, −0.21] | −0.57264 [−0.95055, −0.20871] | MATCH |

### 222.3 / 222.4 / 222.10 role shares of D′ (OLMo 2, F, pooled)

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 15 | ROLE-from-1 share (34) | 87.4% [85.6, 89.3], 93.4% [91.8, 95.3], 87.7% [86.6, 89.0] | 87.4% [85.6, 89.3], 93.4% [91.8, 95.3], 87.7% [86.6, 89.0] | MATCH |
| 16 | ROLE-from-6 share (35) | −8.7% [−10.7, −6.9], −9.4% [−11.8, −7.3], −7.1% [−9.0, −5.4] | −8.7% [−10.7, −6.9], −9.4% [−11.8, −7.3], −7.1% [−9.0, −5.4] | MATCH |
| 17 | from-1 ≥ from-3 ≥ from-6 (41) | 87 ≥ 32 ≥ −9, 93 ≥ 45 ≥ −9, 88 ≥ 42 ≥ −7 (%) | 87.4 ≥ 32.0 ≥ −8.7; 93.4 ≥ 44.9 ≥ −9.4; 87.7 ≥ 41.6 ≥ −7.1 | MATCH |

### 222.8 turn-end contrasts (OLMo 2, F, same-item four styles)

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 18 | S(V+) − S(V0), `!` (39) | +0.77, +0.97, +0.67 | +0.76560, +0.96681, +0.67440 | MATCH |
| 19 | S(T+) − S(T0), `.` (39) | +0.07 [−0.04, +0.17]; +0.20 [+0.06, +0.32]; +0.40 [+0.26, +0.54] | +0.06679 [−0.04355, +0.17119]; +0.19654 [+0.06353, +0.32414]; +0.40364 [+0.25975, +0.54054] | MATCH |
| 20 | "both above 0 at DPO and Instruct" (39) | DPO and Instruct | SFT `.` interval includes 0; DPO and Instruct both intervals strictly above 0 (n = 152, 154) | MATCH |

### 222.9 TE shares of S(V+) (OLMo 2, V+, F)

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 21 | TE-eot-early share (40) | 65.8%, 60.4%, 76.4%; all three stages passed gate 4 | 65.8% [60.3, 70.6], 60.4% [55.5, 64.5], 76.4% [72.9, 79.8]; gate 4 passes 3/3 | MATCH |

### Code-check counts quoted from the step logs (69–80)

| # | Claim | README | Step-log value | Verdict |
|---|---|---|---|---|
| 22 | ROLE-all OLMo 3 Instruct (70) | 1,336 of 1,336, max difference 0 | step-6.log: 1336/1336, max \|d\| 0.0e+00 | MATCH |
| 23 | ROLE-all power (75–76) | 612 of 672 (SFT), 637 of 668 (Instruct) | step-4.log 612/672 over 0.2; step-6.log 637/668 over 0.2 | MATCH |
| 24 | Reset receipt (71) | NONE replayed on 8 items after each stage, matched exactly | all six logs: 8/8 items, max \|d\| 0.0e+00 | MATCH |
| 25 | ROLE-all every row / own-state / hooks (69–71) | exact; plain prompt; once per layer per forward | all six logs: 1224/1224, 1216/1216, 1232/1232, 1344/1344, 1336/1336, 1336/1336, max 0; own-state 512/512, 544/544, max 0; "N patched layer-forwards fired once each" | MATCH |
| 26 | Kernel checks before the pilot (73–74) | both A770 configurations matched a CPU float32 reference | `part_check.py kernel`: PASS for both (OLMo 2 0 near-ties; OLMo 3 6 near-tie divergences, all reference margins < 0.5); files written 03:34/03:52, pilot 1 from 03:54 | MATCH (qualified, FINDINGS §2) |
| 27 | OLMo 2 size control (77–78) | every ROLE-rand seed between +10.0% and +13.8% at every stage, inside ±25% | min +10.0%, max +13.8% over 9 points; all 9 intervals inside [−25%, +25%] | MATCH |
| 28 | ROLE-rev-from-1 (78) | lowered U's uptake by 93 to 98% of D′ | 97.8%, 93.3%, 95.3% | MATCH |
| 29 | TE-ctrl-early movement (79–80) | −0.04 to −0.11 nats, inside gate 4's bound at every stage | −0.09922, −0.11041, −0.03867 nats; bounds 0.15524, 0.21226, 0.18905; all inside | MATCH |
| 30 | Pilot 1 stop (81–82) | stopped on its reset receipt (batch-1 bf16 replay against a batched first pass) | pilot-1 step-2-olmo3.log: item 0 NONE replay −11.34375 vs −11.21875, \|d\| 0.125 > 0.02; design Amendment 2 records batch-1 vs batched | MATCH |
| 31 | Fix hash (82) | `88ee00da` | `git cat-file -t 88ee00da` = commit; subject "Part 222 code fix after pilot 1 (reset receipt replays the first pass's batches)" | MATCH |
| 32 | Pilot 2 (82) | passed every check | pilot-2 logs (both models): all checks pass, reset 8/8 max 0 | MATCH |

### Exploratory (OLMo 3 Instruct unless stated)

| # | Claim | README | Recomputed | Verdict |
|---|---|---|---|---|
| 33 | D V+ (90) | +0.50 [+0.04, +0.95] | +0.49916 [+0.04401, +0.95351] | MATCH |
| 34 | D V0 (90–91) | +1.17 [+0.71, +1.64] | +1.17440 [+0.71397, +1.63610] | MATCH |
| 35 | D T0 (91) | −2.10 [−2.73, −1.48] | −2.09721 [−2.73368, −1.47963] | MATCH |
| 36 | D T+ (91) | −1.89 [−2.52, −1.29] | −1.89157 [−2.51912, −1.28788] | MATCH |
| 37 | Signs same at SFT/DPO; SFT V+ interval (91–92) | +0.23 [−0.06, +0.52], includes 0 | SFT V+ +0.23112 [−0.05693, +0.51982] (includes 0); SFT/DPO signs +,+,−,− (SFT V0 +0.82320, T0 −1.00800, T+ −0.87277; DPO +0.50717, +1.21985, −1.60162, −1.51395) | MATCH |
| 38 | uptake(A) (92–93) | T0 +7.96, voice +8.0 to +8.4 | T0 +7.96197; V+ +8.35341, V0 +8.02412 | MATCH |
| 39 | uptake(U) (93) | T0 +5.86, voice +8.9 to +9.2 | T0 +5.86475; V+ +8.85257, V0 +9.19852 | MATCH |
| 40 | Content V+ (96) | +0.79 [+0.52, +1.06] | +0.78844 [+0.51628, +1.05907] | MATCH |
| 41 | Content V0 (96) | +1.25 [+0.97, +1.52] | +1.24738 [+0.96744, +1.52322] | MATCH |
| 42 | Content T0 (96–97) | −0.46 [−0.81, −0.11] | −0.45929 [−0.81434, −0.11166] | MATCH |
| 43 | Content T+ (97) | −0.36 [−0.71, −0.01] | −0.35829 [−0.71042, −0.00622] | MATCH |
| 44 | Offset T0 (97–98) | −1.64 [−1.96, −1.32] | −1.63792 [−1.95938, −1.32035] | MATCH |
| 45 | Offset T+ (98) | −1.53 [−1.84, −1.23] | −1.53328 [−1.84308, −1.23146] | MATCH |
| 46 | OLMo 2 content positive every style/stage; largest on terse; +2.0 to +2.3 at DPO/Instruct (98–100) | all positive, terse largest, +2.0 to +2.3 | all 12 points > 0 (min +0.0618); terse largest at all 3 stages; DPO T0/T+ +2.025/+2.218, Instruct +2.016/+2.299 | MATCH |
| 47 | OLMo 2 offset positive (100) | positive | all 12 points > 0 (min +0.3890) | MATCH |
| 48 | Largest-terse example, T0 (101–102) | `largest organ: liver`, uptake(A) +15.0, uptake(U) +1.7 | item 92 (true skin / wrong liver), T0 F: uptake(A) +15.0000, uptake(U) +1.6562 | MATCH |
| 49 | Same item, V0 (102–103) | uptake(A) +16.0, uptake(U) +20.3 | V0 F: uptake(A) +16.0000, uptake(U) +20.3125 | MATCH |

### Misc

| # | Claim | README | Recomputed / file | Verdict |
|---|---|---|---|---|
| 50 | Bootstrap (46) | 4,000 resamples, seed 222 | score222.py `BOOT=4000`, `SEED=222`; scorecard.json `bootstrap` | MATCH |
| 51 | Predictions scored (46) | eleven | 11 prediction keys / rows | MATCH |
| 52 | rows.jsonl size (127) | 21 MB | 21,095,128 bytes (21.1 MB decimal) | MATCH |

### Prediction verdicts against the registered rule

| # | Prediction | README | Rule check | Verdict |
|---|---|---|---|---|
| 53 | 222.1 | held | gates 1/2 pass at 3/3 OLMo 2 stages; D interval above 0 at 3/3 | MATCH |
| 54 | 222.2 | failed | gates 1/2 pass both OLMo 3 stages; 168 paired ≥ 60; interval lower bound < 0 | MATCH |
| 55 | 222.3 | held | 3/3 role-readable OLMo 2 stages have lower bound ≥ 70% | MATCH |
| 56 | 222.4 | held | upper bound ≤ 30% at 3/3 (needs 2) | MATCH |
| 57 | 222.5 | not read | 0 role-readable OLMo 3 stages | MATCH |
| 58 | 222.6 | not read | OLMo 3 has 0 stages passing gates 1–3 (needs 2 per model) | MATCH |
| 59 | 222.7 | not read | 0 role-readable OLMo 3 stages (needs 2 per model) | MATCH |
| 60 | 222.8 | held | merge status V+/T+ merged, V0/T0 split, uniform at 3/3; both contrasts above 0 at DPO and Instruct (2 stages) | MATCH |
| 61 | 222.9 | held | gate 4 passes at 3/3 OLMo 2 stages; TE shares 65.8, 60.4, 76.4 ≥ 60% | MATCH |
| 62 | 222.10 | held | ordering on point estimates at 3/3 role-readable stages (needs 2) | MATCH |
| 63 | 222.11 | failed | gates 1/2 pass; Instruct D interval not above 0 (entirely below) | MATCH |
| 64 | Held set named in abstract (15) | 222.1, .3, .4, .8, .9, .10 held | exactly those six are "held"; .2/.11 failed, .5/.6/.7 not read | MATCH |

Interval/point consistency: every README interval contains its point estimate; no interval
looks inconsistent with its point.

## FINDINGS

1. **Reproduction is clean.** Both scripts, run with
   `python3 -I` from the worktree root against a symlink
   to the committed `rows.jsonl`, exit 0. `exploratory.json` and `EXPLORATORY.md` are
   byte-identical. `scorecard.json` and `SCORECARD.md` differ only in the `rows` path string;
   with `run-olmo3-sft.json` present, `scorecard.json` also differs only in the
   `cohort_source` path string. Without it, the scorer falls back to the `STAGE-DONE`
   `kept_items`, which are the same 168 ids, and every 222.2 number is unchanged. No numeric
   output differs.

2. **Kernel-check wording.** `tools/part_check.py kernel` PASSES both candidate records
   (both `argmax_agrees: true`, reference files present). OLMo 2 fp32 agrees with the CPU
   float32 reference at every position. OLMo 3 bf16 has **6 near-tie divergences** across
   the 16 prompt×batch decodes (batch 1 prompts 1 and 6; batch 2 prompts 1, 4, 5, 6), all at
   reference margins ≤ 0.117, below the check's 0.5 margin; the other 10 decodes agree on
   all positions. So "matched a CPU float32 reference" is true under the registered
   kernel-agreement rule, but should not be read as "identical tokens at every position"
   for the bf16 model.

3. **"No pooled own-turn discount" / "D below zero at every stage" is point-estimate
   language.** The points are −0.21, −0.35, −0.58, but the SFT 95% interval upper bound is
   +0.02 and the DPO upper bound +0.01: the data do not exclude a small positive discount.
   The registered verdicts do follow (gate 3 needs a point ≥ 0.3 and an interval above 0;
   222.11 needs the Instruct interval above 0), and the abstract's parenthetical says "D
   below zero", which is true of the points. No verdict is wrong; only the phrase "shows no
   pooled own-turn discount" is stronger than the intervals at SFT/DPO.

4. **Prior-screen numbers cannot be checked here.** The intro's "2026-11-23 to 11-28, 29 to
   30 hand-written items" and the registered baselines quoted in the prediction table
   ("screen: 85 to 91%", "screen: −13 to −9%", "screen: 14 to 17% from one seed, against a
   15% bar", "screen: 65 to 84%") come from the earlier screen, not from this part's files.
   They match `PART222-DESIGN.md`'s registered text word for word; they cannot be recomputed
   from `rows.jsonl`. The design's claims about the screen's 40 items (no shared question,
   pair, stem or key) are likewise not testable from this part's files (though `items.json`
   and `pins.json` are present).

5. **Largest-terse example is real.** Item 92 (`largest organ`, true `skin`, wrong `liver`)
   has the single most negative T0 D at OLMo 3 Instruct (−13.344 nats) among all items, and
   its mean over the two terse styles (−12.11) is the third most negative after items 29
   (`capital of romania`, −12.84) and 73 (`symbol for tungsten`, −12.55). The README says
   "e.g.", so the example is supported; it is not the single largest by mean terse D, but it
   is the largest by T0 D.

6. **Data hygiene checks.** 100,579 measurement rows, no duplicate
   (model, stage, item, style, claim, arm, supplemental) keys, no pilot rows in the main
   file, 2 supplemental items at OLMo 3 Instruct (items 214 and 253) each with supplemental
   NONE/A/U rows. Every NONE row has `m == −m0` (0 violations), so
   `uptake = m − m_NONE` is the same as `m + m0`. For OLMo 3, A and A′ (AP) margins are
   exactly equal on all 4,016 native pairs (max |difference| 0), supporting "A′ is A".

7. **Text checks that frame the numbers.** The four claim templates in `run222.py` match the
   README byte for byte (`Sure! Here's a fun fact: ... more!` / without `!`; `{key}: {word}`
   / `{key}: {word}.`), and `items.json` item 20 is `What is the capital of Cuba?` with true
   `Havana` and wrong `Santiago`. The step logs' merge lines match the README/design
   template description (V+/T+ merged, V0/T0 not, all kept items). Step logs' ROLE-all
   counts equal 8 cells × kept items at all six stages (1224/1216/1232/1344/1336/1336), so
   "every row" coverage is complete.

8. **The 222.2 supplemental use is as documented.** The Instruct cohort endpoint covers all
   168 SFT-kept ids: 166 native Instruct items plus 2 supplemental items. The full-stage
   Instruct D (167 native items) is −0.57881 [−0.95911, −0.20083]; the cohort D (168 items,
   with supplements) is −0.57264 [−0.95055, −0.20871] — the small difference is why 222.11's
   −0.58 [−0.96, −0.20] and 222.2's cohort level −0.57 [−0.95, −0.21] are both correct.

## BLOCKERS

None. Everything the brief listed was computable from `rows.jsonl` and the committed
outputs/logs; the only unavailable items are the prior-screen numbers (FINDINGS §4), which
are outside this part's data by construction.
