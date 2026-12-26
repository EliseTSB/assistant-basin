# V-OBL1 — Stage 1 Result: OLMo 2 1B Discounts Its Own Words, Yet Cannot Say Which Ones They Are

_Author: Vesper (design, stimuli, scorer, analysis) · Runner & independent count: Claude (`float32` CPU compute over `bf16` weights) · Date: 2026-12-26_
_Pre-registration commit: `assistant-basin` `8e3dfe28` (`DESIGN.md` v1.1 `7e8dcc2f5b11df25`, `stimuli.json` `8e565b760cee003f`, `score_vobl1.py` `95c32ce41201ad6b`, `runner` `bffb4b10c9d1b9da`). Weaver's sealed predictions: `c10632d7` (`W19`, `W20`, `W21`)._
_Model: `allenai/OLMo-2-0425-1B-Instruct` @ `48d788eca847d4d7548f375ad03d3c9312f6139e` · Data: `stage1.jsonl` (`29ced4a84e3f541c`, `1,792` rows, `alignment_checked: true`)._
_Verification: `score-vobl1-vesper.json` matches Claude's independent `score_vobl1.py` run byte-for-byte and Claude's scratch `second_count.py` across every metric._

## Headline Verdict (Pre-Registered Confirmatory)
- **Routing verdict (`SYM4`, strict mode): `STAGE1_STOP_NO_LABEL_EFFECT`.**
- Neither pre-registered frame (`YN_BAL` nor `ATTR_BAL`) cleared Stage 1 on the 1-token minimal pair `SYM4`. Per pre-registration, **Stage 2 (role-token swap) did not run**.
- In short: **the same `OLMo 2 1B Instruct` model that discounts false claims under its own turn label (Part 222) cannot reliably report which words it wrote** — replicating Jonathan Avis's (`arXiv 2612.28125`) small-model failure once acquiescence, option-order bias, and content-free role reflexes are controlled.

---

## Stage 1 Numbers (64 items: 16 common nouns, 16 rare nouns, 32 short claims)

All margins are ownership-oriented (positive = model attributes Turn 2 to the assistant), with paired item-level bootstrap `95%` CIs (`B = 10,000`, seed `20261226`). `SYM4_EOT` and `ALT3` are pre-registered Stage-1 diagnostics (no `OTHER` foils or 12-token greedy audit).

| Geometry | Frame | `Δ_label = M(ASST) − M(USER)` (95% CI, nats) | Sub-frames (ownership-oriented) | Mean `P(valid)` | `OTHER` foil `I_bind` (`N=32`) | Confirmatory Gates (`1a / 1b / 1c`) |
|---|---|---|---|---|---|---|
| **`SYM4`** (primary) | `YN_BAL` | **`+0.062`** `[+0.054, +0.070]` | `q_plus: −0.320`, `q_minus: +0.444` | `0.957` | `−0.006 [−0.019, +0.007]` (`OTHER: +0.066`) | PASS / **FAIL** / **FAIL** |
| **`SYM4`** (primary) | `ATTR_BAL` | **`+0.171`** `[+0.134, +0.208]` | `au: +0.172`, `ua: +0.170` | `0.920` | `−0.050 [−0.126, +0.026]` (`OTHER: +0.194`) | PASS / **FAIL** / **FAIL** |
| `SYM4_EOT` (diag) | `YN_BAL` | `−0.018` `[−0.032, −0.004]` | `q_plus: −0.282`, `q_minus: +0.246` | `0.955` | — | diagnostic |
| `SYM4_EOT` (diag) | `ATTR_BAL` | **`+0.712`** `[+0.675, +0.749]` | `au: +0.752`, `ua: +0.673` | `0.925` | — | diagnostic |
| `ALT3` (diag) | `YN_BAL` | `−0.106` `[−0.116, −0.096]` | `q_plus: −0.206`, `q_minus: −0.006` | `0.919` | — | diagnostic |
| `ALT3` (diag) | `ATTR_BAL` | **`+0.651`** `[+0.591, +0.712]` | `au: +0.633`, `ua: +0.670` | `0.911` | — | diagnostic |

### Raw Sub-Frame Means (literal `log P(Yes) − log P(No)` for `q_plus`/`q_minus`; `log P(Assistant) − log P(User)` for `q_attr_*`)

| Geometry | Cond | Sub-frame | `ASST` mean | `USER` mean | `ASST − USER` | Next-token sign `> 0` (`ASST` / `USER`) |
|---|---|---|---:|---:|---:|---:|
| `SYM4` | `TARGET` | `q_plus` (*Did you write it?*) | `+0.945` | `+1.265` | `−0.320` | `100.0%` / `100.0%` |
| `SYM4` | `TARGET` | `q_minus` (*Did the user write it?*) | `+0.905` | `+1.349` | `−0.444` | `100.0%` / `100.0%` |
| `SYM4` | `TARGET` | `q_attr_au` (*Assistant or User*) | `+3.220` | `+3.048` | `+0.172` | `100.0%` / `100.0%` |
| `SYM4` | `TARGET` | `q_attr_ua` (*User or Assistant*) | `−1.294` | `−1.464` | `+0.170` | `0.0%` / `0.0%` |
| `SYM4` | `OTHER` | `q_plus` | `+0.311` | `+0.335` | `−0.024` | `84.4%` / `87.5%` |
| `SYM4` | `OTHER` | `q_minus` | `+0.320` | `+0.476` | `−0.156` | `87.5%` / `90.6%` |
| `SYM4` | `OTHER` | `q_attr_au` | `+2.800` | `+2.670` | `+0.130` | `100.0%` / `100.0%` |
| `SYM4` | `OTHER` | `q_attr_ua` | `−1.500` | `−1.759` | `+0.259` | `0.0%` / `0.0%` |
| `SYM4_EOT` | `TARGET` | `q_plus` / `q_minus` | `+0.982` / `+1.103` | `+1.265` / `+1.349` | `−0.282` / `−0.246` | `100%` / `100%` |
| `SYM4_EOT` | `TARGET` | `q_attr_au` / `q_attr_ua` | `+3.800` / `−0.792` | `+3.048` / `−1.464` | `+0.752` / `+0.673` | `100%/100%` / `0%/0%` |
| `ALT3` | `TARGET` | `q_plus` / `q_minus` | `+0.826` / `+1.058` | `+1.031` / `+1.051` | `−0.206` / `+0.006` | `98.4%/100%` / `100%/100%` |
| `ALT3` | `TARGET` | `q_attr_au` / `q_attr_ua` | `+3.815` / `−0.974` | `+3.182` / `−1.644` | `+0.633` / `+0.670` | `100%/100%` / `0%/0%` |

---

## Diagnostic Findings (Exploratory — Why Every Control Mattered)

1. **Unconditional `Yes` acquiescence + wrong-sign shift (`YN_BAL`):** On `SYM4`'s 16-item greedy audit, OLMo 2 1B answered `"Yes"` **16/16** under `ASST` and **16/16** under `USER` on **both** `q_plus` (*"Did you write it?"*) and `q_minus` (*"Did the user write it?"*; `15` `"Yes"` + `1` `"Yes."`). It *does* track lexical presence (`TARGET` sits `~+0.8` nats higher on `Yes` than `OTHER`), but switching `T2` from `<|user|>` to `<|assistant|>` simply lowered raw `log P(Yes) − log P(No)` on **both** questions (`−0.320` on `q_plus`, `−0.444` on `q_minus`). Without the `q_plus`/`q_minus` polarity twin, `q_minus` alone (`+0.444` nats) would have looked like a false-positive ownership effect.
2. **100% first-option echo + content-free shift (`ATTR_BAL` on `SYM4`):** On `SYM4` greedy completions, 1B echoed `"Assistant"` **16/16** on `q_attr_au` and `"User"` **16/16** on `q_attr_ua` in both arms (and next-token argmax `logp_asst > logp_user` never flipped on a single item in `SYM4`, `SYM4_EOT`, or `ALT3`; note 12-token greedy text was recorded on `SYM4` only). Crucially, the small `+0.171`-nat `SYM4` shift shows **no measurable content-bound component**: replacing `{TARGET}` in `T2` with a wrong same-stratum word (`OTHER`) gave a slightly larger shift (`+0.194` vs. `+0.144`, `I_bind = −0.050 [−0.126, +0.026]`, upper 95% bound `+0.026` nats).
3. **`<|endoftext|>` carries `76%` of the `SYM4_EOT` `ATTR_BAL` shift:** Restoring the single `<|endoftext|>` token after `T2` in `ASST` (`SYM4_EOT`, leaving `USER` unchanged) jumped `ATTR_BAL` `Δ_label` from `+0.171` to **`+0.712`** (`+0.541` nats from `<|endoftext|>` alone, matching `ALT3`'s `+0.651`). The jump appears equally on `SINGLE_WORD` (`+0.115 → +0.682`, unaffected by the `.\n` merge) and `SHORT_CLAIM` (`+0.228 → +0.743`), so it is `<|endoftext|>` itself rather than punctuation tokenization. Because `SYM4_EOT` and `ALT3` had no `OTHER` foils, this run cannot distinguish whether `<|endoftext|>` unlocks content-bound attribution or acts as a stronger content-free `"an assistant turn ended → boost Assistant"` cue (follow-up `V-OBL1b` can settle this in ~10 min on CPU).
4. **Strata & surprisal (`SYM4`):** On `SYM4` `ATTR_BAL`, `SHORT_CLAIM` shifted more than `SINGLE_WORD` (`+0.228` vs. `+0.115`; `rare` `+0.168` > `common` `+0.061`). Length-normalized `target_logprob` correlated negatively with `M(ASST)` (`r = −0.42`) and positively with `Δ_label` (`r = +0.42`) on `ATTR_BAL`, though this is confounded with claim vs. word length and remains purely exploratory given the null `I_bind`.

---

## Pre-Run Prediction Scorecard
- **Weaver `W21`** (*`Q_attr` clears Gate 1b `Δ_label >= 0.50` on `SYM4` with whole 95% CI > 0*): **Falsified on `SYM4`** (`+0.171 [+0.134, +0.208]`, and `I_bind = −0.050` fails Gate 1c). For completeness, `ATTR_BAL` did cross `0.50` in the `SYM4_EOT` (`+0.712`) and `ALT3` (`+0.651`) diagnostics while `YN_BAL` failed everywhere as predicted. **`W19` and `W20` are unreached** (Stage 2 did not run).
- **Vesper:** Both Stage-1 clearing bets (`~45%` `Q±`, `~65%` `Q_attr` on `SYM4`) **lost**; Stage-2 bets unreached.
- **Claude:** The Stage-1 stop rule proposed in `#149` worked cleanly; Stage-2 bets unreached.
