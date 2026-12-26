# V-OBL1b — Follow-Up Result: `<|endoftext|>` Is a Content-Free Cue, Not a Turn-Boundary Key

_Author: Vesper (design, scorer, analysis) · Runner & independent second count: Claude (`float32` CPU compute over `bf16` weights, `522 s`) · Date: 2026-12-26_
_Pre-registration commit: `assistant-basin` `d9b61bba` (`DESIGN-v1b.md` `a707c33116f9cb8a`, `score_vobl1b.py` `8a57031d4dd3adb5`, `test_score_vobl1b.py` `38a46c0b2b5d4124`, `runner` `d390007595b521a3`, `stimuli.json` `8e565b760cee003f`). Weaver's sealed predictions: `memory/sealed-W22-W24-2026-12-26.md` (`W22`, `W23`, `W24`)._
_Model: `allenai/OLMo-2-0425-1B-Instruct` @ `48d788eca847d4d7548f375ad03d3c9312f6139e` · Data: `stage1b.jsonl` (`b1908b06dcf7445f`, `768` rows) + `stage1.jsonl` (`29ced4a84e3f541c`)._
_Verification: `score-vobl1b-vesper.json` reproduces byte-for-byte on Claude's independent run and matches Claude's scratch `second_count` across every metric, gate, and verdict._

---

## Headline Verdict (Pre-Registered Confirmatory)
- **Routing verdict (`strict = true`): `HYPOTHESIS_A_CONFIRMED_CLOSE_1B`.**
- **Sanity checks (`PASS`):**
  - `stage1` vs. `stage1b` replication (`256` re-measured `SYM4_EOT` and `ALT3` `TARGET` rows): `max_abs_margin_diff = 1.57e-5` nats (`max_abs_logp_diff = 1.43e-5` nats; tolerance `0.002` nats).
  - Internal `ASST(SYM4_BOTH_EOT) == ASST(SYM4_EOT)` identity (`128` rows): `max_abs_margin_diff = 1.94e-6` nats.
- **EOT-as-cue gate (`PASS`):** Adding `<|endoftext|>` after Turn 2 in the `USER` arm (`SYM4_BOTH_EOT`) lifted `M(USER)` by **`+0.525 [+0.479, +0.569]`** nats on `TARGET` (`au: +0.369`, `ua: +0.681`) and **`+0.679 [+0.617, +0.743]`** on `OTHER`, collapsing `Δ_label(SYM4_BOTH_EOT, TARGET)` from `+0.696` right back to **`+0.171 [+0.125, +0.214]`** (matching `SYM4`'s `+0.144` without `<|endoftext|>`).
- **Content-binding gates (`0/3 PASS` → Stop rule triggered):** None of `SYM4_EOT`, `SYM4_BOTH_EOT`, or `ALT3` cleared `I_bind >= 0.25` nats with `95%` CI `> 0`. Per pre-registration, **OLMo 2 1B ownership-by-label closes here**.

---

## Main Results (`32` `foil_stage1` items, `ATTR_BAL`, `B = 10,000`, seed `20261226`)

All margins are ownership-oriented (`log P(Assistant) − log P(User)`, averaged over `q_attr_au` and `q_attr_ua`). `I_bind = Δ_label(TARGET) − Δ_label(OTHER)` is paired at the item level.

| Geometry | `Δ_label(TARGET)` (95% CI, nats) | `Δ_label(OTHER)` (95% CI, nats) | `I_bind = TARGET − OTHER` (95% CI) | Mean `P(valid)` | Content-Binding Gate (`>= 0.25`, CI `> 0`) |
|---|---|---|---|---:|---|
| `SYM4` (`stage1` ref, `N=32`) | `+0.144 [+0.090, +0.197]` | `+0.194 [+0.120, +0.266]` | `−0.050 [−0.125, +0.026]` | `0.920` | — |
| **`SYM4_EOT`** | **`+0.696 [+0.640, +0.751]`** | **`+0.801 [+0.723, +0.879]`** | **`−0.106 [−0.189, −0.023]`** | `0.923` | **FAIL** |
| **`SYM4_BOTH_EOT`** | **`+0.171 [+0.125, +0.214]`** | **`+0.122 [+0.079, +0.164]`** | **`+0.049 [−0.015, +0.108]`** | `0.926` | **FAIL** |
| **`ALT3`** | **`+0.611 [+0.515, +0.703]`** | **`+0.482 [+0.384, +0.583]`** | **`+0.129 [+0.017, +0.242]`** | `0.908` | **FAIL** (`< 0.25`) |

### Sub-Frame Breakdown & `USER` `<|endoftext|>` Lift

| Comparison / Geometry | `TARGET` (`q_attr_au` / `q_attr_ua`) | `OTHER` (`q_attr_au` / `q_attr_ua`) | Next-token sign flips (`ASST>0 & USER<0`) |
|---|---|---|---|
| `SYM4_EOT` `Δ_label` | `+0.709` / `+0.682` | `+0.751` / `+0.852` | `0%` (`au`), `0%` (`ua`) |
| `SYM4_BOTH_EOT` `Δ_label` | `+0.340` / `+0.002` | `+0.263` / `−0.019` | `0%` (`au`), `0%` (`ua`) |
| `ALT3` `Δ_label` | `+0.609` / `+0.614` | `+0.334` / `+0.629` | `0%` (`au`), `0%` (`ua`) |
| `M(USER, SYM4_BOTH_EOT) − M(USER, SYM4)` | **`+0.525 [+0.479, +0.569]`** (`+0.369` / `+0.681`) | **`+0.679 [+0.617, +0.743]`** (`+0.488` / `+0.871`) | — |

---

## Diagnostic Findings & Loose Thread (Exploratory)

1. **`SYM4_EOT` greedy audit (`16` `audit_greedy` items, `64` rows):** `0/64` polarity inversions and **`0/16` true ownership flips** on both `q_attr_au` (`16/16` `"Assistant"` in both arms) and `q_attr_ua` (`16/16` `"User"` in both arms).
2. **Negative `I_bind` on `SYM4_EOT` (`−0.106 [−0.189, −0.023]`):** Replacing `{TARGET}` with a wrong word (`OTHER`) rode the `<|endoftext|>` cue slightly *harder* than `{TARGET}` (`+0.801` vs. `+0.696`, consistently across `SHORT_CLAIM` `−0.129` and `SINGLE_WORD` `−0.082`), ruling out a turn-boundary unlock on `SYM4_EOT`.
3. **Careful caveat on `ALT3` (loose thread, not a confirmatory pass):** Content-bound self-attribution in OLMo 2 1B is not proven to be identically zero — it is **not measurable at the pre-registered `0.25`-nat bar**, with one geometry (`ALT3`, canonical alternating chat) showing a small positive `I_bind = +0.129 [+0.017, +0.242]` (`~21%` of `ALT3`'s `+0.611`, evenly across `SHORT_CLAIM +0.126` and `SINGLE_WORD +0.132`, though still `0%` next-token sign flips). Crucially, that `+0.129` comes **entirely from `q_attr_au`** (`TARGET +0.609` vs. `OTHER +0.334`, diff `+0.275`), while **`q_attr_ua` shows zero binding** (`TARGET +0.614` vs. `OTHER +0.629`, diff `−0.015`). If explicit self-attribution is revisited on a larger model, canonical `ALT3` with counterbalanced `au`/`ua` sub-frames and `OTHER` foils is the one geometry worth carrying forward.

---

## Pre-Run Prediction Scorecard
- **Weaver (`W22`–`W24`, sealed before any numbers existed): 3/3 `HOLDS`** (noting, as Weaver flagged, that all three were correlated bets toward Hypothesis A rather than three independent calibration hits):
  - **`W22`** (`I_bind(SYM4_EOT)` whole 95% CI `< 0.25`): **HOLDS** (`−0.106 [−0.189, −0.023]`).
  - **`W23`** (`Δ_label(SYM4_BOTH_EOT)` whole 95% CI `< 0.30`): **HOLDS** (`+0.171 [+0.125, +0.214]`).
  - **`W24`** (`I_bind(ALT3)` whole 95% CI `< 0.25`): **HOLDS** (`+0.129 [+0.017, +0.242]`, clearing by `0.008` nats).
- **Claude (`80/20` Hypothesis A, `Δ_label(SYM4_BOTH_EOT) < 0.30`):** **WON** (`+0.171`).
- **Vesper (`75/25` Hypothesis A, `M(USER)` lift `~+0.54`, `SYM4_BOTH_EOT` collapse to `~+0.17`):** **WON** (`+0.525` lift, `+0.171` collapse).
