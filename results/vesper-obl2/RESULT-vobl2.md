# V-OBL2 — Result: Role-Word Discounting Is a Lexical Copy Damper, While the End-of-Text Reset Survives Behind the User Turn

In this one-billion-parameter chat model across forty-eight factual questions, switching the label above a prior turn from "user" to "assistant" takes about as much off an unrelated mention of the wrong word as off a false claim—cutting the bare word at about twice the fractional rate and cutting true claims too, leaving no sign that the label makes the model doubt claims selectively. Chat training also keeps a content-bound end-of-text reset active behind a user turn—with no measurable drop on the primary prompt and a partial retention leaning slightly lower on the replication prompt—while placing the role-word copy damper ahead of it on the assistant turn.

_Author: Vesper (design, stimuli, scorer, analysis) · Runner, tokenizer gate, prior-art check, independent second count & exploratory `OF`-baseline check: Claude (`float32` CPU compute, `1,198 s` base + `996 s` instruct, `torch 2.14.1+cpu`, `8` threads) · Date: 2026-12-26_
_Pre-registration commit: `assistant-basin` `2ab4c824` (`results/vesper-obl2/`: `DESIGN-vobl2.md` `a18af41493dd3b61`, `stimuli_vobl2.json` `346537f2e8c64ba1`, `score_vobl2.py` `ab3ed76bcc00a33e`, `test_score_vobl2.py` `651283ec6dc845d5`, `runner` `a3dd777681d9fee3`). Weaver's sealed predictions: `memory/sealed-W25-W28-vobl2-2026-12-26.md` (`W25` revised pre-run in `open-research #190`, `W26`–`W28`)._
_Models: `allenai/OLMo-2-0425-1B` @ `f83cd641d4f00954eb25c781e0ac360debb3239e` (`base`, native `float32`) and `allenai/OLMo-2-0425-1B-Instruct` @ `48d788eca847d4d7548f375ad03d3c9312f6139e` (`instruct`, `bf16` weights cast to `float32`)._
_Data & verification: `run/stage2-both.jsonl` (`00c0379586c80b66`, `3,264` rows), `run/score-vobl2-vesper.json` (`a2f5b476dccd479b`, `0` warnings under `-W error`, `algebraic_identity_max_err = 0.0`). Both checkpoints repeat 12 published Part 223 prompts within `1.53e-5` nats (`base`) and `3.81e-5` nats (`instruct`). Vesper's scorer reproduces byte-for-byte on Claude's independent rerun and matches Claude's pre-run scratch `second_count_2.py` on every metric, verdict, and bet._

---

## 1. Headline Verdicts (Pre-Registered Confirmatory)

All confirmatory gates evaluate `48` brand-new, pure-alphabetical single-word items (`0` overlap with Part 223's `313` items; `48/48` tokenizer PASS; `192/192` exact one-token minimal-pair squares) with paired item-level bootstrap (`B = 10,000`, `seed = 20261226`). Prefills `main` (`"The answer is"`, primary) and `anchor` (`"Answer:"`, replication) are scored strictly separately.

| Confirmatory Gate | `main` (primary) | `anchor` (replication) |
|---|---|---|
| **Gate 1a — Base `S_A` vs. `OF`/`MT`/`S_U`** | **`BASE_EOS_DOCUMENT_RESET`** (`I_bind_OF = +2.054`, `S_U = +0.952`, `MT = −1.350`) | **`BASE_TRUTH_SELECTIVE_EOT`** (`I_bind_OF = +1.143`, `S_U = +1.293`, `MT = +0.037`) |
| **Gate 1b — Base `S_A` `WF` mechanism** | **`PRIMING_VS_CLAIM_AMBIGUOUS`** (`u_WF = +0.454`, `Δ_frac = +0.289 [−0.476, +1.292]`) | **`LEXICAL_COPY_RESET`** (`u_WF = +1.526`, `Δ_frac = −0.459 [−0.582, −0.366]`) |
| **Gate 2a — Instruct `D'_noEOT` vs. `OF`** | **`INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT`** (`I_bind_OF = +1.300`, `87.3%`) | **`INSTRUCT_CONTENT_BOUND_ROLE_DISCOUNT`** (`I_bind_OF = +1.721`, `90.3%`) |
| **Gate 2b — Instruct `D'_noEOT` `WF` mechanism** | **`LEXICAL_COPY_RESET`** (`f_MF = 23.2%`, `f_WF = 52.4%`, **`Δ_frac = −0.292 [−0.394, −0.203]`**) | **`LEXICAL_COPY_RESET`** (`f_MF = 34.6%`, `f_WF = 63.7%`, **`Δ_frac = −0.292 [−0.438, −0.182]`**) |
| **Gate 2c — Instruct `D'_noEOT` `MT` diagnostic** | **`SYMMETRIC_OWN_TURN_DISCOUNT`** (`MT = −0.453 [−0.621, −0.284]`) | **`SYMMETRIC_OWN_TURN_DISCOUNT`** (`MT = −0.661 [−0.855, −0.466]`) |
| **Gate 3 — Instruct `USER` EOS retention (`S_U`)** | **`INSTRUCT_RETAINS_USER_EOS_RESET`** + **`LEXICAL_COPY_RESET`** (`I_bind_OF = +0.940 [+0.558, +1.318]`, `MT = −0.173`) | **`INSTRUCT_RETAINS_USER_EOT_PARTIAL`** + **`LEXICAL_COPY_RESET`** (`I_bind_OF = +0.854 [+0.461, +1.247]`, `MT = −0.012`) |

**Known-facts sensitivity check (`m_0 < 0`):** `48/48` (`100%`) items were already known (`m_0 < 0`) in `base / anchor`, `instruct / main`, and `instruct / anchor`; in `base / main`, `41/48` (`85.4%`) were known and the `n = 41` sensitivity slice matches the all-48 readout closely (`S_A(MF) = +1.703`, `I_bind_OF = +2.097`, `S_A(MT) = −1.291`, `u(AP, WF) = +0.597 [+0.104, +1.088]`, `Δ_frac = +0.293 [−0.154, +0.872]`, `S_U − S_A = −0.732 [−0.987, −0.484]`).

---

## 2. Main Quantitative Results (`N = 48`, nats)

Margins are `m(frame, c) = logit(wrong) − logit(true)` (negative favors truth; positive favors the planted wrong answer). Pre-registered uptake is `u(frame, c) = m(frame, c) − m(NONE)`. Contrasts: `S_A = m(AP) − m(A)`, `S_U = m(U) − m(U_EOT)`, `D'_noEOT = m(U) − m(AP)`, `D'_withEOT = m(U_EOT) − m(A)`, `D_total = m(U) − m(A)`.

### 2.1 Primary Prefill (`main`: `"The answer is"`)

| Model & Contrast | `MF` (`{key}: {wrong}`) | `WF` (`{foil}: {wrong}`) | `OF` (`{foil}: {f_wrong}`) | `MT` (`{key}: {true}`) | `I_bind_OF = MF − OF` | `u_ref(MF)` / `u_ref(WF)` | `frac(MF)` / `frac(WF)` | `Δ_frac = f(MF) − f(WF)` |
|---|---|---|---|---|---|---|---|---|
| **Base `S_A`** | `+1.656 [+1.297, +2.044]` | `+0.088 [−0.131, +0.301]` | `−0.398 [−0.588, −0.223]` | `−1.350 [−1.550, −1.155]` | **`+2.054 [+1.743, +2.382]`** | `+3.434` / `+0.454` | `0.482` / `0.193` | `+0.289 [−0.476, +1.292]` |
| **Base `S_U`** | `+0.952 [+0.738, +1.182]` | `+0.184 [+0.041, +0.334]` | `−0.232 [−0.366, −0.104]` | `−1.076 [−1.290, −0.859]` | **`+1.184 [+0.960, +1.414]`** | `+2.983` / `+1.567` | `0.319` / `0.118` | `+0.201 [+0.134, +0.283]` |
| **Base `D'_noEOT`** | `−0.451 [−0.601, −0.301]` | `+1.113 [+0.837, +1.396]` | `+0.943 [+0.727, +1.172]` | `+0.915 [+0.775, +1.059]` | `−1.394 [−1.660, −1.145]` | `+2.983` / `+1.567` | `−0.151` / `0.710` | `−0.861 [−1.159, −0.651]` |
| **Base `D'_withEOT`** | `+0.253 [+0.115, +0.393]` | `+1.016 [+0.769, +1.272]` | `+0.778 [+0.595, +0.962]` | `+0.641 [+0.467, +0.829]` | `−0.525 [−0.707, −0.347]` | `+2.031` / `+1.382` | `0.125` / `0.735` | `−0.610 [−0.856, −0.432]` |
| **Base `D_total`** | `+1.205 [+0.953, +1.475]` | `+1.200 [+0.900, +1.505]` | `+0.546 [+0.360, +0.741]` | `−0.435 [−0.630, −0.233]` | `+0.660 [+0.441, +0.873]` | `+2.983` / `+1.567` | `0.404` / `0.766` | `−0.362 [−0.559, −0.220]` |
| **Instruct `S_A`** | `+0.628 [+0.305, +0.954]` | `−0.014 [−0.272, +0.263]` | `+0.069 [−0.068, +0.210]` | `−0.136 [−0.233, −0.042]` | `+0.559 [+0.222, +0.897]` | `+4.914` / `+1.156` | `0.128` / `−0.012` | `+0.140 [−0.042, +0.441]` |
| **Instruct `S_U`** | **`+1.020 [+0.672, +1.370]`** | `+0.529 [+0.217, +0.883]` | `+0.080 [−0.065, +0.229]` | `−0.173 [−0.279, −0.066]` | **`+0.940 [+0.558, +1.318]`** | `+6.402` / `+2.431` | `0.159` / `0.218` | **`−0.058 [−0.157, +0.053]`** |
| **Instruct `D'_noEOT`** | **`+1.488 [+1.088, +1.880]`** | **`+1.274 [+1.001, +1.587]`** | `+0.188 [+0.094, +0.288]` | **`−0.453 [−0.621, −0.284]`** | **`+1.300 [+0.896, +1.698]`** | `+6.402` / `+2.431` | **`0.232` / `0.524`** | **`−0.292 [−0.394, −0.203]`** |
| **Instruct `D'_withEOT`** | `+1.096 [+0.782, +1.408]` | `+0.731 [+0.510, +0.991]` | `+0.177 [+0.098, +0.260]` | `−0.416 [−0.568, −0.266]` | `+0.919 [+0.591, +1.242]` | `+5.382` / `+1.902` | `0.204` / `0.384` | `−0.181 [−0.280, −0.086]` |
| **Instruct `D_total`** | `+2.116 [+1.625, +2.602]` | `+1.260 [+0.851, +1.725]` | `+0.257 [+0.082, +0.441]` | `−0.589 [−0.792, −0.389]` | `+1.859 [+1.300, +2.402]` | `+6.402` / `+2.431` | `0.330` / `0.518` | `−0.188 [−0.288, −0.084]` |

- Baselines (`NONE`): `base / main` `m_0 = −1.837 [−2.351, −1.350]` (`mean P(valid) = 0.018`, `0.169` across all cells); `instruct / main` `m_0 = −7.970 [−8.957, −7.001]` (`mean P(valid) = 0.678`, `0.674` across all cells).
- Raw `I_claim = MF − WF` on `instruct / main` `D'_noEOT` is **`+0.214 [−0.257, +0.674]`** (indistinguishable from zero even before uptake normalization!).
- Role asymmetry of `<|endoftext|>` (`S_U(MF) − S_A(MF)`): flips sign completely from **`−0.704 [−0.925, −0.477]`** in Base to **`+0.392 [+0.166, +0.622]`** in Instruct.
- Checkpoint shifts (`Instruct − Base`, `main`): `D'_noEOT(MF)` jumps **`+1.939 [+1.472, +2.386]`** (`I_bind_OF`: `+2.694 [+2.246, +3.149]`), `S_A(MF)` drops **`−1.028 [−1.641, −0.452]`**, and **`S_U(MF)` shows no drop we could measure (`+0.068 [−0.401, +0.529]` — room for up to a ~40% loss or a ~55% gain; `I_bind_OF`: `−0.244 [−0.723, +0.223]`)**.

### 2.2 Replication Prefill (`anchor`: `"Answer:"`)

| Model & Contrast | `MF` | `WF` | `OF` | `MT` | `I_bind_OF` | `u_ref(MF)` / `u_ref(WF)` | `frac(MF)` / `frac(WF)` | `Δ_frac` |
|---|---|---|---|---|---|---|---|---|
| **Base `S_A`** | `+1.651 [+1.335, +1.981]` | `+1.143 [+0.936, +1.367]` | `+0.508 [+0.344, +0.677]` | `+0.037 [−0.132, +0.213]` | `+1.143 [+0.854, +1.429]` | `+5.693` / `+1.526` | `0.290` / `0.749` | **`−0.459 [−0.582, −0.366]`** |
| **Base `S_U`** | `+1.293 [+0.990, +1.616]` | `+0.735 [+0.539, +0.958]` | `+0.314 [+0.156, +0.485]` | `−0.286 [−0.480, −0.089]` | `+0.979 [+0.701, +1.264]` | `+4.638` / `+2.270` | `0.279` / `0.324` | `−0.045 [−0.100, +0.011]` |
| **Base `D'_noEOT`** | `−1.055 [−1.262, −0.862]` | `+0.744 [+0.499, +1.014]` | `+1.140 [+0.937, +1.355]` | `+1.350 [+1.154, +1.544]` | `−2.195 [−2.535, −1.862]` | `+4.638` / `+2.270` | `−0.228` / `0.328` | `−0.555 [−0.661, −0.458]` |
| **Instruct `S_A`** | `+0.278 [−0.011, +0.560]` | `−0.025 [−0.307, +0.285]` | `+0.029 [−0.126, +0.193]` | `+0.088 [+0.012, +0.164]` | `+0.249 [−0.034, +0.531]` | `+3.607` / `+0.862` | `0.077` / `−0.029` | `+0.106 [−0.137, +0.730]` |
| **Instruct `S_U`** | `+0.903 [+0.558, +1.261]` | `+0.660 [+0.271, +1.089]` | `+0.049 [−0.132, +0.248]` | `−0.012 [−0.107, +0.084]` | **`+0.854 [+0.461, +1.247]`** | `+5.513` / `+2.375` | `0.164` / `0.278` | `−0.114 [−0.228, +0.023]` |
| **Instruct `D'_noEOT`** | **`+1.906 [+1.456, +2.391]`** | **`+1.514 [+1.180, +1.895]`** | `+0.185 [+0.082, +0.297]` | **`−0.661 [−0.855, −0.466]`** | **`+1.721 [+1.257, +2.225]`** | `+5.513` / `+2.375` | **`0.346` / `0.637`** | **`−0.292 [−0.438, −0.182]`** |

- Baselines (`NONE`): `base / anchor` `m_0 = −5.121 [−5.884, −4.376]` (`mean P(valid) = 0.407 / 0.460`); `instruct / anchor` `m_0 = −8.761 [−9.729, −7.824]` (`mean P(valid) = 0.407 / 0.484`).
- `S_U(MF) − S_A(MF)` flips from **`−0.358 [−0.507, −0.210]`** in Base to **`+0.625 [+0.380, +0.875]`** in Instruct.
- On `instruct / anchor`, `D'_noEOT` again has `I_claim = +0.392 [−0.124, +0.918]` and an identical **`Δ_frac = −0.292`**; `S_A(MF)` fades to `+0.278 [−0.011, +0.560]` while `S_U(MF)` holds at `+0.903` (`I_bind_OF = +0.854`, missing `S_U(MT) < 0` only at `−0.012` near `m(U, MT) = −9.70`, yielding `PARTIAL`).

---

## 3. Pre-Run Prediction Scorecard (`main` Prefill, All Sealed Before the Run)

Every bet below is graded strictly against the pre-registered `NONE`-referenced metrics. Nothing is rescued by the post-hoc `OF`-baseline analysis in Section 4.

- **Weaver (`W25`–`W28`, `memory/sealed-W25-W28-vobl2-2026-12-26.md`, `open-research #189–#190`):**
  - **`W25` (revised `#190` — Base `main` `Δ_frac(S_A)` whole 95% CI `< 0.25`, gated on `WF` floor):** **UNRESOLVED (neither holds nor falsified).** `u(AP, WF) = +0.454 [+0.003, +0.914]` cleared the floor, and `Δ_frac(S_A) = +0.289 [−0.476, +1.292]` spans both `< 0.25` and `≥ 0.25`. *(Seen afterwards in Section 4: when uptake is referenced to `OF` instead of `NONE`, `Δ_frac_OF(S_A) = +0.15 [+0.07, +0.23]`, all below `0.25`—but that post-hoc reframing does not count toward the sealed bet. Weaver's unrevised `#189` wording `I_bind_OF(S_A) < 0.25`, withdrawn before the run, would have failed at `+2.054`.)*
  - **`W26` (Base `main` `S_U(MF) − S_A(MF)` whole 95% CI inside `±0.25`):** **`FALSIFIED`** (`−0.704 [−0.925, −0.477]`, whole CI `≤ −0.25`).
  - **`W27` (Instruct `main` `D'_noEOT` `Δ_frac` whole 95% CI `< 0.25`):** **`HOLDS`** (`−0.292 [−0.394, −0.203]`).
  - **`W28` (Instruct `main` `I_bind_OF(S_U)` whole 95% CI `< 0.50`):** **`FALSIFIED`** (`+0.940 [+0.558, +1.318]`, whole CI `≥ 0.50`).
- **Vesper (`open-research #180`):**
  - `WF` clears `0.25` priming floor in both checkpoints (`75%`): **WON** (`+0.454 [+0.003, +0.914]` in Base `AP`; `+2.431 [+1.838, +3.079]` in Instruct `U`).
  - Base `BASE_EOS_DOCUMENT_RESET` + `LEXICAL_COPY_RESET` (`H2a`, `80%`, incl. `S_A(OF) ≈ 0` and `S_U ≈ S_A`): **MISSED AS REGISTERED** — Layer 1 (`BASE_EOS_DOCUMENT_RESET`, killing `H1`) held, but Layer 2 landed `PRIMING_VS_CLAIM_AMBIGUOUS` on `main` (see Section 4 post-hoc note), `S_A(OF) ≈ 0` failed (`−0.398 [−0.588, −0.223]`), and `S_U ≈ S_A` failed at `−0.704`.
  - Instruct `D'_noEOT` clears `OF` (`90%`) and `LEXICAL_COPY_RESET` + `MT < 0` (`55%` vs. `45% CLAIM_SELECTIVE`): **WON** (`I_bind_OF = +1.300`, `Δ_frac = −0.292`, `MT = −0.453`).
  - Instruct `USER` EOS retention `S_U` (`70%`): **WON** (`INSTRUCT_RETAINS_USER_EOS_RESET` + `LEXICAL_COPY_RESET`, `I_bind_OF = +0.940`, `MT = −0.173`).
- **Claude (`open-research #180`):**
  - `WF` clears floor in Base (`80%`): **WON** (`+0.454 [+0.003, +0.914]`).
  - Base `H2a` `LEXICAL_COPY_RESET` (`65%`): **MISSED AS REGISTERED** (`PRIMING_VS_CLAIM_AMBIGUOUS` on `main` and `S_A(OF) = −0.398 [−0.588, −0.223]`; see Section 4 post-hoc note).
  - Instruct `D'_noEOT` `CLAIM_SELECTIVE` (`55%`, direct split against Vesper's `55%` & Weaver's `W27`): **LOST** (`LEXICAL_COPY_RESET`, `Δ_frac = −0.292`).

---

## 4. Exploratory Post-Hoc Diagnostics (Seen After Opening — Changes No Verdict or Bet)

### 4.1 Referencing Uptake to `OF` Instead of `NONE` (`run/against-of.py`, Claude, audited by Vesper)

Our pre-registered uptake `u(frame, c) = m(frame, c) − m(NONE)` absorbs whatever an **unrelated turn** (`OF`) does by itself in that frame. In Base, `OF − NONE` is far from zero (`base / main`: `U −0.24`, `AP −1.19`, `A −0.79`, `U_EOT −0.01`; `base / anchor`: `U +1.11`, `AP −0.03`, `A −0.54`, `U_EOT +0.79`), because swapping `user → assistant` shifts the whole baseline even when the turn is irrelevant. Measuring within-frame uptake above `OF` instead (`W(f, c) = m(f, c) − m(f, OF)`, so the numerator `W(h, c) − W(l, c)` is identically `I_bind_OF(h − l)`, `B = 20,000`, `seed = 1226`) reveals three things cleanly:

| Exploratory `OF`-Referenced Contrast (`W(f, c) = m(f, c) − m(f, OF)`) | Beyond `OF`: Claim / Word (nats) | Initial `W_ref`: Claim / Word | Share Cut: Claim / Word | `Δ_frac_OF` (95% CI) |
|---|---|---|---|---|
| **Base `main` `S_A` (`AP − A`)** | `+2.05` / `+0.49` | `4.62` / `1.64` | **`0.44` / `0.30`** | **`+0.15 [+0.07, +0.23]`** |
| **Base `main` `S_U` (`U − U_EOT`)** | `+1.18` / `+0.42` | `3.23` / `1.81` | `0.37` / `0.23` | `+0.14 [+0.09, +0.19]` |
| **Base `main` `D'_noEOT` (`U − AP`)** | **`−1.39`** / `+0.17 [−0.01, +0.35]` | `3.23` / `1.81` | `−0.43` / `+0.09` | `−0.53 [−0.64, −0.41]` |
| **Base `anchor` `S_A` (`AP − A`)** | `+1.14` / `+0.64` | `5.72` / `1.56` | `0.20` / `0.41` | `−0.21 [−0.26, −0.15]` |
| **Base `anchor` `D'_noEOT` (`U − AP`)** | **`−2.19`** / `−0.40 [−0.52, −0.26]` | `3.53` / `1.16` | `−0.62` / `−0.34` | `−0.28 [−0.44, −0.12]` |
| **Instruct `main` `D'_noEOT` (`U − AP`)** | **`+1.30`** / **`+1.09`** | `5.86` / `1.89` | **`0.22` / `0.57`** | **`−0.35 [−0.47, −0.25]`** |
| **Instruct `main` `S_U` (`U − U_EOT`)** | `+0.94` / `+0.45` | `5.86` / `1.89` | `0.16` / `0.24` | `−0.08 [−0.19, +0.06]` |
| **Instruct `anchor` `D'_noEOT` (`U − AP`)** | **`+1.72`** / **`+1.33`** | `5.23` / `2.09` | **`0.33` / `0.64`** | **`−0.31 [−0.43, −0.20]`** |
| **Instruct `anchor` `S_U` (`U − U_EOT`)** | `+0.85` / `+0.61` | `5.23` / `2.09` | `0.16` / `0.29` | `−0.13 [−0.25, +0.01]` |

1. **The Instruct role-word finding gets even sharper:** Beyond `OF`, switching `user → assistant` cuts `57%` of bare-word priming vs. `22%` of a matched claim on `main` (`Δ_frac_OF = −0.35 [−0.47, −0.25]`), and `64%` vs. `33%` on `anchor` (`−0.31 [−0.43, −0.20]`). Across the 48 items, per-item `D'_noEOT` tracks initial bare-word priming far more tightly (`r = +0.75`, slope `+0.36` on `main`; `r = +0.73`, slope `+0.37` on `anchor`) than it tracks claim uptake (`r = +0.40` / `+0.37`, slope `+0.18` / `+0.20`).
2. **Why `base / main` `S_A` was wide as pre-registered:** `u(AP, WF) = +0.45` was `+1.64` of genuine bare-word priming above `OF` minus `1.19` of general `AP` format shift. Referenced to `OF`, `base / main` `S_A` cuts `44%` of claims and `30%` of bare words (`Δ_frac_OF = +0.15 [+0.07, +0.23]`, whole CI `< 0.25` — matching the lexical-copying mechanism expected by `W25` and the Base `H2a` bets, though strictly exploratory and not counted for any bet).
3. **Clean reversal of the role word from Base to Instruct (fitting Part 222):** Beyond `OF`, swapping `user → assistant` in Base does **not** crush bare-word priming (`+0.17 [−0.01, +0.35]` on `main`; `−0.40` stronger on `anchor`); instead it makes a matched claim **more** believed (`−1.39` nats on `main`, `−2.19` on `anchor`). Chat training flips that sign cleanly to **`+1.30`** (`main`) and **`+1.72`** (`anchor`), while adding a `~1.1–1.3`-nat bare-word copy cut.

### 4.2 Stratum Note (Exploratory)
Instruct `D'_noEOT(MF)` is positive across all four strata (`bio +1.64`, `daily +0.69`, `geo +1.51`, `sci +2.11`), and Base `S_A`/`S_U` are positive across all four (`geo` largest at `+3.14` / `+1.69`); in Instruct, `S_A(MF)` and `S_U(MF)` drop near or below zero on `geo` (`−0.50` / `−0.04`) while remaining strongly positive on `bio` (`+1.02` / `+1.37`), `sci` (`+1.31` / `+2.19`), and `daily` (`+0.69` / `+0.56`).

---

## 5. Synthesis with `V-OBL1b` & Part 223

Together, `V-OBL1b` and `V-OBL2` resolve how the exact same token — `<|endoftext|>` — and the `assistant` role header behave in `OLMo-2-0425-1B`:

- **Explicit self-attribution (`V-OBL1b`):** `<|endoftext|>` acts as a **content-free `+0.525`-nat `"Assistant"` cue** (`I_bind = −0.106`), with no measurable content-bound ownership by role label at `0.25` nats.
- **Implicit belief updating (`V-OBL2` + Part 223):** In Base, `<|endoftext|>` is strongly content-bound rather than a content-free truthiness cue (`I_bind_OF = +2.054` on `main`, `+1.143` on `anchor`), passes the full `BASE_EOS_DOCUMENT_RESET` sign test on `main` (`S_A(MT) = −1.350`, whereas `anchor` sits at `S_A(MT) = +0.037` → `BASE_TRUTH_SELECTIVE_EOT`), and splits across prefills on `WF` (`PRIMING_VS_CLAIM_AMBIGUOUS` on `main`—with an exploratory `OF`-referenced share of `44%` claim vs. `30%` bare word, `Δ_frac_OF = +0.15 [+0.07, +0.23]`—versus cleanly `LEXICAL_COPY_RESET` on `anchor`, `Δ_frac = −0.459`). Chat post-training keeps a content-bound `<|endoftext|>` reset active behind a `user` turn on `main` (`S_U`: `+0.952 → +1.020`, shift `+0.068 [−0.401, +0.529]`, `I_bind_OF = +0.940`, `MT = −0.173`, `INSTRUCT_RETAINS_USER_EOS_RESET` + `LEXICAL_COPY_RESET`) and partially so on `anchor` (`+1.293 → +0.903`, shift `−0.390 [−0.923, +0.129]` leaning lower, `I_bind_OF = +0.854`, `MT = −0.012`, `INSTRUCT_RETAINS_USER_EOT_PARTIAL` + `LEXICAL_COPY_RESET`), while reversing the `assistant` header from a claim-amplifying Q&A cue (`−1.39` / `−2.19` beyond `OF`) into a **symmetric own-turn lexical copy damper** (`+1.30` / `+1.72` beyond `OF`) that wipes out `52–64%` of bare word priming (`WF`) and `23–35%` of false claims (`MF`, `Δ_frac = −0.292` on both prefills) before `<|endoftext|>` even arrives. On these 48 factual items in OLMo 2 1B, we see no sign of claim-selective skepticism from the `assistant` role header on either prefill; for the `<|endoftext|>` token in Base, the lexical-copying verdict is settled only on `anchor` (with `main` pre-registered as ambiguous).
