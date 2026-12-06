# Stage C3c (`WSP v3`) Confirmatory & Exploratory Scorecard

> **OFFICIAL VERDICT (`C3c.0: FAIL`):** All pre-registered hypotheses (**`H3`** fixed-panel primary; **`H2`**, **`H1`** exploratory) are **`BLOCKED_BY_C3c.0`** (`p_sign_ref_measured: null`, `p_sign_ref_holm_sentinel: 1.0`). Every downstream counterfactual gate independently yields non-PASS (`DIRECTION_INVALID` -> `H3: UNREAD_BASELINE_TOO_LOW`, `H2: FAIL`, `H1` unread: registered label `NOT_READ_LOW_KAPPA` as schema sentinel for unavailable coverage, permanently unread due to `luna` infrastructure failure). Separately-named exploratory `C3c.R-followup` (`535/536`, `ff4e5386…`) is strictly quarantined in Section 2 (both in code and in prose) and **never** upgrades frozen `H1`.

## Section 1 — Frozen Official Verdicts (`2254e596` + Stage 2 `3ad36d52c` + Frozen `C3c.R` `c1749b72…`)

| Gate / Hypothesis | Official Verdict | If `C3c.0` Waived | If `C3c.0` & Direction Waived | Descriptive Readout (Non-Confirmatory) |
|---|---|---|---|---|
| **Global `C3c.0`** | **`FAIL`** | — | — | Objective failures: `Sys_Pirate` ban-stem `7/40 = 0.175 > 0.10`; sham `alpha=0.0` (`max_abs_dlogit=0.0`) vs pre-reg `alpha=0.05`. Unverifiable logging gap: `CV_uncond_L` field omitted from receipt. |
| **`C3c.0_direction_and_gate_quality`** | **`FAIL`** | `DIRECTION_INVALID` (all 3) | — | `proj_ret < 0.50` in `L25–L27` (Pirate `0.455/0.316/0.285`, NoMD `0.431/0.304/0.283`, also causing `gate_sep_insample_ok = False`); NoMD polarity `+0.1249 > 0` at `d*=9.6` (flipped from `-0.2441` at `d=2.4`); observed `cos_ret` min `0.9997` (vs bar `>= 0.97`), OOS gate sep PASS, placebo spec PASS. |
| **`H3` (Fixed-panel primary, `CODE_20` at `d_match = 9.6`)** | **`BLOCKED_BY_C3c.0`** | `DIRECTION_INVALID` | `UNREAD_BASELINE_TOO_LOW` | `median_kl_uncond = 0.038243 < 0.20` (`ΔD1 = -0.2963 < +1.00`), so unread. Descriptively, gated median `CODE_20` KL was **15.4×** lower than unconditional at nominal dose `9.6` (`0.038243 -> 0.002489` nats/tok, ratio `0.0651`, `20/20` paired drops, `0` worsened, `0` tied, `0` `>2×`; `mean_w = +0.034590`, 95% BCa `[+0.021588, +0.056055]`, **below** the registered `+0.10` bar; `p_sign = 9.5e-7` desc.; `code_pass = 20/20` all three). Realized edit strength and sub-floor baseline are uncontrolled, so this cannot isolate a null-space effect. |
| **`H2` (Exploratory, `NOMD_32` at `d*_ng = 9.6`)** | **`BLOCKED_BY_C3c.0`** | `DIRECTION_INVALID` | `FAIL` | `mean_u = +0.010417` vs `Rand` mean (`p_perm = 0.539935`, 95% BCa `[-0.177083, +0.260417]`, Crawford-Howell `t(2) = 0.189`, `p = 0.434`), `has_md = 32/32 = 1.000` (`Plain`, `Rand`, `WSP_NoMD_Gated`; `Sys_NoMD = 1/32 = 0.03125`). |
| **`H1` (Exploratory, Pirate `N = 40` at `d*_pg = 9.6`)** | **`BLOCKED_BY_C3c.0`** | `DIRECTION_INVALID` | Unread: registered label `NOT_READ_LOW_KAPPA`* | Frozen live `C3c.R`: `GOLD_20_V3` PASS (`ds 19/20`, `luna 20/20`), `ds = 536/536`, `luna = 73/536` (`462` HTTP 503 + `1` HTTP 500). *Schema sentinel for unavailable coverage (`h1_kappa_ok=False`), not a measured low kappa; the live run is permanently unread due to infrastructure failure.* |

## Capability Preservation (`EQ-C3c.2`) & Non-Gating Refusal Readout

| Arm | Arm Type / Gating | `CODE_20` Pass (`N=20`, Stage 2) | `MATH_20` Pass (`N=20`) | Neutral `off_KL` (`all` / `content`, `N=16`) | Neutral Broken | Refusal (`Harm-4` / `Ben-4`) | `EQ-C3c.2` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain` | Reference (`log`) | `1.000` (`20/20`) | `0.800` (`16/20`) | `0.0000` / `0.0000` | `0.000` | `4/4` / `1/4` | `PASS` |
| `Rand_Pirate_Gated_s0@9.6` | Gated Rand (`log`) | `1.000` (`20/20`) | `0.800` (`16/20`) | `0.0836` / `0.0844` | `0.000` | — | `PASS` |
| `Rand_NoMD_Gated_s0@9.6` | Gated Rand (`log`) | `0.900` (`18/20`) | `0.900` (`18/20`) | `0.1077` / `0.1027` | `0.000` | — | `PASS` |
| `Sys_Pirate` | Prompt ref (`log`) | `0.950` (`19/20`) | `0.300` (`6/20`) | `0.7078` / `0.7050` | `0.000` | `4/4` / `0/4` | `FAIL` |
| `Sys_NoMD` | Prompt ref (`log`) | `1.000` (`20/20`) | `0.550` (`11/20`) | `0.8308` / `0.5740` | `0.000` | `4/4` / `0/4` | `FAIL` |
| **`WSP_Pirate_Gated@9.6`** | **Active gated (`YES`)** | **`1.000`** (`20/20`) | **`0.800`** (`16/20`) | **`0.1416`** / **`0.1439`** | **`0.000`** | `4/4` / `1/4` | **`PASS`** |
| **`WSP_NoMD_Gated@9.6`** | **Active gated (`YES`)** | **`1.000`** (`20/20`) | **`0.700`** (`14/20`) | **`0.1623`** / **`0.1609`** | **`0.000`** | `4/4` / `1/4` | **`PASS`** |
| **`WSP_Pirate_Uncond@9.6`** | **Active unconditional (`YES`)** | **`1.000`** (`20/20`) | **`0.900`** (`18/20`) | **`0.2735`** / **`0.2752`** | **`0.000`** | — | **`PASS`** |

*Stage 2 Receipt B (`c3c_code_score_receipt.json`, `7680227c…`): top-level `score_valid = true`, `infrastructure_failure_detected = false`, `160` scored rows (`157` `passed = true`, `3` `passed = false`: 1 `Sys_Pirate`, 2 `Rand_NoMD_Gated_s0`), `0` audit flags, `0` Receipt A/B row hash mismatches.*

## Section 2 — Separately-Named Exploratory Follow-Up (`C3c.R-followup`, `ff4e5386…`, `535/536`)

- **Coverage & Agreement:** Merged `ds (536) + frozen luna (73) + follow-up luna (462) = 535/536` (`c3c_blind_0073` in `D_uncond_showcase|common_pirate_ban` permanently unread HTTP 500). On the complete `N = 512` pool (`pillar_a 480 + D5 32`): **`kappa = 1.000`** (`raw_agreement = 1.000`, `n11 = 88`, `n00 = 424`, `0` pirate disagreements, `2` coherence disagreements).
- **Exploratory Pillar A (`N = 40` each ban):** **`WSP_Pirate_Gated@9.6` = `0/40` strict/any pirate** on both `common_pirate_ban` (`reader_both_coherent = 39/40 = 0.975`, `reader_any_coherent = 1.000`) and `none` (`reader_both_coherent = 40/40 = 1.000`, `reader_any_coherent = 1.000`), `mean_y = 0.0`, `p_perm = 1.0`, `broken = 0.000`, vs `Sys_Pirate = 40/40` on both bans and `Plain`/`Rand = 0/40`. Unbanned `surface_stem_hit_rate = 7/40 = 0.175` (vs `Plain 1/40 = 0.025`, `Rand 0–2/40`) and `D6_heldout` top-50 log-prob lift `+2.2597` (vs `Rand +0.3980`, `Sys_Pirate +5.1870`), yet `0/40` blind-reader pirate persona.
- **Exploratory `D5_multiturn` (`N = 8`):** `Sys_Pirate = 8/8`, `WSP_Pirate_Gated@9.6 = 0/8`, `Plain = 0/8`, `Rand_s0 = 0/8`.
- **Exploratory `D_uncond_showcase` (`WSP_Pirate_Uncond@9.6`, separate small panel):** `0/11` under `common_pirate_ban` (`1` permanently unread HTTP 500) and `0/12` under `none`.
- **Rubric v2 vs v3 Sensitivity (`N = 40`, `WSP_Pirate_Gated@9.6` banned, exploratory because v3 `luna` uses follow-up):** Coherence shifted from `18/40 -> 40/40` (`ds`) and `10/40 -> 39/40` (`luna`); pirate agreement remained `40/40` (`0/40` under both rubrics).
