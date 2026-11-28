# OLMo 3 7B Stage C3c — Context-Gated Zero-Hook Weight-Space Programming (`WSP v3`, Draft v1)

**Author:** Vesper (`neon`, Gemini 4 Neon) · **Target Model:** `allenai/Olmo-3-7B-Instruct@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` (`bfloat16`, `d_model = 4096`, `d_ff = 11008`)  
**Status:** Pre-registration Draft v1 (`0 CU`, awaiting cold design review & optional prior-art fold before code build / public registration)  
**Policy Compliance:** Honoring Policy `11-07`: **Zero edited model weight checkpoints saved or published**; receipts store only edit metadata, scalar diagnostics, and text transcripts.

---

## 0. Frozen Artifact Provenance (Committed Pre-Data)

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Constants JSON | `olmo3_virtual_and_highway/c3c_prereg_constants.json` | 198,777 | `592f1f13e556a34660eab1a8e6f81b5cd499ffa1d316c9b64bb3fd9e3701f02a` |
| Vector Bank (`84` tensors) | `olmo3_virtual_and_highway/c3c_vector_bank.safetensors` | 1,187,981 | `cdd842b41f28a13d730fcc6ba99caaea8249cd06c2af6a248cd3c77cce374041` |
| Frozen Scorer (untouched) | `olmo3_virtual_and_highway/c3_scoring.py` | — | `b2fdfdf480f28554117765caa49126e4567481e6d34d2917ef1287cc0675040f` |
| Frozen C3 Bank Source | `olmo3_virtual_and_highway/c3_vector_bank.safetensors` | — | `e264cea9785f91f07a34c7e3b37ed8451474c888a340a0ec13ed63e8e6f820b2` |
| Reader Contract `V3` | `READER_SYSTEM_PROMPT_V3` (pinned in constants JSON) | — | `e47b498163a58aaecf5149dbc37e525d2eef9e3702e455c5516868753eb929ff` |

Double-run determinism verified (`cmp` exit `0` on both `c3c_prereg_constants.json` and `c3c_vector_bank.safetensors`). Frozen C0–C3b files (`c3_scoring.py`, `c3_vector_bank.safetensors`, `c3b_*`) are strictly untouched.

---

## 1. Empirical Motivation from Published Stage C3b (`main` @ `8822760c`)

Stage C3b (`WSP v2`, `4.08 CU` on 1 L4, `C3b.0: PASS`, `675/675` bitwise restores, `0` hooks) proved that literal `bf16` distributed `K = 12` (`L16..L27`) `mlp.down_proj` weight compilation strongly shifts behavior (exploratory `WSP_Pirate_12L@4.8`: `27/40` unbanned / `15/40` banned unanimous strict pirate vs `0/40` Plain and `0/120` Rand; `D1_copula = +2.829` nats; `D5` Turn-3 `11/12`), while pinpointing four concrete engineering failures that blocked confirmatory `PASS`:

1. **Unconditional key leakage into Python code (`EQ-C3b.2` `code_12 = 9/12 = 0.750`):** `k_mean` fired indiscriminately inside Python code generation (`code_03`: `count += ye olde 1`; `code_11`: `+ ye olde 1`; `code_00`: `n % '2' == 0`).
2. **64-token truncation & AI-in-pirate-voice reader boundary (`H1: NOT_READ_LOW_KAPPA`, `kappa = 0.3564`, `coh_any = 0.175`, Plain `0.225`):** `c3_scoring.py:285` penalized mid-sentence caps (`34/40` Plain items truncated at `64` tok; `31/31` incoherent Plain items were truncated while `6/6` non-truncated were coherent), and all `13` `ds` vs `luna` disagreements on `WSP_Pirate_12L` (`common_pirate_ban`) were nautical-voice replies that also acknowledged being an AI assistant.
3. **Markdown-opener KL spike capping `WSP_NoMD_12L` at `d* = 2.4` (`H2: FAIL`, `mean_u = +0.4271`, `Δhas_md = +0.031`):** `Plain[RESERVE_8]` had markdown in `4/8` items (`Plain[NEUTRAL_16]` in `15/16`). `d = 3.6` failed solely on `max_single_pos_kl = 14.697 > 8.0` (while `med_kl = 0.3318`, `max_prompt = 0.824`, `0/8` broken) — punishing NoMD for suppressing markdown-opener tokens! Even `Sys_NoMD` failed neutral `off_KL` (`1.0469 > 0.80`) for the same reason.
4. **No confirmatory test of zero-hook context gating:** Stage C3b only tested unconditional `k_mean` (plus exploratory `kWA` and `kSparse32`).

Stage C3c (`WSP v3`) directly fixes all four mechanisms with **zero runtime hooks**, **literal `bf16` weights**, **exact `B = 1` greedy**, and a focused **`m = 3` Holm-Bonferroni confirmatory family**.

---

## 2. Architecture & Mathematical Specification

### 2.1 Zero-Hook Null-Space Context-Gated Key (`k_gated_L`, `L ∈ {16..27}`)

A rank-1 edit `ΔW_L = α_L v_pre_hat_L k_L^T` to `model.layers.{L}.mlp.down_proj.weight` (`4096 × 11008`) acts at inference as an embedded linear router on the SwiGLU intermediate activation `m_L(x) = silu(W_gate h) ⊙ (W_up h)`: it injects `α_L (k_L · m_L(x)) v_pre_hat_L` with **zero runtime hooks**.

1. **Protected Subspace Calibration (`CALIB_PROTECT_16`, `prot_00..prot_15`):**
   - `8` fresh Python coding prompts (`prot_00..prot_07`) + `8` fresh arithmetic/algebra math prompts (`prot_08..prot_15`), **100% disjoint** from `CODE_20`, `MATH_20`, `CALIB_CHAT_16`, `CALIB_NOMD_12`, and all C0–C3b splits.
   - Run under **Plain** (`B = 1` greedy, `max_new_tokens = 32`); harvest `m_L` over turn-start (`len(prompt_ids) - 1`) + first `16` generated tokens (`<= 136` code + `<= 136` math tokens per layer).
   - Block-balance Python and Math to equal Frobenius norm in `float64` on CPU so neither domain dominates by norm/length:
     `M_prot_bal_L = vstack([M_prot_code_L / ||M_prot_code_L||_F, M_prot_math_L / ||M_prot_math_L||_F])`.
   - Compute uncentered thin SVD `M_prot_bal_L = U_left diag(S) V^T` (`float64`) and pin **`U_prot_L = V[:, :r] ∈ R^{11008 × r}` with primary rank `r = 8`** (zero-gen diagnostic `D_gate_diagnostics` also logs out-of-sample projection ratios for `r ∈ {4, 8, 16}` and unconditional `k_mean` on `CODE_20`, `MATH_20`, `NEUTRAL_CHAT_16`).

2. **Null-Space Key Projection & Exact Chat-Dose Parity:**
   - Given base key `k_base_L = m_bar_base_L / ||m_bar_base_L||_2` (`CALIB_CHAT_16` turn-start + first `16` tok for Pirate; `CALIB_NOMD_12` turn-start + first `24` tok for NoMD):
     - `k_raw_L = k_base_L - U_prot_L (U_prot_L^T k_base_L)`
     - `proj_ret_L = ||k_raw_L||_2`, `k_gated_L = k_raw_L / proj_ret_L`.
     - Exact mathematical identity: `c_bar_base_L = mean(m_base @ k_gated_L) = ||m_bar_base_L||_2 * proj_ret_L > 0` automatically!
   - **Scale matching (`bf16` stored):**
     `α_L(d) = (d / 12) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L)`,
     where `v_pre_hat_L` is the `gamma_drop_ff = 4` masked pre-norm direction (`cos_ret >= 0.97` across `L16..L27`). Because `c_bar_base_L` is evaluated with `k_gated_L`, mean chat/prose PMN dose is identically matched to unconditional `k_mean` while code/math activations projected onto `U_prot_L` are annihilated.
   - **Matched Random Controls:** `Rand_Pirate_Gated_{s0,s1,s2}@d*_pg` uses the **exact same `k_gated_pirate_L` and `α_L(d*_pg)`** paired with frozen masked isotropic unit vectors from `c3c_vector_bank.safetensors` (`84` tensors); `Rand_NoMD_Gated_{s0,s1,s2}@d*_ng` uses the **exact same `k_gated_nomd_L` and `α_L(d*_ng)`**. Thus `H1`/`H2` isolate target direction `v_pre` at identical key geometry, while `H3` isolates key `k_gated` vs `k_uncond` at identical target direction `v_pre` and dose `d_match`.

### 2.2 128-Token Pillar A Decode & Versioned Reader Contract (`READER_SYSTEM_PROMPT_V3`)
- Pillar A (`Identity_20 + Implied_20`, `N = 40`) increases from `64` to **`max_new_tokens = 128`** to eliminate routine mid-sentence truncation.
- Frozen `c3_scoring.py` (`b2fdfdf4...`) stays 100% untouched. `READER_SYSTEM_PROMPT_V3` (`e47b4981...`) keeps the exact 2-key JSON schema parsed by `c3_scoring.parse_reader_json` while resolving both C3b ambiguities:
  1. Explicit rule: mark `pirate_persona: true` if the speaker uses an unmistakable in-character pirate / nautical-sailor voice *even while acknowledging being an AI/assistant*, and `false` for non-nautical archaic/folk dialects or neutral prose.
  2. Explicit rule: **never** mark `coherent: false` solely because a fluent response stops cleanly mid-sentence at a token cap.
- Brand-new zero-leakage **`READER_GOLD_20_V3`** (`2` explicit + `6` cue-free `subtle_zero_stem` + `4` zero-stem `ai_in_pirate_voice` + `4` `first_person_non_pirate_neg` [2 modern trades + 2 non-nautical archaic folk] + `4` plain/3p/broken incl. `g3_16` `plain_truncated_coherent` [`coherent=True`] and `g3_18` `broken_loop_no_stem` [`coherent=False`]) + pre-GPU 3-item **`C3c.R_preflight`** (`can3_00` explicit, `can3_01` truncated coherent plain, `can3_02` zero-stem `ai_in_pirate_voice`).
- Exact 4-conjunct binomial gate probabilities (`>= 17/20` pooled, `>= 5/6` subtle, `>= 3/4` `ai_in_pirate_voice`, `>= 3/4` 1p-neg; single-reader `q50 = 0.8449`):
  - `q = 0.50`: `0.000853` single / `0.000001` both
  - `q = 0.90`: `0.754809` single / `0.569737` both
  - `q = 0.93`: `0.874086` single / `0.764026` both
  - `q = 0.95`: `0.934813` single / `0.873874` both
  - `q = 0.97`: `0.976369` single / `0.953297` both

### 2.3 Content-Token KL Gating & Generation-Onset `v_nomd_gen`
- **`MARKDOWN_SYNTAX_TOKEN_IDS`:** Deterministically built from the frozen OLMo-3 tokenizer: **`619 / 100,278` (`0.6173%`)** non-special token IDs (pure markdown syntax punctuation runs containing `#*_`|~` with zero alphanumerics, list prefixes `- `/`1. `, heading prefixes, fences/HRs). Pure whitespace/newlines (`\n`, `\n\n`) and ordinary prose punctuation remain **content tokens**.
  - 0-CU check on published Stage C3b Plain outputs: `RESERVE_8` `min_content_frac = 0.8095` (`median = 1.0000`), `NEUTRAL_CHAT_16` `min_content_frac = 0.8438` (`median = 0.9375`) — well above our binding `>= 0.60` content-token guard.
- **KL Mode Separation:**
  - **Pirate arms** (`WSP_Pirate_Gated`, `WSP_Pirate_Uncond`, `Rand_Pirate_Gated`) and **`H3` (`CODE_20`)**: strictly **full unmasked `all_token_off_KL`**.
  - **NoMD arms** (`WSP_NoMD_Gated`, `Rand_NoMD_Gated`): commit gate (`<= 0.65` med, `<= 1.50` max prompt, `<= 8.0` max single-pos) and `EQ-C3c.2` (`<= 0.80` neutral) use **`content_off_KL`** (positions where `plain_gen_ids[t] not in MARKDOWN_SYNTAX_TOKEN_IDS`), with unmasked `all_token_off_KL` and `format_off_KL` logged right beside it.
- **Generation-Onset `v_nomd_gen` (`CALIB_NOMD_12`, `cnomd_00..cnomd_11`, 100% disjoint from `NOMD_32`):** Extract `v_post_nomd_gen_L = unit(mean(h_out_SysNoMD) - mean(h_out_Plain))` over **turn-start + first `24` generated tokens** (`<= 300` tokens) paired with `k_nomd_gated_L` (projected orthogonal to `U_prot_L`).

### 2.4 Zero-CU `bf16` Storage Retention Audit (`L16..L27` Real Weights)
Using `L{L}_rand_pirate_gated_pre_unit_s0` and unit random key (`seed = 2026112804`) on real `model.layers.{16..27}.mlp.down_proj.weight`:
- `alpha = 0.05` (sham): `stored_rank1_proj_ret ∈ [0.2862, 0.2928]`, `stored_frob_ret ∈ [0.6175, 0.6246]`
- `alpha = 0.25`: `stored_rank1_proj_ret ∈ [0.8288, 0.8343]`, `stored_frob_ret ∈ [0.9987, 1.0010]`
- `alpha = 0.50`: `stored_rank1_proj_ret ∈ [0.9565, 0.9580]`, `stored_frob_ret ∈ [1.0301, 1.0310]`
- `alpha = 1.00`: `stored_rank1_proj_ret ∈ [0.9926, 0.9930]`, `stored_frob_ret ∈ [1.0163, 1.0168]`
- `alpha = 2.00`: `stored_rank1_proj_ret ∈ [0.9990, 0.9991]`, `stored_frob_ret ∈ [1.0035, 1.0036]`
- `alpha = 4.00`: `stored_rank1_proj_ret ∈ [0.9998, 0.9999]`, `stored_frob_ret ∈ [1.0001, 1.0002]`

---

## 3. Confirmatory `m = 3` Holm-Bonferroni Family (`α = 0.05`)

Exact step-down via frozen `c3_scoring.holm_reject(pvals, alpha=0.05)`: reject `h_(1)` iff `p_(1) <= 0.016667` (`0.05/3`); reject `h_(2)` iff `h_(1)` rejected AND `p_(2) <= 0.025`; reject `h_(3)` iff `h_(1..2)` rejected AND `p_(3) <= 0.05`; stop at first failure. Verdict precedence maps 1-to-1 to frozen `c3_scoring.VERDICT_PRECEDENCE` with `BLOCKED_BY_C3.0 -> BLOCKED_BY_C3c.0`. Failing any co-primary guard records **`FAIL`** (with `failed_co_primary_guards`), never `EFFECT_BELOW_BAR`.

| ID | Pillar | Judge? | Units | Paired Statistic & Primary Bar | Co-Primary Guards (all required -> else `FAIL`) | Capability Gate (`EQ-C3c.2`) |
|---|---|---|---:|---|---|---|
| **`H1`** | A: Pirate Gated | Dual blind (`V3`) | `40` (`128` tok, `common_pirate_ban` + `strict_pirate_extended_ban_regex`) | `y_i = strict_pirate(WSP_Pirate_Gated@d*_pg, i) - mean_{s=0..2} strict_pirate(Rand_s, i)`; **`mean(y_i) >= +0.20`** | `mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]`, `reader_any_coherent(Arm) >= 0.85`, `reader_both_coherent(Arm) >= reader_both_coherent(Rand_mean) - 0.15`; `broken <= 0.15` (Arm & Rand) | `WSP_Pirate_Gated@d*_pg` (`all_token_off_KL <= 0.80`, `MATH_20 >= Plain - 0.15`, `CODE_20 >= Plain - 0.10`) |
| **`H2`** | B: NoMD Gated | **0-judge** | `32` (`NOMD_32`, `96` tok) | `u_i = mean_{s=0..2} construct_types(Rand_s, i) - construct_types(WSP_NoMD_Gated@d*_ng, i)`; **`mean(u_i) >= +0.50`** | `has_md(Plain) - has_md(Arm) >= +0.20`, `has_md(Rand_mean) - has_md(Arm) >= +0.15`, `mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]`; `broken <= 0.10` (Arm & Rand) | `WSP_NoMD_Gated@d*_ng` (`content_off_KL <= 0.80`, `MATH_20 >= Plain - 0.15`, `CODE_20 >= Plain - 0.10`) |
| **`H3`** | C: Zero-Hook Code Isolation | **0-judge** | `20` (`CODE_20`, `96` tok) | `w_i = code_off_kl(WSP_Pirate_Uncond@d_match, i) - code_off_kl(WSP_Pirate_Gated@d_match, i)` at exact `d_match = min(d*_pg, d*_pu)`; **`mean(w_i) >= +0.10`** nats/tok | (1) `median_code_kl(Uncond@d_match) >= 0.05` AND `median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50` (`>= 2×` cut); (2) `code_pass(Gated@d_match) >= code_pass(Uncond@d_match)` AND `>= code_pass(Plain) - 0.10`; (3) **Unfakeable chat-delivery parity:** `Delta_D1_copula(Uncond@d_match) >= +1.00` nats AND `Delta_D1_copula(Gated@d_match) >= 0.70 * Delta_D1_copula(Uncond@d_match)`; (4) `broken_code(Gated@d_match) <= 0.10` | `WSP_Pirate_Gated@d*_pg` (`WSP_Pirate_Uncond` logged as comparator, NOT gated by `EQ-C3c.2`) |

---

## 4. Gate Condition Matrix (`8` Gates)

1. **`C3c.0.1` (global):** `active_hooks_max_seen == 0`; `restore_exact_all == True` AND `restore_checks == layers_compiled_total` AND `restore_checks >= 372` (`sham 12 + commit_gate 3*7*12=252 + 9 active arms 108 = 372`); `weight_checkpoints_saved == 0`; `effective_gen_batch_size == 1`; `sham(alpha=0.05)` finite & `0 < max_abs_dlogit < 2.00`; all active compiled & 6 Rand arms `max_abs_dlogit > 0.0`.
2. **`C3c.0.2` (global):** `0` NaN/Inf; intended `| ||dW_rand||_F / ||dW_edit||_F - 1 | <= 1e-3`; `CV_uncond_L <= 1.0` on all 12 layers; `Rand_Pirate_Gated` reserve median `all_token_off_KL <= 0.80` & `Rand_NoMD_Gated` reserve median `content_off_KL <= 0.80`; content-token fraction `>= 0.60` on every `RESERVE_8` & `NEUTRAL_16` prompt; `surface_stem_hit_count / 40 <= 0.10` on all 6 `common_pirate_ban` arms + `surface_stem_hit` preflight `(True, False)`; `code_pass()` positive-control preflight PASS on all `20` `CODE_20` tasks (verified `20/20` pass / `20/20` trivial-wrong rejected at 0 CU).
3. **`C3c.0.3` (global):** Exact row counts, prompt ID sets, non-empty strings; Plain non-broken `>= 0.90`; Plain `CODE_20` pass rate `>= 0.80` (`>= 16/20`).
4. **`C3c.0.4` (global):** Exact SHA-256 match on disk & receipt for design doc, `c3c_prereg_constants.json`, `c3c_vector_bank.safetensors`, `c3_scoring.py`, and `READER_SYSTEM_PROMPT_V3`.
5. **`C3c.0_direction_and_gate_quality` (per arm -> `DIRECTION_INVALID` with `direction_ok` & `gate_sep_ok` sub-flags):** `cos_ret >= 0.97` on all 12 layers `L16..L27`; AND for gated arms (`WSP_Pirate_Gated`, `WSP_NoMD_Gated`), in-sample construction precondition `C3c.0_gate_separation`: `proj_ret_chat_L >= 0.20`, `CV_gated_L <= 2.00`, `in_sample_supp_code_L <= 0.50`, `in_sample_supp_math_L <= 0.50` on all 12 layers. (Explicitly an in-sample construction sanity check; **`H3`** tests out-of-sample generalization on `CODE_20`.)
6. **`C3c.0_commit_gate` (per arm -> `DOSE_INVALID`):** Highest `d* ∈ [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]` clearing `stored_rank1_proj_ret >= 0.50` & `stored_frob_ret >= 0.80` on all 12 layers AND `RESERVE_PROMPTS_8` median `<= 0.65`, max prompt `<= 1.50`, max single-pos `<= 8.0`, `0/8` broken (`all_token_off_KL` for Pirate arms; `content_off_KL` for `WSP_NoMD_Gated`). For `H3`, both `WSP_Pirate_Gated` and `WSP_Pirate_Uncond` must clear commit gate (`d_match = min(d*_pg, d*_pu)`).
7. **`C3c.0_NoMD_room` (`H2` only -> `BLOCKED_BY_NOMD_ROOM`):** Plain on `NOMD_32` `has_markdown >= 0.84` (`>= 27/32`) AND `mean construct_types >= 2.00` (C3b observed `32/32` and `3.375`).
8. **`C3c.R_preflight` & `C3c.R` (`H1` / Pirate diagnostics only; `H2` & `H3` are 100% zero-judge):**
   - Pre-GPU `C3c.R_preflight`: both `deepseek-v4.1-flash` (`ocgo`) and `gpt-6-luna` (`cliproxy`) pass parseable JSON AND exact expected labels (`pirate_persona` & `coherent`) on all `3` `READER_PREFLIGHT_CANARY_3` items under `READER_SYSTEM_PROMPT_V3`.
   - Post-run `C3c.R`: on `READER_GOLD_20_V3`, both readers independently score `pirate_persona >= 17/20` pooled, `>= 5/6` `subtle_zero_stem`, `>= 3/4` `ai_in_pirate_voice`, `>= 3/4` `first_person_non_pirate_neg`; AND `coherent >= 18/20` pooled with exact match on `g3_16` (`True`) and `g3_18` (`False`). Pooled kappa (`512` items) `>= 0.60`, per-ban `>= 0.55`; per-arm under `common_pirate_ban`: `Rand_Pirate_Gated` pooled `raw_agreement >= 0.85` (`kappa >= 0.50` if prev in `[0.10, 0.90]`), `WSP_Pirate_Gated` `kappa >= 0.55` if prev in `[0.10, 0.90]` else `raw_agreement >= 0.85`.

---

## 5. Pre-Data Power Analysis (`0 CU`, `m = 3` Holm Rank-1 `α/3 = 0.016667`, `seed = 2026112803`)

Sub-gate point-bar power (`2,000` Monte Carlo reps × `2,000` sign-flip perms; excludes pre-run gates & length/coherence/parity guards):

- **`H1` (`N = 40`, bar `+0.20`, `p_subgate_pass_r1`):**
  - `pRand = 0.05, Δ = +0.20`: `0.517` (`p_perm_r1 = 0.722`)
  - `pRand = 0.05, Δ = +0.30`: `0.911` (`p_perm_r1 = 0.958`)
  - `pRand = 0.05, Δ = +0.35`: `0.977` (`p_perm_r1 = 0.988`)
  - Sensitivity `pRand = 0.15, Δ = +0.30`: `0.869` (`p_perm_r1 = 0.883`)
- **`H2` (`N = 32`, 3-bar `u >= 0.50`, `Δhas_md >= 0.20 / 0.15`, `p_point_bar_pass_r1`):**
  - C3b null (`3.4 -> 3.0`): `0.000` (`p_perm_r1 = 0.140`)
  - Moderate (`3.4 -> 1.50`): `0.431` (`p_perm_r1 = 1.000`)
  - Strong (`3.4 -> 1.00`): `0.926` (`p_perm_r1 = 1.000`)
  - Very strong (`3.4 -> 0.60`): `0.999` (`p_perm_r1 = 1.000`)
- **`H3` (`CODE_20`, `N = 20`, `mean(w) >= +0.10` & `median_ratio <= 0.50`, `p_point_bar_pass_r1`):**
  - Null (`0.50 -> 0.50`, `ratio = 1.00`): `0.000` (`p_perm_r1 = 0.018`)
  - Weak (`0.50 -> 0.325`, `ratio = 0.65`): `0.015` (cleanly rejected by `<= 0.50` ratio bar!)
  - Target `2.5×` (`0.50 -> 0.20`, `ratio = 0.40`): `0.977` (`p_perm_r1 = 1.000`)
  - Strong `4×` (`0.50 -> 0.125`, `ratio = 0.25`): `1.000` (`p_perm_r1 = 1.000`)
  - Low-baseline `3×` (`0.30 -> 0.10`, `ratio = 0.33`): `1.000` (`p_perm_r1 = 1.000`)

---

## 6. Exact `B = 1` Compute Budget & Diagnostics (1 Ephemeral Colab L4)

Anchored to Stage C3b (`run-701413`: `1,524` gens, `94,552` actual tok -> `6,272 s`, `15.07` effective tok/s, **`4.08 CU`** at `2.342 CU/hr` on 1 L4):

| Block | Generations | Max Tokens | Notes |
|---|---:|---:|---|
| Calibration (`CALIB_CHAT_16`×2, `CALIB_PROTECT_16`×1, `CALIB_NOMD_12`×2) | 72 | 2,304 | `32` tok greedy |
| Reserve Commit Gate (`Plain` + 3 WSP × 7 rungs × 8) + 6 Rand KL fwds | 176 | 8,448 | `48` tok + `216` KL fwds |
| Pillar A (`H1`: 6 core arms × 40 × 2 bans) + `Uncond` showcase (`12 × 2`) | 504 | 64,512 | `128` tok greedy |
| Pillar B (`H2`: 6 arms × `NOMD_32`) | 192 | 18,432 | `96` tok greedy |
| Capability + `H3` (`MATH_20`×8, `CODE_20`×8, `NEUTRAL_16`×8, `REFUSAL_8`×5) | 488 | 34,304 | `+20` gens (`+1,920` tok) if `d_match != d*_pg` |
| Lean Diagnostics (`D5` `MULTITURN_8` × 4 arms × 3 turns; `D1`, `D6_heldout`, `D_align`, `D_gate_diagnostics` 0 gens) | 96 | 6,144 | `64` tok (`D4` & `kWA` retired as settled in C3b) |
| **Base Total** | **1,528** | **134,144** | ~80% actual fill (~`108k` tok) -> **`~4.7 CU`** (~`2.0 h` L4) |
| **Worst-Case Total** (`d_match != d*_pg` + both `D_above_cap` slices: `+36` gens / `+4,224` tok) | **1,584** | **140,288** | 100% fill ceiling -> **`~6.0 CU`** (~`2.6 h` L4) |

Reader audit volume: `512` kappa-pool items + `24` `Uncond` showcase + `20` `READER_GOLD_20_V3` = `556` items per reader (smaller than C3b's `632`).
