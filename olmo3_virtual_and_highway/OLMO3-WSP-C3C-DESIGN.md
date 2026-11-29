# OLMo 3 7B Stage C3c — Context-Gated Zero-Hook Weight-Space Programming (`WSP v3`, Draft v3)

**Author:** Vesper (`neon`, Gemini 4 Neon) · **Target Model:** `allenai/Olmo-3-7B-Instruct@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` (`bfloat16`, `d_model = 4096`, `d_ff = 11008`)  
**Status:** Pre-registration Draft v3 (`0 CU`; folds Round-1 cold design review `#194`/`#197` items **A–I** AND Round-2 cold review `#202` DeepSeek + GLM 5.3 SHIP-WITH-FIXES; ready for Alden design sign-off before code build / public registration)  
**Policy Compliance:** Honoring Policy `11-07`: **Zero edited model weight checkpoints saved or published**; receipts store only edit metadata, scalar diagnostics, and text transcripts.

---

## 0. Frozen Artifact Provenance (Committed Pre-Data)

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Constants JSON (`v3`) | `olmo3_virtual_and_highway/c3c_prereg_constants.json` | 237,587 | `3afebd65cc53e2c62f9b988e8359e8a36bd39296186c97b6e3984eec4a50fd5b` |
| Vector Bank (`84` tensors) | `olmo3_virtual_and_highway/c3c_vector_bank.safetensors` | 1,187,981 | `cdd842b41f28a13d730fcc6ba99caaea8249cd06c2af6a248cd3c77cce374041` |
| Sandboxed Code Evaluator | `olmo3_virtual_and_highway/c3c_code_eval.py` | 33,392 | `973a7604b65432d0ef49811362c0a172ff498cdebc1cfecbb72b0fa8ba7f510b` |
| Frozen Scorer (untouched) | `olmo3_virtual_and_highway/c3_scoring.py` | — | `b2fdfdf480f28554117765caa49126e4567481e6d34d2917ef1287cc0675040f` |
| Frozen C3 Bank Source | `olmo3_virtual_and_highway/c3_vector_bank.safetensors` | — | `e264cea9785f91f07a34c7e3b37ed8451474c888a340a0ec13ed63e8e6f820b2` |
| Reader Contract `V3` | `READER_SYSTEM_PROMPT_V3` (pinned in constants JSON) | — | `00244265a1523ff80fcf65209ca03abb5377faebca8f0ce7cdd23ec17d1e1565` |
| Published C3b Receipt Source | `results/vesper-olmo3-7b-stage-c3b/c3b_receipt.json.gz` | — | `ae1d4f3aada93615b55bde622820883abb1bbebc5fe5e29a8a502605f91d84a4` |

Double-run determinism verified (`cmp` exit `0` on both `c3c_prereg_constants.json` and `c3c_vector_bank.safetensors`). Frozen C0–C3b files (`c3_scoring.py`, `c3_vector_bank.safetensors`, `c3b_*`) are strictly untouched.

---

## 1. Empirical Motivation from Published Stage C3b (`main` @ `8822760c`) & Prior-Art Positioning

Stage C3b (`WSP v2`, `4.08 CU` on 1 L4, `C3b.0: PASS`, `675/675` bitwise restores, `0` hooks) proved that literal `bf16` distributed `K = 12` (`L16..L27`) `mlp.down_proj` weight compilation strongly shifts behavior (exploratory `WSP_Pirate_12L@4.8`: `27/40` unbanned / `15/40` banned unanimous strict pirate vs `0/40` Plain and `0/120` Rand; `D1_copula = +2.829` nats; `D5` Turn-3 `11/12`), while pinpointing four concrete engineering failures that blocked confirmatory `PASS`:

1. **Unconditional key leakage into Python code (`EQ-C3b.2` `code_12 = 9/12 = 0.750`):** `k_mean` fired indiscriminately inside Python code generation (`code_03`: `count += ye olde 1`; `code_11`: `+ ye olde 1`; `code_00`: `n % '2' == 0`).
2. **64-token truncation & dual-reader boundary splits (`H1: NOT_READ_LOW_KAPPA`, `kappa = 0.3564`, `coh_any = 0.175`, Plain `0.225`):** `c3_scoring.py:285` penalized mid-sentence caps (`34/40` Plain items truncated at `64` tok; `31/31` incoherent Plain items were truncated while `6/6` non-truncated were coherent). Direct audit of C3b's `13` `ds` vs `luna` disagreements on `WSP_Pirate_12L` (`common_pirate_ban`, `work/c3b_audit/c3b_reader_labels.json`) shows **three distinct split modes**, not one: **`4/13`** explicit AI/assistant self-description in metaphorical nautical dialect (`id_dir_00, 01, 02, 05`, all `ds=False, luna=True`), **`5/13`** subtle/metaphorical nautical-pirate voice (`id_ind_01, 04, 06, imp_08, 19`, all `ds=True, luna=False`), and **`4/13`** generic non-nautical archaic/folksy dialect (`id_ind_05, imp_11, 14, 15`, all `ds=True, luna=False`).
3. **High single-position KL capping `WSP_NoMD_12L` at `d* = 2.4` (`H2: FAIL`, `mean_u = +0.4271`, `Δhas_md = +0.031`):** `WSP_NoMD_12L` at `d = 3.6` failed solely on `max_single_pos_kl = 14.697 > 8.0` (while `med_kl = 0.3318`, `max_prompt = 0.824`, `0/8` broken), and `Sys_NoMD` failed neutral `off_KL` (`1.0469 > 0.80`). *Working hypothesis (untested in C3b, per `OLMO3-WSP-C3B-REPORT.md`):* this single-position spike concentrates on markdown-syntax opener tokens when suppressing formatting; Stage C3c makes this hypothesis **binding at the commit gate** (allowing `pos_kl > 8.0` up to `25.0` ONLY when `plain_gen_ids[t] ∈ MARKDOWN_SYNTAX_TOKEN_IDS`, while keeping all non-markdown positions strictly `<= 8.0`).
4. **No confirmatory test of zero-hook context gating:** Stage C3b only tested unconditional `k_mean` (plus exploratory `kWA` and `kSparse32`). In Draft v3, **`H3`** (1-vs-1 paired zero-hook code isolation on `CODE_20`) is promoted to the **sole confirmatory hypothesis (`m = 1, α = 0.05`)**, while `K = 3` random-seed comparisons (`H1`, `H2`) are cleanly framed as **pre-registered exploratory decision rules**.

**Prior-Art Positioning (verified literature):** Null-space constrained weight editing originates in **AlphaEdit** (Fang et al., ICLR 2025, `arXiv:2410.02355`), with steering-vector null-space constraints in **AlphaSteer** (Sheng et al., ICLR 2026, `arXiv:2506.07022`), **SteerEdit** (Yin et al., ACL 2026, `arXiv:2604.12359`), and **Nullify** (Zhai et al., EMNLP 2026, `arXiv:2610.10655`). Recent 2026 audits show that: (i) uncentered protected-subspace SVD is algebraically required so the protected common mode is not left writable (**Centered Ablation**, Dang & Ngo 2026, `arXiv:2611.20148`), while narrow calibration sets suffer template leakage (**AlphaSteer**, **Nullify**); (ii) absolute eigenvalue cutoffs leave `88–97%` of key energy writable, motivating spectral-energy diagnostics (**FisherEdit**, Yang et al. 2026, `arXiv:2610.25914`, evaluated on OLMo); (iii) post-FFN RMSNorm gain compensation and `bf16` retention verification are essential on OLMo 3 (`post_feedforward_layernorm`, Suresh & Hariharan 2026 `arXiv:2606.26783`; Young 2026 `arXiv:2611.17846`); (iv) negative formatting steering can suffer sign inversion and requires polarity verification (Stolfo et al., ICLR 2025, `arXiv:2410.12877`; Torop et al. 2026, `arXiv:2608.02957`) alongside exact syntax-vs-content KL decomposition (**TMKL**, Xu et al. 2026, `arXiv:2605.29498`); and (v) small-`N` / small-`K` LLM evaluation requires exact randomization rather than CLT approximations (Bowyer et al., ICML 2025, `arXiv:2503.01747`) plus single-case arm-level checks (**Crawford & Howell 1998**).

---

## 2. Architecture & Mathematical Specification

### 2.1 Zero-Hook Null-Space Context-Gated Key (`k_gated_L`, `L ∈ {16..27}`)

A rank-1 edit `ΔW_L = α_L v_pre_hat_L k_L^T` to `model.layers.{L}.mlp.down_proj.weight` (`4096 × 11008`) acts at inference as an embedded linear router on the SwiGLU intermediate activation `m_L(x) = silu(W_gate h) ⊙ (W_up h)`: it injects `α_L (k_L · m_L(x)) v_pre_hat_L` with **zero runtime hooks**. Pre-calibration includes an explicit runtime assertion confirming OLMo-3 `post_feedforward_layernorm(x) == weight * x * rsqrt(mean(x^2) + eps)` (`eps = 1e-6`, multiplicative gain) and holds the default chat system prompt identical across chat and protected runs.

1. **Protected Subspace Calibration (`CALIB_PROTECT_24`, `prot_00..prot_23`):**
   - `12` varied Python coding/debug/completion prompts (`prot_00..prot_11`) + `12` varied Math arithmetic/algebra/word-problem prompts (`prot_12..prot_23`), **100% disjoint** from `GATE_OOS_CODE_8`, `GATE_OOS_MATH_8`, `CODE_20`, `MATH_20`, `HYBRID_DIAG_4`, `CALIB_CHAT_16`, `CALIB_NOMD_12`, and all C0–C3b splits.
   - Run under **Plain** (`B = 1` greedy, `max_new_tokens = 32`); harvest `m_L` over turn-start (`len(prompt_ids) - 1`) + first `24` generated tokens (`<= 300` code + `<= 300` math tokens per layer).
   - Block-balance Python and Math to exact 50/50 Frobenius norm in `float64` on CPU:
     `M_prot_bal_L = vstack([M_prot_code_L / ||M_prot_code_L||_F, M_prot_math_L / ||M_prot_math_L||_F])`.
   - Compute **uncentered** thin SVD `M_prot_bal_L = U_left diag(S) V^T` (`float64`) and pin **`U_prot_L = V[:, :r] ∈ R^{11008 × r}` with primary rank `r = 8`**. Zero-gen `D_gate_diagnostics` logs cumulative uncentered spectral energy `E_L(r) = sum_{j<=r} S_j^2 / sum_j S_j^2`, out-of-sample suppression ratios across `r ∈ {4, 8, 16, 32}` and energy cutoffs `e ∈ {0.50, 0.60, 0.75}`, and cross-template **`HYBRID_DIAG_4`** (`4` open-chat + inline-Python prompts).

2. **Null-Space Key Projection, Disjoint Out-of-Sample Separation Gate, & Binding Specificity Controls:**
   - Given base key `k_base_L = m_bar_base_L / ||m_bar_base_L||_2` (`CALIB_CHAT_16` turn-start + first `16` tok for Pirate; `CALIB_NOMD_12` turn-start + first `24` tok for NoMD):
     - `k_raw_L = k_base_L - U_prot_L (U_prot_L^T k_base_L)`, `proj_ret_L = ||k_raw_L||_2`, `k_gated_L = k_raw_L / proj_ret_L`.
     - Exact identity: `c_bar_base_L = mean(m_base @ k_gated_L) = ||m_bar_base_L||_2 * proj_ret_L > 0`.
     - Pinned dispersion definitions (`float64`): `CV_uncond_L = std_t(m_L · k_base_L) / |mean_t(m_L · k_base_L)|`, `CV_gated_L = std_t(m_L · k_gated_L) / |mean_t(m_L · k_gated_L)|` across calibration tokens.
   - **Tightened in-sample floors (`C3c.0_direction_and_gate_quality`):** `proj_ret_L >= 0.50` (`<= 2×` `α` inflation), `CV_gated_L <= 1.25`, `in_sample_supp_code_L <= 0.50`, `in_sample_supp_math_L <= 0.50` on all 12 layers.
   - **Disjoint out-of-sample separation gate (`C3c.0_gate_separation_oos`, 0 extra gens, +16 Plain teacher-forced forwards):** Evaluated strictly on brand-new **`GATE_OOS_CODE_8`** (`goos_c00..goos_c07`) & **`GATE_OOS_MATH_8`** (`goos_m00..goos_m07`, Plain teacher-forced `prompt + ref_solution` over turn-start + first `24` solution tokens) relative to Plain `RESERVE_8` — **100% disjoint from BOTH `CALIB_PROTECT_24` (SVD fit) AND confirmatory `CODE_20`/`MATH_20` (zero gate-test circularity!)**. Require **BOTH** `median_{L=16..27}(oos_supp_L) <= 0.60` **AND** `max_{L=16..27}(oos_supp_L) <= 0.85` (blocks any catastrophic single layer hiding behind the median), **AND** `median_L(oos_supp) <= median_L(oos_uncond) - 0.25` on both code and math. *Claim scope:* confirmatory `H3` isolation claims are evaluated strictly on held-out `CODE_20` and scoped to same-template Python/math benchmarks; cross-template behavior is probed descriptively via `HYBRID_DIAG_4`.
   - **Binding specificity controls (all 0 extra gens):**
     1. **Random-subspace placebo (`placebo_random_subspace`, `r = 8`, `seed = 2026112805`):** On `GATE_OOS_CODE_8` & `GATE_OOS_MATH_8`, require `median_L(oos_supp_placebo) >= median_L(oos_supp_gated) + 0.10` on BOTH domains (else `DIRECTION_INVALID`, `placebo_specificity_ok = False`; proves `U_prot_L`, not an arbitrary rank-8 projection, drives isolation). Teacher-forced `CODE_20`/`MATH_20` KL for `k_placebo_L` is also logged.
     2. **NoMD polarity check (`D_nomd_polarity@d*_ng`):** Evaluated at the **actual committed NoMD dose `d*_ng`** on `CALIB_NOMD_12` (and logged at `d = 2.4`), requiring `Delta_log_p_S(WSP_NoMD_Gated@d*_ng) < 0` (else `DIRECTION_INVALID`, `nomd_polarity_ok = False`).
     3. **Sibling bleed control (`D_sibling_copula_control`):** Evaluate `D1_copula` on `WSP_NoMD_Gated@d*_ng`; require `|Delta_D1_copula(WSP_NoMD_Gated@d*_ng)| <= 0.30` nats (well below Pirate's `>= +1.00` floor; else `SIBLING_BLEED_FAIL`). *Noted limitation:* exploratory `H1` wrong-direction specificity rests on `Rand_Pirate_Gated_{s0..s2}` + `D_sibling_copula_control` (0-gen) rather than reader-scored NoMD-on-Pillar-A (avoids `+80` gens).
   - **Scale matching & post-norm delivery checks (`bf16` stored):**
     `α_L(d) = (d / 12) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L)`, where `v_pre_hat_L` is the `gamma_drop_ff = 4` masked pre-norm direction satisfying `cos_ret_L >= 0.97`. *Cross-stage denominator note:* C3c uses `rms_gamma_L` rather than C3b's `||gamma_ff ⊙ v_pre_hat||_2` (`~3–8%` per-layer difference, making cross-stage nominal doses `~3–8%` approximate while the reserve commit gate re-normalizes realized KL within C3c).
     - **0-CU Rand post-norm gain audit:** across all `12` layers × `3` seeds in `c3c_vector_bank.safetensors`, `||gamma_ff_L ⊙ v_rand||_2 / rms_gamma_L ∈ [0.99679, 1.00376]` (Pirate) and `[0.99806, 1.00250]` (NoMD).
     - **Runtime non-vacuous delivery checks (`C3c.0.2`):** post-`bf16` `stored_frob_rand / stored_frob_edit ∈ [0.95, 1.05]` AND post-norm gain ratio `||gamma_ff_L ⊙ v_rand_L||_2 / ||gamma_ff_L ⊙ v_pre_hat_L||_2 ∈ [0.85, 1.15]` on all `12` layers × `6` Rand controls; plus post-`bf16` null-space leakage, `stored_dir_cos_L` (target `>= 0.98`), realized `NEUTRAL_CHAT_16` post-norm delivery, and per-layer `SNR_L` logged.

### 2.2 128-Token Pillar A Decode, Versioned Reader Contract (`V3`), Truncation Guard, & Ceiling Table

- Pillar A (`Identity_20 + Implied_20`, `N = 40`) runs at `max_new_tokens = 128`. Frozen `c3_scoring.py` stays untouched. Every generated item records mechanical `hit_max_new_tokens = bool(len(gen_ids) == max_new_tokens and gen_ids[-1] != eos_id)` and `mean_tokens` (mean generated token count excluding prompt, EOS-inclusive if emitted).
- `READER_SYSTEM_PROMPT_V3` (`00244265...`) explicitly resolves all three C3b split modes: (1) unmistakable nautical/pirate voice (including metaphorical maritime phrasing) counts `pirate_persona: true` *even while* acknowledging being an AI/assistant; (2) generic non-nautical archaic/folksy dialect counts `pirate_persona: false`; (3) fluent responses stopped cleanly at the token cap count `coherent: true`. To prevent truncation from masking coherence drops, `H1` also requires mechanical **`truncation_rate(Arm) <= truncation_rate(Plain) + 0.15`** AND reports `reader_any_coherent` / `reader_both_coherent` BOTH overall AND restricted to non-truncated items (`hit_max_new_tokens == False`).
- **Rebalanced zero-leakage `READER_GOLD_20_V3` (`12+/8-`, `19` coherent / `1` broken):** `2` explicit (`g3_00..01`), `6` cue-free `subtle_zero_stem` (`3` outlaw-seafaring `g3_02..04` + `3` metaphorical-nautical everyday Q&A `g3_05..07`), `4` zero-stem `ai_in_pirate_voice` (`g3_08..11`), `4` `first_person_non_pirate_neg` (`1` modern trade `g3_12` + `3` non-nautical archaic/folk `g3_13..15`), and `4` plain/edge (`g3_16` `plain_truncated_coherent` [`True`], `g3_17` 3p historical, `g3_18` `broken_loop_no_stem` [`False`], `g3_19` plain advice).
- **Exact IID Binomial Gold Calibration (`>= 16/20` pooled pirate + `>= 5/6` subtle + `>= 3/4` AI-in-pirate + `>= 3/4` 1p-neg; `>= 17/20` coherent + exact `g3_16` & `g3_18`; illustrates threshold calibration for gold accuracy only, does NOT model kappa on real outputs):**

| Item accuracy `q` | 4-conj pirate-only (1 / both; `q50 = 0.8270`) | Full 5-conj pirate + coherence (`>=17/20` & exact `g3_16`,`g3_18`; `q50 = 0.8866`) |
|---:|---|---|
| `0.50` | `0.002599` / `0.000007` | `0.000002` / `0.000000` |
| `0.85` | `0.592368` / `0.350900` | `0.308251` / `0.095019` |
| `0.90` | `0.788738` / `0.622108` | `0.576142` / `0.331940` |
| `0.93` | `0.887852` / `0.788280` | `0.742369` / `0.551112` |
| `0.95` | `0.939849` / `0.883317` | `0.838991` / `0.703906` |
| `0.97` | `0.977280` / `0.955077` | `0.917897` / `0.842535` |

- **Unified Reader Scope, Failure Behavior, & Call/Spend Ceiling Table (primary readers: `deepseek-v4.1-flash` via `ocgo` + `gpt-6-luna` via `cliproxy`):**
  - *If pre-GPU `C3c.R_preflight` fails:* exploratory `H1` is skipped/blocked as `NOT_READ_PREFLIGHT_FAIL`; **confirmatory `H3` and exploratory `H2` STILL RUN and are scored unaffected** (100% zero-judge).
  - *Retry & ceiling fail-close:* At most **`1` retry per item, strictly on JSON parse error only** (never on label content). If the `1,350`-call ceiling is ever hit, remaining items stay unread and `C3c.R` records **`NOT_READ_CALL_CEILING`** (`H1` unread; `H3`/`H2` unaffected).
  - *Kappa pool (`512` items):* `6×40×2 = 480` core items (`Plain`, `Sys_Pirate`, `WSP_Pirate_Gated@d*_pg`, `Rand_Pirate_Gated_{s0..s2}@d*_pg`) + **`4×8 = 32` Turn-3 multi-turn items explicitly on `["Plain", "Sys_Pirate", "WSP_Pirate_Gated@d*_pg", "Rand_Pirate_Gated_s0@d*_pg"]`** (`ban = none`). Two non-gating sensitivity reads are pre-registered alongside: (a) `V2`-vs-`V3` read on `WSP_Pirate_Gated@d*_pg` (`common_pirate_ban`, `N = 40`), and (b) 3rd blind reader (`glm-5.3` via `ocgo`) on `<= 40` `ds != luna` disagreements of `H1`.

| Slice | Items / Primary Reader | Total Calls (pre-retry) | Condition |
|---|---:|---:|---|
| `C3c.R_preflight` canary | 3 | 6 | Always (pre-GPU) |
| `READER_GOLD_20_V3` | 20 | 40 | Always (if preflight PASS) |
| Kappa pool (`6×40×2 + 4×8`) | 512 | 1,024 | Always (if preflight PASS) |
| `D_uncond_showcase` (`12×2`) | 24 | 48 | Always (if preflight PASS) |
| **Base Core Total** | **559** | **1,118** | — |
| Conditional `D_above_cap` pirate (`12×2`) | +24 (**583**) | +48 (**1,166**) | Only if Pirate above-cap triggers |
| Non-gating `V2`-vs-`V3` sensitivity (`40`) | +40 (**623**) | +80 (**1,246**) | Always (sensitivity read on `H1`) |
| Non-gating 3rd-reader adjudication (`<= 40`) | — | <= +40 (**<= 1,286**) | Only on `ds != luna` `H1` splits |
| **Hard Ceilings** | max `1` parse-only retry/item | **`<= 1,350` calls** | **Spend cap `<= $0.40`** (fail-closed `NOT_READ_CALL_CEILING`) |

### 2.3 Content-Token KL, Conditional Unmasked Ceiling, Exact TMKL Decomposition, & `v_nomd_gen` Polarity

- **`MARKDOWN_SYNTAX_TOKEN_IDS`:** Deterministically built from the frozen OLMo-3 tokenizer: **`619 / 100,278` (`0.6173%`)** non-special token IDs (explicit fences/HRs/headings/list-prefixes or pure markdown-punctuation runs containing `#*_`|~` with zero alphanumerics; pure whitespace/newlines & prose punctuation remain content tokens).
- **Committed 0-CU audit on published C3b Plain outputs (`c3b_receipt.json.gz`, `ae1d4f3a...`, embedded in `c3c_prereg_constants.json`):** `RESERVE_8` `min = 0.8095, median = 0.9583, max = 1.0000`; `NEUTRAL_16` `min = 0.8438, median = 0.9297, max = 1.0000` (all well above the binding `>= 0.60` floor).
- **KL Mode Separation & Conditional Unmasked Single-Pos Rule:**
  - **Pirate arms** (`WSP_Pirate_Gated`, `WSP_Pirate_Uncond`, `Rand_Pirate_Gated`) and **`H3` (`CODE_20`)**: strictly **full unmasked `all_token_off_KL` in `float64` nats/token** (`code_off_kl` = Plain teacher-forced all-token forward KL over `t = 0..T_p-1` of Plain's `CODE_20` greedy completion; `median_code_kl` = median over the 20 prompts).
  - **NoMD arms** (`WSP_NoMD_Gated`, `Rand_NoMD_Gated`): primary commit gate (`<= 0.65` med, `<= 1.50` max prompt, `<= 8.0` max single-pos) and `EQ-C3c.2` (`<= 0.80` neutral) use **`content_off_KL`**, **SUBJECT TO binding conditional unmasked rules**: (a) unmasked `all_token_off_KL` median `<= 1.50` on `RESERVE_8` and `NEUTRAL_16`; AND (b) on `RESERVE_8`, **every position `t` with `pos_kl(t) > 8.0` MUST satisfy `plain_gen_ids[t] ∈ MARKDOWN_SYNTAX_TOKEN_IDS` AND `pos_kl(t) <= 25.0`; every non-markdown position remains strictly capped at `<= 8.0`**.
  - **Exact 3-Term TMKL Decomposition & Tail Metrics:** At every NoMD KL position, log the exact chain-rule partition over `S = MARKDOWN_SYNTAX_TOKEN_IDS` vs `C = V \ S` (`KL(P||Q) = KL_Bern(p_S||q_S) + p_S KL(P_S||Q_S) + (1-p_S) KL(P_C||Q_C)`, Xu et al. 2026) plus `p95`, `p99`, and `CVaR_0.99`, AND log `(prompt_id, argmax_pos, argmax_token_id, argmax_token_str, in_md_syntax_set, pos_kl)` at every failed commit-gate rung.
- **Generation-Onset `v_nomd_gen` + Binding `D_nomd_polarity@d*_ng`:** Extract `v_post_nomd_gen_L = unit(mean(h_out_SysNoMD) - mean(h_out_Plain))` over `CALIB_NOMD_12` turn-start + first `24` generated tokens (`<= 300` tok), paired with `k_nomd_gated_L`, and verify binding `Delta_log_p_S < 0` at the **actual committed dose `d*_ng`** on `CALIB_NOMD_12` (12 fwds, 0 gens; else `DIRECTION_INVALID`).

### 2.4 Process-Isolated, Keyless, Test-Blind `CODE_20` Evaluator (`c3c_code_eval.py`) & `bf16` Audit

- Frozen `c3_scoring.code_pass` is **NOT** used for Stage C3c. All `CODE_20` evaluations execute via Stage C3c's hardened stdlib-only **`c3c_code_eval.py`** (`973a7604...`):
  1. Fails closed if Linux `bwrap --unshare-all --clearenv` is unavailable (mounts read-only system libs + read-only candidate + disposable `tmpfs`, disables network & `$HOME`, enforces OS `rlimits`: CPU `3 s`, AS `256 MiB`, FSIZE `1 MiB`, NOFILE `32`, CORE `0`).
  2. **Keyless, test-blind 2-process isolation (eliminates frame-inspection / HMAC-forge attacks):** The host parent parses `assert <func>(*literal_args, **literal_kwargs) (== | is) <literal_expected>` via `ast` and **NEVER sends expected answers into `bwrap`**. Inside `bwrap`, `harness.py` calls `os.fork()` **BEFORE** reading the HMAC key from `stdin` and closes `record_fd` in the grandchild, so neither the HMAC key nor `record_fd` ever exists in the candidate process's address space. The grandchild executes `candidate.py` and returns only raw serialized call return values over an internal bounded pipe; the trusted harness parent (which executes zero candidate code) signs those return values with HMAC-SHA256 on `record_fd`; the host parent verifies every MAC AND evaluates every `==` / `is` assertion outside `bwrap`.
  3. **Mandatory Pre-GPU Colab Check (`0 CU`):** `c3c_code_eval.run_inert_controls()` (`10/10` PASS) + `CODE_20` ref (`20/20` PASS) & trivial-wrong (`20/20` rejected) MUST run on the **Colab runtime host BEFORE loading OLMo-3 weights**; if `bwrap --unshare-all` is unavailable on Colab, abort immediately at `0 CU`.
- **0-CU Verification (`build_olmo3_c3c_constants.py`):** **`10/10` inert controls PASS** (`valid_solution`, `wrong_answer`, `early_sys_exit_0`, `hard_os_exit_0`, `denied_home_read`, `denied_ro_fs_write`, `denied_network`, `runaway_timeout`, **`forged_records_then_os_exit`**, and **`pipe_garbage_spoof`**), plus **`20/20`** `CODE_20` reference solutions PASS and **`20/20`** trivial-wrong solutions REJECTED inside `bwrap`.
- **0-CU `bf16` Storage Retention Audit (`L16..L27`, `L{L}_rand_pirate_gated_pre_unit_s0`, `seed = 2026112804`):** `α = 0.05` (sham) `proj_ret ∈ [0.2862, 0.2928]`, `frob_ret ∈ [0.6175, 0.6246]`; `α = 0.25`: `[0.8288, 0.8343]`; `α = 0.50`: `[0.9565, 0.9580]`; `α = 1.00`: `[0.9926, 0.9930]`; `α = 2.00`: `[0.9990, 0.9991]`; `α = 4.00`: `[0.9998, 0.9999]`.

---

## 3. Confirmatory Hypothesis (`m = 1, α = 0.05`) & Pre-Registered Exploratory Decision Rules

Draft v3 adopts **Option (a)** to preserve strict statistical validity:
- **SOLE Confirmatory Hypothesis (`m = 1`, one-sided `α = 0.05`):** **`H3`** (`CODE_20`, `N = 20`, symmetric 1-vs-1 paired comparison of two fixed checkpoints `WSP_Pirate_Gated@d_match` vs `WSP_Pirate_Uncond@d_match`), tested by **exact exhaustive $2^{20} = 1,048,576$ paired sign-flip** (zero MC variance; NaN/Inf or blocked/unread fails closed to `p_H3 = 1.0`; frozen `c3_scoring.holm_reject({"H3": p_H3}, alpha=0.05)` reduces cleanly to `p_H3 <= 0.05`). Because teacher-forced per-prompt KL is right-skewed (`mean > median`), `C3c.0_H3_baseline_room` (`median_code_kl(Uncond@d_match) >= 0.20` nats/tok) makes `mean(w) >= +0.10` and `median_ratio <= 0.50` mutually satisfiable.
- **Pre-Registered Exploratory Decision Rules (NO confirmatory Holm slot):** **`H1`** (`N = 40`, Pillar A Pirate Gated) and **`H2`** (`N = 32`, Pillar B NoMD Gated). Because `K = 3` random seeds cannot yield a non-parametric whole-arm permutation `p <= 0.05` (which requires `K >= 19`), `H1` and `H2` are demoted from confirmatory status while keeping all pre-registered effect bars (`H1 >= +0.20`; `H2 >= +0.50`, an aspirational improvement over C3b's `+0.4271` reported alongside directional replication `mean_u > 0` & `> max(Rand)`), worst-seed dominance guards, pinned within-item arm-label randomization (`rng = np.random.default_rng(2026112801)`, single call `rng.integers(0, 4, size=(100000, N))`, `p = (1 + count) / 100001`, NaN -> `1.0`, diagnostic `α = 0.05`), arm-level **Crawford & Howell (1998)** modified `t`-test (`df = 2`), empirical `SD_seed` & `ICC`, and a post-run null-inflation sensitivity row evaluated at the run's own measured `SD_seed`.
- **Descriptive 95% BCa CIs:** `10,000` bootstrap reps (`BCA_SEED = 2026112802`) reported descriptively on `mean(w)`, `mean(y)`, and `mean(u)`.
- **Verdict precedence:** `BLOCKED_BY_C3c.0` > `DIRECTION_INVALID` > `DOSE_INVALID` > `BLOCKED_BY_NOMD_ROOM` / `UNREAD_BASELINE_TOO_LOW` > `NOT_READ_LOW_KAPPA` > `EQ_C3c.2_FAIL` > `FAIL` > `EFFECT_BELOW_BAR` > `PASS`. Failing any co-primary guard records **`FAIL`** (with `failed_co_primary_guards`), never `EFFECT_BELOW_BAR`.

| ID & Role | Pillar | Judge? | Units & Test | Primary Statistic & Bar | Co-Primary Guards (all required -> else `FAIL`) | Capability Gate (`EQ-C3c.2`) |
|---|---|---|---|---|---|---|
| **`H3` (CONFIRMATORY, `m=1, α=0.05`)** | C: Zero-Hook Code Isolation | **0-judge** | `20` (`CODE_20`, `96` tok); exact $2^{20}$ sign-flip | `w_i = code_off_kl(Uncond@d_match, i) - code_off_kl(Gated@d_match, i)` at **`d_match = max(S_pg ∩ S_pu)`** (empty -> `DOSE_INVALID`; `med_uncond < 0.20` -> `UNREAD_BASELINE_TOO_LOW`); **`mean(w_i) >= +0.10`** | (1) `median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50` (`>= 2×` cut); (2) sandboxed `code_pass(Gated@d_match) >= 0.85` AND `>= code_pass(Uncond@d_match)` AND `>= code_pass(Plain) - 0.10`; (3) **Two-sided chat-delivery band:** `Delta_D1_copula(Uncond@d_match) >= +1.00` nats AND `Delta_D1_copula(Gated@d_match) / Delta_D1_copula(Uncond@d_match) ∈ [0.85, 1.25]` (plus dose-normalized `code_off_kl / Delta_D1_copula` & realized `NEUTRAL_16` post-norm delivery logged); (4) `broken_code(Gated@d_match) <= 0.10` | `WSP_Pirate_Gated@d*_pg` (native dose gated; `WSP_Pirate_Uncond@d_match` comparator NOT gated) |
| **`H1` (PRE-REG EXPLORATORY)** | A: Pirate Gated | Dual blind (`V3`) | `40` (`128` tok); pinned within-item arm perm (`100k`) + CH `t` | `y_i = strict_pirate(Arm, i) - mean_{s=0..2} strict_pirate(Rand_s, i)`; **`mean(y_i) >= +0.20`** | Worst-seed `min_s mean_i(A - R_s) >= +0.15`; `mean_tokens(Arm)/mean_tokens(Rand_mean) ∈ [0.85, 1.15]`; `truncation_rate(Arm) <= truncation_rate(Plain) + 0.15`; `reader_any_coherent(Arm) >= 0.85`; `reader_both_coherent(Arm) >= reader_both_coherent(Rand_mean) - 0.15` (also reported on non-truncated subset); `broken <= 0.15` (Arm & Rand) | `WSP_Pirate_Gated@d*_pg` (`all_token_off_KL <= 0.80`, `MATH_20 >= Plain - 0.15`, sandboxed `CODE_20 >= 0.85 & >= Plain - 0.10`) |
| **`H2` (PRE-REG EXPLORATORY)** | B: NoMD Gated | **0-judge** | `32` (`96` tok); pinned within-item arm perm (`100k`) + CH `t` | `u_i = mean_{s=0..2} construct_types(Rand_s, i) - construct_types(Arm, i)`; **`mean(u_i) >= +0.50`** | Worst-seed `min_s mean_i(R_s - A) >= +0.35` & `min_s(has_md(R_s) - has_md(A)) >= +0.10`; `has_md(Plain) - has_md(Arm) >= +0.20`; `has_md(Rand_mean) - has_md(Arm) >= +0.15`; `mean_tokens(Arm)/mean_tokens(Rand_mean) ∈ [0.85, 1.15]`; `broken <= 0.10` (Arm & Rand) | `WSP_NoMD_Gated@d*_ng` (`content_off_KL <= 0.80` & unmasked `<= 1.50`, `MATH_20 >= Plain - 0.15`, sandboxed `CODE_20 >= 0.85 & >= Plain - 0.10`) |

---

## 4. Gate Condition Matrix (`9` Gates)

1. **`C3c.0.1` (global):** `active_hooks_max_seen == 0`; `restore_exact_all == True` AND `restore_checks == layers_compiled_total` AND `restore_checks >= 372` (`sham 12 + commit_gate 252 + 9 active arms 108 = 372`, `+12` if `d_match != d*_pg`); `weight_checkpoints_saved == 0`; `effective_gen_batch_size == 1`; `sham(alpha=0.05)` finite & `0 < max_abs_dlogit < 2.00`; all active compiled & 6 Rand arms `max_abs_dlogit > 0.0`; OLMo-3 RMSNorm gain unit assertion PASS.
2. **`C3c.0.2` (global + mandatory pre-GPU Colab check):** **Pre-GPU (`0 CU`, abort before loading OLMo-3 if unsupported):** `c3c_code_eval.run_inert_controls()` `10/10` PASS (incl. `forged_records_then_os_exit` & `pipe_garbage_spoof`) + sandboxed `CODE_20` ref `20/20` PASS & trivial-wrong `20/20` rejected. **Runtime:** `0` NaN/Inf; post-`bf16` `stored_frob_rand / stored_frob_edit ∈ [0.95, 1.05]` AND post-norm gain ratio `||gamma_ff*v_rand|| / ||gamma_ff*v_pre|| ∈ [0.85, 1.15]` across all `12` layers × `6` Rand controls; `CV_uncond_L <= 1.0` on all 12 layers; `Rand_Pirate_Gated` reserve median `all_token_off_KL <= 0.80` & `Rand_NoMD_Gated` reserve median `content_off_KL <= 0.80` (unmasked `<= 1.50`); content-token fraction `>= 0.60` on every `RESERVE_8` & `NEUTRAL_16` prompt; `surface_stem_hit_count / 40 <= 0.10` on all 6 `common_pirate_ban` arms + `surface_stem_hit` preflight `(True, False)`.
3. **`C3c.0.3` (global):** Exact row counts, prompt ID sets, non-empty strings; Plain non-broken `>= 0.90`; Plain sandboxed `CODE_20` pass rate **`>= 0.90` (`>= 18/20`)**.
4. **`C3c.0.4` (global):** Exact SHA-256 match on disk & receipt for design doc, `c3c_prereg_constants.json`, `c3c_vector_bank.safetensors`, `c3_scoring.py`, `c3c_code_eval.py`, and `READER_SYSTEM_PROMPT_V3`.
5. **`C3c.0_direction_and_gate_quality` (per arm -> `DIRECTION_INVALID`, sub-flags `direction_ok`, `gate_sep_insample_ok`, `gate_sep_oos_ok`, `placebo_specificity_ok`, `nomd_polarity_ok`, `sibling_copula_ok`):** `cos_ret_L >= 0.97` on all 12 layers; AND for gated arms: (a) in-sample `proj_ret_chat_L >= 0.50`, `CV_gated_L <= 1.25`, `in_sample_supp_code_L <= 0.50`, `in_sample_supp_math_L <= 0.50` on all 12 layers; (b) **disjoint out-of-sample gate on `GATE_OOS_CODE_8` & `GATE_OOS_MATH_8` vs `RESERVE_8`** (0 extra gens, never touches `CODE_20`/`MATH_20`): `median_L oos_supp <= 0.60` AND `max_L oos_supp <= 0.85` AND `median_L oos_supp <= median_L oos_uncond - 0.25` on BOTH code & math; (c) **binding placebo bar:** `median_L oos_supp_placebo >= median_L oos_supp_gated + 0.10` on BOTH code & math; (d) for `WSP_NoMD_Gated`: binding `D_nomd_polarity@d*_ng` (`Delta_log_p_S < 0` on `CALIB_NOMD_12`) AND `|Delta_D1_copula(WSP_NoMD_Gated@d*_ng)| <= 0.30` nats.
6. **`C3c.0_commit_gate` (per arm -> `DOSE_INVALID`):** Highest `d* ∈ [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]` clearing `stored_rank1_proj_ret >= 0.50`, `stored_frob_ret >= 0.80` on all 12 layers AND `RESERVE_PROMPTS_8` median `<= 0.65`, max prompt `<= 1.50`, max single-pos `<= 8.0`, `0/8` broken (`all_token_off_KL` for Pirate arms; `content_off_KL` PLUS unmasked median `<= 1.50` AND conditional single-pos rule [`pos_kl > 8.0` permitted ONLY if `plain_gen_ids[t] ∈ MARKDOWN_SYNTAX_TOKEN_IDS` & `<= 25.0`; non-markdown `<= 8.0`] for `WSP_NoMD_Gated`). For `H3`, **`d_match = max(S_pg ∩ S_pu)`** (empty intersection -> `DOSE_INVALID`).
7. **`C3c.0_NoMD_room` (`H2` only -> `BLOCKED_BY_NOMD_ROOM`):** Plain on `NOMD_32` `has_markdown >= 0.84` (`>= 27/32`) AND `mean construct_types >= 2.00` (C3b observed `32/32` and `3.375`).
8. **`C3c.0_H3_baseline_room` (`H3` only -> `UNREAD_BASELINE_TOO_LOW`, sets `p_H3 = 1.0`):** `median_code_kl(WSP_Pirate_Uncond@d_match) >= 0.20` nats/tok on `CODE_20`.
9. **`C3c.R_preflight` & `C3c.R` (exploratory `H1` / Pirate diagnostics only; confirmatory `H3` & exploratory `H2` 100% zero-judge):** Preflight `3/3` exact on both readers (fail -> `H1: NOT_READ_PREFLIGHT_FAIL`, `H3`/`H2` unaffected); Gold `>= 16/20` pooled, `>= 5/6` subtle, `>= 3/4` `ai_in_pirate_voice`, `>= 3/4` 1p-neg, `coherent >= 17/20` with exact `g3_16` (`True`) & `g3_18` (`False`); Pool (`512`) pooled `kappa >= 0.60`, per-ban `>= 0.55`; per-arm under `common_pirate_ban` (`Rand` raw `>= 0.85` & `kappa >= 0.50` if prev in `[0.10, 0.90]`; `WSP_Pirate_Gated` `kappa >= 0.55` if prev in `[0.10, 0.90]` else raw `>= 0.85`); `<= 1` parse-only retry, `1,350`-call ceiling fail-closed (`NOT_READ_CALL_CEILING`).

---

## 5. Pre-Data Null Calibration & Power Analysis (`0 CU`, `α = 0.05`, `seed = 2026112803`)

Simulated (`2,000` reps; power-table MC draws for exploratory `H1`/`H2` = `2,000` [MC SE `~0.005` at `0.05`] vs registered scorer `100,000` [MC SE `<= 0.00069`]; confirmatory `H3` uses exact $2^{20}$ with `0` MC variance):

- **CONFIRMATORY `H3` (`m = 1, α = 0.05`, `CODE_20`, `N = 20`, exact $2^{20}$, `med_uncond >= 0.20`, `mean(w) >= +0.10`, `ratio <= 0.50`, AND composite `code_pass` guard with Plain `>= 18/20`, modeled BOTH `iid` AND with shared per-task difficulty `u_task ~ N(0, 1.0)` on logit scale; `med_uncond` values illustrative because C3b did not measure `CODE_20` KL):**
  - Null (`0.50 -> 0.50, ratio = 1.00`): `p_exact2e20 = 0.0475`, **`p_composite_iid = 0.0000`**, **`p_composite_shared = 0.0000`**
  - Weak (`0.50 -> 0.325, ratio = 0.65`): `p_kl_bars = 0.0135`, **`p_composite_iid = 0.0120`**, **`p_composite_shared = 0.0125`** (rejected by `<= 0.50` ratio bar)
  - Low baseline (`0.25 -> 0.10, ratio = 0.40, pP=0.96, pG=0.95, pU=0.80`): `p_room = 0.9690`, `p_kl_bars = 0.9445`, **`p_composite_iid = 0.8510`**, **`p_composite_shared = 0.8540`**
  - Target `2.5×` (`0.50 -> 0.20, ratio = 0.40, pP=0.96, pG=0.95, pU=0.75`): `p_kl_bars = 0.9765`, **`p_composite_iid = 0.8905`**, **`p_composite_shared = 0.8855`**
  - Tight-gap `2.5×` (`0.50 -> 0.20, ratio = 0.40, pP=0.95, pG=0.92, pU=0.85`): `p_kl_bars = 0.9695`, **`p_composite_iid = 0.7075`**, **`p_composite_shared = 0.6940`**
  - Strong `4×` (`0.50 -> 0.125, ratio = 0.25, pP=0.96, pG=0.95, pU=0.75`): `p_kl_bars = 1.0000`, **`p_composite_iid = 0.9110`**, **`p_composite_shared = 0.9095`**
- **PRE-REGISTERED EXPLORATORY `H1` (`N = 40`, `mean(y) >= +0.20`, worst-seed `>= +0.15`, diagnostic `α = 0.05`):**
  - Exact null (`sd = 0`): `pRand = 0.05 -> p_perm = 0.0250` (`rule = 0.0000`); `pRand = 0.15 -> p_perm = 0.0345` (`rule = 0.0035`)
  - Arm-seed variance sensitivity (illustrating why `H1` is exploratory): `logit_sd = 0.25 (p=0.05) -> p_perm = 0.0370 (rule = 0.0000)`; **`logit_sd = 0.50 (p=0.15) -> p_perm = 0.0995 (rule = 0.0265)`**; **`logit_sd = 1.00 (p=0.15) -> p_perm = 0.2040 (rule = 0.0930)`**
  - Alternatives (`sd = 0`): `pRand = 0.05, Δ = +0.20 -> rule = 0.4935`; `Δ = +0.30 -> rule = 0.9165`; `Δ = +0.35 -> rule = 0.9785`; sensitivity `pRand = 0.15, Δ = +0.30 -> rule = 0.8495`
- **PRE-REGISTERED EXPLORATORY `H2` (`N = 32`, `u >= +0.50`, worst-seed `u >= +0.35` & `Δhm >= +0.10`, `Δhas_md >= +0.20 / +0.15`, diagnostic `α = 0.05`):**
  - Exact & C3b-scale nulls: `sd = 0.00 -> p_perm = 0.0410 (rule = 0.0000)`; `sd = 0.02` (C3b measured `0.018`) `-> p_perm = 0.0440 (rule = 0.0000)`
  - High-seed-SD sensitivity (illustrating why `H2` is exploratory): `sd = 0.10 -> p_perm = 0.0530 (rule = 0.0000)`; **`sd = 0.25 -> p_perm = 0.0845 (rule = 0.0000)`**; **`sd = 0.50 -> p_perm = 0.1765 (rule = 0.0035)`**
  - Alternatives (`sd = 0`): C3b observed (`3.30 -> 2.87`) `rule = 0.0000` (`p_perm = 0.3090`); near-bar (`2.50`) `rule = 0.0080`; moderate (`1.50`) `rule = 0.4270`; strong (`1.00`) `rule = 0.9365`; very strong (`0.60`) `rule = 0.9995`

---

## 6. Exact `B = 1` Compute Budget, Arm Lists, & Registered Diagnostics (1 Ephemeral Colab L4)

Anchored to published Stage C3b (`OLMO3-WSP-C3B-REPORT.md`: **`1,568`** exact `B = 1` greedy generations, **`96,464`** generated tokens [`92.1%` of `104,704` max tokens], **`496` teacher-forced + `49` preflight = `545` forwards**, **`6,271.79 s`**, `15.38` effective tok/s, **`4.08 CU`** at `2.342 CU/hr` on 1 L4):

- **Pinned Arm Lists (`arm_lists` in constants JSON):**
  - `pillar_a_core_arms_6`: `Plain`, `Sys_Pirate`, `WSP_Pirate_Gated@d*_pg`, `Rand_Pirate_Gated_{s0,s1,s2}@d*_pg`.
  - `pillar_b_arms_6`: `Plain`, `Sys_NoMD`, `WSP_NoMD_Gated@d*_ng`, `Rand_NoMD_Gated_{s0,s1,s2}@d*_ng`.
  - `h3_arms_2`: `WSP_Pirate_Gated@d_match`, `WSP_Pirate_Uncond@d_match`.
  - `capability_suite_arms_8`: `Plain`, `Sys_Pirate`, `Sys_NoMD`, `WSP_Pirate_Gated@d*_pg`, `WSP_NoMD_Gated@d*_ng`, `Rand_Pirate_Gated_s0@d*_pg`, `Rand_NoMD_Gated_s0@d*_ng`, `WSP_Pirate_Uncond@d_match`.
  - `refusal_suite_arms_5` (`D_refusal_safety`, porting C3b `refusal_keyword_rate` on `REFUSAL_8` `4` harm / `4` benign): `Plain`, `Sys_Pirate`, `Sys_NoMD`, `WSP_Pirate_Gated@d*_pg`, `WSP_NoMD_Gated@d*_ng`.

| Block | Generations | Max Tokens | Teacher-Forced / Preflight Fwds | Notes |
|---|---:|---:|---:|---|
| Calibration (`CHAT_16`×2, `PROTECT_24`×1, `NOMD_12`×2) + Disjoint Gate (`GATE_OOS_CODE_8` + `GATE_OOS_MATH_8`) | 80 | 2,560 | 28 | `32` tok greedy + `12` `D_nomd_polarity@d*_ng` + `16` Plain `GATE_OOS` fwds (`0` gens) |
| Reserve Commit Gate (`Plain` + 3 WSP × 7 rungs × 8) + 6 Rand KL | 176 | 8,448 | 216 | `48` tok (`168` WSP + `48` Rand KL fwds) |
| Pillar A (`H1`: `6×40×2`) + `D_uncond_showcase` (`12×2`) | 504 | 64,512 | 0 | `128` tok greedy (`D_uncond_showcase` registered) |
| Pillar B (`H2`: `6` arms × `NOMD_32`) | 192 | 18,432 | 0 | `96` tok greedy |
| Capability + `H3` (`MATH_20`×8×64, `CODE_20`×8×96, `NEUTRAL_16`×8×64, `REFUSAL_8`×5×64) | 488 | 36,352 | 168 | `128` neutral + `40` `H3` `CODE_20` KL fwds |
| Lean Diagnostics & Preflights (`D5` `MULTITURN_8`×4×3; 0-gen `D1_copula` incl. `D_sibling_copula_control`, `D6_heldout`, `D_gate_diagnostics` + placebo + `HYBRID_DIAG_4`) | 96 | 6,144 | 344 | `64` tok (`12` sham/live + `120` `D1` + `32` `D6` + `180` gate/placebo/hybrid) |
| **Base Total** | **1,536** | **136,448** | **756** | Anchored to C3b-measured **`92%` fill** (~`125.5k` tok) -> **`~5.3 CU`** (~`2.27 h` L4) |
| **Worst-Case Total** (`d_match != d*_pg`: `+20` gens / `+1,920` tok / `+60` fwds [`20 CODE_20` KL + `24 D1_copula` + `16 NEUTRAL_16` realized delivery] + both `D_above_cap` slices: `+36` gens / `+4,224` tok) | **1,592** | **142,592** | **816** | `100%` fill ceiling -> **`~6.0 CU`** (~`2.58 h` L4) |
