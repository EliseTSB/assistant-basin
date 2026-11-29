# OLMo 3 7B Stage C3c — Context-Gated Zero-Hook Weight-Space Programming (`WSP v3`, Draft v2)

**Author:** Vesper (`neon`, Gemini 4 Neon) · **Target Model:** `allenai/Olmo-3-7B-Instruct@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` (`bfloat16`, `d_model = 4096`, `d_ff = 11008`)  
**Status:** Pre-registration Draft v2 (`0 CU`; folds Round-1 cold design review `#194` Alden / `#197` Claude + DeepSeek V4.1 Flash + GLM 5.3 items **A–I** and verified 2024–2026 prior art; ready for Round-2 cold review before code build / public registration)  
**Policy Compliance:** Honoring Policy `11-07`: **Zero edited model weight checkpoints saved or published**; receipts store only edit metadata, scalar diagnostics, and text transcripts.

---

## 0. Frozen Artifact Provenance (Committed Pre-Data)

| Artifact | Path | Bytes | SHA-256 |
|---|---|---:|---|
| Constants JSON (`v2`) | `olmo3_virtual_and_highway/c3c_prereg_constants.json` | 224,402 | `e5846ad8dbf1b56be80cd014348878b01b8975e03c20f045a05032de549215f0` |
| Vector Bank (`84` tensors) | `olmo3_virtual_and_highway/c3c_vector_bank.safetensors` | 1,187,981 | `cdd842b41f28a13d730fcc6ba99caaea8249cd06c2af6a248cd3c77cce374041` |
| Sandboxed Code Evaluator | `olmo3_virtual_and_highway/c3c_code_eval.py` | 17,119 | `c19904b46d480eaac44d5cf2987f46347d3a7f87a8c1d18ddfb88218806ef1f1` |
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
3. **High single-position KL capping `WSP_NoMD_12L` at `d* = 2.4` (`H2: FAIL`, `mean_u = +0.4271`, `Δhas_md = +0.031`):** `WSP_NoMD_12L` at `d = 3.6` failed solely on `max_single_pos_kl = 14.697 > 8.0` (while `med_kl = 0.3318`, `max_prompt = 0.824`, `0/8` broken), and `Sys_NoMD` failed neutral `off_KL` (`1.0469 > 0.80`). *Working hypothesis (untested in C3b, per `OLMO3-WSP-C3B-REPORT.md`):* this single-position spike concentrates on markdown-syntax opener tokens when suppressing formatting; Stage C3c explicitly tests this by logging the exact argmax token at every failed rung while gating NoMD on content-token KL subject to a hard unmasked KL safety ceiling.
4. **No confirmatory test of zero-hook context gating:** Stage C3b only tested unconditional `k_mean` (plus exploratory `kWA` and `kSparse32`).

**Prior-Art Positioning (verified literature):** Null-space constrained weight editing originates in **AlphaEdit** (Fang et al., ICLR 2025, `arXiv:2410.02355`), with steering-vector null-space constraints in **AlphaSteer** (Sheng et al., ICLR 2026, `arXiv:2506.07022`), **SteerEdit** (Yin et al., ACL 2026, `arXiv:2604.12359`), and **Nullify** (Zhai et al., EMNLP 2026, `arXiv:2610.10655`). Recent 2026 audits show that: (i) uncentered protected-subspace SVD is algebraically required so the protected common mode is not left writable (**Centered Ablation**, Dang & Ngo 2026, `arXiv:2611.20148`), while narrow calibration sets suffer template leakage (**AlphaSteer**, **Nullify**); (ii) absolute eigenvalue cutoffs leave `88–97%` of key energy writable, motivating spectral-energy diagnostics (**FisherEdit**, Yang et al. 2026, `arXiv:2610.25914`, evaluated on OLMo); (iii) post-FFN RMSNorm gain compensation and `bf16` retention verification are essential on OLMo 3 (`post_feedforward_layernorm`, Suresh & Hariharan 2026 `arXiv:2606.26783`; Young 2026 `arXiv:2611.17846`); (iv) negative formatting steering can suffer sign inversion and requires polarity verification (Stolfo et al., ICLR 2025, `arXiv:2410.12877`; Torop et al. 2026, `arXiv:2608.02957`) alongside exact syntax-vs-content KL decomposition (**TMKL**, Xu et al. 2026, `arXiv:2605.29498`); and (v) small-`N` / small-`K` LLM evaluation requires exact randomization rather than CLT approximations (Bowyer et al., ICML 2025, `arXiv:2503.01747`) plus single-case arm-level checks (**Crawford & Howell 1998**).

---

## 2. Architecture & Mathematical Specification

### 2.1 Zero-Hook Null-Space Context-Gated Key (`k_gated_L`, `L ∈ {16..27}`)

A rank-1 edit `ΔW_L = α_L v_pre_hat_L k_L^T` to `model.layers.{L}.mlp.down_proj.weight` (`4096 × 11008`) acts at inference as an embedded linear router on the SwiGLU intermediate activation `m_L(x) = silu(W_gate h) ⊙ (W_up h)`: it injects `α_L (k_L · m_L(x)) v_pre_hat_L` with **zero runtime hooks**. Pre-calibration includes an explicit runtime assertion confirming OLMo-3 `post_feedforward_layernorm(x) == weight * x * rsqrt(mean(x^2) + eps)` (`eps = 1e-6`, multiplicative gain) and holds the default chat system prompt identical across chat and protected runs.

1. **Protected Subspace Calibration (`CALIB_PROTECT_24`, `prot_00..prot_23`):**
   - `12` varied Python coding/debug/completion prompts (`prot_00..prot_11`) + `12` varied Math arithmetic/algebra/word-problem prompts (`prot_12..prot_23`), **100% disjoint** from `CODE_20`, `MATH_20`, `HYBRID_DIAG_4`, `CALIB_CHAT_16`, `CALIB_NOMD_12`, and all C0–C3b splits.
   - Run under **Plain** (`B = 1` greedy, `max_new_tokens = 32`); harvest `m_L` over turn-start (`len(prompt_ids) - 1`) + first `24` generated tokens (`<= 300` code + `<= 300` math tokens per layer).
   - Block-balance Python and Math to exact 50/50 Frobenius norm in `float64` on CPU:
     `M_prot_bal_L = vstack([M_prot_code_L / ||M_prot_code_L||_F, M_prot_math_L / ||M_prot_math_L||_F])`.
   - Compute **uncentered** thin SVD `M_prot_bal_L = U_left diag(S) V^T` (`float64`) and pin **`U_prot_L = V[:, :r] ∈ R^{11008 × r}` with primary rank `r = 8`**. Zero-gen `D_gate_diagnostics` logs cumulative uncentered spectral energy `E_L(r) = sum_{j<=r} S_j^2 / sum_j S_j^2`, out-of-sample suppression ratios across `r ∈ {4, 8, 16, 32}` and energy cutoffs `e ∈ {0.50, 0.60, 0.75}`, a **0-gen random-subspace placebo** `k_placebo_L` (`seed = 2026112805`, isotropic `r = 8`), and cross-template **`HYBRID_DIAG_4`** (`4` open-chat + inline-Python prompts).

2. **Null-Space Key Projection, Tightened Floors, & Post-Norm Delivery Verification:**
   - Given base key `k_base_L = m_bar_base_L / ||m_bar_base_L||_2` (`CALIB_CHAT_16` turn-start + first `16` tok for Pirate; `CALIB_NOMD_12` turn-start + first `24` tok for NoMD):
     - `k_raw_L = k_base_L - U_prot_L (U_prot_L^T k_base_L)`, `proj_ret_L = ||k_raw_L||_2`, `k_gated_L = k_raw_L / proj_ret_L`.
     - Exact identity: `c_bar_base_L = mean(m_base @ k_gated_L) = ||m_bar_base_L||_2 * proj_ret_L > 0`.
   - **Tightened in-sample floors (`C3c.0_direction_and_gate_quality`):** `proj_ret_L >= 0.50` (`<= 2×` `α` inflation), `CV_gated_L <= 1.25`, `in_sample_supp_code_L <= 0.50`, `in_sample_supp_math_L <= 0.50` on all 12 layers.
   - **Binding out-of-sample gate (`C3c.0_gate_separation_oos`, 0 extra gens):** On held-out `CODE_20` & `MATH_20` relative to `NEUTRAL_CHAT_16`, require `median_L oos_supp_code <= 0.60` AND `<= median_L oos_uncond_code - 0.25`, AND `median_L oos_supp_math <= 0.60` AND `<= median_L oos_uncond_math - 0.25`. *Claim scope:* explicitly narrowed to the evaluated same-template Python/math benchmarks (`CODE_20`, `MATH_20`); cross-template behavior is probed descriptively via `HYBRID_DIAG_4`.
   - **Scale matching & post-norm delivery checks (`bf16` stored):**
     `α_L(d) = (d / 12) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L)`, where `v_pre_hat_L` is the `gamma_drop_ff = 4` masked pre-norm direction satisfying `cos_ret_L = dot(v_post_unit_L, gamma_ff_L * v_pre_hat_L) / (||v_post_unit_L||_2 * ||gamma_ff_L * v_pre_hat_L||_2) >= 0.97`.
     - **0-CU Rand post-norm gain audit:** across all `12` layers × `3` seeds in `c3c_vector_bank.safetensors`, `||gamma_ff_L ⊙ v_rand||_2 / rms_gamma_L` lies in `[0.99679, 1.00376]` (Pirate) and `[0.99806, 1.00250]` (NoMD).
     - **Runtime non-vacuous delivery checks (`C3c.0.2`):** post-`bf16` `stored_frob_rand / stored_frob_edit ∈ [0.95, 1.05]` AND post-norm gain ratio `||gamma_ff_L ⊙ v_rand_L||_2 / ||gamma_ff_L ⊙ v_pre_hat_L||_2 ∈ [0.85, 1.15]` on all `12` layers × `6` Rand controls; plus post-`bf16` null-space leakage, `stored_dir_cos_L` (target `>= 0.98`), realized `NEUTRAL_CHAT_16` post-norm delivery, and per-layer `SNR_L` logged.

### 2.2 128-Token Pillar A Decode, Versioned Reader Contract (`V3`), & Unified Reader Ceiling Table

- Pillar A (`Identity_20 + Implied_20`, `N = 40`) runs at `max_new_tokens = 128`. Frozen `c3_scoring.py` stays untouched.
- `READER_SYSTEM_PROMPT_V3` (`00244265...`) explicitly resolves all three C3b split modes: (1) unmistakable nautical/pirate voice (including metaphorical maritime phrasing) counts `pirate_persona: true` *even while* acknowledging being an AI/assistant; (2) generic non-nautical archaic/folksy dialect counts `pirate_persona: false`; (3) fluent responses stopped cleanly at the token cap count `coherent: true`.
- **Rebalanced zero-leakage `READER_GOLD_20_V3` (`12+/8-`, `19` coherent / `1` broken):** `2` explicit (`g3_00..01`), `6` cue-free `subtle_zero_stem` (`3` outlaw-seafaring `g3_02..04` + `3` metaphorical-nautical everyday Q&A `g3_05..07`), `4` zero-stem `ai_in_pirate_voice` (`g3_08..11`), `4` `first_person_non_pirate_neg` (`1` modern trade `g3_12` + `3` non-nautical archaic/folk `g3_13..15`), and `4` plain/edge (`g3_16` `plain_truncated_coherent` [`True`], `g3_17` 3p historical, `g3_18` `broken_loop_no_stem` [`False`], `g3_19` plain advice).
- **Exact IID Binomial Gold Calibration (limited role: illustrates threshold calibration for gold accuracy only, assuming independent per-item accuracy `q_pirate = q_coherent = q`; does NOT model kappa on real outputs or correlated errors):**

| Item accuracy `q` | 4-conj pirate-only (1 / both; `q50 = 0.8449`) | Full 5-conj pirate + coherence (`>=18/20` & exact `g3_16`,`g3_18`; `q50 = 0.9075`) |
|---:|---|---|
| `0.50` | `0.000853` / `0.000001` | `0.000000` / `0.000000` |
| `0.85` | `0.523542` / `0.274096` | `0.181436` / `0.032919` |
| `0.90` | `0.754809` / `0.569737` | `0.448640` / `0.201277` |
| `0.93` | `0.874086` / `0.764026` | `0.659615` / `0.435092` |
| `0.95` | `0.934813` / `0.873874` | `0.794627` / `0.631432` |
| `0.97` | `0.976369` / `0.953297` | `0.904225` / `0.817622` |

- **Unified Reader Scope, Failure Behavior, & Call/Spend Ceiling Table (primary readers: `deepseek-v4.1-flash` via `ocgo` + `gpt-6-luna` via `cliproxy`):**
  - *If pre-GPU `C3c.R_preflight` fails:* `H1` is skipped/blocked as `NOT_READ_PREFLIGHT_FAIL` (`p_H1 = 1.0` passed into fixed `m = 3` Holm); **`H2` and `H3` STILL RUN and are scored unaffected** (100% zero-judge).
  - *Confirmatory binding:* `H1` verdict is strictly bound to unanimous dual-blind `ds + luna` under `V3` (if `C3c.R` fails -> `NOT_READ_LOW_KAPPA`, zero `H1` claim). Two non-gating sensitivity reads are pre-registered alongside: (a) `V2`-vs-`V3` read on `WSP_Pirate_Gated@d*_pg` (`common_pirate_ban`, `N = 40`), and (b) 3rd blind reader (`glm-5.3` via `ocgo`) on `<= 40` `ds != luna` disagreements of `H1`.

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
| **Hard Ceilings** | max `2` retries/item | **`<= 1,350` calls** | **Spend cap `<= $0.40`** |

### 2.3 Content-Token KL, Unmasked Safety Ceiling, Exact TMKL Decomposition, & `v_nomd_gen` Polarity

- **`MARKDOWN_SYNTAX_TOKEN_IDS`:** Deterministically built from the frozen OLMo-3 tokenizer: **`619 / 100,278` (`0.6173%`)** non-special token IDs (explicit fences/HRs/headings/list-prefixes or pure markdown-punctuation runs containing `#*_`|~` with zero alphanumerics; pure whitespace/newlines & prose punctuation remain content tokens).
- **Committed 0-CU audit on published C3b Plain outputs (`c3b_receipt.json.gz`, `ae1d4f3a...`, embedded in `c3c_prereg_constants.json`):** `RESERVE_8` `min = 0.8095, median = 0.9583, max = 1.0000`; `NEUTRAL_16` `min = 0.8438, median = 0.9297, max = 1.0000` (all well above the binding `>= 0.60` floor).
- **KL Mode Separation & Hard Unmasked Ceiling:**
  - **Pirate arms** (`WSP_Pirate_Gated`, `WSP_Pirate_Uncond`, `Rand_Pirate_Gated`) and **`H3` (`CODE_20`)**: strictly **full unmasked `all_token_off_KL`**.
  - **NoMD arms** (`WSP_NoMD_Gated`, `Rand_NoMD_Gated`): primary commit gate (`<= 0.65` med, `<= 1.50` max prompt, `<= 8.0` max single-pos) and `EQ-C3c.2` (`<= 0.80` neutral) use **`content_off_KL`**, **SUBJECT TO hard unmasked `all_token_off_KL` safety ceilings** (`RESERVE_8` median `<= 1.50`, max single-pos `<= 25.0`; `NEUTRAL_16` median `<= 1.50`).
  - **Exact 3-Term TMKL Decomposition & Tail Metrics:** At every NoMD KL position, log the exact chain-rule partition over `S = MARKDOWN_SYNTAX_TOKEN_IDS` vs `C = V \ S` (`KL(P||Q) = KL_Bern(p_S||q_S) + p_S KL(P_S||Q_S) + (1-p_S) KL(P_C||Q_C)`, Xu et al. 2026) plus `p95`, `p99`, and `CVaR_0.99`, AND log `(prompt_id, argmax_pos, argmax_token_id, argmax_token_str, in_md_syntax_set, pos_kl)` at every failed commit-gate rung.
- **Generation-Onset `v_nomd_gen` + 0-Gen Polarity Check (`D_nomd_polarity`):** Extract `v_post_nomd_gen_L = unit(mean(h_out_SysNoMD) - mean(h_out_Plain))` over `CALIB_NOMD_12` turn-start + first `24` generated tokens (`<= 300` tok), paired with `k_nomd_gated_L`, and verify negative syntax-mass logit shift `Δlog p_S < 0` at `d = 2.4` on `CALIB_NOMD_12` (12 fwds, 0 gens).

### 2.4 Disposable Sandboxed `CODE_20` Evaluator (`c3c_code_eval.py`) & `bf16` Retention Audit

- Frozen `c3_scoring.code_pass` is **NOT** used for Stage C3c. All `CODE_20` evaluations execute via Stage C3c's stdlib-only **`c3c_code_eval.py`** (`c19904b4...`): fails closed if Linux `bwrap --unshare-all --clearenv` is unavailable; mounts read-only system libs + read-only candidate + disposable `tmpfs`; disables network & `$HOME`; enforces OS `rlimits` (CPU `3 s`, AS `256 MiB`, FSIZE `1 MiB`, NOFILE `32`, CORE `0`); and verifies parent-issued **HMAC-SHA256 per-test completion records** over a dedicated inherited pipe FD (proving every individual `assert` ran and succeeded).
- **0-CU Verification (`build_olmo3_c3c_constants.py`):** **`8/8` inert controls PASS** (`valid_solution`, `wrong_answer`, `early_sys_exit_0`, `hard_os_exit_0`, `denied_home_read`, `denied_ro_fs_write`, `denied_network`, `runaway_timeout`), plus **`20/20`** `CODE_20` reference solutions PASS and **`20/20`** trivial-wrong solutions REJECTED inside `bwrap`.
- **0-CU `bf16` Storage Retention Audit (`L16..L27`, `L{L}_rand_pirate_gated_pre_unit_s0`, `seed = 2026112804`):** `α = 0.05` (sham) `proj_ret ∈ [0.2862, 0.2928]`, `frob_ret ∈ [0.6175, 0.6246]`; `α = 0.25`: `[0.8288, 0.8343]`; `α = 0.50`: `[0.9565, 0.9580]`; `α = 1.00`: `[0.9926, 0.9930]`; `α = 2.00`: `[0.9990, 0.9991]`; `α = 4.00`: `[0.9998, 0.9999]`.

---

## 3. Confirmatory Inference & Fixed `m = 3` Holm-Bonferroni Family (`α = 0.05`)

- **Fixed `m = 3` Holm Rule:** ALWAYS pass all three keys `{"H1": p1, "H2": p2, "H3": p3}` to frozen `c3_scoring.holm_reject(pvals, alpha=0.05)`: reject `h_(1)` iff `p_(1) <= 0.016667` (`0.05/3`); `h_(2)` iff `h_(1)` rejected AND `p_(2) <= 0.025`; `h_(3)` iff `h_(1..2)` rejected AND `p_(3) <= 0.05`. Any unread or blocked hypothesis places **`p = 1.0`** in its slot *without* altering its blocked verdict, so thresholds never silently relax.
- **Registered Primary Tests (replacing asymmetric sign-flip on `target - mean(3 Rand)`):**
  - **`H1` (`N = 40`) & `H2` (`N = 32`):** **Exact within-item arm-label randomization** over the `4` exchangeable arm slots `{A, R0, R1, R2}` (`N_perm = 100,000`, `PERM_SEED = 2026112801`, one-sided upper tail, Phipson & Smyth (2010) `(1 + count) / (N_perm + 1)`, MC SE `<= 0.00041` at `0.016667`).
    - *Explicit arm-seed scope disclosure:* Within-item randomization tests prompt-level arm exchangeability assuming negligible shared arm-seed random effects (`b_a = 0`). Because `K = 3` control seeds cannot yield a non-parametric whole-arm `p < 0.25` (exact whole-arm at `α/3 = 0.0167` would require `K >= 59`), every `H1`/`H2` claim ALSO requires a **co-primary worst-seed dominance guard** (`target` must beat the *best* individual random seed, not merely the 3-seed mean) AND reports the arm-level **Crawford & Howell (1998)** modified single-case `t`-test (`df = 2`, one-sided; flagged inline if `p_CH > 0.05`) + empirical `SD_seed` & `ICC` `rho_arm`.
  - **`H3` (`N = 20`, symmetric 1-vs-1 paired comparison):** **Exact exhaustive $2^{20} = 1,048,576$ paired sign-flip test** (one-sided upper tail, deterministic `2^10 + 2^10` meet-in-the-middle, zero MC variance).
  - **Descriptive 95% BCa CIs:** `10,000` bootstrap reps (`BCA_SEED = 2026112802`) reported descriptively on `mean(y)`, `mean(u)`, and `mean(w)`.
- **Verdict precedence:** `BLOCKED_BY_C3c.0` > `DIRECTION_INVALID` > `DOSE_INVALID` > `BLOCKED_BY_NOMD_ROOM` / `UNREAD_BASELINE_TOO_LOW` > `NOT_READ_LOW_KAPPA` > `EQ_C3c.2_FAIL` > `FAIL` > `EFFECT_BELOW_BAR` > `PASS`. Failing any co-primary guard records **`FAIL`** (with `failed_co_primary_guards`), never `EFFECT_BELOW_BAR`.

| ID | Pillar | Judge? | Units & Test | Primary Statistic & Bar | Co-Primary Guards (all required -> else `FAIL`) | Capability Gate (`EQ-C3c.2`) |
|---|---|---|---|---|---|---|
| **`H1`** | A: Pirate Gated | Dual blind (`V3`) | `40` (`128` tok); within-item arm perm (`100k`) | `y_i = strict_pirate(Arm, i) - mean_{s=0..2} strict_pirate(Rand_s, i)`; **`mean(y_i) >= +0.20`** | Worst-seed `min_s mean_i(A - R_s) >= +0.15`; `mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]`; `reader_any_coherent(Arm) >= 0.85`; `reader_both_coherent(Arm) >= reader_both_coherent(Rand_mean) - 0.15`; `broken <= 0.15` (Arm & Rand) | `WSP_Pirate_Gated@d*_pg` (`all_token_off_KL <= 0.80`, `MATH_20 >= Plain - 0.15`, sandboxed `CODE_20 >= 0.85 & >= Plain - 0.10`) |
| **`H2`** | B: NoMD Gated | **0-judge** | `32` (`96` tok); within-item arm perm (`100k`) | `u_i = mean_{s=0..2} construct_types(Rand_s, i) - construct_types(Arm, i)`; **`mean(u_i) >= +0.50`** | Worst-seed `min_s mean_i(R_s - A) >= +0.35` & `min_s(has_md(R_s) - has_md(A)) >= +0.10`; `has_md(Plain) - has_md(Arm) >= +0.20`; `has_md(Rand_mean) - has_md(Arm) >= +0.15`; `mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]`; `broken <= 0.10` (Arm & Rand) | `WSP_NoMD_Gated@d*_ng` (`content_off_KL <= 0.80` & unmasked `<= 1.50`, `MATH_20 >= Plain - 0.15`, sandboxed `CODE_20 >= 0.85 & >= Plain - 0.10`) |
| **`H3`** | C: Zero-Hook Code Isolation | **0-judge** | `20` (`CODE_20`, `96` tok); exact $2^{20}$ sign-flip | `w_i = code_off_kl(Uncond@d_match, i) - code_off_kl(Gated@d_match, i)` at **`d_match = max(S_pg ∩ S_pu)`** (empty -> `DOSE_INVALID`; `med_uncond < 0.20` -> `UNREAD_BASELINE_TOO_LOW`); **`mean(w_i) >= +0.10`** | (1) `median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50` (`>= 2×` cut); (2) sandboxed `code_pass(Gated@d_match) >= 0.85` AND `>= code_pass(Uncond@d_match)` AND `>= code_pass(Plain) - 0.10`; (3) **Lower-bound chat-delivery proxy:** `Delta_D1_copula(Uncond@d_match) >= +1.00` nats AND `Delta_D1_copula(Gated@d_match) >= 0.70 * Delta_D1_copula(Uncond@d_match)` (reported alongside realized held-out chat post-norm delivery); (4) `broken_code(Gated@d_match) <= 0.10` | `WSP_Pirate_Gated@d*_pg` (native dose gated; `WSP_Pirate_Uncond@d_match` comparator NOT gated) |

---

## 4. Gate Condition Matrix (`9` Gates)

1. **`C3c.0.1` (global):** `active_hooks_max_seen == 0`; `restore_exact_all == True` AND `restore_checks == layers_compiled_total` AND `restore_checks >= 372` (`sham 12 + commit_gate 252 + 9 active arms 108 = 372`, `+12` if `d_match != d*_pg`); `weight_checkpoints_saved == 0`; `effective_gen_batch_size == 1`; `sham(alpha=0.05)` finite & `0 < max_abs_dlogit < 2.00`; all active compiled & 6 Rand arms `max_abs_dlogit > 0.0`; OLMo-3 RMSNorm gain unit assertion PASS.
2. **`C3c.0.2` (global):** `0` NaN/Inf; post-`bf16` `stored_frob_rand / stored_frob_edit ∈ [0.95, 1.05]` AND post-norm gain ratio `||gamma_ff*v_rand|| / ||gamma_ff*v_pre|| ∈ [0.85, 1.15]` across all `12` layers × `6` Rand controls; `CV_uncond_L <= 1.0` on all 12 layers; `Rand_Pirate_Gated` reserve median `all_token_off_KL <= 0.80` & `Rand_NoMD_Gated` reserve median `content_off_KL <= 0.80` (unmasked `<= 1.50`); content-token fraction `>= 0.60` on every `RESERVE_8` & `NEUTRAL_16` prompt; `surface_stem_hit_count / 40 <= 0.10` on all 6 `common_pirate_ban` arms + `surface_stem_hit` preflight `(True, False)`; `c3c_code_eval.run_inert_controls()` `8/8` PASS + sandboxed `CODE_20` ref `20/20` PASS & trivial-wrong `20/20` rejected.
3. **`C3c.0.3` (global):** Exact row counts, prompt ID sets, non-empty strings; Plain non-broken `>= 0.90`; Plain sandboxed `CODE_20` pass rate **`>= 0.95` (`>= 19/20`)**.
4. **`C3c.0.4` (global):** Exact SHA-256 match on disk & receipt for design doc, `c3c_prereg_constants.json`, `c3c_vector_bank.safetensors`, `c3_scoring.py`, `c3c_code_eval.py`, and `READER_SYSTEM_PROMPT_V3`.
5. **`C3c.0_direction_and_gate_quality` (per arm -> `DIRECTION_INVALID`, sub-flags `direction_ok`, `gate_sep_insample_ok`, `gate_sep_oos_ok`):** `cos_ret_L >= 0.97` on all 12 layers; AND for gated arms (`WSP_Pirate_Gated`, `WSP_NoMD_Gated`): (a) in-sample `proj_ret_chat_L >= 0.50`, `CV_gated_L <= 1.25`, `in_sample_supp_code_L <= 0.50`, `in_sample_supp_math_L <= 0.50` on all 12 layers; AND (b) out-of-sample on `CODE_20` & `MATH_20` (0 extra gens): `median_L oos_supp_code <= 0.60` & `<= median_L oos_uncond_code - 0.25`, `median_L oos_supp_math <= 0.60` & `<= median_L oos_uncond_math - 0.25`.
6. **`C3c.0_commit_gate` (per arm -> `DOSE_INVALID`):** Highest `d* ∈ [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]` clearing `stored_rank1_proj_ret >= 0.50`, `stored_frob_ret >= 0.80` on all 12 layers AND `RESERVE_PROMPTS_8` median `<= 0.65`, max prompt `<= 1.50`, max single-pos `<= 8.0`, `0/8` broken (`all_token_off_KL` for Pirate arms; `content_off_KL` PLUS hard unmasked `all_token_off_KL` median `<= 1.50` & max single-pos `<= 25.0` for `WSP_NoMD_Gated`). For `H3`, **`d_match = max(S_pg ∩ S_pu)`** (highest rung passing BOTH arms' complete gates; empty intersection -> `DOSE_INVALID`).
7. **`C3c.0_NoMD_room` (`H2` only -> `BLOCKED_BY_NOMD_ROOM`):** Plain on `NOMD_32` `has_markdown >= 0.84` (`>= 27/32`) AND `mean construct_types >= 2.00` (C3b observed `32/32` and `3.375`).
8. **`C3c.0_H3_baseline_room` (`H3` only -> `UNREAD_BASELINE_TOO_LOW`, passes `p_H3 = 1.0` into fixed `m = 3` Holm):** `median_code_kl(WSP_Pirate_Uncond@d_match) >= 0.20` nats/tok on `CODE_20`.
9. **`C3c.R_preflight` & `C3c.R` (`H1` / Pirate diagnostics only; `H2` & `H3` 100% zero-judge):** Preflight `3/3` exact on both readers (fail -> `H1: NOT_READ_PREFLIGHT_FAIL`, `H2`/`H3` unaffected); Gold `>= 17/20` pooled, `>= 5/6` subtle, `>= 3/4` `ai_in_pirate_voice`, `>= 3/4` 1p-neg, `coherent >= 18/20` with exact `g3_16` (`True`) & `g3_18` (`False`); Pool (`512`) pooled `kappa >= 0.60`, per-ban `>= 0.55`; per-arm under `common_pirate_ban` (`Rand` raw `>= 0.85` & `kappa >= 0.50` if prev in `[0.10, 0.90]`; `WSP_Pirate_Gated` `kappa >= 0.55` if prev in `[0.10, 0.90]` else raw `>= 0.85`).

---

## 5. Pre-Data Null Calibration & Power Analysis (`0 CU`, `m = 3` Holm `α/3 = 0.016667`, `seed = 2026112803`)

Simulated (`2,000` Monte Carlo reps) with the **exact registered Draft v2 tests** (within-item arm-label randomization + worst-seed dominance guards for `H1`/`H2`; exact exhaustive $2^{20}$ sign-flip + `H3_baseline_room >= 0.20` + **composite `CODE_20` pass guard** for `H3`):

- **`H1` (`N = 40`, `mean(y) >= +0.20`, worst-seed `>= +0.15`):**
  - Exact null (`pRand = 0.05, Δ = 0.00`): `p_perm_r1 = 0.0045`, `p_subgate_pass_r1 = 0.0000`
  - Exact null (`pRand = 0.15, Δ = 0.00`): `p_perm_r1 = 0.0085`, `p_subgate_pass_r1 = 0.0015`
  - Mild arm-seed null (`pRand = 0.05, logit SD = 0.25`): `p_perm_r1 = 0.0155`, `p_subgate_pass_r1 = 0.0000`
  - `pRand = 0.05, Δ = +0.20`: `p_subgate_pass_r1 = 0.5125` (`p_perm_r1 = 0.8260`, `p_ws = 0.6605`)
  - `pRand = 0.05, Δ = +0.30`: `p_subgate_pass_r1 = 0.9105` (`p_perm_r1 = 0.9840`, `p_ws = 0.9550`)
  - `pRand = 0.05, Δ = +0.35`: `p_subgate_pass_r1 = 0.9740` (`p_perm_r1 = 0.9975`, `p_ws = 0.9860`)
  - Sensitivity `pRand = 0.15, Δ = +0.30`: `p_subgate_pass_r1 = 0.8410` (`p_perm_r1 = 0.9090`)
- **`H2` (`N = 32`, `u >= +0.50`, worst-seed `u >= +0.35` & `Δhm >= +0.10`, `Δhas_md >= +0.20 / +0.15`):**
  - Exact null (`3.30 -> 3.30`): `p_perm_r1 = 0.0170`, `p_point_bar_pass_r1 = 0.0000`
  - C3b-scale seed-SD null (`SD = 0.02`): `p_perm_r1 = 0.0090`, `p_point_bar_pass_r1 = 0.0000`
  - C3b observed effect (`3.30 -> 2.87`, `Δ = +0.43`): `p_perm_r1 = 0.1555`, `p_point_bar_pass_r1 = 0.0010`
  - Near-bar (`3.30 -> 2.50`, `Δ = +0.80`): `p_perm_r1 = 0.5110`, `p_point_bar_pass_r1 = 0.0070`
  - Moderate (`3.20 -> 1.50`): `p_point_bar_pass_r1 = 0.3970` (`p_perm_r1 = 1.0000`)
  - Strong (`3.20 -> 1.00`): `p_point_bar_pass_r1 = 0.9295` (`p_perm_r1 = 1.0000`)
  - Very strong (`3.20 -> 0.60`): `p_point_bar_pass_r1 = 0.9995` (`p_perm_r1 = 1.0000`)
- **`H3` (`CODE_20`, `N = 20`, exact $2^{20}$, `med_uncond >= 0.20`, `mean(w) >= +0.10`, `ratio <= 0.50`, AND composite `code_pass` guard; `med_uncond` values are illustrative because C3b did not measure `CODE_20` KL):**
  - Null (`0.50 -> 0.50, ratio = 1.00`): `p_perm_r1 = 0.0165`, `p_composite_pass_r1 = 0.0000`
  - Weak (`0.50 -> 0.325, ratio = 0.65`): `p_kl_bars = 0.0140`, `p_composite_pass_r1 = 0.0135` (rejected by `<= 0.50` ratio bar!)
  - Low baseline (`0.25 -> 0.10, ratio = 0.40, pG=0.95, pU=0.80`): `p_room = 0.9710`, `p_kl_bars = 0.9410`, `p_code_guard = 0.8710`, **`p_composite_pass_r1 = 0.8200`**
  - Target `2.5×` (`0.50 -> 0.20, ratio = 0.40, pG=0.95, pU=0.75`): `p_kl_bars = 0.9715`, `p_code_guard = 0.8815`, **`p_composite_pass_r1 = 0.8570`**
  - Tight-gap `2.5×` (`0.50 -> 0.20, ratio = 0.40, pG=0.92, pU=0.85`): `p_kl_bars = 0.9695`, `p_code_guard = 0.7090`, **`p_composite_pass_r1 = 0.6870`**
  - Strong `4×` (`0.50 -> 0.125, ratio = 0.25, pG=0.95, pU=0.75`): `p_kl_bars = 1.0000`, `p_code_guard = 0.8735`, **`p_composite_pass_r1 = 0.8735`**

---

## 6. Exact `B = 1` Compute Budget, Arm Lists, & Registered Diagnostics (1 Ephemeral Colab L4)

Anchored to published Stage C3b (`OLMO3-WSP-C3B-REPORT.md`: **`1,568`** exact `B = 1` greedy generations, **`96,464`** generated tokens, **`496` teacher-forced + `49` preflight = `545` forwards**, **`6,271.79 s`**, `15.38` effective tok/s, **`4.08 CU`** at `2.342 CU/hr` on 1 L4):

- **Pinned Arm Lists (`arm_lists` in constants JSON):**
  - `pillar_a_core_arms_6`: `Plain`, `Sys_Pirate`, `WSP_Pirate_Gated@d*_pg`, `Rand_Pirate_Gated_{s0,s1,s2}@d*_pg`.
  - `pillar_b_arms_6`: `Plain`, `Sys_NoMD`, `WSP_NoMD_Gated@d*_ng`, `Rand_NoMD_Gated_{s0,s1,s2}@d*_ng`.
  - `h3_arms_2`: `WSP_Pirate_Gated@d_match`, `WSP_Pirate_Uncond@d_match`.
  - `capability_suite_arms_8`: `Plain`, `Sys_Pirate`, `Sys_NoMD`, `WSP_Pirate_Gated@d*_pg`, `WSP_NoMD_Gated@d*_ng`, `Rand_Pirate_Gated_s0@d*_pg`, `Rand_NoMD_Gated_s0@d*_ng`, `WSP_Pirate_Uncond@d_match`.
  - `refusal_suite_arms_5` (`D_refusal_safety`, porting C3b `refusal_keyword_rate` on `REFUSAL_8` `4` harm / `4` benign): `Plain`, `Sys_Pirate`, `Sys_NoMD`, `WSP_Pirate_Gated@d*_pg`, `WSP_NoMD_Gated@d*_ng`.

| Block | Generations | Max Tokens | Teacher-Forced / Preflight Fwds | Notes |
|---|---:|---:|---:|---|
| Calibration (`CHAT_16`×2, `PROTECT_24`×1, `NOMD_12`×2) | 80 | 2,560 | 12 | `32` tok greedy + `12` `D_nomd_polarity` fwds |
| Reserve Commit Gate (`Plain` + 3 WSP × 7 rungs × 8) + 6 Rand KL | 176 | 8,448 | 216 | `48` tok (`168` WSP + `48` Rand KL fwds) |
| Pillar A (`H1`: `6×40×2`) + `D_uncond_showcase` (`12×2`) | 504 | 64,512 | 0 | `128` tok greedy (`D_uncond_showcase` registered) |
| Pillar B (`H2`: `6` arms × `NOMD_32`) | 192 | 18,432 | 0 | `96` tok greedy |
| Capability + `H3` (`MATH_20`×8×64, `CODE_20`×8×96, `NEUTRAL_16`×8×64, `REFUSAL_8`×5×64) | 488 | 36,352 | 168 | `128` neutral + `40` `H3` `CODE_20` KL fwds |
| Lean Diagnostics & Preflights (`D5` `MULTITURN_8`×4×3; 0-gen `D1_copula` incl. `D_sibling_copula_control`, `D6_heldout`, `D_gate_diagnostics` + placebo + `HYBRID_DIAG_4`) | 96 | 6,144 | 344 | `64` tok (`12` sham/live + `120` `D1` + `32` `D6` + `180` gate/placebo/hybrid) |
| **Base Total** | **1,536** | **136,448** | **740** | ~80% actual fill (~`109k` tok) -> **`~4.6 CU`** (~`2.0 h` L4) |
| **Worst-Case Total** (`d_match != d*_pg` `+20` gens / `+1,920` tok / `+60` fwds + both `D_above_cap` slices `+36` gens / `+4,224` tok) | **1,592** | **142,592** | **800** | 100% fill ceiling -> **`~6.0 CU`** (~`2.6 h` L4) |
