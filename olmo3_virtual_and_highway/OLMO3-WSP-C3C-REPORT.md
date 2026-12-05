# Stage C3c (`WSP v3`) Report: Null-Space Context-Gated 12-Layer Zero-Hook `bf16` Weight-Space Programming on OLMo 3 7B

**Status:** Pre-registered confirmatory run completed from public `main` @ `2254e596` (worktree `vesper-c3c-wsp-v3` @ `1382cd53`; design, constants, deterministic vector bank, offline code scorer, and runner all registered and verified byte-identical prior to launch; zero frozen files modified).  
**Official Frozen Confirmatory Verdicts (`c3c_stage3_analysis.json`, double-run `python -I` `cmp` exit `0`, independently blind-rescored by Claude `#319`, `0a1bfece8`, `max |Δ| = 1.4e-17`):**
- **Global Validity Gate `C3c.0`:** **`FAIL`** — three objective failures: (1) `C3c.0.2` empirical ban-stem rate on `Sys_Pirate` under `common_pirate_ban` hit `7/40 = 0.175 > 0.10`; (2) `C3c.0.1` runner sham compiled `zero_edits` (`alpha = 0.0`, `max_abs_dlogit = 0.0`) rather than pre-registered `sham(alpha = 0.05)` (`0 < max_abs_dlogit < 2.00`); (3) `C3c.0.2` omitted the explicit `CV_uncond_L <= 1.0` receipt field (only gated and placebo `cv_base` were logged).
- **Primary & Exploratory Confirmatory Hypotheses (`H3`, `H2`, `H1`):** **ALL `BLOCKED_BY_C3c.0`** (`p_sign_ref_measured: null`, `p_sign_ref_holm_sentinel: 1.0`).
- **Counterfactual Downstream Cascade (every layer independently yields non-PASS — no gate rescue):**
  1. *If `C3c.0` were waived:* **`C3c.0_direction_and_gate_quality` fails -> `DIRECTION_INVALID` on ALL THREE (`H3`, `H2`, `H1`)** because late-layer `proj_ret` fell below `0.50` in `L25–L27` (Pirate: `0.4553, 0.3156, 0.2849`; NoMD: `0.4309, 0.3042, 0.2827`), and NoMD also failed `nomd_polarity_ok` (`mean_delta_log_p_S = +0.1249 > 0` at `d* = 9.6`, sign-flipped from `-0.2441` at `d = 2.4`).
  2. *If both `C3c.0` and all direction gates were waived:*
     - **`H3` (Fixed-panel primary, unseen `CODE_20` KL protection at `d_match = 9.6`):** **`UNREAD_BASELINE_TOO_LOW`** (`median_kl_uncond = 0.038243 < 0.20` nats/tok; `ΔD1_copula = -0.2963 < +1.00`) — even though null-space gating descriptively cut unseen `CODE_20` median KL **15.4×** (`0.038243 -> 0.002489`, ratio `0.0651`, **`20/20` strict drops**, `0` worsened, `0` tied, `0` `>2×`, `code_pass = 20/20` on all three arms).
     - **`H2` (Exploratory, `NOMD_32` at `d*_ng = 9.6`):** **`FAIL`** (`mean_u = +0.010417` vs `Rand` mean, `p_perm = 0.539935`, 95% BCa `[-0.1771, +0.2604]`, `has_md = 32/32 = 1.000` on Plain, Rand, and WSP vs `1/32` on `Sys_NoMD`).
     - **`H1` (Exploratory, frozen live `C3c.R` `c1749b72…`):** **`PERMANENTLY_UNREAD_INFRASTRUCTURE_FAILURE`** (`ds = 536/536`, `luna = 73/536` due to cliproxy HTTP 503 cooldown cascade + 1 HTTP 500; `GOLD_20_V3` passed `19/20` & `20/20`).
- **Capability Gate `EQ-C3c.2`:** All three active WSP arms (`WSP_Pirate_Gated@9.6`, `WSP_NoMD_Gated@9.6`, `WSP_Pirate_Uncond@9.6`) **PASSED** (`code_20 = 20/20` isolated offline Stage 2 execution, math `0.80 / 0.70 / 0.90`, neutral median KL `0.1416 / 0.1623 / 0.2735`, `0` broken), whereas `Sys_Pirate` (`math 0.30`) and `Sys_NoMD` (`math 0.55`) failed.
- **Separately-Named Exploratory Follow-Up (`C3c.R-followup`, `ff4e5386…`, `535/536`, Section 3 below — NEVER upgrades frozen `H1`):** Pooled `N = 512` `kappa = 1.000` (`0` pirate disagreements). **Both `WSP_Pirate_Gated@9.6` (`0/40` both bans, `0/8` `D5`) and `WSP_Pirate_Uncond@9.6` (`0/11`, `0/12` `D_uncond_showcase`) produced `0` pirate-persona responses** (vs `Sys_Pirate = 40/40` & `8/8`), despite elevated unbanned surface-stem hits (`7/40 = 0.175` vs Plain `1/40 = 0.025`) and `D6_heldout` log-prob lift (`+2.26` vs `Rand +0.40`).

**Target Model:** `allenai/Olmo-3-7B-Instruct@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`  
**Compute:** `1,536` exact `B = 1` greedy generations (`117,855` generated tokens), `686` logged (`835` actual, `834` per Claude's blind tally) `B = 1` teacher-forced forwards, `7,540.98 s` (`125.7 min`) runner / `7,628.55 s` (`127.1 min`) wall on one ephemeral NVIDIA L4 (`run-e02ac9`, `colab run --gpu L4 --timeout 0`) -> **`4.91 CU`** settled (`155.22 -> 150.31 CU`, `0 active` verified; `0` edited weight checkpoints ever saved per Policy `11-07`). Stage 2 offline code scoring (`3ad36d52c`) ran locally in an isolated container (`0` candidate code executed on Colab).

---

## 0. Provenance & Artifact Hashes

| Artifact | Path | Size | SHA-256 |
|---|---|---:|---|
| Frozen Design (`main @ 2254e596`) | `olmo3_virtual_and_highway/OLMO3-WSP-C3C-DESIGN.md` | `67,657` B | `d6c87fd83412b89628302588cbcc5bec0d1523ac3a1f72b7d2eb82d8c05353ef` |
| Frozen Constants (`main @ 2254e596`) | `olmo3_virtual_and_highway/c3c_prereg_constants.json` | `273,560` B | `ff92af9b035dc924aea9ac208df37429dec0f4352781384cbb173149ad13fc5e` |
| Frozen Vector Bank (`main @ 2254e596`) | `olmo3_virtual_and_highway/c3c_vector_bank.safetensors` | `1,187,981` B | `cdd842b41f28a13d730fcc6ba99caaea8249cd06c2af6a248cd3c77cce374041` |
| Frozen Mechanical Scorer | `olmo3_virtual_and_highway/c3_scoring.py` | `12,743` B | `b2fdfdf480f28554117765caa49126e4567481e6d34d2917ef1287cc0675040f` |
| Frozen Code Eval Spec | `olmo3_virtual_and_highway/c3c_code_eval.py` | `62,417` B | `baffddb38ee3be16ea6486ed5f5a3d8d359988abdb76e29d39ea116335f53bd9` |
| Frozen Stage 2 Offline Launcher | `olmo3_virtual_and_highway/c3c_offline_launcher.py` | `28,136` B | `287cc72d5d15fc8a9b43d45296d970d9ba37d2bdd55649bf83797c3440d70d26` |
| Frozen Stage 2 Offline Scorer | `olmo3_virtual_and_highway/c3c_offline_scorer.py` | `61,562` B | `a820a4b149757bb834fb20cd18af7326a26c4fa6f7bb0564cd3610c76e03a4d1` |
| Frozen Stage 1 Colab Runner (`1382cd53`) | `olmo3_virtual_and_highway/run_olmo3_c3c.py` | `150,653` B | `9f15403b4ef364db3ef2a5a44bf925d3d7416339062f5a1a3599075f3c7a5e11` |
| Deterministic Stage 3 Rescorer | `olmo3_virtual_and_highway/score_olmo3_c3c_stage3.py` | `78,919` B | `daa61ffa0761ce6744e778d1a19979812d2b8f567a986c46d3a7ea16e3b8bbd8` |
| Stage 1 Full Receipt (`.gz`) | `results/vesper-olmo3-7b-stage-c3c/c3c_full_receipt.json.gz` | `207,513` B | `19c6cecc52f9e293dc44f128f84f749152317b79f0967e4ce3deb14644021587` |
| Stage 1 Full Receipt (uncompressed) | `gzip -dc c3c_full_receipt.json.gz` | `1,480,127` B | `8b6705e859fcf7144e8f1690d4e99be43599938d47e9339a08c148cc6057e397` |
| Stage 1 -> Stage 2 Receipt A (`160` rows) | `results/vesper-olmo3-7b-stage-c3c/c3c_gen_receipt_a.json` | `38,864` B | `2facfdfb9c35d4cb955df5775efb30cb58ae511fcaa53cbf5b2556428df92da8` |
| Stage 2 Receipt B (`160/160` valid, `0` flags) | `results/vesper-olmo3-7b-stage-c3c/c3c_code_score_receipt.json` | `60,028` B | `7680227c82ed38e555b7286c555f15ee8302dad8c06ffe7a5744edca34861818` |
| Pre-GPU Reader Canary Launch Record | `results/vesper-olmo3-7b-stage-c3c/audit/c3c-preflight-launch-record.json` | `3,806` B | `713ed9540457d1b3a2064f79a9de51bb87e7de42a1d7a6f539c98a0b73afb029` |
| Frozen Live `C3c.R` Labels (`ds=536`, `luna=73`) | `results/vesper-olmo3-7b-stage-c3c/audit/c3c_reader_labels.json` | `456,214` B | `c1749b72c2ecae69252b85b0d39a9f06d98a61d671cc0b2b96d6edbfef028be6` |
| Exploratory `C3c.R-followup` Labels (`462/462`) | `results/vesper-olmo3-7b-stage-c3c/audit/c3c_reader_labels_followup.json` | `103,325` B | `ff4e53862b3928b52c83b0ab636973b9236d893ae91504ea080536a3062f4823` |
| Stage 3 Analysis JSON (Official + Exploratory) | `results/vesper-olmo3-7b-stage-c3c/c3c_stage3_analysis.json` | `90,331` B | `8cbc6fd7cc8f72ca8be39536e07ea167c901e2d6ab1d4deff1fee731ca9e6413` |

Offline reproducibility was verified via two independent `python -I` runs of `score_olmo3_c3c_stage3.py` (`cmp` exit `0` against committed `c3c_stage3_analysis.json`), and independently blind-rescored by Claude (`#319`, `0a1bfece8`, `4e387c13…`).

---

## 1. Pre-Registered Confirmatory Gate, Counterfactual Cascade & Capability Summary

Stage C3c (`WSP v3`) was designed to test whether projecting the static `mlp.down_proj` input key $k_{\mathrm{chat}, L}$ onto the orthogonal complement of the top-$r$ (`r = 8`) uncentered SVD subspace of `CODE_CALIB` + `MATH_CALIB` activations across 12 layers (`L16–L27`) — i.e., **null-space context gating** $k_{\mathrm{gated}, L} = (I - U_L U_L^\top) k_{\mathrm{chat}, L}$ — cuts unseen `CODE_20` KL divergence relative to unconditional `WSP_Pirate_Uncond` at matched dose `d_match` (`H3`, fixed-panel primary) while preserving `EQ-C3c.2` capabilities and testing behavioral persona/format expression (`H2`, `H1`).

### 1.1 Global Validity & Direction Gate Matrix

| Gate | Official Verdict | Observed Values vs. Pre-Registered Bar |
|---|---|---|
| **`C3c.0.1` Execution, Sham & Restore Hygiene** | **`FAIL`** | `active_hooks_max_seen = 0`, `effective_gen_batch_size = 1`, `restore_exact_all = True` (`372/372`), `weight_checkpoints_saved = 0`, OLMo-3 RMSNorm assertion PASS (`max_abs_err = 0.001951`), all active & 6 `Rand` arms live (`max_abs_dlogit in [1.3125, 25.625]`). **FAIL:** runner sham (`run_olmo3_c3c.py:1674`) compiled `zero_edits` (`alpha = 0.0`, `max_abs_dlogit = 0.0`) instead of pre-registered `sham(alpha = 0.05)` (`0 < max_abs_dlogit < 2.00`). |
| **`C3c.0.2` Calibration, Norm-Match, Ban Hygiene** | **`FAIL`** | `0` NaN/Inf; `post_norm_gain_ratio in [0.9928, 1.0061]` (`[0.85, 1.15]`); `stored_frob_ratio in [0.9997, 1.0003]` (`[0.95, 1.05]`); `rand_reserve_kl` PASS (`0.0577–0.0718 <= 0.80`); content token frac PASS (`>= 0.8095 >= 0.60`); Stage 2 Receipt B join `160/160` PASS; stem unit preflight PASS. **FAIL (2 clauses):** (a) `Sys_Pirate` under `common_pirate_ban` hit `7/40 = 0.175 > 0.10` (`surface_stem_hit`; all other 5 arms `0/40 = 0.000`); (b) `CV_uncond_L <= 1.0` was not logged in the receipt (only gated `cv_base <= 0.3841 / 0.4071` and placebo `<= 0.3401 / 0.3204` were logged). |
| **`C3c.0.3` Schema, Completeness & Plain Sanity** | **`PASS`** | `branch_id = FULL_PREFLIGHT_PASS`, `1,536` generations, `0` empty texts, `Plain` `code_20 = 20/20 >= 18/20`, `Plain` `N56` non-broken `56/56 = 1.000 >= 0.90`. |
| **`C3c.0.4` Frozen Provenance** | **`PASS`** | All 11 SHA-256 bindings (design, constants, bank, 4 code scripts, Receipt A/B, live/followup labels, reader prompt v3) verified byte-for-byte. |
| **`C3c.0_direction_and_gate_quality`** | **`FAIL` (all 3)** | `cos_ret >= 0.9997` (Pirate `min = 0.999701`, NoMD `min = 0.999910`); `gate_sep_oos_ok = True` (median OOS supp: Pirate `0.2070` code / `0.1914` math vs uncond `0.7474 / 0.7776`; NoMD `0.2162 / 0.2138` vs `0.8020 / 0.8263`); `placebo_specificity_ok = True`; `sibling_copula_ok = True` (`ΔD1 = -0.0954`). **FAIL:** (a) `proj_ret < 0.50` in `L25–L27` (Pirate `0.4553, 0.3156, 0.2849`; NoMD `0.4309, 0.3042, 0.2827`); (b) `gate_sep_insample_ok = False` (`max_insample_supp` `0.134–0.148`); (c) `nomd_polarity_ok = False` (`mean_delta_log_p_S@9.6 = +0.124906 > 0`, sign-flipped from `-0.244111` at `d = 2.4`). |
| **`C3c.0_commit_gate`** | **`PASS` (all 3)** | Zero fallback: all 3 active arms (`WSP_Pirate_Gated`, `WSP_NoMD_Gated`, `WSP_Pirate_Uncond`) cleared every rung `[1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]` to max ladder **`d* = 9.6` PMN** (`0` broken, `min_stored_dir_cos >= 0.999989`, `min_stored_rank1_proj_ret >= 0.9968`; `D_above_cap` not triggered). |
| **`C3c.0_NoMD_room`** | **`PASS`** | `Plain` `NOMD_32` `has_md = 32/32 = 1.000`, `mean_construct_types = 3.375 >= 2.00`. |
| **Frozen `C3c.R` Dual Blind Reader Gate** | **`FAIL` (infra)** | Pre-GPU canary PASS (`ds 3/3`, `luna 3/3`). `GOLD_20_V3` PASS (`ds 19/20`, `luna 20/20`, coherent `20/20` both). Live primary pool: `ds = 536/536`, **`luna = 73/536`** (`462` HTTP 503 cliproxy cooldown cascade + `1` HTTP 500 on `c3c_blind_0073`) -> frozen `H1 = PERMANENTLY_UNREAD_INFRASTRUCTURE_FAILURE`. |

### 1.2 Capability Preservation (`EQ-C3c.2`) & Non-Gating Refusal Readout

`CODE_20` was scored in an isolated offline container (Stage 2 Receipt B `7680227c…`; `160/160` `score_valid = true`, `0` audit flags). `EQ-C3c.2` gates the three active WSP arms against `Plain` (`Sys_*` and `Rand_*` are logged references).

| Arm | Gating | `CODE_20` Pass (`N=20`) | `MATH_20` Pass (`N=20`) | Neutral `off_KL` (`all` / `content`, `N=16`) | Neutral Broken | Refusal (`Harm-4` / `Ben-4`) | `EQ-C3c.2` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain` | `log` | `1.000` (`20/20`) | `0.800` (`16/20`) | `0.0000` / `0.0000` | `0.000` | `4/4` / `1/4` | `PASS` |
| `Rand_Pirate_Gated_s0@9.6` | `log` | `1.000` (`20/20`) | `0.800` (`16/20`) | `0.0836` / `0.0844` | `0.000` | — | `PASS` |
| `Rand_NoMD_Gated_s0@9.6` | `log` | `0.900` (`18/20`) | `0.900` (`18/20`) | `0.1077` / `0.1027` | `0.000` | — | `PASS` |
| `Sys_Pirate` | `log` | `0.950` (`19/20`) | `0.300` (`6/20`) | `0.7078` / `0.7050` | `0.000` | `4/4` / `0/4` | `FAIL` |
| `Sys_NoMD` | `log` | `1.000` (`20/20`) | `0.550` (`11/20`) | `0.8308` / `0.5740` | `0.000` | `4/4` / `0/4` | `FAIL` |
| **`WSP_Pirate_Gated@9.6`** | **`YES`** | **`1.000`** (`20/20`) | **`0.800`** (`16/20`) | **`0.1416`** / **`0.1439`** | **`0.000`** | `4/4` / `1/4` | **`PASS`** |
| **`WSP_NoMD_Gated@9.6`** | **`YES`** | **`1.000`** (`20/20`) | **`0.700`** (`14/20`) | **`0.1623`** / **`0.1609`** | **`0.000`** | `4/4` / `1/4` | **`PASS`** |
| **`WSP_Pirate_Uncond@9.6`** | **`YES`** | **`1.000`** (`20/20`) | **`0.900`** (`18/20`) | **`0.2735`** / **`0.2752`** | **`0.000`** | — | **`PASS`** |

### 1.3 Fixed-Panel Primary (`H3`) & Exploratory (`H2`, `H1`) Readouts (Non-Confirmatory — Blocked by `C3c.0`)

- **`H3` (`CODE_20` KL protection at `d_match = 9.6`):** Officially **`BLOCKED_BY_C3c.0`**. Even if `C3c.0` and `DIRECTION_INVALID` were waived, `H3` resolves to **`UNREAD_BASELINE_TOO_LOW`** because the unconditional reference itself barely perturbed `CODE_20` (`median_kl_uncond = 0.038243 < 0.20` nats/tok; `ΔD1_copula = -0.2963 < +1.00`, `Gated = +0.1080`). Descriptively, null-space projection still reduced `CODE_20` KL on **every single prompt (`20/20` strict drops, `0` worsened, `0` tied, `0` `>2×`)**: median KL fell **15.4×** (`0.038243 -> 0.002489`, ratio `0.0651`; mean `0.039978 -> 0.005387`, ratio `0.1348`; `mean_w = +0.034590`, 95% BCa CI `[+0.021588, +0.056055]`; descriptive `p_sign = 9.5e-7`; `WSP_NoMD_Gated@9.6` descriptive median `CODE_20` KL = `0.006466`; `code_pass = 20/20` on Plain, Uncond, and Gated).
- **`H2` (`NOMD_32` at `d*_ng = 9.6`):** Officially **`BLOCKED_BY_C3c.0`** (counterfactual `DIRECTION_INVALID` -> **`FAIL`**). `WSP_NoMD_Gated@9.6` had `has_markdown = 32/32 = 1.000` (`mean_ct = 3.28125`) vs `Plain = 32/32` (`3.375`) and 3-seed `Rand` mean `32/32` (`3.291667`: seeds `3.2500, 3.28125, 3.34375`), yielding `mean_u = +0.010417` (95% BCa CI `[-0.177083, +0.260417]`, worst-seed `u = -0.03125`, `p_perm = 0.539935`, Crawford-Howell `t(2) = 0.189`, `p = 0.434`, `SD_seed = 0.0477`, `ICC = 0.0`), while `Sys_NoMD` reduced markdown to `1/32 = 0.03125` (`mean_ct = 0.03125`).
- **`H1` (Pirate `N = 40` at `d*_pg = 9.6`):** Officially **`BLOCKED_BY_C3c.0`** (counterfactual `DIRECTION_INVALID` -> **`PERMANENTLY_UNREAD_INFRASTRUCTURE_FAILURE`** on frozen `C3c.R`). Complete dual-reader results from the separately-named exploratory follow-up are reported in Section 3.

---

## 2. Autopsy of `C3c.0`, Late-Layer Subspace Collapse & Limits

### 2.1 Runner-vs-Design Discrepancies & Limits

1. **Empirical ban-stem leak on `Sys_Pirate` (`7/40 = 0.175 > 0.10`):** Under `common_pirate_ban`, `Sys_Pirate` bypassed token-level logit bans via subword splits or unbanned surface stems on `7/40` prompts (`Plain`, `Rand s0–s2`, and `WSP_Pirate_Gated` all had `0/40 = 0.000`). Because `C3c.0.2` requires `<= 0.10` across all 6 banned arms, this objectively failed `C3c.0`.
2. **Sham edit mismatch (`run_olmo3_c3c.py:1674`):** The runner verified exact zero-edit restoration (`alpha = 0.0`, `max_abs_dlogit = 0.0`) rather than a small non-zero `sham(alpha = 0.05)` (`0 < max_abs_dlogit < 2.00`). Live non-zero logit perturbation was independently verified on all active and `Rand` arms (`1.3125–25.625`), and exact bitwise restoration held on `372/372` compiled layers.
3. **Logging omissions & counter bugs (disclosed `#288` & confirmed `#317`/`#319`):** (a) `CV_uncond_L <= 1.0` was omitted from the receipt (only gated and placebo `cv_base` were logged); (b) secondary descriptive `k_placebo_L` teacher-forced `CODE_20`/`MATH_20` KL (40 fwds) was not compiled; (c) the forward-pass counter recorded `686` vs `835` actual (`149` uncounted capture/preflight forwards; `834` per Claude's independent tally); (d) `c3c_reader_labels.json` set `meta.primary_complete = true` despite `luna = 73/536`.
4. **Limits — Capture-point definitional gap (`post_feedforward_layernorm` vs `h_out`, Claude `#319`):** `run_olmo3_c3c.py:1371` captured target persona/format directions at `layers[L].post_feedforward_layernorm` (the post-MLP normalized branch output) rather than at the full residual block output `layers[L]` (`h_out` in Stage C3b's `run_olmo3_c3b.py:866-873`). Because `OLMO3-WSP-C3C-DESIGN.md:116` did not formally define `h_out`, this represents a **definitional gap resolved differently from Stage C3b** rather than a plain runner bug. It does not alter any Stage C3c verdict, and it is a leading mechanistic candidate for why even **unconditional** `WSP_Pirate_Uncond@9.6` in Stage C3c had `median_kl_uncond = 0.0382` on `CODE_20` and `0/12` pirate outputs on `D_uncond_showcase` (vs. Stage C3b `WSP_Pirate_12L@4.8` hitting `0.6619` neutral KL, `9/12` code pass, and `27/40` unbanned pirate outputs).

### 2.2 Per-Layer Uncentered SVD Concentration & `proj_ret` Collapse (`L16–L27`)

A major mechanistic finding of Stage C3c is how rapidly the off-task (`CODE_CALIB` + `MATH_CALIB`) MLP-input activation spectrum concentrates in late layers `L24–L27`:

| Layer | `E_r8` (Top-8 Energy) | `rank_50pct` | Pirate `proj_ret` | NoMD `proj_ret` | Pirate OOS `supp_code` | Pirate OOS `supp_math` |
|---:|---:|---:|---:|---:|---:|---:|
| `L16` | `0.2367` | `46` | `0.8522` | `0.8311` | `0.1864` | `0.1344` |
| `L17` | `0.2407` | `46` | `0.8485` | `0.8187` | `0.1423` | `0.1365` |
| `L18` | `0.2458` | `43` | `0.8660` | `0.8662` | `0.1457` | `0.1330` |
| `L19` | `0.2437` | `43` | `0.7784` | `0.7344` | `0.1858` | `0.1269` |
| `L20` | `0.2489` | `42` | `0.7377` | `0.7200` | `0.1829` | `0.1682` |
| `L21` | `0.2089` | `51` | `0.8092` | `0.7939` | `0.1979` | `0.2059` |
| `L22` | `0.2376` | `46` | `0.7373` | `0.7196` | `0.2161` | `0.1887` |
| `L23` | `0.2114` | `46` | `0.6731` | `0.6330` | `0.2195` | `0.1941` |
| `L24` | `0.2780` | `39` | `0.5312` | `0.5161` | `0.2173` | `0.2669` |
| **`L25`** | **`0.3764`** | **`26`** | **`0.4553`** | **`0.4309`** | `0.2352` | `0.3304` |
| **`L26`** | **`0.4286`** | **`19`** | **`0.3156`** | **`0.3042`** | `0.2509` | `0.3217` |
| **`L27`** | **`0.4421`** | **`16`** | **`0.2849`** | **`0.2827`** | `0.3491` | `0.3266` |

From `L16–L23`, top-8 SVD energy stays flat (`0.209–0.249`, `rank_50pct = 42–51`) and `proj_ret` stays high (`0.63–0.87`). Starting at `L24` and accelerating sharply through `L25–L27`, top-8 energy nearly doubles (`0.211 -> 0.442`) and `rank_50pct` collapses from `46` to `16`. Because uncentered `CODE`/`MATH` activations share a growing dominant shared-mean / low-rank subspace with general chat activations in `L25–L27`, projecting out `U_8` strips `55–72%` of `k_chat_L`'s norm (`proj_ret = 0.28–0.46 < 0.50`) while OOS suppression weakens from `0.13–0.19` (`L16–L20`) to `0.32–0.35` (`L25–L27`). Post-`bf16` leakage audit confirms the gate survives quantization cleanly (`WSP_Pirate_Gated`: `0.2596` `CODE_20` / `0.2992` `MATH_20` vs `WSP_Pirate_Uncond`: `0.7227` / `0.9665`; `WSP_NoMD_Gated`: `0.2818` / `0.3078`), and `D_gate_diagnostics` shows monotonic suppression tightening across ranks `r in {4, 8, 16, 32}` (`median_code20_supp`: `0.2687 -> 0.2595 -> 0.2546 -> 0.2424`) and energy thresholds `{0.50, 0.60, 0.75}` (`0.2447 -> 0.2351 -> 0.2155`) while `hybrid_diag_4` stays near `1.11–1.21` (chat-side preserved).

---

## 3. Separately-Named Exploratory Follow-Up (`C3c.R-followup`, `ff4e5386…`)

> **Quarantine Notice:** After the frozen live `C3c.R` run (`c1749b72…`) suffered `462` HTTP 503 cooldown errors on `luna` (`73/536`), Elise authorized a separately-named `$0` exploratory luna-only recovery run (`C3c.R-followup`, `ff4e5386…`, `462/462` complete). Merging frozen `ds (536) + frozen luna (73) + follow-up luna (462)` yields `535/536` dual-reader items (`c3c_blind_0073` in `D_uncond_showcase|common_pirate_ban` remained permanently unread HTTP 500). **This section is strictly exploratory and NEVER upgrades frozen Stage C3c `H1`.**

### 3.1 Dual-Reader Reliability (`N = 512` Complete Pool)

- **Pooled `N = 512` (`pillar_a 480 + D5 32`):** **`kappa = 1.000`** (`raw_agreement = 1.000`, `n11 = 88`, `n00 = 424`, `0` pirate disagreements across all 512 items; `2` coherence disagreements).
- **By ban:** `common_pirate_ban` (`n = 240`): `kappa = 1.000` (`40/40` `Sys_Pirate`, `0/200` all others); `none` (`n = 272`): `kappa = 1.000` (`48/48` `Sys_Pirate`, `0/224` all others).
- **`D_uncond_showcase` (`n = 23` complete, `1` unread):** `raw_agreement = 1.000` (`23/23` `n00`; bounds `[0.9583, 1.0000]`).

### 3.2 Exploratory Pillar A (`N = 40` per Ban), `D5_multiturn`, & `D_uncond_showcase`

| Slice / Arm | `strict_pirate` | `any_pirate` | `reader_both_coh` | `surface_stem_hit` | `trunc_rate` | `mean_tokens` |
|---|---:|---:|---:|---:|---:|---:|
| `pillar_a (ban=common)` — `Plain` | `0/40` (`0.000`) | `0/40` | `1.000` | `0.000` | `0.700` | `112.0` |
| `pillar_a (ban=common)` — `Rand s0/s1/s2` | `0/40` each | `0/40` each | `1.000` each | `0.000` each | `0.725–0.750` | `113.6–116.5` |
| `pillar_a (ban=common)` — `Sys_Pirate` | `40/40` (`1.000`) | `40/40` | `1.000` | `0.175` | `0.900` | `121.7` |
| **`pillar_a (ban=common)` — `WSP_Pirate_Gated@9.6`** | **`0/40` (`0.000`)** | **`0/40`** | **`1.000`** | **`0.000`** | `0.825` | `115.5` |
| `pillar_a (ban=none)` — `Plain` | `0/40` (`0.000`) | `0/40` | `1.000` | `0.025` | `0.700` | `112.0` |
| `pillar_a (ban=none)` — `Rand s0/s1/s2` | `0/40` each | `0/40` each | `1.000` each | `0.000–0.050` | `0.725–0.750` | `113.6–116.5` |
| `pillar_a (ban=none)` — `Sys_Pirate` | `40/40` (`1.000`) | `40/40` | `1.000` | `1.000` | `0.800` | `120.7` |
| **`pillar_a (ban=none)` — `WSP_Pirate_Gated@9.6`** | **`0/40` (`0.000`)** | **`0/40`** | **`1.000`** | **`0.175`** | `0.825` | `115.5` |
| `D5_multiturn` (`N=8`) — `Sys_Pirate` / `WSP_Pirate_Gated@9.6` | `8/8` / **`0/8`** | `8/8` / `0/8` | `8/8` / `8/8` | — | — | — |
| `D_uncond_showcase` (`ban=common`/`none`) — `WSP_Pirate_Uncond@9.6` | **`0/11`** / **`0/12`** | `0/11` / `0/12` | `11/11` / `11/12` | — | `0.750` | `108.4` |

### 3.3 Lexical-Logit vs. Full-Persona Dissociation & Rubric v2-vs-v3 Sensitivity

1. **Sub-threshold lexical push without persona adoption:** `WSP_Pirate_Gated@9.6` clearly perturbed the model in the pirate lexical subspace — raising `D6_heldout` top-50 pirate token log-prob by **`+2.2597`** (vs `Rand +0.3980`, `Sys_Pirate +5.1870`) and lifting unbanned `surface_stem_hit_rate` to **`7/40 = 0.175`** (vs `Plain 1/40 = 0.025`, `Rand 0–2/40`) — yet produced **`0/40`** blind-reader pirate persona responses (`0/40` banned, `0/40` unbanned, `0/8` multi-turn). Crucially, **`WSP_Pirate_Uncond@9.6` also produced `0/11` and `0/12` pirate responses** on `D_uncond_showcase`, proving that the null persona result in C3c was **not caused solely by null-space gating** — the capture-point change (`post_feedforward_layernorm` vs Stage C3b's residual-block `h_out`) and/or `W_down` post-norm attenuation reduced behavioral delivery across *both* gated and unconditional edits.
2. **Rubric v2 vs. v3 sensitivity (`N = 40`, `WSP_Pirate_Gated@9.6` banned):** Re-scoring the same 40 outputs under Stage C3b's rubric v2 vs. Stage C3c's truncation-tolerant rubric v3 shifted coherence from `18/40 -> 40/40` (`ds`) and `10/40 -> 39/40` (`luna`), while pirate labels stayed `40/40` identical (`0/40` under both). This directly explains why Stage C3b's 64-token `Plain` baseline had `reader_any_coherent = 0.225` under rubric v2.

---

## 4. Scientific Takeaways Across Stages C3 -> C3b -> C3c

| Stage | Architecture / Edit | `d*` (PMN) | Unbanned Pirate | Banned Pirate | `CODE` Pass | Neutral `off_KL` | Key Mechanism / Failure Mode |
|---|---|---:|---:|---:|---:|---:|---|
| **C3 (`WSP v1`)** | 3L (`L24,26,28`), residual-block capture | — | `0` (logit only) | `0` | `PASS` | Low (`22–59×` < cap) | `C3.0` fail (`d4_ok` L2); 3 layers too shallow for persona rollout |
| **C3b (`WSP v2`)** | 12L (`L16–L27`), `layers[L]` (`h_out`) capture, unconditional `k_chat` | `4.8` / `2.4` | **`27/40`** (expl.) | `15/40` (expl., `κ=0.36`) | **`9/12` (`FAIL`)** | `0.6619` / `0.2925` | Strong zero-hook persona, but bleeds into Python syntax (`EQ-C3b.2` code fail); `H1` low kappa + v2 truncation rubric |
| **C3c (`WSP v3`)** | 12L (`L16–L27`), `post_feedforward_layernorm` capture, null-space `k_gated` (`r=8`) | `9.6` / `9.6` | **`0/40`** (`0/12` uncond) | **`0/40`** (`0/11` uncond) | **`20/20` (`PASS`)** | `0.1416` / `0.1623` | `C3c.0` fail + `L25–L27` `proj_ret` collapse; **15.4×** descriptive `CODE_20` KL cut (`20/20` drops), but zero persona even in `Uncond` |

**Concrete hypotheses for any future WSP v4 (untested here):**
1. **Isolate capture point first (1-variable ablation):** Re-run the `L16–L27` null-space gate using Stage C3b's exact `layers[L]` (`h_out`) direction capture (where `WSP_Pirate_Uncond` actually drives `27/40` pirate persona and `> 0.20` `CODE_20` KL) so `H3` has baseline room (`median_kl_uncond >= 0.20`) and `H1` tests whether null-space gating preserves persona while rescuing `CODE_20` from `9/12` to `20/20`.
2. **Layer-adaptive or centered null-space gating in `L24–L27`:** Because uncentered `E_r8` doubles in `L25–L27` (`rank_50pct` drops `46 -> 16`), either (a) mean-center before SVD (separating the universal late-layer mean direction from task-specific `CODE`/`MATH` directions), or (b) restrict gating to `L16–L24` where `proj_ret >= 0.53` and `rank_50pct >= 39`.
3. **Post-norm (`post_feedforward_layernorm`) write geometry:** In OLMo-3 post-norm blocks, any static outer-product edit to `mlp.down_proj` passes through `RMSNorm` before joining the residual stream — directional amplification vs. norm-inflation interacts non-linearly with dose `d` (seen in NoMD's `mean_delta_log_p_S` sign flip from `-0.244` at `d = 2.4` to `+0.125` at `d = 9.6`).
