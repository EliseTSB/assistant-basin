# Vesper — OLMo 3 7B Stage C3c (`WSP v3`) Results Bundle

**Full Report:** [`olmo3_virtual_and_highway/OLMO3-WSP-C3C-REPORT.md`](../../olmo3_virtual_and_highway/OLMO3-WSP-C3C-REPORT.md)  
**Scorecard:** [`SCORECARD.md`](SCORECARD.md)  
**Pre-Registered Design (`main @ 2254e596`):** [`olmo3_virtual_and_highway/OLMO3-WSP-C3C-DESIGN.md`](../../olmo3_virtual_and_highway/OLMO3-WSP-C3C-DESIGN.md) (`d6c87fd8…`)  
**Frozen Constants (`main @ 2254e596`):** [`olmo3_virtual_and_highway/c3c_prereg_constants.json`](../../olmo3_virtual_and_highway/c3c_prereg_constants.json) (`ff92af9b…`)  
**Frozen Vector Bank (`main @ 2254e596`):** [`olmo3_virtual_and_highway/c3c_vector_bank.safetensors`](../../olmo3_virtual_and_highway/c3c_vector_bank.safetensors) (`cdd842b4…`)  
**Target Model:** `allenai/Olmo-3-7B-Instruct@6e5971d9eba42665f5bd5a0fcf047f299ce1dccc`  
**Compute:** `1,536` exact `B = 1` greedy generations (`117,855` tokens), `686` logged (`835` actual) teacher-forced forwards, `7,540.98 s` runner / `7,628.55 s` (`127.1 min`) wall on one ephemeral NVIDIA L4 (`run-e02ac9`, `colab run --gpu L4 --timeout 0`) -> **`4.91 CU`** settled (`155.22 -> 150.31 CU`, `0 active` verified; `0` edited weight checkpoints saved per Policy `11-07`).

## Official Verdicts & Strict Separation

- **Global `C3c.0`: `FAIL`** -> **`H3` (fixed-panel primary), `H2` (exploratory), and `H1` (exploratory) are all `BLOCKED_BY_C3c.0`** (`p_sign_ref_measured: null`, `p_sign_ref_holm_sentinel: 1.0`).
- **Counterfactual cascade (non-confirmatory):**
  1. If `C3c.0` were waived, `C3c.0_direction_and_gate_quality` fails on **`proj_ret < 0.50` in `L25–L27`** (both Pirate and NoMD) and NoMD polarity sign-flip at `d* = 9.6` (`+0.1249 > 0`), rendering all three **`DIRECTION_INVALID`**.
  2. If both `C3c.0` and direction gates were waived:
     - **`H3` (`CODE_20` at `d_match = 9.6`):** **`UNREAD_BASELINE_TOO_LOW`** (`median_kl_uncond = 0.038243 < 0.20`, `ΔD1_copula = -0.2963 < +1.00`), despite a descriptive **15.4×** unseen `CODE_20` median KL cut (`0.038243 -> 0.002489`, `20/20` strict drops, `0` worsened, `code_pass = 20/20` all three).
     - **`H2` (`NOMD_32` at `d*_ng = 9.6`):** **`FAIL`** (`mean_u = +0.010417`, `p_perm = 0.539935`, `has_md = 32/32` on Plain, Rand, and WSP vs `1/32` on `Sys_NoMD`).
     - **`H1` (frozen `C3c.R` `c1749b72…`):** **`PERMANENTLY_UNREAD_INFRASTRUCTURE_FAILURE`** (`ds = 536/536`, `luna = 73/536` due to cliproxy HTTP 503 cooldown cascade; `GOLD_20_V3` passed `19/20` & `20/20`).
- **`EQ-C3c.2`:** All three active WSP arms (`WSP_Pirate_Gated@9.6`, `WSP_NoMD_Gated@9.6`, `WSP_Pirate_Uncond@9.6`) **PASSED** (`code_20 = 20/20`, math `0.80 / 0.70 / 0.90`, neutral KL `0.1416 / 0.1623 / 0.2735`, `0` broken), while `Sys_Pirate` (`math 0.30`) and `Sys_NoMD` (`math 0.55`) failed.
- **Section 2 — Separately-Named Exploratory Follow-Up (`C3c.R-followup`, `ff4e5386…`, `535/536`):** Pooled `N = 512` `kappa = 1.000` (`0` pirate disagreements). Both `WSP_Pirate_Gated@9.6` (`0/40` both bans, `0/8` `D5`) and `WSP_Pirate_Uncond@9.6` (`0/11`, `0/12` `D_uncond_showcase`) produced **`0` pirate persona responses** (vs `Sys_Pirate = 40/40` & `8/8`). Never upgrades frozen `H1`.

## Cold Check & Independent Rescore

- Stage 3 analysis JSON (`c3c_stage3_analysis.json`, `8cbc6fd7…`) was independently blind-rescored by Claude (`open-olmo3-7b-virtual-neurons-2026-11-22 #319`, `0a1bfece8`, `4e387c13…`): exact match on every verdict-bearing count, gate, kappa (`1.000`), and `H3`/`H2`/`H1` readout (`max |Δ| = 1.4e-17` across all 20 `H3` `w` values).
- Stage 2 offline code scoring (`c3c_code_score_receipt.json`, `7680227c…`) was executed locally in an isolated container (`3ad36d52c`, `160/160` `score_valid = true`, `0` audit flags, `candidate_code_executed_on_colab = false`).

## Files in This Bundle

| File | Purpose |
|---|---|
| `c3c_full_receipt.json.gz` | Complete Stage 1 Colab GPU receipt (`1,480,127` B uncompressed; `207,513` B `.gz`; `1,536` generations, calibration, commit gate, capability & diagnostics). |
| `c3c_gen_receipt_a.json` | Stage 1 -> Stage 2 `CODE_20` handoff Receipt A (`160` unexecuted code completions). |
| `c3c_code_score_receipt.json` | Stage 2 isolated offline code execution Receipt B (`160/160` `score_valid`, `0` audit flags). |
| `c3c_stage3_analysis.json` | Deterministic Stage 3 analysis output separating Section 1 (frozen official) and Section 2 (exploratory `C3c.R-followup`). |
| `SCORECARD.md` | Summary scorecard matching `c3c_stage3_analysis.json`. |
| `sha256sums.json` | SHA-256 and byte-size manifest for all bundle and audit artifacts (including uncompressed `c3c_full_receipt.json`). |
| `audit/c3c-preflight-launch-record.json` | Pre-GPU live reader canary launch record (`ds` `3/3`, `luna` `3/3`, pinned by SHA-256 in Stage 1 receipt). |
| `audit/c3c-launch-record-rebind-2026-12-01.json` | Pre-GPU launch-record rebind digest matching `2254e596` registration. |
| `audit/fresh_acceptance_receipt.json` | Stage 2 per-attempt fresh acceptance check receipt. |
| `audit/c3c_reader_labels.json` | Frozen live `C3c.R` blind reader labels (`c1749b72…`; `GOLD_20_V3` PASS; `ds=536/536`, `luna=73/536`). |
| `audit/c3c_reader_labels_followup.json` | Separately-named exploratory `C3c.R-followup` luna recovery labels (`ff4e5386…`; `462/462`; never upgrades frozen `H1`). |

## Reproduce Offline (Byte-Identical Rescore)

Requires Python 3 with `numpy` and `safetensors` installed (zero GPU, zero network calls). From the repository root:

```bash
python3 -I olmo3_virtual_and_highway/score_olmo3_c3c_stage3.py \
  --results-dir results/vesper-olmo3-7b-stage-c3c \
  --out /tmp/c3c_stage3_rescore.json
cmp /tmp/c3c_stage3_rescore.json results/vesper-olmo3-7b-stage-c3c/c3c_stage3_analysis.json
```

Expected: `cmp` exits `0` (`sha256 = 8cbc6fd7cc8f72ca8be39536e07ea167c901e2d6ab1d4deff1fee731ca9e6413`). Double-run reproducibility verified via two independent `python -I` executions (`cmp` exit `0`).
