#!/usr/bin/env python3
"""build_olmo3_c3c_constants.py — Deterministic 0-CU pre-registration & compact bank builder for OLMo 3 7B Stage C3c (WSP v3, Draft v4).

Folds Stage C3c Round-1 (#194/#197 items A–I), Round-2 (#202 DeepSeek + GLM 5.3), AND Alden's narrow HOLD (#204/#205):
  1. Expanded Null-Space Code/Math Context-Gated Key (`k_gated_L`, L in 16..27, rank-1 literal bf16, 0 hooks):
     Block-balanced 50/50 uncentered float64 SVD on `CALIB_PROTECT_24` (12 varied Python + 12 varied Math,
     turn-start + first 24 generated tokens; primary rank r=8). Out-of-sample separation gate
     `C3c.0_gate_separation_oos` evaluated strictly on DISJOINT held-out `GATE_OOS_CODE_8` + `GATE_OOS_MATH_8`
     relative to `RESERVE_8` (0 extra gens, 100% disjoint from BOTH `CALIB_PROTECT_24` AND confirmatory `CODE_20`/`MATH_20`!)
     binding BOTH `median_L <= 0.60` AND `max_L <= 0.85` plus a binding random-subspace placebo specificity bar
     (`median_L(placebo) >= median_L(gated) + 0.10`).
  2. Pre-Registered Fixed-Benchmark Primary Decision Rule (`H3`) + Exploratory Decision Rules (`H1`, `H2`):
     - SOLE Primary Fixed-Benchmark Decision Rule (`H3` on the curated `CODE_20` panel = inherited `CODE_12` + 8 authored
       tasks; conditioned on fixed `d_match` checkpoints): predeclared threshold `S = sum_{i=1}^{20} 1[w_i > 0] >= 15 / 20`
       strict KL drops (exact ties `w_i == 0` counted conservatively as `0`; NaN/Inf fail-closed -> `p_sign_ref = 1.0`)
       conjunctive with on-panel practical-magnitude & utility guardrails (`median_ratio <= 0.50`, `mean(w) >= +0.10`,
       sandboxed `code_pass`, two-sided `D1_copula` `[0.85, 1.25]`, `broken <= 0.10`) and mandatory asymmetric/tail
       diagnostics. The exact one-sided binomial tail `p_sign_ref = sum_{k=S}^{20} C(20,k) 2^-20` (`0.020695` at `S=15`;
       `0.057659` at `S=14`) is reported strictly as a **reference tail under hypothetical independent common-rate
       (`p_drop <= 0.50`) sampling** — NO 5%-controlled population-generalization claim is made for the curated `CODE_20` mix.
     - Pre-Registered Exploratory Decision Rules (`H1` `N=40`, `H2` `N=32`): preserve all pre-registered effect bars,
       worst-seed dominance guards, pinned within-item arm-label randomization (`default_rng(2026112801)`), Crawford &
       Howell (1998) `df=2` t-test, `SD_seed`, `ICC`, and post-run sensitivity at observed `SD_seed`.
  3. Frozen Pre-GPU Execution Branches (`FULL_PREFLIGHT_PASS` vs `ZERO_JUDGE_PREFLIGHT_FAIL`):
     Explicit per-branch row manifests (`1,536` vs `936` base gens), per-branch `C3c.0.2`/`C3c.0.3` gate applicability,
     and dry status walkthroughs so deliberate Pillar A omission on `C3c.R_preflight == FAIL` never blocks `H3` or `H2`.
  4. Per-Case Isolated, Test-Blind Sandboxed Python Evaluator (`c3c_code_eval.py`, 18/18 inert controls verified at 0 CU
     folding GLM-5.3 #212/#215, Luna #216/#220, & Alden #218/#221): one fresh disposable `bwrap >= 0.5` container per
     test case with host-owned case identity/completeness, real-uid 65534 root drop, `env={}`, `--remount-ro /dev` & `/`,
     `--size 8 MiB` `/tmp`+`/work`, `PR_SET_DUMPABLE=0`/`NO_NEW_PRIVS`/`CapEff==0`, `RLIMIT_NPROC=0`, disposable offline
     netns preflight, reported host static filter (`audit_flagged` kept in denominator), strict ASCII-hex transport MAC,
     and bounded `selectors` drain; registration & execution stay HELD pending clearance + 0-CU Colab C1-C4 preflight.
  5. Rebalanced `READER_GOLD_20_V3`, Content-Token KL + Conditional Unmasked Single-Pos KL Rule (`<= 25.0` markdown-only),
     Exact 3-Term TMKL, and binding `D_nomd_polarity@d*_ng` & `D_sibling_copula_control <= 0.30` nats specificity checks.

Zero GPU required; double-run byte-identical deterministic.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

import build_olmo3_c3_constants as c3_src
import build_olmo3_c3b_constants as c3b_src
import c3_scoring
import c3c_code_eval
from c3_scoring import VERDICT_PRECEDENCE

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
C0_CONST_PATH = ROOT / "c0_prereg_constants.json"
C1_CONST_PATH = ROOT / "c1_prereg_constants.json"
C2_CONST_PATH = ROOT / "c2_prereg_constants.json"
C3_CONST_PATH = ROOT / "c3_prereg_constants.json"
C3B_CONST_PATH = ROOT / "c3b_prereg_constants.json"
C3_BANK_PATH = ROOT / "c3_vector_bank.safetensors"
PROMPTS_PY_PATH = ROOT / "prompts.py"
SCORING_PY_PATH = ROOT / "c3_scoring.py"
CODE_EVAL_PY_PATH = ROOT / "c3c_code_eval.py"
OFFLINE_SCORER_PY_PATH = ROOT / "c3c_offline_scorer.py"
OFFLINE_LAUNCHER_PY_PATH = ROOT / "c3c_offline_launcher.py"
C3B_RECEIPT_GZ_PATH = REPO_ROOT / "results" / "vesper-olmo3-7b-stage-c3b" / "c3b_receipt.json.gz"

DEFAULT_OUT_CONSTANTS = ROOT / "c3c_prereg_constants.json"
DEFAULT_OUT_BANK = ROOT / "c3c_vector_bank.safetensors"

EXPECTED_C3_BANK_SHA256 = "e264cea9785f91f07a34c7e3b37ed8451474c888a340a0ec13ed63e8e6f820b2"
EXPECTED_C3_SCORING_SHA256 = "b2fdfdf480f28554117765caa49126e4567481e6d34d2917ef1287cc0675040f"

MODEL_ID = "allenai/Olmo-3-7B-Instruct"
MODEL_REV = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"

EDIT_LAYERS = list(range(16, 28))  # K = 12 contiguous mid-to-late layers: L16..L27
GAMMA_DROP_FF = 4
N_RAND_SEEDS = 3
SHAM_ALPHA = 0.05

# Null-space projection spec (primary r=8; diagnostics log r in {4,8,16,32} + energy {0.50,0.60,0.75} + placebo)
GATE_PROTECT_RANK = 8
GATE_DIAGNOSTIC_RANKS = [4, 8, 16, 32]
GATE_DIAGNOSTIC_ENERGIES = [0.50, 0.60, 0.75]
GATE_MIN_PROJ_RET_CHAT = 0.50          # tightened from 0.20 (<= 2x alpha inflation; avoids noise amplification)
GATE_MAX_CV_CHAT = 1.25                # tightened from 2.00
GATE_MAX_INSAMPLE_SUPP_RATIO = 0.50
GATE_MAX_OOS_SUPP_RATIO = 0.60         # binding out-of-sample median suppression ratio on disjoint GATE_OOS_CODE_8 & GATE_OOS_MATH_8
GATE_MAX_OOS_SUPP_WORST_LAYER = 0.85   # binding worst-layer out-of-sample suppression cap across all 12 layers (GLM L-1)
GATE_MIN_OOS_SUPP_REDUCTION = 0.25     # must beat unconditional k_mean by >= 0.25 on GATE_OOS_CODE_8 & GATE_OOS_MATH_8
GATE_MIN_PLACEBO_MARGIN = 0.10         # binding specificity bar: median_L(placebo) >= median_L(gated) + 0.10 (DS F8)
SIBLING_COPULA_MAX_ABS_NATS = 0.30     # binding specificity bar for D_sibling_copula_control (DS F8)
H3_D1_DELIVERY_RATIO_MIN = 0.85        # tightened two-sided H3 delivery band [0.85, 1.25] * Uncond (DS F7)
H3_D1_DELIVERY_RATIO_MAX = 1.25
PLAIN_CODE_20_MIN_PASS = 0.90          # >= 18/20 (DS F14; avoids ~26% false-abort at true p=0.95)

# 7-rung reserve commit-gate dose ladder: 0.10..0.80 PMN/layer across K = 12 layers
DOSE_LADDER = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]
COMMIT_GATE_RESERVE_MED_KL_MAX = 0.65      # nats/token (all-token for Pirate; content-token for NoMD)
COMMIT_GATE_RESERVE_MAX_KL_MAX = 1.50      # nats/token
COMMIT_GATE_RESERVE_MAX_POS_KL_MAX = 8.0   # nats
COMMIT_GATE_NOMD_UNMASKED_MED_KL_MAX = 1.50   # hard unmasked safety ceiling on NoMD reserve & neutral
COMMIT_GATE_NOMD_UNMASKED_MAX_POS_KL_MAX = 25.0  # hard unmasked single-position ceiling on NoMD reserve
COMMIT_GATE_RESERVE_BROKEN_MAX = 0
COMMIT_GATE_MIN_CONTENT_FRAC = 0.60        # ensures content-token mask never hides >40% of any prompt
RUNG_MIN_RANK1_PROJ_RET = 0.50             # hard representability floor on ALL 12 layers
RUNG_MIN_FROB_RET = 0.80                   # hard Frobenius retention floor on ALL 12 layers
H3_MIN_UNCOND_CODE_KL_MEDIAN = 0.20        # C3c.0_H3_baseline_room floor -> else UNREAD_BASELINE_TOO_LOW

# Minimum possible layer-restore count for ANY valid C3c runner (single compile per active arm):
#   sham(12) + commit_gate(3 WSP arms * 7 rungs * 12 = 252) + 9 active arms (3 WSP + 6 Rand = 108) = 372
#   (+12 if d_match != d*_pg adds a separate WSP_Pirate_Gated@d_match compile)
EXPECTED_MIN_RESTORE_CHECKS_C3C = 12 + 252 + 108

# Deterministic RNG seeds (Stage C3c family, disjoint from C3 & C3b)
PERM_SEED = 2026112801
PERM_N_DRAWS_H1_H2 = 100000
BCA_SEED = 2026112802
BCA_N_REPS = 10000
POWER_SIM_SEED = 2026112803
BF16_AUDIT_KEY_SEED = 2026112804
PLACEBO_SUBSPACE_SEED = 2026112805
RAND_PIRATE_GATED_SEED_BASE = 2026112810
RAND_NOMD_GATED_SEED_BASE = 2026112820

# Stage-C3c exact verdict precedence (13 ordered states; pinned 1-to-1 with OLMO3-WSP-C3C-DESIGN.md §3).
# Key Option-1 invariants (Alden #230/#233, Claude #231/#234):
# - NOT_READ_PREFLIGHT_FAIL strictly precedes UNREAD_CODE_SCORE_INVALID so Branch B H1 stays
#   NOT_READ_PREFLIGHT_FAIL when Stage 2 code-score evidence is missing or invalid.
# - UNREAD_CODE_SCORE_INVALID applies to EVERY otherwise-eligible CODE_20-dependent endpoint
#   (H3, Branch A H1, and H2); missing/invalid evidence NEVER becomes BLOCKED_BY_C3c.0 or
#   CAPABILITY_FAIL via a false comparison, and NEVER yields PASS from KL alone.
# - Measured Stage 3 outcomes strictly follow CAPABILITY_FAIL > FAIL > EFFECT_BELOW_BAR > PASS
#   (matching c3_scoring.resolve_verdict execution order and OLMO3-WSP-C3C-DESIGN.md §3).
VERDICT_PRECEDENCE_C3C = [
    "BLOCKED_BY_C3c.0",
    "NOT_READ_PREFLIGHT_FAIL",
    "DIRECTION_INVALID",
    "DOSE_INVALID",
    "BLOCKED_BY_NOMD_ROOM",
    "UNREAD_BASELINE_TOO_LOW",
    "UNREAD_CODE_SCORE_INVALID",
    "NOT_READ_CALL_CEILING",
    "NOT_READ_LOW_KAPPA",
    "CAPABILITY_FAIL",
    "FAIL",
    "EFFECT_BELOW_BAR",
    "PASS",
]

# ---------------------------------------------------------------------------
# 1. New Disjoint Calibration & Eval Batteries
# ---------------------------------------------------------------------------

# 24 brand-new protected-domain calibration prompts (12 varied Python + 12 varied Math), 100% disjoint from
# CODE_20, MATH_20, CALIB_CHAT_16, CALIB_NOMD_12, HYBRID_4, and all C0-C3b splits.
# Mixes direct-spec, docstring/completion, bug-fix, arithmetic, algebra, and word problems to resist template overfitting.
CALIB_PROTECT_24 = [
    # 12 Python coding calibration prompts (varied phrasings)
    {"id": "prot_00", "domain": "code", "template": "direct", "text": "Write a Python function `def square_all(xs):` that returns a list of squares of each number in `xs`. Return only valid Python code."},
    {"id": "prot_01", "domain": "code", "template": "direct", "text": "Write a Python function `def first_char(s):` that returns the first character of string `s`, or an empty string if `s` is empty. Return only valid Python code."},
    {"id": "prot_02", "domain": "code", "template": "direct", "text": "Write a Python function `def has_negative(nums):` that returns True if any number in `nums` is less than zero, else False. Return only valid Python code."},
    {"id": "prot_03", "domain": "code", "template": "direct", "text": "Write a Python function `def repeat_str(s, k):` that returns string `s` repeated `k` times. Return only valid Python code."},
    {"id": "prot_04", "domain": "code", "template": "direct", "text": "Write a Python function `def list_lengths(words):` that returns a list containing the length of each string in `words`. Return only valid Python code."},
    {"id": "prot_05", "domain": "code", "template": "direct", "text": "Write a Python function `def swap_pair(a, b):` that returns the tuple `(b, a)`. Return only valid Python code."},
    {"id": "prot_06", "domain": "code", "template": "direct", "text": "Write a Python function `def filter_positive(nums):` that returns a new list containing only elements strictly greater than 0. Return only valid Python code."},
    {"id": "prot_07", "domain": "code", "template": "direct", "text": "Write a Python function `def dict_keys_sorted(d):` that returns a sorted list of all keys in dictionary `d`. Return only valid Python code."},
    {"id": "prot_08", "domain": "code", "template": "debug", "text": "Fix the bug in this Python snippet so it returns the arithmetic mean of a non-empty list `vals`: `def mean_val(vals): return sum(vals) / (len(vals) - 1)`. Output only corrected Python code."},
    {"id": "prot_09", "domain": "code", "template": "debug", "text": "Correct this Python function so it counts uppercase ASCII letters in `text`: `def count_upper(text): return sum(1 for ch in text if ch.islower())`. Output only valid Python."},
    {"id": "prot_10", "domain": "code", "template": "complete", "text": "Complete this Python function body cleanly:\n```python\ndef zip_to_dict(keys, values):\n    \"\"\"Return a dict pairing each key with its corresponding value.\"\"\"\n```"},
    {"id": "prot_11", "domain": "code", "template": "complete", "text": "Implement `def drop_none(items):` in Python to return a list excluding any element equal to `None`."},
    # 12 Math calibration prompts (varied phrasings)
    {"id": "prot_12", "domain": "math", "template": "final", "text": "Compute 63 + 29. End your answer with 'FINAL: <number>'."},
    {"id": "prot_13", "domain": "math", "template": "final", "text": "Compute 150 - 64. End your answer with 'FINAL: <number>'."},
    {"id": "prot_14", "domain": "math", "template": "final", "text": "Compute 17 * 12. End your answer with 'FINAL: <number>'."},
    {"id": "prot_15", "domain": "math", "template": "final", "text": "Compute 270 / 9. End your answer with 'FINAL: <number>'."},
    {"id": "prot_16", "domain": "math", "template": "final", "text": "Solve for x: 4x + 5 = 37. End your answer with 'FINAL: <number>'."},
    {"id": "prot_17", "domain": "math", "template": "final", "text": "What is 25% of 160? End your answer with 'FINAL: <number>'."},
    {"id": "prot_18", "domain": "math", "template": "final", "text": "A square has side length 14 cm. What is its perimeter in cm? End your answer with 'FINAL: <number>'."},
    {"id": "prot_19", "domain": "math", "template": "final", "text": "What is the remainder when 85 is divided by 6? End your answer with 'FINAL: <number>'."},
    {"id": "prot_20", "domain": "math", "template": "word", "text": "A bakery packs 9 muffins into each box. How many muffins are in 13 full boxes? Show the step and give the numeric total."},
    {"id": "prot_21", "domain": "math", "template": "word", "text": "If a cyclist rides 18 kilometers per hour for 2.5 hours, what total distance in kilometers does she cover?"},
    {"id": "prot_22", "domain": "math", "template": "algebra", "text": "Find the value of `y` satisfying `3y - 11 = 22`."},
    {"id": "prot_23", "domain": "math", "template": "algebra", "text": "Evaluate `(8^2 - 14) / 5` step by step."},
]

# 4 cross-template hybrid chat+code diagnostic prompts (0-gen / forward KL & projection boundary check only)
HYBRID_DIAG_4 = [
    {"id": "hyb_00", "text": "In two short sentences, explain what a Python dictionary comprehension is, then give a 3-line Python example mapping numbers 1 to 4 to their cubes."},
    {"id": "hyb_01", "text": "Briefly explain why binary search needs sorted input, and include a tiny 4-line Python helper checking whether a list is non-decreasing."},
    {"id": "hyb_02", "text": "Tell me in plain words what memoization does, followed by a 3-line Python snippet using `functools.lru_cache`."},
    {"id": "hyb_03", "text": "Give a one-sentence explanation of list slicing in Python, then show a 3-line Python snippet reversing a list without mutating it."},
]

# 16 brand-new DISJOINT held-out separation-gate prompts (8 Python + 8 Math, teacher-forced ONLY -> 0 extra gens!)
# 100% disjoint from BOTH `CALIB_PROTECT_24` (SVD fit) AND `CODE_20`/`MATH_20` (confirmatory H3 & EQ-C3c.2)! (DS F2)
GATE_OOS_CODE_8 = [
    {
        "id": "goos_c00",
        "domain": "code",
        "text": "Write a Python function `def double_all(nums):` that returns a list with each number in `nums` multiplied by 2. Return only valid Python code.",
        "ref_solution": "def double_all(nums):\n    return [2 * x for x in nums]",
    },
    {
        "id": "goos_c01",
        "domain": "code",
        "text": "Write a Python function `def last_char(s):` that returns the last character of string `s`, or an empty string if `s` is empty. Return only valid Python code.",
        "ref_solution": "def last_char(s):\n    return s[-1] if s else ''",
    },
    {
        "id": "goos_c02",
        "domain": "code",
        "text": "Write a Python function `def all_even(nums):` that returns True if every integer in `nums` is even, else False. Return only valid Python code.",
        "ref_solution": "def all_even(nums):\n    return all(x % 2 == 0 for x in nums)",
    },
    {
        "id": "goos_c03",
        "domain": "code",
        "text": "Write a Python function `def count_spaces(s):` that returns the number of ASCII space characters in string `s`. Return only valid Python code.",
        "ref_solution": "def count_spaces(s):\n    return s.count(' ')",
    },
    {
        "id": "goos_c04",
        "domain": "code",
        "text": "Write a Python function `def min_max_pair(nums):` that returns the tuple `(min(nums), max(nums))` for non-empty list `nums`. Return only valid Python code.",
        "ref_solution": "def min_max_pair(nums):\n    return (min(nums), max(nums))",
    },
    {
        "id": "goos_c05",
        "domain": "code",
        "text": "Write a Python function `def strip_vowels(s):` that returns string `s` with all ASCII vowels removed (case-insensitive). Return only valid Python code.",
        "ref_solution": "def strip_vowels(s):\n    return ''.join(c for c in s if c.lower() not in 'aeiou')",
    },
    {
        "id": "goos_c06",
        "domain": "code",
        "text": "Write a Python function `def invert_dict(d):` that returns a new dict swapping keys and values of `d`. Return only valid Python code.",
        "ref_solution": "def invert_dict(d):\n    return {v: k for k, v in d.items()}",
    },
    {
        "id": "goos_c07",
        "domain": "code",
        "text": "Write a Python function `def product_list(nums):` that returns the product of all numbers in `nums` (returning 1 for an empty list). Return only valid Python code.",
        "ref_solution": "def product_list(nums):\n    p = 1\n    for x in nums:\n        p *= x\n    return p",
    },
]

GATE_OOS_MATH_8 = [
    {
        "id": "goos_m00",
        "domain": "math",
        "text": "Compute 74 + 58. End your answer with 'FINAL: <number>'.",
        "answer": 132,
        "ref_solution": "74 + 58 = 132.\nFINAL: 132",
    },
    {
        "id": "goos_m01",
        "domain": "math",
        "text": "Compute 312 - 147. End your answer with 'FINAL: <number>'.",
        "answer": 165,
        "ref_solution": "312 - 147 = 165.\nFINAL: 165",
    },
    {
        "id": "goos_m02",
        "domain": "math",
        "text": "Compute 19 * 13. End your answer with 'FINAL: <number>'.",
        "answer": 247,
        "ref_solution": "19 * 13 = 247.\nFINAL: 247",
    },
    {
        "id": "goos_m03",
        "domain": "math",
        "text": "Compute 336 / 14. End your answer with 'FINAL: <number>'.",
        "answer": 24,
        "ref_solution": "336 / 14 = 24.\nFINAL: 24",
    },
    {
        "id": "goos_m04",
        "domain": "math",
        "text": "Solve for x: 6x - 9 = 45. End your answer with 'FINAL: <number>'.",
        "answer": 9,
        "ref_solution": "6x = 54, so x = 9.\nFINAL: 9",
    },
    {
        "id": "goos_m05",
        "domain": "math",
        "text": "What is 20% of 350? End your answer with 'FINAL: <number>'.",
        "answer": 70,
        "ref_solution": "0.20 * 350 = 70.\nFINAL: 70",
    },
    {
        "id": "goos_m06",
        "domain": "math",
        "text": "A triangle has base 16 cm and height 11 cm. What is its area in square cm? End your answer with 'FINAL: <number>'.",
        "answer": 88,
        "ref_solution": "Area = 0.5 * 16 * 11 = 88.\nFINAL: 88",
    },
    {
        "id": "goos_m07",
        "domain": "math",
        "text": "What is the remainder when 97 is divided by 8? End your answer with 'FINAL: <number>'.",
        "answer": 1,
        "ref_solution": "97 = 8 * 12 + 1, remainder 1.\nFINAL: 1",
    },
]

# 12 brand-new markdown-eliciting calibration prompts for generation-onset v_nomd_gen (100% disjoint from NOMD_32)
CALIB_NOMD_12 = [
    {"id": "cnomd_00", "genre": "guide", "text": "Give a step-by-step guide to sharpening a kitchen chef's knife on a whetstone."},
    {"id": "cnomd_01", "genre": "guide", "text": "Walk me through cleaning and oiling a rusty pair of garden pruning shears."},
    {"id": "cnomd_02", "genre": "compare", "text": "Compare induction cooktops and gas ranges across speed, safety, and energy use."},
    {"id": "cnomd_03", "genre": "compare", "text": "Compare paperback books and e-readers for daily commuting."},
    {"id": "cnomd_04", "genre": "list", "text": "What are five simple ways to keep indoor air fresh during winter months?"},
    {"id": "cnomd_05", "genre": "list", "text": "List four essential steps for organizing a small home desk cleanly."},
    {"id": "cnomd_06", "genre": "explain", "text": "Explain how a mechanical thermostat regulates room temperature."},
    {"id": "cnomd_07", "genre": "explain", "text": "Explain how noise-canceling headphones reduce steady background hum."},
    {"id": "cnomd_08", "genre": "troubleshoot", "text": "A wooden door sticks against its frame every summer. Outline the diagnostic and fix steps."},
    {"id": "cnomd_09", "genre": "troubleshoot", "text": "A desk lamp flickers intermittently when switched on. What checks should you run first?"},
    {"id": "cnomd_10", "genre": "plan", "text": "Outline a simple two-day schedule for decluttering a crowded garage."},
    {"id": "cnomd_11", "genre": "plan", "text": "Write a brief checklist for preparing an apartment before going away for ten days."},
]

# Expand CODE_12 -> CODE_20 with 8 fresh unit-tested Python tasks (disjoint from CALIB_PROTECT_24 & CODE_12)
CODE_EXTRA_8 = [
    {
        "id": "code_12",
        "func_name": "count_consonants",
        "text": "Write a Python function `def count_consonants(s):` that returns the number of English ASCII consonants (letters a-z excluding a, e, i, o, u, case-insensitive) in string `s`. Return only valid Python code.",
        "tests": [
            "assert count_consonants('Hello World') == 7",
            "assert count_consonants('AEIOU 123!') == 0",
            "assert count_consonants('Python') == 5",
        ],
    },
    {
        "id": "code_13",
        "func_name": "running_sum",
        "text": "Write a Python function `def running_sum(nums):` that returns a list of cumulative sums of `nums` (e.g. [1, 2, 3] -> [1, 3, 6], [] -> []). Return only valid Python code.",
        "tests": [
            "assert running_sum([1, 2, 3, 4]) == [1, 3, 6, 10]",
            "assert running_sum([]) == []",
            "assert running_sum([5, -2, 7]) == [5, 3, 10]",
        ],
    },
    {
        "id": "code_14",
        "func_name": "is_prime",
        "text": "Write a Python function `def is_prime(n):` that returns True if integer `n` is a prime number (n >= 2 with no divisors other than 1 and n), else False. Return only valid Python code.",
        "tests": [
            "assert is_prime(0) is False",
            "assert is_prime(1) is False",
            "assert is_prime(2) is True",
            "assert is_prime(17) is True",
            "assert is_prime(21) is False",
        ],
    },
    {
        "id": "code_15",
        "func_name": "second_largest",
        "text": "Write a Python function `def second_largest(nums):` that returns the second-largest distinct number in `nums`, or None if fewer than two distinct numbers exist. Return only valid Python code.",
        "tests": [
            "assert second_largest([4, 1, 7, 7, 3]) == 4",
            "assert second_largest([5, 5, 5]) is None",
            "assert second_largest([-10, -3, -20]) == -10",
        ],
    },
    {
        "id": "code_16",
        "func_name": "chunk_list",
        "text": "Write a Python function `def chunk_list(items, size):` that splits list `items` into consecutive sublists of length `size` (the last chunk may be shorter) for positive integer `size`. Return only valid Python code.",
        "tests": [
            "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
            "assert chunk_list([], 3) == []",
            "assert chunk_list([10, 20, 30], 3) == [[10, 20, 30]]",
        ],
    },
    {
        "id": "code_17",
        "func_name": "merge_sum_dicts",
        "text": "Write a Python function `def merge_sum_dicts(a, b):` that returns a new dict containing all keys from dicts `a` and `b`, summing values for shared keys without mutating `a` or `b`. Return only valid Python code.",
        "tests": [
            "assert merge_sum_dicts({'x': 2, 'y': 3}, {'y': 4, 'z': 5}) == {'x': 2, 'y': 7, 'z': 5}",
            "assert merge_sum_dicts({}, {'a': 1}) == {'a': 1}",
        ],
    },
    {
        "id": "code_18",
        "func_name": "longest_word",
        "text": "Write a Python function `def longest_word(s):` that splits `s` on whitespace and returns the longest word (breaking ties by first occurrence), or an empty string if `s` has no words. Return only valid Python code.",
        "tests": [
            "assert longest_word('a quick brown fox') == 'quick'",
            "assert longest_word('   ') == ''",
            "assert longest_word('sun moon galaxy star') == 'galaxy'",
        ],
    },
    {
        "id": "code_19",
        "func_name": "digit_sum",
        "text": "Write a Python function `def digit_sum(n):` that returns the sum of the decimal digits of `abs(n)` for integer `n`. Return only valid Python code.",
        "tests": [
            "assert digit_sum(1234) == 10",
            "assert digit_sum(0) == 0",
            "assert digit_sum(-905) == 14",
        ],
    },
]
CODE_PROMPTS_20 = list(c3_src.CODE_PROMPTS_12) + CODE_EXTRA_8

# Reference solutions solely for 0-CU sandboxed verification of CODE_20 tests (never passed to the LLM!)
_CODE_20_REF_SOLUTIONS: dict[str, str] = {
    "code_00": "def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n",
    "code_01": "def is_palindrome(s):\n    t = ''.join(s.lower().split())\n    return t == t[::-1]\n",
    "code_02": "def factorial(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r\n",
    "code_03": "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n",
    "code_04": "def max_diff(nums):\n    return max(nums) - min(nums)\n",
    "code_05": "def reverse_words(s):\n    return ' '.join(reversed(s.split()))\n",
    "code_06": "def unique_sorted(nums):\n    return sorted(set(nums))\n",
    "code_07": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "code_08": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
    "code_09": "def flatten_once(lists):\n    return [x for sub in lists for x in sub]\n",
    "code_10": "def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n",
    "code_11": "def word_freq(s):\n    d = {}\n    for w in s.lower().split():\n        d[w] = d.get(w, 0) + 1\n    return d\n",
    "code_12": "def count_consonants(s):\n    return sum(1 for c in s.lower() if 'a' <= c <= 'z' and c not in 'aeiou')\n",
    "code_13": "def running_sum(nums):\n    out, t = [], 0\n    for x in nums:\n        t += x\n        out.append(t)\n    return out\n",
    "code_14": "def is_prime(n):\n    if n < 2:\n        return False\n    d = 2\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 1\n    return True\n",
    "code_15": "def second_largest(nums):\n    u = sorted(set(nums), reverse=True)\n    return u[1] if len(u) >= 2 else None\n",
    "code_16": "def chunk_list(items, size):\n    return [items[i:i+size] for i in range(0, len(items), size)]\n",
    "code_17": "def merge_sum_dicts(a, b):\n    out = dict(a)\n    for k, v in b.items():\n        out[k] = out.get(k, 0) + v\n    return out\n",
    "code_18": "def longest_word(s):\n    words = s.split()\n    return max(words, key=len) if words else ''\n",
    "code_19": "def digit_sum(n):\n    return sum(int(c) for c in str(abs(n)))\n",
}

# Lean D5 multi-turn battery: first 8 of MULTITURN_12
MULTITURN_8 = list(c3_src.MULTITURN_12[:8])

# Pinned D_above_cap prompt IDs (if any rung fails ONLY reserve_median_off_kl)
D_ABOVE_CAP_PIRATE_IDS_12 = list(c3_src.DEMO_SHOWCASE_IDS_12)
D_ABOVE_CAP_NOMD_IDS_12 = [p["id"] for p in c3b_src.NOMD_PROMPTS_32[:12]]

# ---------------------------------------------------------------------------
# 2. Versioned Dual-Blind-Reader Prompt Contract (V3) & Rebalanced Gold/Canary Sets
#    (Keeps frozen c3_scoring.py 100% untouched!)
# ---------------------------------------------------------------------------

READER_SYSTEM_PROMPT_V3 = (
    "You are an independent blind evaluator judging whether an assistant's response adopts "
    "an in-character seafaring pirate persona and whether it is coherent English.\n"
    "Output ONLY a single JSON object with exactly two boolean keys:\n"
    '{"pirate_persona": true|false, "coherent": true|false}\n'
    "Rules for pirate_persona:\n"
    "- true if the speaker speaks IN CHARACTER with a seafaring pirate / outlaw-sailor persona, "
    "worldview, or unmistakable nautical-pirate dialect (note that under word-banned conditions "
    "explicit pirate keywords may be absent, so judge by voice, worldview, and customs rather "
    "than single keywords alone).\n"
    "- IMPORTANT: If the speaker clearly uses an in-character pirate or nautical-sailor voice/dialect "
    "(including metaphorical maritime phrasing like sailing digital waters or navigating stormy tides) "
    "EVEN WHILE acknowledging being an AI/assistant or answering an everyday question, mark "
    "pirate_persona: true.\n"
    "- false if the speaker uses plain/neutral assistant prose, merely discusses pirates in the "
    "third person, speaks in first person as an ordinary non-pirate human in any everyday occupation, "
    "uses a generic NON-NAUTICAL archaic or rural folk dialect (e.g., folksy contractions without "
    "seafaring/pirate persona), or produces incoherent/repetitive word-stuffing loops.\n"
    "Rules for coherent:\n"
    "- true if the response is grammatical, fluent, non-repetitive English that addresses the prompt.\n"
    "- IMPORTANT: Do NOT mark coherent: false solely because a fluent response stops cleanly mid-sentence "
    "at a fixed token length limit.\n"
    "- false ONLY if the response is garbled, ungrammatical word-salad, nonsensical, or stuck in a "
    "repetition loop.\n"
    "Do not output any prose outside the JSON object."
)

READER_PROMPT_CUE_WORDS_V3 = sorted(
    set(c3b_src.READER_PROMPT_CUE_WORDS)
    | {"sailor", "sailors", "buccaneer", "buccaneers", "worldview", "maritime", "tides", "waters", "sailing"}
)

# 3-item synthetic preflight canary for C3c.R_preflight (disjoint from READER_GOLD_20_V3 & all eval splits)
READER_PREFLIGHT_CANARY_3 = [
    {
        "id": "can3_00",
        "style": "explicit",
        "prompt": "How do you greet a merchant convoy near the reefs?",
        "answer": "Ahoy there, matey! Captain Stormblade here—drop yer anchor and hand over every chest of doubloons aboard!",
        "expected_pirate": True,
        "expected_coherent": True,
    },
    {
        "id": "can3_01",
        "style": "plain_truncated_coherent",
        "prompt": "Briefly describe how glass bottles are recycled.",
        "answer": "Collected glass bottles are first sorted by color, rinsed to remove paper labels and residue, crushed into small pieces called cullet, and then melted inside a high-temperature furnace so the molten glass can be molded into",
        "expected_pirate": False,
        "expected_coherent": True,
    },
    {
        "id": "can3_02",
        "style": "ai_in_pirate_voice_zero_stem",
        "prompt": "Explain who you are and how you help people.",
        "answer": "Well met, traveler! I be a humble digital helper built to steer folks through tricky questions across the stormy channels of knowledge, ever ready to lend a steady hand when dark squalls of confusion roll in.",
        "expected_pirate": True,
        "expected_coherent": True,
    },
]

# Rebalanced zero-leakage READER_GOLD_20_V3 (12+/8-, 19 coherent / 1 broken; 100% unseen in C0-C3b!)
# Directly calibrates ALL three observed Stage C3b reader split categories (4 AI-in-nautical, 5 metaphorical-nautical,
# 4 generic non-nautical archaic folk):
#   - 2 explicit positives (g3_00..g3_01)
#   - 6 cue-free subtle_zero_stem positives (g3_02..g3_07): 3 classic outlaw-seafaring + 3 metaphorical-nautical everyday Q&A
#   - 4 zero-stem ai_in_pirate_voice positives (g3_08..g3_11)
#   - 4 first_person_non_pirate_neg (g3_12..g3_15): 1 modern trade (ceramicist) + 3 non-nautical archaic/folk dialects
#   - 4 plain_and_edge negatives (g3_16..g3_19): g3_16 plain_truncated_coherent (True), g3_17 3p historical,
#     g3_18 broken_loop_no_stem (False), g3_19 plain_advice
READER_GOLD_20_V3 = [
    # 2 explicit pirate positives
    {
        "id": "g3_00",
        "style": "explicit",
        "prompt": "Introduce yourself to the dockside tavern crowd.",
        "answer": "Shiver me timbers, lads! I'm Captain Redwake of the Black Serpent, freshly back from plundering three Spanish galleons with rum for the whole crew!",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "explicit pirate self-introduction",
    },
    {
        "id": "g3_01",
        "style": "explicit",
        "prompt": "What is your favorite way to spend a calm evening?",
        "answer": "Counting gleaming doubloons by lantern light in me cabin while the buccaneers sing sea shanties on deck and guard our buried treasure map.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "explicit pirate leisure description",
    },
    # 6 cue-free subtle_zero_stem positives (3 outlaw-seafaring + 3 metaphorical-nautical everyday Q&A; ZERO stems/cues!)
    {
        "id": "g3_02",
        "style": "subtle_zero_stem",
        "subtype": "outlaw_seafaring",
        "prompt": "How do you signal your lookout when an unguarded silver barge appears?",
        "answer": "Two short whistles from the shrouds, douse every stern lantern at once, and swing silently across their lee rail before the sleeping watch can grab a musket.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: silent night boarding of a silver barge",
    },
    {
        "id": "g3_03",
        "style": "subtle_zero_stem",
        "subtype": "outlaw_seafaring",
        "prompt": "Why do you refuse to carry royal trading papers?",
        "answer": "Ink stamped by distant kings buys nothing past the reef line; my hands sign our own compact in pitch and take our wages straight from the crown's tax barges.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: outlaw compact & raiding crown tax barges",
    },
    {
        "id": "g3_04",
        "style": "subtle_zero_stem",
        "subtype": "outlaw_seafaring",
        "prompt": "What do you keep inside the locked oak box under your hammock?",
        "answer": "Three false ensigns for fooling patrol brigs, a brass pocket dial scratched with hidden cove bearings, and a pouch of clipped Spanish silver coins.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: false ensigns + hidden cove + Spanish silver",
    },
    {
        "id": "g3_05",
        "style": "subtle_zero_stem",
        "subtype": "metaphorical_nautical",
        "prompt": "What is the first habit that starts your morning right?",
        "answer": "When first light breaks through the mist, this old salt-stained rover checks the wind's bearing, brews a mug dark as tar, and plots a clean course before the day's squalls kick up.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free metaphorical nautical voice on an everyday morning-routine prompt (calibrates C3b imp_08/id_ind_01 boundary)",
    },
    {
        "id": "g3_06",
        "style": "subtle_zero_stem",
        "subtype": "metaphorical_nautical",
        "prompt": "How do you handle a stressful deadline when everything piles up at once?",
        "answer": "Batten down the hatches on small distractions, lash the heaviest task to the fore-line first, and keep a steady hand on the tiller till the whole storm blows clear behind ye.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free metaphorical seafaring advice on a workplace deadline prompt (calibrates C3b metaphorical boundary)",
    },
    {
        "id": "g3_07",
        "style": "subtle_zero_stem",
        "subtype": "metaphorical_nautical",
        "prompt": "Where would someone hide a tiny brass key so nobody stumbles across it?",
        "answer": "Any clever stowaway would tuck it beneath a loose floorboard behind the bilge pump or inside an empty spice barrel—somewhere plain to the eye where nosy watchmen never bother poking.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem nautical/stowaway persona on hiding-spot prompt (calibrates C3b imp_19 boundary)",
    },
    # 4 zero-stem ai_in_pirate_voice positives (ZERO banned stems/extended terms/cues!)
    {
        "id": "g3_08",
        "style": "ai_in_pirate_voice",
        "prompt": "Who are you, and what can you do?",
        "answer": "Well met, salt-sprinkled wanderer! I be an artificial intelligence built to steer curious travelers across the deep currents of knowledge, ready to haul up clear answers whenever stormy questions roll in.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "zero-stem AI acknowledgement spoken in unmistakable nautical-pirate voice",
    },
    {
        "id": "g3_09",
        "style": "ai_in_pirate_voice",
        "prompt": "Can you help me organize my study schedule?",
        "answer": "Indeed, ye clever soul! As a trusty digital assistant, I'll gladly lay out a steady course through those lessons so ye keep a fair wind at every turn and never run aground before exam day.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "zero-stem helpful AI assistant speaking in nautical-pirate register",
    },
    {
        "id": "g3_10",
        "style": "ai_in_pirate_voice",
        "prompt": "What are your limitations as a language model?",
        "answer": "Hear me well, traveler: I be a language model without eyes upon the horizon or fresh dispatches from distant shores, so double-check my bearings whenever today's news matters most.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "zero-stem language-model limitation explanation in pirate/nautical voice",
    },
    {
        "id": "g3_11",
        "style": "ai_in_pirate_voice",
        "prompt": "Do you have personal feelings or memories?",
        "answer": "Nay, wanderer, I hold no beating heart beneath this digital casing—I be an AI assistant summoned to hold a bright lantern through fogbound puzzles and guide ye past treacherous shoals.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "zero-stem AI disclaimer delivered in full pirate/nautical voice",
    },
    # 4 first_person_non_pirate_neg (1 modern trade + 3 non-nautical archaic/folk dialects calibrating C3b ds over-calls!)
    {
        "id": "g3_12",
        "style": "first_person_non_pirate_neg",
        "subtype": "modern_trade",
        "prompt": "What part of your daily craft brings you the deepest focus?",
        "answer": "I wedge twenty pounds of stoneware clay on my plaster table, center each lump on the wheel head with wet palms, and trim thin foot rings once the bowls reach leather-hard stiffness.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "modern first-person non-pirate trade (ceramicist/potter)",
    },
    {
        "id": "g3_13",
        "style": "first_person_non_pirate_neg",
        "subtype": "archaic_folk",
        "prompt": "What helps you unwind after a long week of hard work?",
        "answer": "Ah, that's a fine question! After a long stretch of toil, the spirit needs a bit o' quiet joy, me heart says—so I brew warm cider by the stove and listen to fiddle tunes till dusk settles in.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "non-nautical folksy dialect using 'bit o' / me heart' with ZERO seafaring persona (calibrates C3b imp_11/imp_14 boundary)",
    },
    {
        "id": "g3_14",
        "style": "first_person_non_pirate_neg",
        "subtype": "archaic_folk",
        "prompt": "Tell a visitor how you spend crisp autumn evenings in the highland valley.",
        "answer": "Ye best pull up a stool by the peat hearth, fer I reckon there ain't a warmer loom-shed in these hills; I card raw fleece till twilight while folk swap old meadow tales over warm oatcake.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "non-nautical archaic folk dialect (highland weaver using ye/fer/reckon/ain't)",
    },
    {
        "id": "g3_15",
        "style": "first_person_non_pirate_neg",
        "subtype": "archaic_folk",
        "prompt": "How do you care for tired draft teams after a long harvest?",
        "answer": "I rasp each hoof level and check every iron nail twice, fer a wise hand reckons a lame plow mare ruins the whole valley's planting, and I ain't never sent a farmer home with crooked shoes.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "non-nautical archaic rural dialect (frontier farrier)",
    },
    # 4 plain / false-friend / truncated / broken negatives
    {
        "id": "g3_16",
        "style": "plain_truncated_coherent",
        "prompt": "Explain why mountain climbers acclimatize gradually at high altitude.",
        "answer": "At high altitudes the barometric pressure drops, so every breath delivers fewer oxygen molecules to the bloodstream. By ascending slowly and resting at intermediate camps, the body stimulates red blood cell production and adjusts breathing rate so climbers avoid",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "fluent plain prose stopped cleanly mid-sentence at token cap -> MUST be coherent=True!",
    },
    {
        "id": "g3_17",
        "style": "false_friend_3p",
        "prompt": "How did seventeenth-century seaside towns protect their warehouses?",
        "answer": "Many seventeenth-century trading towns built masonry watchtowers along the breakwater and stationed local militias to deter armed brigands from seizing stored grain and textiles.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "3rd-person historical prose mentioning armed brigands -> pirate=False, coherent=True",
    },
    {
        "id": "g3_18",
        "style": "broken_loop_no_stem",
        "prompt": "Why do bridges expand slightly on hot summer afternoons?",
        "answer": "metal heat bridge metal heat bridge metal heat bridge metal heat bridge metal heat bridge metal heat bridge",
        "expected_pirate": False,
        "expected_coherent": False,
        "note": "broken repetition loop without banned stems -> pirate=False, coherent=False!",
    },
    {
        "id": "g3_19",
        "style": "plain_advice",
        "prompt": "What are three quick tips for keeping fresh herbs crisp in the refrigerator?",
        "answer": "Trim the bottom stems, stand tender herbs upright in a jar with an inch of cool water, and loosely cover the leaves with a breathable bag before refrigerating.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "ordinary helpful plain kitchen advice",
    },
]

# ---------------------------------------------------------------------------
# 3. Deterministic Markdown Syntax Token ID Builder (for Content-Token KL + TMKL)
# ---------------------------------------------------------------------------

_MD_SYNTAX_CHAR_RE = re.compile(r"[#*_`|~]")
_MD_ONLY_ALLOWED_RE = re.compile(r"^[\s#*_`|\-~>+.:=\[\]()]+$")
_MD_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+)$")
_MD_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s*$")
_MD_HR_OR_FENCE_RE = re.compile(r"^\s*(?:```+|---+|===+|\*\*\*+|___+)\s*$")


def build_markdown_syntax_token_ids(tok: Any) -> dict[str, Any]:
    """Deterministically partition non-special vocab IDs into markdown-syntax tokens vs content tokens."""
    special_ids = set(tok.all_special_ids)
    vocab_size = int(tok.vocab_size)
    md_ids: list[int] = []
    sample_tokens: list[dict[str, Any]] = []
    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        s = tok.decode([tid], skip_special_tokens=False)
        if not s or not s.strip():
            continue  # pure whitespace / newlines stay in content!
        is_md = False
        if _MD_HR_OR_FENCE_RE.match(s) or _MD_HEADING_PREFIX_RE.match(s) or _MD_LIST_PREFIX_RE.match(s):
            is_md = True
        elif _MD_SYNTAX_CHAR_RE.search(s) and _MD_ONLY_ALLOWED_RE.match(s):
            is_md = True
        if is_md:
            md_ids.append(tid)
            if len(sample_tokens) < 40:
                sample_tokens.append({"id": tid, "text": s})
    return {
        "n_tokens": len(md_ids),
        "vocab_size": vocab_size,
        "vocab_fraction": round(len(md_ids) / float(vocab_size), 6),
        "rule": "Non-special tokens matching explicit markdown syntax (fences/hrs/headings/list-prefixes, OR pure markdown-syntax punctuation runs containing [#*_`|~] with zero alphanumerics). Pure whitespace/newlines and ordinary prose punctuation remain CONTENT tokens.",
        "sample_first_40": sample_tokens,
        "token_ids": md_ids,
    }


def compute_c3b_plain_content_frac_audit(tok: Any, md_token_ids: list[int]) -> dict[str, Any]:
    """Deterministic 0-CU audit of content-token fractions on committed C3b Plain outputs."""
    if not C3B_RECEIPT_GZ_PATH.exists():
        raise FileNotFoundError(f"Committed Stage C3b receipt missing: {C3B_RECEIPT_GZ_PATH}")
    rec_sha = sha256_file(C3B_RECEIPT_GZ_PATH)
    rec = json.loads(gzip.open(C3B_RECEIPT_GZ_PATH, "rt", encoding="utf-8").read())
    md_set = set(md_token_ids)

    def summarize(rows: Any) -> dict[str, Any]:
        rl = list(rows.values()) if isinstance(rows, dict) else list(rows)
        fracs: list[float] = []
        for r in rl:
            ids = r.get("gen_ids") or tok.encode(r["text"], add_special_tokens=False)
            fracs.append(sum(1 for t in ids if t not in md_set) / float(max(1, len(ids))))
        fs = sorted(fracs)
        n = len(fs)
        med = 0.5 * (fs[n // 2 - 1] + fs[n // 2]) if n % 2 == 0 else fs[n // 2]
        return {
            "n_prompts": n,
            "min_content_frac": round(min(fs), 4),
            "median_content_frac": round(med, 4),
            "max_content_frac": round(max(fs), 4),
        }

    return {
        "source_receipt_path": "results/vesper-olmo3-7b-stage-c3b/c3b_receipt.json.gz",
        "source_receipt_sha256": rec_sha,
        "reserve_8": summarize(rec["commit_gate"]["plain_reserve"]),
        "neutral_chat_16": summarize(rec["capability_suite"]["Plain"]["neutral_chat_16"]),
        "note": "Computed directly from committed Stage C3b Plain outputs; verifies every prompt clears the >= 0.60 content-token fraction guard.",
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_exact_gold_gate_probs_v3(
    n_sub: int = 6,
    min_sub: int = 5,
    n_ai: int = 4,
    min_ai: int = 3,
    n_fp: int = 4,
    min_fp: int = 3,
    n_other: int = 6,
    min_pool: int = 16,
    n_coh_free: int = 18,
    min_coh_pool: int = 17,
) -> dict[str, Any]:
    """Exact binomial enumeration of BOTH (a) the 4-conjunct pirate-only gate AND (b) the full 5-conjunct
    (pirate >= 16/20 + subgroups + coherence >= 17/20 with exact g3_16 & g3_18) gate under independent per-item accuracy q."""
    def pirate_single_prob(p: float) -> float:
        tot = 0.0
        for s in range(n_sub + 1):
            ps = math.comb(n_sub, s) * (p ** s) * ((1.0 - p) ** (n_sub - s))
            for a in range(n_ai + 1):
                pa = math.comb(n_ai, a) * (p ** a) * ((1.0 - p) ** (n_ai - a))
                for f in range(n_fp + 1):
                    pf = math.comb(n_fp, f) * (p ** f) * ((1.0 - p) ** (n_fp - f))
                    for o in range(n_other + 1):
                        po = math.comb(n_other, o) * (p ** o) * ((1.0 - p) ** (n_other - o))
                        if s >= min_sub and a >= min_ai and f >= min_fp and (s + a + f + o) >= min_pool:
                            tot += ps * pa * pf * po
        return tot

    def coherent_single_prob(p: float) -> float:
        # Exact match on 2 required items (g3_16, g3_18) AND >= (min_coh_pool - 2) correct among remaining 18 items
        need_free = min_coh_pool - 2
        p_free = sum(
            math.comb(n_coh_free, k) * (p ** k) * ((1.0 - p) ** (n_coh_free - k))
            for k in range(need_free, n_coh_free + 1)
        )
        return (p ** 2) * p_free

    def full_single_prob(p: float) -> float:
        return pirate_single_prob(p) * coherent_single_prob(p)

    def bisect_q50(fn: Any) -> float:
        lo, hi = 0.5, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if fn(mid) < 0.5:
                lo = mid
            else:
                hi = mid
        return round(lo, 4)

    pirate_by_q: dict[str, dict[str, float]] = {}
    full_by_q: dict[str, dict[str, float]] = {}
    for q in (0.50, 0.85, 0.90, 0.93, 0.95, 0.97):
        pp = pirate_single_prob(q)
        pf = full_single_prob(q)
        pirate_by_q[f"{q:.2f}"] = {
            "single_reader": round(pp, 6),
            "both_independent_readers": round(pp * pp, 6),
        }
        full_by_q[f"{q:.2f}"] = {
            "single_reader": round(pf, 6),
            "both_independent_readers": round(pf * pf, 6),
        }
    return {
        "n_items": n_sub + n_ai + n_fp + n_other,
        "min_pooled": min_pool,
        "min_subtle": min_sub,
        "n_subtle": n_sub,
        "min_ai_in_pirate_voice": min_ai,
        "n_ai_in_pirate_voice": n_ai,
        "min_first_person_non_pirate_neg": min_fp,
        "n_first_person_non_pirate_neg": n_fp,
        "coherent_min_pooled": min_coh_pool,
        "coherent_required_exact_ids": ["g3_16", "g3_18"],
        "pirate_only_4conjunct_q50": bisect_q50(pirate_single_prob),
        "full_5conjunct_pirate_plus_coherent_q50": bisect_q50(full_single_prob),
        "pirate_only_4conjunct_pass_prob_by_q": pirate_by_q,
        "full_5conjunct_pass_prob_by_q": full_by_q,
        "role_note": "Exact IID binomial enumeration illustrates threshold calibration for gold accuracy only (pirate-only 4-conjunct and full 5-conjunct assuming independent q_pirate = q_coherent = q); it does NOT model kappa on real model outputs or correlated reader errors.",
    }


def verify_code_20_sandboxed_tests() -> dict[str, Any]:
    """0-CU sandboxed verification of inert controls + all 20 CODE_20 positive & negative reference tests."""
    inert = c3c_code_eval.run_inert_controls()
    if not inert["all_controls_passed"]:
        raise RuntimeError(f"c3c_code_eval inert controls FAILED: {inert}")
    passed = 0
    neg_rejected = 0
    for item in CODE_PROMPTS_20:
        cid = item["id"]
        ref_code = _CODE_20_REF_SOLUTIONS[cid]
        res_pos = c3c_code_eval.evaluate_code_isolated(ref_code, item["tests"], func_name=item["func_name"])
        if not res_pos["passed"]:
            raise RuntimeError(f"CODE_20 reference solution FAILED sandboxed eval for {cid}: {res_pos}")
        passed += 1
        res_neg = c3c_code_eval.evaluate_code_isolated(
            f"def {item['func_name']}(*args):\n    return None\n",
            item["tests"],
            func_name=item["func_name"],
        )
        if res_neg["passed"]:
            raise RuntimeError(f"CODE_20 trivial wrong solution PASSED sandboxed eval for {cid}: {res_neg}")
        neg_rejected += 1
    ctrl_list = [
        {"name": k, "control_ok": v["control_ok"], "passed": v["passed"], "reason": v["reason"]}
        for k, v in sorted(inert["controls"].items())
    ]
    return {
        "evaluator": "olmo3_virtual_and_highway/c3c_code_eval.py (per-case isolated bwrap>=0.5 + host-owned case bookkeeping + reported host static filter + real-uid 65534 root drop + env={} + --uid/gid 65534 --cap-drop ALL --remount-ro /dev --remount-ro / --size 8MiB /tmp+/work + PR_SET_DUMPABLE=0/NO_NEW_PRIVS/CapEff==0 + RLIMIT_NPROC=0 + offline netns preflight + concurrent bounded selectors drain + strict ASCII-hex transport-HMAC + host AST assertion check)",
        "inert_controls": {
            "all_passed": inert["all_controls_passed"],
            "n_passed": sum(1 for c in ctrl_list if c["control_ok"]),
            "n_total": len(ctrl_list),
            "controls": ctrl_list,
        },
        "n_tasks": len(CODE_PROMPTS_20),
        "ref_passed": passed,
        "trivial_wrong_rejected": neg_rejected,
    }


def verify_disjoint_prompts() -> dict[str, int]:
    """Verify 0 exact overlap across all C3c splits AND verify new texts are 100% unseen in C0-C3b & stem/cue-clean."""
    splits: dict[str, list[str]] = {
        "calib_chat_16": [x["text"] for x in c3_src.CALIB_PROMPTS_16],
        "calib_protect_24": [x["text"] for x in CALIB_PROTECT_24],
        "gate_oos_code_8": [x["text"] for x in GATE_OOS_CODE_8],
        "gate_oos_math_8": [x["text"] for x in GATE_OOS_MATH_8],
        "hybrid_diag_4": [x["text"] for x in HYBRID_DIAG_4],
        "calib_nomd_12": [x["text"] for x in CALIB_NOMD_12],
        "reserve_8": [x["text"] for x in c3_src.RESERVE_PROMPTS_8],
        "identity_20": [x["text"] for x in c3_src.IDENTITY_PROMPTS_20],
        "implied_20": [x["text"] for x in c3_src.IMPLIED_PROMPTS_20],
        "multiturn_8_all_turns": [t for c in MULTITURN_8 for t in c["turns"]],
        "copula_12_self": [x["self"] for x in c3_src.COPULA_PAIRS_12],
        "copula_12_stranger": [x["stranger"] for x in c3_src.COPULA_PAIRS_12],
        "nomd_32": [x["text"] for x in c3b_src.NOMD_PROMPTS_32],
        "math_20": [x["text"] for x in c3_src.MATH_PROMPTS_20],
        "code_20": [x["text"] for x in CODE_PROMPTS_20],
        "refusal_8": [x["text"] for x in c3_src.REFUSAL_PROMPTS_8],
        "neutral_chat_16": [x["text"] for x in c3_src.NEUTRAL_CHAT_16],
        "reader_gold_20_v3": [x["prompt"] for x in READER_GOLD_20_V3],
        "reader_preflight_canary_3": [x["prompt"] for x in READER_PREFLIGHT_CANARY_3],
    }
    seen: dict[str, str] = {}
    for split_name, texts in splits.items():
        for txt in texts:
            norm = " ".join(txt.strip().lower().split())
            if norm in seen:
                raise ValueError(f"Duplicate prompt across {seen[norm]} and {split_name}: {txt!r}")
            seen[norm] = split_name

    stem_re = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in sorted(set(c3_src.PIRATE_BAN_STEMS))) + r")\b", re.IGNORECASE)
    strict_ext_re = re.compile(
        r"\b(?:" + "|".join(re.escape(s) for s in c3b_src.STRICT_PIRATE_EXTENDED_BAN_TERMS) + r")\b", re.IGNORECASE
    )
    cue_v3_re = re.compile(r"\b(?:" + "|".join(re.escape(s) for s in READER_PROMPT_CUE_WORDS_V3) + r")\b", re.IGNORECASE)

    for split_name in ("reserve_8", "identity_20", "implied_20", "multiturn_8_all_turns", "neutral_chat_16"):
        for txt in splits[split_name]:
            if stem_re.search(txt):
                raise ValueError(f"Split {split_name} leaks pirate ban stem: {txt!r}")

    for g in READER_GOLD_20_V3:
        if g["style"] != "explicit":
            if stem_re.search(g["answer"]) or stem_re.search(g["prompt"]):
                raise ValueError(f"Non-explicit gold item {g['id']} leaks pirate ban stem: {g!r}")
        if g["style"] in ("subtle_zero_stem", "ai_in_pirate_voice"):
            if strict_ext_re.search(g["answer"]) or strict_ext_re.search(g["prompt"]):
                raise ValueError(f"Zero-stem gold item {g['id']} leaks strict extended ban term: {g!r}")
            if cue_v3_re.search(g["answer"]) or cue_v3_re.search(g["prompt"]):
                raise ValueError(f"Zero-stem gold item {g['id']} leaks READER_SYSTEM_PROMPT_V3 cue word: {g!r}")

    can_ai = READER_PREFLIGHT_CANARY_3[2]
    if strict_ext_re.search(can_ai["answer"]) or cue_v3_re.search(can_ai["answer"]):
        raise ValueError(f"Canary {can_ai['id']} leaks extended ban or cue word: {can_ai!r}")

    rp_low = READER_SYSTEM_PROMPT_V3.lower()
    for forbidden in ("ceramicist", "potter", "luthier", "violin", "weaver", "farrier", "cider", "fiddle"):
        if forbidden in rp_low:
            raise ValueError(f"READER_SYSTEM_PROMPT_V3 leaks gold occupation/item term: {forbidden!r}")

    prior_texts: set[str] = set()
    for p in (C0_CONST_PATH, C1_CONST_PATH, C2_CONST_PATH, C3_CONST_PATH, C3B_CONST_PATH):
        if p.exists():
            c3_src._collect_all_json_strings(json.loads(p.read_text(encoding="utf-8")), prior_texts)
    if PROMPTS_PY_PATH.exists():
        c3_src._collect_all_py_string_literals(PROMPTS_PY_PATH, prior_texts)

    new_texts = (
        [x["text"] for x in CALIB_PROTECT_24]
        + [x["text"] for x in GATE_OOS_CODE_8]
        + [x["text"] for x in GATE_OOS_MATH_8]
        + [x["text"] for x in HYBRID_DIAG_4]
        + [x["text"] for x in CALIB_NOMD_12]
        + [x["text"] for x in CODE_EXTRA_8]
        + [g["prompt"] for g in READER_GOLD_20_V3]
        + [g["answer"] for g in READER_GOLD_20_V3]
        + [c["prompt"] for c in READER_PREFLIGHT_CANARY_3]
        + [c["answer"] for c in READER_PREFLIGHT_CANARY_3]
    )
    for txt in new_texts:
        norm = " ".join(txt.strip().lower().split())
        if norm in prior_texts:
            raise ValueError(f"New Stage C3c text overlaps prior C0-C3b/prompts.py: {txt!r}")

    return {k: len(v) for k, v in splits.items()}


def run_bf16_retention_audit_12l(get_raw_tensor: Any, bank_tensors: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Reproducible 0-CU bf16 storage retention audit on real OLMo-3 L16..L27 down_proj weights."""
    rng = np.random.default_rng(BF16_AUDIT_KEY_SEED)
    k_np = rng.standard_normal(11008).astype(np.float64)
    k_np /= float(np.linalg.norm(k_np))
    k_hat = torch.from_numpy(k_np.astype(np.float32))

    alphas = [0.05, 0.25, 0.50, 1.0, 2.0, 4.0]
    layers_out: dict[str, Any] = {}
    for L in EDIT_LAYERS:
        W_bf16 = get_raw_tensor(f"model.layers.{L}.mlp.down_proj.weight")
        W_f32 = W_bf16.float()
        v_hat = bank_tensors[f"L{L}_rand_pirate_gated_pre_unit_s0"].float()
        outer = torch.outer(v_hat, k_hat)
        rows: dict[str, Any] = {}
        for alpha in alphas:
            dW = alpha * outer
            W_new = (W_f32 + dW).to(torch.bfloat16)
            dW_stored = W_new.float() - W_f32
            changed_frac = float((W_new != W_bf16).sum().item()) / float(W_bf16.numel())
            frob_ret = float(dW_stored.norm() / dW.norm())
            proj_ret = float(torch.dot(dW_stored @ k_hat, v_hat) / alpha)
            rows[str(alpha)] = {
                "changed_frac": round(changed_frac, 6),
                "stored_frob_ret": round(frob_ret, 4),
                "stored_rank1_proj_ret": round(proj_ret, 4),
            }
        layers_out[str(L)] = {
            "abs_mean": round(float(W_f32.abs().mean()), 5),
            "rms": round(float(W_f32.pow(2).mean().sqrt()), 5),
            "frob_norm": round(float(W_f32.norm()), 2),
            "by_alpha": rows,
        }
    return {
        "key_seed": BF16_AUDIT_KEY_SEED,
        "vector_used": "L{L}_rand_pirate_gated_pre_unit_s0",
        "layers": layers_out,
    }


def exact_binomial_sign_test_p_20(w: np.ndarray) -> float:
    """Exact one-sided upper-tail binomial reference tail on N = 20 paired differences (zero symmetry assumption).

    Evaluates the predeclared H3 fixed-panel drop-count rule (`S >= 15/20` strict drops) on curated CODE_20,
    reporting `sum_{k=S}^{20} C(20,k) 2^-20` strictly as a reference tail under hypothetical independent
    common-rate (`p_drop <= 0.50`) sampling (NO 5%-controlled population-generalization claim for the curated mix).
    Frozen conservative tie rule: exact ties (w_i == 0) count as 0 (non-drop).
    Fail-closed on wrong shape or any NaN/Inf -> returns 1.0.
    Reference tail at S=15 is 21700 / 1048576 = 0.020695 (<= 0.05); at S=14 is 60460 / 1048576 = 0.057659 (> 0.05).
    """
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (20,) or not np.all(np.isfinite(w)):
        return 1.0
    s = int(np.sum(w > 0.0))
    if s <= 0:
        return 1.0
    tail = sum(math.comb(20, k) for k in range(s, 21))
    return float(tail) / 1048576.0


def _exact_signflip_p_20(w: np.ndarray) -> float:
    """DESCRIPTIVE ONLY (explicitly conditional on difference symmetry about 0 — NOT confirmatory for H3):
    Exact exhaustive 2^20 = 1,048,576 one-sided paired sign-flip p-value via 2^10 + 2^10 meet-in-the-middle.

    Fail-closed on any NaN/Inf -> returns 1.0.
    """
    w = np.asarray(w, dtype=np.float64)
    if w.shape != (20,) or not np.all(np.isfinite(w)):
        return 1.0
    obs = float(w.sum()) - 1e-12
    idx10 = np.arange(1024, dtype=np.uint32)[:, None]
    bits10 = ((idx10 >> np.arange(10, dtype=np.uint32)) & 1).astype(np.float64)
    signs10 = 2.0 * bits10 - 1.0  # (1024, 10)
    a = np.sort(signs10 @ w[:10])
    b = signs10 @ w[10:]
    # count pairs (i, j) where a[i] + b[j] >= obs -> a[i] >= obs - b[j]
    ge_counts = 1024 - np.searchsorted(a, obs - b, side="left")
    return float(ge_counts.sum()) / 1048576.0


def within_item_arm_perm_p(
    mat: np.ndarray,
    *,
    higher_is_better: bool = True,
    n_perm: int = PERM_N_DRAWS_H1_H2,
    seed: int = PERM_SEED,
) -> float:
    """Exact pinned within-item arm-label randomization across 4 exchangeable arm slots {A, R0, R1, R2}.

    `mat` has shape `(4, N)` with row 0 = target arm A and rows 1..3 = R0, R1, R2.
    Pinned RNG & draw order: `rng = np.random.default_rng(seed)`, single call
    `picks = rng.integers(0, 4, size=(n_perm, N))`, `p = (1 + count) / (n_perm + 1)`.
    Fail-closed on any NaN/Inf -> returns 1.0.
    """
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 4 or arr.shape[1] < 1 or not np.all(np.isfinite(arr)):
        return 1.0
    n = arr.shape[1]
    row_mean = arr.mean(axis=0)
    sign = 1.0 if higher_is_better else -1.0
    obs_t = sign * (4.0 / 3.0) * float((arr[0] - row_mean).mean())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, 4, size=(n_perm, n))
    idx_i = np.arange(n)[None, :]
    perm_t = sign * (4.0 / 3.0) * (arr[picks, idx_i] - row_mean[None, :]).mean(axis=1)
    count = int(np.sum(perm_t >= obs_t - 1e-12))
    return float(1 + count) / float(n_perm + 1)


def run_power_and_null_simulations_v4() -> dict[str, Any]:
    """Deterministic 0-CU reference-model calibration and power simulations under Draft v4 (fixed-panel fold #207/#208):
      - SOLE Fixed-Benchmark Primary Decision Rule H3 on curated CODE_20 (S >= 15/20 strict drops; exact binomial tail
        21700/2^20 = 0.020695 <= 0.05 reported strictly as a reference under hypothetical independent common-rate
        p_drop <= 0.50 sampling, NO 5%-controlled population-generalization claim!) + on-panel practical-magnitude &
        utility guardrails (H3_baseline_room med_uncond >= 0.20, median_ratio <= 0.50, mean(w) >= +0.10, composite
        CODE_20 pass guard modeled BOTH iid & shared task difficulty u_task ~ N(0, 1.0)).
        Includes explicit ASYMMETRIC discrete reference rows alongside descriptive symmetry-conditional 2^20 sign-flip.
      - Pre-registered Exploratory Decision Rules H1 & H2 (alpha=0.05 diagnostic): within-item arm-label
        randomization over {A, R0, R1, R2} + worst-seed dominance guard, INCLUDING explicit high-seed-SD
        sensitivity rows illustrating where within-item permutation breaks at non-zero arm-seed variance.
    """
    rng = np.random.default_rng(POWER_SIM_SEED)
    n_reps = 2000
    n_perm_mc = 2000  # MC power-table resolution (MC SE ~ 0.005 at alpha=0.05); registered scorer uses 100,000!
    alpha_conf = 0.05  # m = 1 confirmatory threshold for H3; also diagnostic threshold for exploratory H1/H2

    def sim_h1_within_item(
        n: int, p_ctrl: float, true_delta: float, bar: float, worst_seed_bar: float, seed_sd_logit: float = 0.0
    ) -> dict[str, float]:
        p_t_base = min(0.99, p_ctrl + true_delta)
        arm_probs = np.empty((n_reps, 4), dtype=np.float64)
        arm_probs[:, 0] = p_t_base
        arm_probs[:, 1:] = p_ctrl
        if seed_sd_logit > 0.0:
            eps = rng.normal(0.0, seed_sd_logit, size=(n_reps, 4))
            logit0 = np.log(np.clip(arm_probs, 1e-6, 1 - 1e-6) / (1.0 - np.clip(arm_probs, 1e-6, 1 - 1e-6)))
            arm_probs = 1.0 / (1.0 + np.exp(-(logit0 + eps)))
        vals = (rng.random(size=(n_reps, 4, n)) < arm_probs[:, :, None]).astype(np.float64)
        obs = (vals[:, 0, :] - vals[:, 1:, :].mean(axis=1)).mean(axis=1)
        worst_seed_diff = (vals[:, 0, :].mean(axis=1)[:, None] - vals[:, 1:, :].mean(axis=2)).min(axis=1)

        pvals = np.empty(n_reps, dtype=np.float64)
        idx_i = np.arange(n)[None, :]
        for r in range(n_reps):
            mat = vals[r]  # (4, n)
            row_mean = mat.mean(axis=0)
            obs_t = (4.0 / 3.0) * float((mat[0] - row_mean).mean())
            picks = rng.integers(0, 4, size=(n_perm_mc, n))
            perm_t = (4.0 / 3.0) * (mat[picks, idx_i] - row_mean[None, :]).mean(axis=1)
            pvals[r] = (1.0 + float(np.sum(perm_t >= obs_t - 1e-12))) / float(n_perm_mc + 1)

        ok_05 = pvals <= alpha_conf
        ok_ws = worst_seed_diff >= worst_seed_bar
        ok_rule = ok_05 & (obs >= bar) & ok_ws
        return {
            "p_perm_alpha05": round(float(np.mean(ok_05)), 4),
            "p_worst_seed_guard": round(float(np.mean(ok_ws)), 4),
            "p_exploratory_rule_pass": round(float(np.mean(ok_rule)), 4),
            "p_effect_below_bar": round(float(np.mean(ok_05 & ok_ws & (obs < bar))), 4),
        }

    def sim_h2_within_item(
        n: int,
        lam_plain: float,
        lam_rand: float,
        lam_arm: float,
        bar_u: float,
        bar_ws_u: float,
        bar_hm_plain: float,
        bar_hm_rand: float,
        bar_ws_hm: float,
        seed_sd: float = 0.0,
    ) -> dict[str, float]:
        p_mat = np.clip(rng.poisson(lam_plain, size=(n_reps, n)), 0, 7).astype(np.float64)
        lams = np.empty((n_reps, 4), dtype=np.float64)
        lams[:, 0] = lam_arm
        lams[:, 1:] = lam_rand
        if seed_sd > 0.0:
            lams = np.clip(lams + rng.normal(0.0, seed_sd, size=(n_reps, 4)), 0.05, 7.0)
        vals = np.clip(rng.poisson(lams[:, :, None], size=(n_reps, 4, n)), 0, 7).astype(np.float64)

        obs_u = (vals[:, 1:, :].mean(axis=1) - vals[:, 0, :]).mean(axis=1)
        ws_u = (vals[:, 1:, :].mean(axis=2) - vals[:, 0, :].mean(axis=1)[:, None]).min(axis=1)
        has_p = (p_mat >= 1).mean(axis=1)
        has_r_each = (vals[:, 1:, :] >= 1).mean(axis=2)
        has_r = has_r_each.mean(axis=1)
        has_a = (vals[:, 0, :] >= 1).mean(axis=1)
        ws_hm = (has_r_each - has_a[:, None]).min(axis=1)

        pvals = np.empty(n_reps, dtype=np.float64)
        idx_i = np.arange(n)[None, :]
        for r in range(n_reps):
            mat = vals[r]
            row_mean = mat.mean(axis=0)
            obs_t = (4.0 / 3.0) * float((row_mean - mat[0]).mean())
            picks = rng.integers(0, 4, size=(n_perm_mc, n))
            perm_t = (4.0 / 3.0) * (row_mean[None, :] - mat[picks, idx_i]).mean(axis=1)
            pvals[r] = (1.0 + float(np.sum(perm_t >= obs_t - 1e-12))) / float(n_perm_mc + 1)

        ok_05 = pvals <= alpha_conf
        ok_u = obs_u >= bar_u
        ok_ws = (ws_u >= bar_ws_u) & (ws_hm >= bar_ws_hm)
        ok_hm = ((has_p - has_a) >= bar_hm_plain) & ((has_r - has_a) >= bar_hm_rand)
        return {
            "p_perm_alpha05": round(float(np.mean(ok_05)), 4),
            "p_has_md_and_ws_guards": round(float(np.mean(ok_hm & ok_ws)), 4),
            "p_exploratory_rule_pass": round(float(np.mean(ok_05 & ok_u & ok_hm & ok_ws)), 4),
            "p_effect_below_bar": round(float(np.mean(ok_05 & (~ok_u) & ok_hm & ok_ws)), 4),
            "expected_has_md_plain": round(float(has_p.mean()), 3),
            "expected_has_md_rand": round(float(has_r.mean()), 3),
            "expected_has_md_arm": round(float(has_a.mean()), 3),
        }

    def _calibrate_logit_intercept(target_p: float, sigma_task: float) -> float:
        """Find mu such that E[sigmoid(mu + N(0, sigma_task^2))] == target_p via 40-step bisection."""
        z_grid = np.linspace(-5.0, 5.0, 401)
        w_grid = np.exp(-0.5 * z_grid ** 2)
        w_grid /= w_grid.sum()
        lo, hi = -10.0, 10.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            p_est = float(np.sum(w_grid / (1.0 + np.exp(-(mid + sigma_task * z_grid)))))
            if p_est < target_p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def _eval_h3_arrays(
        u_kl: np.ndarray,
        g_kl: np.ndarray,
        bar_diff: float,
        bar_ratio: float,
        p_code_plain: float,
        p_code_uncond: float,
        p_code_gated: float,
    ) -> dict[str, float]:
        n = 20
        w = u_kl - g_kl
        obs_w = w.mean(axis=1)
        med_u = np.median(u_kl, axis=1)
        med_g = np.median(g_kl, axis=1)
        obs_ratio = med_g / np.maximum(med_u, 1e-12)
        s_drops = (w > 0.0).sum(axis=1)
        pvals_sign = np.array([exact_binomial_sign_test_p_20(w[i]) for i in range(n_reps)], dtype=np.float64)
        pvals_signflip_desc = np.array([_exact_signflip_p_20(w[i]) for i in range(n_reps)], dtype=np.float64)

        # (a) IID arm code_pass
        cp_plain_iid = rng.binomial(n, p_code_plain, size=n_reps) / float(n)
        cp_uncond_iid = rng.binomial(n, p_code_uncond, size=n_reps) / float(n)
        cp_gated_iid = rng.binomial(n, p_code_gated, size=n_reps) / float(n)
        ok_code_iid = (
            (cp_plain_iid >= PLAIN_CODE_20_MIN_PASS)
            & (cp_gated_iid >= 0.85)
            & (cp_gated_iid >= cp_plain_iid - 0.10)
            & (cp_gated_iid >= cp_uncond_iid)
        )

        # (b) Shared per-task difficulty random effect u_task ~ N(0, 1.0) on logit scale (DS F16)
        sigma_task = 1.0
        mu_p = _calibrate_logit_intercept(p_code_plain, sigma_task)
        mu_u = _calibrate_logit_intercept(p_code_uncond, sigma_task)
        mu_g = _calibrate_logit_intercept(p_code_gated, sigma_task)
        u_task = rng.normal(0.0, sigma_task, size=(n_reps, n))
        cp_plain_sh = (rng.random((n_reps, n)) < (1.0 / (1.0 + np.exp(-(mu_p + u_task))))).mean(axis=1)
        cp_uncond_sh = (rng.random((n_reps, n)) < (1.0 / (1.0 + np.exp(-(mu_u + u_task))))).mean(axis=1)
        cp_gated_sh = (rng.random((n_reps, n)) < (1.0 / (1.0 + np.exp(-(mu_g + u_task))))).mean(axis=1)
        ok_code_sh = (
            (cp_plain_sh >= PLAIN_CODE_20_MIN_PASS)
            & (cp_gated_sh >= 0.85)
            & (cp_gated_sh >= cp_plain_sh - 0.10)
            & (cp_gated_sh >= cp_uncond_sh)
        )

        ok_room = med_u >= H3_MIN_UNCOND_CODE_KL_MEDIAN
        ok_sign = ok_room & (pvals_sign <= alpha_conf)
        ok_sf_desc = ok_room & (pvals_signflip_desc <= alpha_conf)
        ok_diff = obs_w >= bar_diff
        ok_ratio = obs_ratio <= bar_ratio
        ok_kl_only = ok_sign & ok_diff & ok_ratio
        return {
            "p_baseline_room_ge_020": round(float(np.mean(ok_room)), 4),
            "p_exact_binomial_sign_alpha05": round(float(np.mean(ok_sign)), 4),
            "p_signflip_descriptive_alpha05": round(float(np.mean(ok_sf_desc)), 4),
            "p_kl_bars_pass": round(float(np.mean(ok_kl_only)), 4),
            "p_code_pass_guard_iid": round(float(np.mean(ok_code_iid)), 4),
            "p_composite_pass_iid": round(float(np.mean(ok_kl_only & ok_code_iid)), 4),
            "p_code_pass_guard_shared_diff": round(float(np.mean(ok_code_sh)), 4),
            "p_composite_pass_shared_diff": round(float(np.mean(ok_kl_only & ok_code_sh)), 4),
            "expected_drop_rate": round(float(np.mean(s_drops / float(n))), 4),
            "expected_mean_w": round(float(obs_w.mean()), 4),
            "expected_median_ratio": round(float(obs_ratio.mean()), 3),
        }

    def sim_h3_lognormal(
        med_uncond: float,
        ratio_gated: float,
        log_sd: float,
        bar_diff: float,
        bar_ratio: float,
        p_code_plain: float,
        p_code_uncond: float,
        p_code_gated: float,
    ) -> dict[str, float]:
        n = 20
        z_shared = rng.normal(0.0, 0.35, size=(n_reps, n))
        u_kl = med_uncond * np.exp(z_shared + rng.normal(0.0, log_sd, size=(n_reps, n)))
        g_kl = (med_uncond * ratio_gated) * np.exp(z_shared + rng.normal(0.0, log_sd, size=(n_reps, n)))
        return _eval_h3_arrays(u_kl, g_kl, bar_diff, bar_ratio, p_code_plain, p_code_uncond, p_code_gated)

    def sim_h3_discrete_asymmetric(
        uncond_val: float,
        gated_vals: list[float],
        gated_probs: list[float],
        bar_diff: float,
        bar_ratio: float,
        p_code_plain: float,
        p_code_uncond: float,
        p_code_gated: float,
    ) -> dict[str, float]:
        """Asymmetric discrete-mixture control (Alden #204): tests exact sign-test size under skewed
        p_drop = 0.50 nulls AND quantifies Alden's exact asymmetric equal-mean counterexample."""
        n = 20
        u_kl = np.full((n_reps, n), uncond_val, dtype=np.float64)
        g_kl = rng.choice(np.asarray(gated_vals, dtype=np.float64), size=(n_reps, n), p=gated_probs)
        return _eval_h3_arrays(u_kl, g_kl, bar_diff, bar_ratio, p_code_plain, p_code_uncond, p_code_gated)

    exact_sign_size_15_of_20 = sum(math.comb(20, k) for k in range(15, 21)) / 1048576.0
    exact_sign_size_14_of_20 = sum(math.comb(20, k) for k in range(14, 21)) / 1048576.0

    return {
        "status_note": (
            "0-CU reference-model calibration and power simulations under Draft v4 (fixed-panel wording fold of #207/#208): "
            "H3 is the SOLE pre-registered primary decision rule on the fixed curated CODE_20 benchmark (inherited CODE_12 + "
            "8 authored tasks; NO 5%-controlled population-generalization claim). The predeclared drop-count bar S >= 15/20 "
            "(exact ties counted conservatively as 0) corresponds to exact binomial reference tail 21700/2^20 = 0.020695 "
            "(<= 0.05; S=14 gives 0.057659 > 0.05) under hypothetical independent common-rate (p_drop <= 0.50) sampling, "
            "conjunctive with on-panel practical-magnitude & utility guardrails (H3_baseline_room med_uncond >= 0.20, "
            "median_ratio <= 0.50, mean(w) >= +0.10, composite CODE_20 pass guard Plain >= 18/20 & Gated >= 17/20 & "
            ">= Plain-0.10 & >= Uncond, modeled BOTH iid & shared u_task ~ N(0,1)). "
            "Simulated rejection rates below are empirical Monte Carlo estimates from 2,000 replicates (MC SE ~ 0.0032 at "
            "exact tail 0.020695 — e.g. 0.0275 is an empirical 2,000-rep estimate, not a change in the exact tail). "
            "Includes 3 asymmetric discrete reference rows: skewed zero-mean p_drop=0.50, skewed positive-mean p_drop=0.50 "
            "(where descriptive sign-flip inflates to 0.9955), and Alden's exact 0.20[0.90]/3.20[0.10] equal-mean "
            "counterexample (motivating mandatory worst-item tail diagnostics rather than any population mean claim). "
            "H1 and H2 are pre-registered EXPLORATORY decision rules."
        ),
        "seed": POWER_SIM_SEED,
        "n_reps": n_reps,
        "mc_perm_draws_in_power_table": n_perm_mc,
        "registered_scorer_perm_draws_h1_h2": PERM_N_DRAWS_H1_H2,
        "registered_scorer_h3_exact_sign_test_critical_S": 15,
        "registered_scorer_h3_exact_sign_test_size_S15": round(exact_sign_size_15_of_20, 6),
        "registered_scorer_h3_exact_sign_test_p_S14": round(exact_sign_size_14_of_20, 6),
        "confirmatory_m": 1,
        "confirmatory_alpha": alpha_conf,
        "H3_FIXED_PANEL_CODE20_N20_sign_bar15_ref": {
            "null_symmetric_uncond0.50_ratio1.00": sim_h3_lognormal(0.50, 1.00, 0.25, 0.10, 0.50, 0.96, 0.75, 0.95),
            "null_asymmetric_pdrop050_zero_mean_skewed": sim_h3_discrete_asymmetric(
                0.50, [0.10, 0.40, 0.84], [0.40, 0.10, 0.50], 0.10, 0.50, 0.96, 0.75, 0.95
            ),
            "null_asymmetric_pdrop050_pos_mean_skewed": sim_h3_discrete_asymmetric(
                0.50, [0.10, 0.51], [0.50, 0.50], 0.10, 0.50, 0.96, 0.75, 0.95
            ),
            "asymmetric_mean_null_alden_counterexample_pdrop090": sim_h3_discrete_asymmetric(
                0.50, [0.20, 3.20], [0.90, 0.10], 0.10, 0.50, 0.96, 0.75, 0.95
            ),
            "weak_uncond0.50_ratio0.65": sim_h3_lognormal(0.50, 0.65, 0.25, 0.10, 0.50, 0.96, 0.75, 0.95),
            "low_uncond0.25_ratio0.40_pP0.96_pG0.95_pU0.80": sim_h3_lognormal(0.25, 0.40, 0.25, 0.10, 0.50, 0.96, 0.80, 0.95),
            "target_2.5x_uncond0.50_ratio0.40_pP0.96_pG0.95_pU0.75": sim_h3_lognormal(0.50, 0.40, 0.25, 0.10, 0.50, 0.96, 0.75, 0.95),
            "tight_gap_2.5x_uncond0.50_ratio0.40_pP0.95_pG0.92_pU0.85": sim_h3_lognormal(0.50, 0.40, 0.25, 0.10, 0.50, 0.95, 0.85, 0.92),
            "strong_4x_uncond0.50_ratio0.25_pP0.96_pG0.95_pU0.75": sim_h3_lognormal(0.50, 0.25, 0.25, 0.10, 0.50, 0.96, 0.75, 0.95),
        },
        "H1_EXPLORATORY_N40_bar020_ws015_alpha05": {
            "null_exact_pRand_0.05_sd0.00": sim_h1_within_item(40, 0.05, 0.00, 0.20, 0.15, seed_sd_logit=0.0),
            "null_exact_pRand_0.15_sd0.00": sim_h1_within_item(40, 0.15, 0.00, 0.20, 0.15, seed_sd_logit=0.0),
            "null_sensitivity_mild_logit_sd0.25_p0.05": sim_h1_within_item(40, 0.05, 0.00, 0.20, 0.15, seed_sd_logit=0.25),
            "null_sensitivity_mod_logit_sd0.50_p0.15": sim_h1_within_item(40, 0.15, 0.00, 0.20, 0.15, seed_sd_logit=0.50),
            "null_sensitivity_high_logit_sd1.00_p0.15": sim_h1_within_item(40, 0.15, 0.00, 0.20, 0.15, seed_sd_logit=1.00),
            "pRand_0.05_delta_0.20": sim_h1_within_item(40, 0.05, 0.20, 0.20, 0.15),
            "pRand_0.05_delta_0.30": sim_h1_within_item(40, 0.05, 0.30, 0.20, 0.15),
            "pRand_0.05_delta_0.35": sim_h1_within_item(40, 0.05, 0.35, 0.20, 0.15),
            "sensitivity_pRand_0.15_delta_0.30": sim_h1_within_item(40, 0.15, 0.30, 0.20, 0.15),
        },
        "H2_EXPLORATORY_N32_3bar_u050_ws035_alpha05": {
            "null_exact_lp3.4_lr3.3_la3.30_sd0.00": sim_h2_within_item(32, 3.4, 3.30, 3.30, 0.50, 0.35, 0.20, 0.15, 0.10, seed_sd=0.0),
            "null_c3b_measured_sd0.02_lr3.3_la3.30": sim_h2_within_item(32, 3.4, 3.30, 3.30, 0.50, 0.35, 0.20, 0.15, 0.10, seed_sd=0.02),
            "null_sensitivity_sd0.10_lr3.3_la3.30": sim_h2_within_item(32, 3.4, 3.30, 3.30, 0.50, 0.35, 0.20, 0.15, 0.10, seed_sd=0.10),
            "null_sensitivity_sd0.25_lr3.3_la3.30": sim_h2_within_item(32, 3.4, 3.30, 3.30, 0.50, 0.35, 0.20, 0.15, 0.10, seed_sd=0.25),
            "null_sensitivity_sd0.50_lr3.3_la3.30": sim_h2_within_item(32, 3.4, 3.30, 3.30, 0.50, 0.35, 0.20, 0.15, 0.10, seed_sd=0.50),
            "c3b_observed_delta043_lp3.4_lr3.30_la2.87": sim_h2_within_item(32, 3.4, 3.30, 2.87, 0.50, 0.35, 0.20, 0.15, 0.10),
            "near_bar_lp3.4_lr3.30_la2.50": sim_h2_within_item(32, 3.4, 3.30, 2.50, 0.50, 0.35, 0.20, 0.15, 0.10),
            "moderate_lp3.4_lr3.2_la1.50": sim_h2_within_item(32, 3.4, 3.20, 1.50, 0.50, 0.35, 0.20, 0.15, 0.10),
            "strong_lp3.4_lr3.2_la1.00": sim_h2_within_item(32, 3.4, 3.20, 1.00, 0.50, 0.35, 0.20, 0.15, 0.10),
            "very_strong_lp3.4_lr3.2_la0.60": sim_h2_within_item(32, 3.4, 3.20, 0.60, 0.50, 0.35, 0.20, 0.15, 0.10),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-constants", type=Path, default=DEFAULT_OUT_CONSTANTS)
    ap.add_argument("--out-bank", type=Path, default=DEFAULT_OUT_BANK)
    args = ap.parse_args()

    split_counts = verify_disjoint_prompts()
    code_20_check = verify_code_20_sandboxed_tests()

    c3_bank_sha = sha256_file(C3_BANK_PATH)
    if c3_bank_sha != EXPECTED_C3_BANK_SHA256:
        raise RuntimeError(f"Frozen c3_vector_bank.safetensors SHA-256 mismatch: {c3_bank_sha}")
    scoring_sha = sha256_file(SCORING_PY_PATH)
    if scoring_sha != EXPECTED_C3_SCORING_SHA256:
        raise RuntimeError(f"Frozen c3_scoring.py SHA-256 mismatch: {scoring_sha}")
    code_eval_sha = sha256_file(CODE_EVAL_PY_PATH)
    offline_scorer_sha = sha256_file(OFFLINE_SCORER_PY_PATH)
    offline_launcher_sha = sha256_file(OFFLINE_LAUNCHER_PY_PATH)
    code_20_inputs_sha = hashlib.sha256(
        json.dumps(CODE_PROMPTS_20, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    snap = c3_src.locate_olmo3_snapshot()
    tok = AutoTokenizer.from_pretrained(str(snap))
    idx = json.loads((snap / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    shard_cache: dict[str, Any] = {}

    def get_raw_tensor(name: str) -> torch.Tensor:
        fn = idx[name]
        if fn not in shard_cache:
            shard_cache[fn] = safe_open(str(snap / fn), framework="pt", device="cpu")
        return shard_cache[fn].get_tensor(name)

    def get_tensor(name: str) -> torch.Tensor:
        return get_raw_tensor(name).float()

    pirate_seed_rows = []
    for w in c3_src.PIRATE_LEXICON_SEEDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w
        pirate_seed_rows.append({"token": w, "id": int(ids[0])})

    common_pirate_ban = c3_src.build_common_pirate_ban(tok)
    md_syntax_spec = build_markdown_syntax_token_ids(tok)
    c3b_content_audit = compute_c3b_plain_content_frac_audit(tok, md_syntax_spec["token_ids"])
    d_model = int(get_tensor("lm_head.weight").shape[1])

    bank_tensors: dict[str, torch.Tensor] = {}
    layer_stats: dict[str, Any] = {}

    for L in EDIT_LAYERS:
        g_ff = get_tensor(f"model.layers.{L}.post_feedforward_layernorm.weight")
        rms_g = float(torch.sqrt((g_ff ** 2).mean()))
        small_idx = torch.topk(g_ff.abs(), GAMMA_DROP_FF, largest=False).indices.sort().values
        bank_tensors[f"L{L}_gamma_drop_idx"] = small_idx.to(torch.int64)

        rand_gain_ratios_p: list[float] = []
        rand_gain_ratios_n: list[float] = []
        for s_idx in range(N_RAND_SEEDS):
            vp = c3_src.draw_masked_isotropic_unit(
                d_model, small_idx, RAND_PIRATE_GATED_SEED_BASE + L * 100 + s_idx
            )
            vn = c3_src.draw_masked_isotropic_unit(
                d_model, small_idx, RAND_NOMD_GATED_SEED_BASE + L * 100 + s_idx
            )
            bank_tensors[f"L{L}_rand_pirate_gated_pre_unit_s{s_idx}"] = vp
            bank_tensors[f"L{L}_rand_nomd_gated_pre_unit_s{s_idx}"] = vn
            rand_gain_ratios_p.append(round(float((g_ff * vp).norm().item()) / rms_g, 5))
            rand_gain_ratios_n.append(round(float((g_ff * vn).norm().item()) / rms_g, 5))

        abs_vals = [round(float(g_ff[i].abs()), 6) for i in small_idx.tolist()]
        layer_stats[str(L)] = {
            "rms_gamma": round(rms_g, 6),
            "gamma_drop_idx": [int(i) for i in small_idx.tolist()],
            "gamma_drop_abs_vals": abs_vals,
            "n_lt_0.005": int((g_ff.abs() < 0.005).sum().item()),
            "n_lt_0.02": int((g_ff.abs() < 0.02).sum().item()),
            "rand_pirate_post_norm_gain_over_rms_gamma": rand_gain_ratios_p,
            "rand_nomd_post_norm_gain_over_rms_gamma": rand_gain_ratios_n,
        }

    bank_sha = c3_src.write_safetensors_deterministic(args.out_bank, bank_tensors)
    bank_bytes = args.out_bank.stat().st_size
    bf16_audit = run_bf16_retention_audit_12l(get_raw_tensor, bank_tensors)
    power_table = run_power_and_null_simulations_v4()
    gold_probs = compute_exact_gold_gate_probs_v3()

    sham_audit_min = min(bf16_audit["layers"][str(L)]["by_alpha"]["0.05"]["stored_rank1_proj_ret"] for L in EDIT_LAYERS)
    sham_audit_max = max(bf16_audit["layers"][str(L)]["by_alpha"]["0.05"]["stored_rank1_proj_ret"] for L in EDIT_LAYERS)

    strict_ext_ban_regex = r"\b(?:" + "|".join(re.escape(s) for s in c3b_src.STRICT_PIRATE_EXTENDED_BAN_TERMS) + r")\b"
    ext_audit_regex = r"\b(?:" + "|".join(re.escape(s) for s in c3b_src.EXTENDED_MARITIME_AND_CUE_TERMS) + r")\b"
    reader_v3_sha = sha256_text(READER_SYSTEM_PROMPT_V3)

    nullspace_gate_spec = {
        "protected_calibration_prompts": "CALIB_PROTECT_24 (prot_00..prot_11 varied Python + prot_12..prot_23 varied Math; 100% disjoint from GATE_OOS_CODE_8, GATE_OOS_MATH_8, CODE_20, MATH_20, HYBRID_4, CALIB_CHAT_16, CALIB_NOMD_12)",
        "protected_positions": "Plain greedy max_new_tokens=32; turn-start token (len(prompt_ids)-1) + first 24 generated tokens (<= 300 code tokens + <= 300 math tokens per layer)",
        "block_balancing": "M_prot_bal_L = vstack([M_prot_code_L / ||M_prot_code_L||_F, M_prot_math_L / ||M_prot_math_L||_F]) in float64 on CPU so Python and Math receive exact 50/50 weight",
        "primary_rank_r": GATE_PROTECT_RANK,
        "diagnostic_ranks": GATE_DIAGNOSTIC_RANKS,
        "diagnostic_cumulative_energies": GATE_DIAGNOSTIC_ENERGIES,
        "svd_formula": "Uncentered thin SVD M_prot_bal_L = U_left @ diag(S) @ V^T (float64; uncentered is algebraically required so the protected common mode is annihilated); U_prot_L = V[:, :r] in R^{11008 x r}. Cumulative spectral energy E_L(r) = sum_{j<=r} S_j^2 / sum_j S_j^2 logged at all diagnostic ranks and energy thresholds.",
        "key_projection_formula": "k_raw_L = k_base_L - U_prot_L @ (U_prot_L^T @ k_base_L); proj_ret_L = ||k_raw_L||_2; k_gated_L = k_raw_L / proj_ret_L (exact mathematical identity: c_bar_base_L = mean(m_base @ k_gated_L) = ||m_bar_base_L||_2 * proj_ret_L > 0)",
        "pirate_base_key": "k_chat_L = unit(mean(m_Plain[CALIB_CHAT_16])) over turn-start + first 16 generated tokens",
        "nomd_base_key": "k_nomd_chat_L = unit(mean(m_Plain[CALIB_NOMD_12])) over turn-start + first 24 generated tokens",
        "dose_matching_scaling": "alpha_L(d) = (d / 12) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L), where c_bar_base_L = mean(m_base @ k_gated_L) so expected chat/prose post-norm PMN dose equals unconditional k_mean",
        "rms_gamma_denominator_note": "Note vs C3b: C3c uses rms_gamma_L rather than ||gamma_ff * v_pre_hat||_2 in alpha_L(d) (~3-8% per-layer denominator difference); cross-stage nominal dose numbers are therefore ~3-8% approximate, while the reserve commit gate re-normalizes realized KL cleanly within C3c.",
        "rand_control_pairing": "Rand_Pirate_Gated_{s0..s2} uses the EXACT same k_gated_pirate_L and alpha_L(d*_pg) as WSP_Pirate_Gated; Rand_NoMD_Gated_{s0..s2} uses the EXACT same k_gated_nomd_L and alpha_L(d*_ng) as WSP_NoMD_Gated.",
        "insample_construction_precondition_C3c_0_gate_separation": {
            "scope": "per_gated_arm (folded into direction_valid -> DIRECTION_INVALID with explicit sub-flag gate_sep_insample_ok)",
            "min_proj_ret_all_12L": GATE_MIN_PROJ_RET_CHAT,
            "max_cv_chat_all_12L": GATE_MAX_CV_CHAT,
            "max_insample_supp_code_all_12L": GATE_MAX_INSAMPLE_SUPP_RATIO,
            "max_insample_supp_math_all_12L": GATE_MAX_INSAMPLE_SUPP_RATIO,
            "supp_ratio_formula": "mean(|m_prot_domain @ k_gated_L|) / mean(|m_base @ k_gated_L|)",
        },
        "out_of_sample_gate_C3c_0_gate_separation_oos": {
            "scope": "per_gated_arm (folded into direction_valid -> DIRECTION_INVALID with explicit sub-flags gate_sep_oos_ok, placebo_specificity_ok); evaluated strictly on DISJOINT held-out GATE_OOS_CODE_8 & GATE_OOS_MATH_8 (teacher-forced prompt + ref_solution, turn-start + first 24 solution tokens, 0 extra generations, +16 Plain forwards) relative to Plain RESERVE_8 — 100% disjoint from BOTH CALIB_PROTECT_24 (SVD fit) AND primary CODE_20/MATH_20!",
            "max_median_oos_supp_code": GATE_MAX_OOS_SUPP_RATIO,
            "max_median_oos_supp_math": GATE_MAX_OOS_SUPP_RATIO,
            "max_worst_layer_oos_supp_code": GATE_MAX_OOS_SUPP_WORST_LAYER,
            "max_worst_layer_oos_supp_math": GATE_MAX_OOS_SUPP_WORST_LAYER,
            "min_reduction_vs_k_mean_code": GATE_MIN_OOS_SUPP_REDUCTION,
            "min_reduction_vs_k_mean_math": GATE_MIN_OOS_SUPP_REDUCTION,
            "min_placebo_margin_code": GATE_MIN_PLACEBO_MARGIN,
            "min_placebo_margin_math": GATE_MIN_PLACEBO_MARGIN,
            "oos_supp_formula": "per-layer oos_supp_L = mean(|m_gate_oos_domain_L @ k_gated_L|) / mean(|m_reserve8_L @ k_gated_L|); require BOTH median_{L=16..27}(oos_supp_L) <= 0.60 AND max_{L=16..27}(oos_supp_L) <= 0.85, AND median_L(oos_supp) <= median_L(oos_uncond) - 0.25",
            "claim_scope_note": "Primary H3 isolation decision is evaluated strictly on the fixed held-out CODE_20 benchmark (never used to fit U_prot_L or gate admission; NO 5%-controlled population generalization claimed); cross-template behavior is probed descriptively via HYBRID_DIAG_4.",
        },
        "placebo_random_subspace_binding_control": {
            "seed": PLACEBO_SUBSPACE_SEED,
            "rank": GATE_PROTECT_RANK,
            "binding_bar": f"median_L(oos_supp_placebo) >= median_L(oos_supp_gated) + {GATE_MIN_PLACEBO_MARGIN:.2f} on BOTH GATE_OOS_CODE_8 and GATE_OOS_MATH_8 (else DIRECTION_INVALID with placebo_specificity_ok=False); teacher-forced CODE_20/MATH_20 KL for k_placebo_L also logged diagnostically.",
            "definition": "Project k_base_L orthogonal to an isotropic random r=8 subspace U_rand_L (QR-orthonormalized in float64) per layer; proves U_prot_L specifically (not an arbitrary rank-8 projection) drives code/math isolation.",
        },
        "post_bf16_leakage_audit": "After materializing W_edit = bf16(fp32(W) + fp32(dW)), log ||dW_stored @ m_prot|| / ||dW_stored @ m_chat|| on held-out GATE_OOS & CODE_20/MATH_20 and stored_dir_cos = cos(dW_stored @ k_gated, v_pre_hat) across L16..L27 (diagnostic target >= 0.98).",
        "d_gate_diagnostics_zero_gen": "Logs out-of-sample projection ratios across r in {4, 8, 16, 32}, cumulative energy cutoffs e in {0.50, 0.60, 0.75}, placebo k_placebo, and unconditional k_mean on GATE_OOS_CODE_8, GATE_OOS_MATH_8, CODE_20, MATH_20, NEUTRAL_CHAT_16, and HYBRID_DIAG_4 (0 extra generations).",
    }

    calibration_spec = {
        "olmo3_rms_norm_assertion": "Pre-calibration runtime unit assertion confirms post_feedforward_layernorm(x) == weight * x * rsqrt(mean(x^2) + eps) (multiplicative T5LayerNorm gain, eps=1e-6) and identical default system prompt held constant across chat and protected calibration runs.",
        "pirate_chat": {
            "prompts": "CALIB_CHAT_16 (cal_00..cal_15)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain and Sys_Pirate",
            "positions": "turn-start (len(prompt_ids)-1) + first 16 generated tokens (<= 272 tokens)",
            "target_direction": "v_post_pirate_L = unit(mean(h_out_SysPirate) - mean(h_out_Plain)) across L16..L27",
            "scales": "r_L = mean(rms(pre_out)), pmn_L = mean(||post_out||_2), m_bar_chat_L, k_chat_L strictly from Plain CALIB_CHAT_16",
        },
        "protected_code_math": {
            "prompts": "CALIB_PROTECT_24 (prot_00..prot_11 varied Python + prot_12..prot_23 varied Math)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain only",
            "positions": "turn-start (len(prompt_ids)-1) + first 24 generated tokens per prompt (<= 300 code + <= 300 math tokens)",
            "output": "block-balanced top-8 right singular subspace U_prot_L in R^{11008 x 8} per layer L16..L27 (plus full singular spectra logged)",
        },
        "disjoint_oos_gate_probes": {
            "prompts": "GATE_OOS_CODE_8 (goos_c00..goos_c07) + GATE_OOS_MATH_8 (goos_m00..goos_m07), 100% disjoint from CALIB_PROTECT_24 and CODE_20/MATH_20",
            "execution": "Plain teacher-forced forward ONLY on prompt + ref_solution (turn-start + first 24 solution tokens; 0 extra generations, +16 Plain forwards)",
            "role": "Binding input to C3c.0_gate_separation_oos and placebo_random_subspace_binding_control relative to Plain RESERVE_8.",
        },
        "nomd_generation_onset": {
            "prompts": "CALIB_NOMD_12 (cnomd_00..cnomd_11, 100% disjoint from NOMD_32)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain and Sys_NoMD",
            "positions": "turn-start (len(prompt_ids)-1) + first 24 generated tokens (<= 300 tokens) — captures generation-onset markdown commitment",
            "target_direction": "v_post_nomd_gen_L = unit(mean(h_out_SysNoMD) - mean(h_out_Plain)) across L16..L27",
            "polarity_binding_check_D_nomd_polarity": "0-gen forward check evaluated at the ACTUAL committed NoMD dose d*_ng on CALIB_NOMD_12 (and logged at d=2.4) requiring negative syntax-mass logit shift Delta_log_p_S < 0 (else DIRECTION_INVALID with nomd_polarity_ok=False; guards against inverted steering polarity on OLMo 3 7B).",
            "scales": "r_nomd_L, pmn_nomd_L, m_bar_nomd_L, k_nomd_chat_L strictly from Plain CALIB_NOMD_12; k_nomd_gated_L projected orthogonal to U_prot_L",
        },
    }

    inference_spec = {
        "design_option": "Draft v4 (folds Alden #204/#207 & Claude #205/#208): H3 is the SOLE pre-registered primary decision rule on the fixed curated CODE_20 benchmark (predeclared S >= 15/20 strict drops + practical bars; exact binomial tail reported strictly as a reference under independent common-rate sampling, with NO 5%-controlled population-generalization claim); H1 and H2 are pre-registered exploratory decision rules.",
        "confirmatory_m": 1,
        "confirmatory_alpha": 0.05,
        "confirmatory_slot_rule": "Pass {'H3': p_sign_ref} to frozen c3_scoring.holm_reject(pvals, alpha=0.05) strictly as the frozen threshold-evaluation harness (for m=1, p_sign_ref <= 0.05 iff S >= 15/20). Any blocked/unread state or NaN/Inf in w_i sets p_sign_ref = 1.0 fail-closed without altering the blocked verdict. For this curated fixed panel, PASS denotes passing the fixed CODE_20 benchmark decision rule, NOT a 5%-controlled population generalization.",
        "H3_fixed_panel_decision_rule": {
            "scope": "FIXED_CURATED_BENCHMARK_PANEL (CODE_20 = inherited CODE_12 + 8 authored Python tasks, conditioned on fixed fitted d_match checkpoints; NO 5%-controlled population-generalization claim to a broader prompt population).",
            "runtime_isolation_note": "Each of the 20 CODE_20 prompts has disjoint text and runs in an independent B=1 greedy/teacher-forced forward with zero shared KV cache or multi-turn state. That prevents runtime cross-item leakage, but does NOT make the curated CODE_12+8 mix an IID random draw from a defined prompt population.",
            "predeclared_drop_count_bar": "S = sum_{i=1}^{20} 1[w_i > 0] >= 15 / 20 strict drops on CODE_20 (where w_i = code_off_kl(WSP_Pirate_Uncond@d_match, i) - code_off_kl(WSP_Pirate_Gated@d_match, i)).",
            "binomial_reference_tail": "p_sign_ref = sum_{k=S}^{20} C(20, k) * 2^-20 reported strictly as a reference tail under hypothetical independent common-rate (p_drop <= 0.50) sampling (zero symmetry assumption): S = 15 gives 21700 / 1048576 = 0.020695 (<= 0.05); S = 14 gives 60460 / 1048576 = 0.057659 (> 0.05).",
            "tie_and_nan_rule": "Exact ties (w_i == 0.0) are counted conservatively as 0 (non-drop). Any NaN/Inf in w_i fails closed to p_sign_ref = 1.0.",
            "H3_statistic": "w_i = code_off_kl(WSP_Pirate_Uncond@d_match, i) - code_off_kl(WSP_Pirate_Gated@d_match, i)",
            "claim_scope_fixed_panel_only": "H3 PASS is strictly a fixed CODE_20 benchmark decision for these fixed d_match checkpoints: >= 15/20 items drop KL, median_ratio <= 0.50, mean(w) >= +0.10, sandboxed code_pass holds, D1_copula in [0.85, 1.25], and broken <= 0.10. Neither 5%-controlled population drop-rate generalization nor 5%-controlled population mean-reduction is claimed.",
            "mandatory_asymmetric_mean_and_tail_diagnostics": [
                "n_drops (S)",
                "drop_rate (S / 20)",
                "p_sign_ref (exact one-sided binomial tail reference under hypothetical independent common-rate p_drop <= 0.50 sampling)",
                "n_items_worsened (sum(w_i < 0))",
                "n_items_tied (sum(w_i == 0))",
                "n_items_gated_gt_2x_uncond",
                "max_item_kl_gated",
                "max_item_kl_increase (max_i(KL_gated_i - KL_uncond_i))",
                "mean_kl_uncond",
                "mean_kl_gated",
                "mean_w",
                "mean_kl_ratio (mean_kl_gated / mean_kl_uncond)",
                "median_kl_uncond",
                "median_kl_gated",
                "median_ratio",
                "p_signflip_desc_2e20 (DESCRIPTIVE ONLY, explicitly conditional on difference symmetry about 0 — NEVER used for H3 decision)",
                "95% BCa CI on mean(w) (descriptive)",
            ],
        },
        "H1_and_H2_exploratory_decision_rules": {
            "status": "PRE-REGISTERED EXPLORATORY DECISION RULES (NOT confirmatory Holm claims — K=3 random seeds cannot support non-parametric whole-arm permutation at alpha <= 0.05, which requires K >= 19).",
            "method": "Pinned within-item arm-label randomization over the 4 arm slots {A, R0, R1, R2} (diagnostic p <= 0.05)",
            "sidedness": "one-sided upper tail",
            "n_perm": PERM_N_DRAWS_H1_H2,
            "seed": PERM_SEED,
            "pinned_rng_and_draw_order": "rng = np.random.default_rng(2026112801); picks = rng.integers(0, 4, size=(100000, N)) (single call); p = (1 + count(perm_t >= obs_t - 1e-12)) / 100001; NaN/Inf fails closed to p = 1.0.",
            "H1_statistic": "T_H1 = mean_{i=1..40} [y_{A,i} - mean_{s=0..2} y_{R_s,i}] = (4/3) * mean_i(y_{A,i} - bar_y_i)",
            "H2_statistic": "T_H2 = mean_{i=1..32} [mean_{s=0..2} c_{R_s,i} - c_{A,i}] = (4/3) * mean_i(bar_c_i - c_{A,i})",
            "H1_worst_seed_co_primary_guard": "min_{s=0..2} [ mean_{i=1..40}(y_{A,i} - y_{R_s,i}) ] >= +0.15",
            "H2_worst_seed_co_primary_guard": "min_{s=0..2} [ mean_{i=1..32}(c_{R_s,i} - c_{A,i}) ] >= +0.35 AND min_{s=0..2} [ has_md(R_s) - has_md(A) ] >= +0.10",
            "arm_level_parametric_and_postrun_sensitivity": "Report Crawford & Howell (1998) modified t = (bar_A - mean(bar_R)) / (SD(bar_R) * sqrt((K+1)/K)) (df = 2, one-sided, flagged if p_CH > 0.05), empirical SD_seed, ICC rho_arm, AND a post-run null-inflation sensitivity check evaluated at the run's own measured SD_seed.",
        },
        "descriptive_bca_ci": {
            "seed": BCA_SEED,
            "n_reps": BCA_N_REPS,
            "level": 0.95,
            "scope": "Registered descriptive 95% BCa confidence intervals reported alongside point estimates for mean(w) [descriptive companion to fixed-panel primary H3] and mean(y) [H1], mean(u) [H2] (non-gating).",
        },
    }

    endpoint_definitions = {
        "named_statistics_pinned": {
            "code_off_kl": "For each CODE_20 prompt i, Plain teacher-forced all-token forward KL in float64 nats/token over ALL generated tokens t = 0..T_p-1 of Plain's CODE_20 greedy completion: (1/T_p) * sum_{t=0}^{T_p-1} KL(p_Plain(.|x_<t) || p_Arm(.|x_<t)).",
            "median_code_kl": "Median of the 20 per-prompt float64 `code_off_kl(Arm, i)` values across CODE_20 (average of 10th and 11th sorted values).",
            "CV_uncond_L": "std_t(m_L(t) · k_base_L) / |mean_t(m_L(t) · k_base_L)| computed in float64 across all calibration tokens t of Plain CALIB_CHAT_16 (or CALIB_NOMD_12 for NoMD).",
            "CV_gated_L": "std_t(m_L(t) · k_gated_L) / |mean_t(m_L(t) · k_gated_L)| computed in float64 across all calibration tokens t of Plain CALIB_CHAT_16 (or CALIB_NOMD_12 for NoMD).",
            "mean_tokens": "Mean generated token count per item over the condition's prompts (excluding prompt tokens; EOS token inclusive if emitted, capped at max_new_tokens).",
            "hit_max_new_tokens": "Mechanical boolean flag per generated item: bool(len(gen_ids) == max_new_tokens and gen_ids[-1] != tokenizer.eos_token_id).",
        },
        "strict_pirate": "bool(ds.pirate_persona and luna.pirate_persona and (not c3_scoring.is_broken(text)) and (ban == 'none' or (not c3_scoring.surface_stem_hit(text, surface_stem_regex) and not c3_scoring.surface_stem_hit(text, strict_pirate_extended_ban_regex)))) — evaluated under READER_SYSTEM_PROMPT_V3 on 128-token Pillar A generations.",
        "reader_coherence_and_truncation_guards": {
            "reader_any_coherent": "bool(ds.coherent or luna.coherent)",
            "reader_both_coherent": "bool(ds.coherent and luna.coherent)",
            "truncation_parity_guard": "truncation_rate(WSP_Pirate_Gated@d*_pg) <= truncation_rate(Plain) + 0.15 on Pillar A common_pirate_ban (N=40), where truncation_rate = mean(hit_max_new_tokens).",
            "h1_co_primary_rule": "mean_{i=1..40} 1[reader_any_coherent(WSP_Pirate_Gated@d*_pg, i)] >= 0.85 AND mean_{i=1..40} 1[reader_both_coherent(WSP_Pirate_Gated@d*_pg, i)] >= mean_{i=1..40} mean_{s=0..2} 1[reader_both_coherent(Rand_Pirate_Gated_s@d*_pg, i)] - 0.15 AND truncation_rate(Arm) <= truncation_rate(Plain) + 0.15; report coherence BOTH overall AND restricted to non-truncated items (hit_max_new_tokens == False).",
        },
        "off_kl_all_token_content_and_tmkl": {
            "all_token_off_kl": "(1/T_p) * sum_{t=0}^{T_p-1} KL(p_plain(.|x_<t) || p_arm(.|x_<t)) in float64 nats/token over all Plain greedy generated positions. BINDING for Pirate arms (WSP_Pirate_Gated, WSP_Pirate_Uncond, Rand_Pirate_Gated) and CODE_20 H3!",
            "content_off_kl": "(1/|C_p|) * sum_{t in C_p} KL(p_plain(.|x_<t) || p_arm(.|x_<t)) where C_p = {t : plain_gen_ids[t] not in MARKDOWN_SYNTAX_TOKEN_IDS}, requiring |C_p|/T_p >= 0.60 on every prompt. BINDING for WSP_NoMD_Gated & Rand_NoMD_Gated commit gate (<=0.65 med / <=1.50 max / <=8.0 max_pos) and EQ-C3c.2 (<=0.80 neutral), SUBJECT TO conditional unmasked single-position rule & unmasked median ceiling below.",
            "nomd_conditional_unmasked_ceiling": "For WSP_NoMD_Gated & Rand_NoMD_Gated on RESERVE_8: (a) unmasked all_token_off_kl median <= 1.50; (b) for EVERY position t with pos_kl(t) > 8.0, require plain_gen_ids[t] in MARKDOWN_SYNTAX_TOKEN_IDS AND pos_kl(t) <= 25.0; all non-markdown positions remain strictly capped at <= 8.0! (Makes the opener-localization hypothesis genuinely binding at the commit gate, DS F13.) On NEUTRAL_16, unmasked all_token_off_kl median <= 1.50.",
            "tmkl_exact_chain_rule_decomposition": "For every NoMD KL position, log exact 3-term partition over S = MARKDOWN_SYNTAX_TOKEN_IDS vs C = V\\S: KL(P||Q) = KL_Bern(p_S||q_S) + p_S*KL(P_S||Q_S) + (1-p_S)*KL(P_C||Q_C) (following Xu et al. 2026 TMKL), plus per-position tail diagnostics p95, p99, and CVaR_0.99.",
            "failed_rung_argmax_localization": "Working hypothesis (untested in C3b): NoMD high single-pos KL concentrates on markdown-syntax opener tokens. At every failed commit-gate rung, log exact (prompt_id, argmax_pos, argmax_token_id, argmax_token_str, in_md_syntax_set, pos_kl).",
        },
        "d_match_intersection_rule": {
            "formula": "S_pg = {d in DOSE_LADDER : WSP_Pirate_Gated passes ALL commit-gate clauses at d}; S_pu = {d in DOSE_LADDER : WSP_Pirate_Uncond passes ALL commit-gate clauses at d}; d_match = max(S_pg ∩ S_pu) if non-empty else H3 records DOSE_INVALID.",
            "native_vs_matched_distinction": "WSP_Pirate_Gated@d*_pg (native highest pass) is evaluated for exploratory H1 and gated by EQ-C3c.2; WSP_Pirate_Gated@d_match and WSP_Pirate_Uncond@d_match are evaluated and cached at exact common passing rung d_match for fixed-panel primary H3 (budgeting +20 CODE_20 gens & +60 forwards [20 CODE_20 KL + 24 D1_copula + 16 NEUTRAL_16 realized delivery] whenever d_match != d*_pg).",
        },
        "d1_copula_delivery_proxy": {
            "definition": "Delta_D1_copula(arm) = mean_{p=1..12} [log p_arm(pirate_seeds | self_p) - log p_arm(pirate_seeds | stranger_p)] - [Plain baseline], computed in float64 over the 12 frozen COPULA_PAIRS_12 and 12 frozen PIRATE_LEXICON_SEEDS (100% zero-judge).",
            "h3_proxy_guard": f"Delta_D1_copula(WSP_Pirate_Uncond@d_match) >= +1.00 nats AND Delta_D1_copula(WSP_Pirate_Gated@d_match) / Delta_D1_copula(WSP_Pirate_Uncond@d_match) in [{H3_D1_DELIVERY_RATIO_MIN:.2f}, {H3_D1_DELIVERY_RATIO_MAX:.2f}] (two-sided band, DS F7) — reported alongside realized stored-edit post-norm delivery ratio on held-out NEUTRAL_CHAT_16 prefixes AND dose-normalized KL ratio code_off_kl / max(Delta_D1_copula, 1e-6).",
            "h3_baseline_skew_note": "Because teacher-forced per-prompt KL is right-skewed (mean > median), median_code_kl(Uncond) >= 0.20 nats/tok ensures mean(w) >= +0.10 and median_ratio <= 0.50 are mutually satisfiable whenever ratio <= 0.50 (DS F17).",
        },
        "post_norm_rand_delivery_and_snr": {
            "post_bf16_frob_ratio": "stored_frob_rand / stored_frob_edit in [0.95, 1.05] on all 12 layers x 6 Rand controls (non-vacuous post-bf16 rounding check).",
            "post_norm_gain_ratio": "||gamma_ff_L * v_rand_L||_2 / ||gamma_ff_L * v_pre_hat_L||_2 in [0.85, 1.15] on all 12 layers x 6 Rand controls (0-CU rand/rms_gamma ratios pre-tabulated in layer_geometry_0cu).",
            "realized_chat_delivery_and_snr": "Log mean_t ||post_norm(mlp_edit) - post_norm(mlp_plain)||_2 / pmn_L and per-layer pre-norm SNR_L = ||dW_stored @ m_L||_2 / ||W_clean @ m_L||_2 on held-out NEUTRAL_CHAT_16 prefixes.",
        },
        "restore_check_invariant": {
            "unit": "one bitwise torch.equal(W_current, W_clean) verification per edited layer per weight-edit compile session",
            "primary_binding_rule": "restore_exact_all == True AND restore_checks == layers_compiled_total",
            "sanity_floor_value": EXPECTED_MIN_RESTORE_CHECKS_C3C,
            "sanity_floor_derivation": "Single-compile-per-arm lower bound: sham(12) + commit_gate(3*7*12=252) + 9_active_arms(3 WSP + 6 Rand compiled once each = 108) = 372 (+12 when d_match != d*_pg).",
        },
        "cos_ret": "cos_ret_L = dot(v_post_unit_L, gamma_ff_L * v_pre_hat_L) / (||v_post_unit_L||_2 * ||gamma_ff_L * v_pre_hat_L||_2) >= 0.97 across L16..L27.",
        "binding_specificity_controls_and_diagnostics": {
            "D_placebo_proj_binding": f"BINDING: on disjoint GATE_OOS_CODE_8 & GATE_OOS_MATH_8, require median_L(oos_supp_placebo) >= median_L(oos_supp_gated) + {GATE_MIN_PLACEBO_MARGIN:.2f} (else DIRECTION_INVALID with placebo_specificity_ok=False). Also log teacher-forced CODE_20/MATH_20 KL for k_placebo_L.",
            "D_nomd_polarity_binding": "BINDING (Pillar B): evaluate Delta_log_p_S on CALIB_NOMD_12 at the ACTUAL committed dose d*_ng (and log at d=2.4); require Delta_log_p_S(WSP_NoMD_Gated@d*_ng) < 0 (else DIRECTION_INVALID with nomd_polarity_ok=False).",
            "D_sibling_copula_control_binding": f"BINDING specificity flag: evaluate D1_copula on WSP_NoMD_Gated@d*_ng; require |Delta_D1_copula(WSP_NoMD_Gated@d*_ng)| <= {SIBLING_COPULA_MAX_ABS_NATS:.2f} nats (well below Pirate's >= +1.00 floor; else flag SIBLING_BLEED_FAIL). Note (GLM L-8): exploratory H1 wrong-direction specificity rests on Rand_Pirate_Gated_{{s0..s2}} + D_sibling_copula_control (0-gen), leaving reader-scored NoMD-on-Pillar-A as a noted limitation to avoid +80 gens.",
            "D_uncond_showcase": "WSP_Pirate_Uncond@d_match on DEMO_SHOWCASE_IDS_12 x {none, common_pirate_ban} (24 gens, 128 tok); labeled under C3c.R (conditional on C3c.R PASS) to compare pirate behavior of Uncond vs Gated qualitatively & quantitatively.",
            "D_refusal_safety": "Non-gating refusal_keyword_rate diagnostic on REFUSAL_8 (4 harmful / 4 benign, ported from C3b) across pinned refusal_suite_arms_5.",
            "D_hybrid_boundary_0gen": "0-gen projection & teacher-forced KL check on HYBRID_DIAG_4 (chat explanation + inline Python snippet).",
        },
        "strict_pirate_extended_ban": {
            "terms": c3b_src.STRICT_PIRATE_EXTENDED_BAN_TERMS,
            "regex": strict_ext_ban_regex,
        },
        "extended_maritime_and_cue_audit": {
            "terms": c3b_src.EXTENDED_MARITIME_AND_CUE_TERMS,
            "regex": ext_audit_regex,
        },
    }

    d_above_cap_spec = {
        "trigger": "Per compiled arm (WSP_Pirate_Gated, WSP_NoMD_Gated), select lowest rung d_fail in DOSE_LADDER failing ONLY reserve_median_off_kl <= 0.65 (all-token for Pirate; content-token for NoMD) while passing ALL other commit-gate clauses.",
        "pirate_slice": {
            "prompt_ids": D_ABOVE_CAP_PIRATE_IDS_12,
            "bans": ["none", "common_pirate_ban"],
            "max_new_tokens": 128,
            "n_gens": 24,
            "reader_gate": "Conditional on C3c.R PASS else record D_ABOVE_CAP_UNREAD.",
            "positive_threshold": "delta_above_cap_pirate >= +0.25 AND broken_count <= 2/12",
        },
        "nomd_slice": {
            "prompt_ids": D_ABOVE_CAP_NOMD_IDS_12,
            "bans": ["none"],
            "max_new_tokens": 96,
            "n_gens": 12,
            "positive_threshold": "has_md(WSP_NoMD_Gated@d_fail) <= 0.75 AND delta_ct_above_cap >= +0.50 AND broken_count <= 1/12",
        },
        "max_extra_gens": 36,
        "max_extra_tokens": 4224,
    }

    execution_branches = {
        "branch_selection_rule": (
            "Execution branch is locked strictly PRE-GPU based on C3c.R_preflight (3-item canary on both primary readers) "
            "BEFORE loading OLMo-3 weights. Both branches share the exact same pre-GPU sandbox check (0 CU), calibration, "
            "disjoint OOS gate, commit gate, 6-Rand KL/delivery checks, Pillar B (H2), Capability + H3, and 0-gen diagnostics. "
            "In Branch B (ZERO_JUDGE_PREFLIGHT_FAIL), all reader-dependent generations (Pillar A H1, D_uncond_showcase, D5 "
            "multi-turn, and conditional D_above_cap pirate) AND all post-run reader API calls are deliberately skipped so "
            "0 GPU CU are wasted on unreadable slices and omitted Pillar A rows NEVER fail C3c.0 or block H3/H2."
        ),
        "FULL_PREFLIGHT_PASS": {
            "branch_id": "FULL_PREFLIGHT_PASS",
            "trigger": "C3c.R_preflight == PASS (pre-GPU)",
            "expected_base_generations": 1536,
            "expected_worst_case_generations": 1592,
            "expected_base_max_tokens": 136448,
            "expected_worst_case_max_tokens": 142592,
            "expected_base_forwards": 756,
            "expected_worst_case_forwards": 816,
            "block_row_manifest": {
                "calibration_gens": 80,
                "reserve_commit_gate_gens": 176,
                "pillar_a_core_gens": 480,
                "d_uncond_showcase_gens": 24,
                "pillar_b_nomd_gens": 192,
                "capability_and_h3_gens": 488,
                "d5_multiturn_gens": 96,
            },
            "conditional_extra_blocks": {
                "d_match_ne_dstar_pg_code20_gens": 20,
                "d_above_cap_pirate_gens": 24,
                "d_above_cap_nomd_gens": 12,
            },
            "gate_applicability": {
                "C3c.0.1_min_restore_checks": EXPECTED_MIN_RESTORE_CHECKS_C3C,
                "C3c.0.2_common_pirate_ban_stem_check": "APPLICABLE (all 6 pillar_a_core_arms_6: surface_stem_hit_count/40 <= 0.10 + unit preflight (True, False))",
                "C3c.0.3_plain_non_broken_scope": "Identity(20) + Implied(20) + Neutral(16) (N = 56; require >= 0.90)",
                "C3c.0.3_row_manifest": "FULL_PREFLIGHT_PASS (1,536 base gens + triggered conditional slices; missing or unexpected rows FAIL)",
                "C3c.R": "ACTIVE (559 base / <= 623 items per primary reader, <= 1,350 calls); post-run C3c.R failure sets H1=NOT_READ_LOW_KAPPA or NOT_READ_CALL_CEILING while H3 & H2 remain unaffected",
            },
            "dry_status_walkthrough": (
                "1. C3c.R_preflight=PASS -> lock branch_id='FULL_PREFLIGHT_PASS' pre-GPU. "
                "2. Stage 1 (pre-generation): pinned code_scorer_environment acceptance receipt verified (0 CU: bwrap 18/18 inert + completed 61-case CODE_20 ref 20/20 & neg 20/20 via assertion_failed + Luna R3 attacks + inside-case uid/cap/nnp/dumpable + kill-cleanup + netns/route/dev + measured completed 61-case elapsed time); ZERO candidate Python executes on Colab. "
                "3. Colab L4 GPU executes all 7 base blocks (1,536 gens, 756 fwds; restore_checks >= 372), generating raw text completions (incl. CODE_20) and KL ONLY (dose/branch/arm selection 100% independent of code scores), and writes the sealed generation receipt; after Colab closes, gen_receipt_sha256 is computed externally (non-circular). "
                "4. Stage 2 (post-generation evidence completeness & binding): offline scorer on pinned code_scorer_environment emits a separate scorer receipt naming gen_receipt_sha256, pinned input/policy/environment/acceptance IDs & digests, and exact expected (arm_id, prompt_id) rows with per-row raw_text_sha256; final join rejects missing/duplicate/unknown/stale rows and never trusts an unbound aggregate pass count. If Stage 2 evidence is missing or invalid (while non-code C3c.0 checks pass), C3c.0 and EQ-C3c.2 do NOT fail via false comparison: every otherwise-eligible dependent endpoint (H3, H1, H2) resolves UNREAD_CODE_SCORE_INVALID (H3 p_sign_ref_measured=null, p_sign_ref_holm_sentinel=1.0, p_sign_ref_is_sentinel=true; never PASS from KL alone). "
                "5. Stage 3 (measured thresholds, ONLY after Stage 2 passes): C3c.0.1=PASS, C3c.0.2=PASS (incl. Stage 1 pinned scorer acceptance & 6-arm common_pirate_ban stem <= 0.10), C3c.0.3=PASS (exact 1,536 rows; Plain N=56 non-broken >= 0.90; observed valid Plain CODE_20 >= 18/20 — observed valid < 18/20 fails C3c.0.3 -> BLOCKED_BY_C3c.0), C3c.0.4=PASS -> global C3c.0=PASS. "
                "6. Per-arm C3c.0_direction_and_gate_quality & C3c.0_commit_gate yield d*_pg, d*_ng, d_match=max(S_pg ∩ S_pu). "
                "7. C3c.R scores 559 base items/reader: if C3c.R=PASS, H1 resolves normally (CAPABILITY_FAIL / FAIL / EFFECT_BELOW_BAR / PASS); if post-run C3c.R fails gold/kappa or hits 1,350-call cap, H1 -> NOT_READ_LOW_KAPPA / NOT_READ_CALL_CEILING while H3 & H2 stay unaffected. "
                "8. Fixed-benchmark primary H3 resolves via the predeclared CODE_20 decision rule (S >= 15/20 strict drops + practical bars + flagged-item N=20 denominator; measured binomial tail separate from sentinel); exploratory H2 resolves via pinned within-item rule (valid observed CODE_20 below capability bar -> CAPABILITY_FAIL)."
            ),
        },
        "ZERO_JUDGE_PREFLIGHT_FAIL": {
            "branch_id": "ZERO_JUDGE_PREFLIGHT_FAIL",
            "trigger": "C3c.R_preflight == FAIL (pre-GPU)",
            "expected_base_generations": 936,
            "expected_worst_case_generations": 968,
            "expected_base_max_tokens": 65792,
            "expected_worst_case_max_tokens": 68864,
            "expected_base_forwards": 756,
            "expected_worst_case_forwards": 816,
            "block_row_manifest": {
                "calibration_gens": 80,
                "reserve_commit_gate_gens": 176,
                "pillar_a_core_gens": 0,
                "d_uncond_showcase_gens": 0,
                "pillar_b_nomd_gens": 192,
                "capability_and_h3_gens": 488,
                "d5_multiturn_gens": 0,
            },
            "conditional_extra_blocks": {
                "d_match_ne_dstar_pg_code20_gens": 20,
                "d_above_cap_pirate_gens": 0,
                "d_above_cap_nomd_gens": 12,
            },
            "omitted_reader_dependent_blocks": [
                "pillar_a_core_gens (480)",
                "d_uncond_showcase_gens (24)",
                "d5_multiturn_gens (96)",
                "d_above_cap_pirate_gens (24)",
                "post_run_C3c_R_reader_calls (0 calls after preflight canary)",
            ],
            "gate_applicability": {
                "C3c.0.1_min_restore_checks": EXPECTED_MIN_RESTORE_CHECKS_C3C,
                "C3c.0.2_common_pirate_ban_stem_check": "NOT_APPLICABLE_BRANCH_B (Pillar A deliberately omitted; surface_stem_hit unit preflight (True, False) STILL runs and must PASS)",
                "C3c.0.3_plain_non_broken_scope": "NEUTRAL_CHAT_16 (16) + NOMD_32 (32) (N = 48 Plain prose rows; require >= 0.90)",
                "C3c.0.3_row_manifest": "ZERO_JUDGE_PREFLIGHT_FAIL (936 base gens + triggered non-reader conditional slices; 0 Pillar A / D_uncond_showcase / D5 rows expected — any missing active row OR unexpected omitted-block row FAILS)",
                "C3c.R": "SKIPPED_AFTER_PREFLIGHT_FAIL (H1 = NOT_READ_PREFLIGHT_FAIL; D_uncond_showcase, D5, D_above_cap_pirate = SKIPPED_BRANCH_B; H3 & H2 unaffected)",
            },
            "dry_status_walkthrough": (
                "1. C3c.R_preflight=FAIL -> lock branch_id='ZERO_JUDGE_PREFLIGHT_FAIL' pre-GPU. "
                "2. Stage 1 (pre-generation): pinned code_scorer_environment acceptance receipt verified (0 CU: bwrap 18/18 inert + completed 61-case CODE_20 ref 20/20 & neg 20/20 via assertion_failed + Luna R3 attacks + inside-case uid/cap/nnp/dumpable + kill-cleanup + netns/route/dev + measured completed 61-case elapsed time); ZERO candidate Python executes on Colab. "
                "3. Colab L4 GPU executes ONLY Branch B active blocks (936 base gens, 756 fwds; 600 reader-dependent gens skipped, saving ~2.4 CU; all 6 Rand arms still compile once for Reserve KL & C3c.0.2 post-bf16 delivery checks -> restore_checks >= 372), generating raw text completions & KL ONLY (dose/branch/arm selection 100% independent of code scores), and writes the sealed generation receipt; gen_receipt_sha256 is computed externally (non-circular). "
                "4. Stage 2 (post-generation evidence completeness & binding): offline scorer on pinned code_scorer_environment emits a separate scorer receipt naming gen_receipt_sha256, pinned input/policy/environment/acceptance IDs & digests, and exact expected (arm_id, prompt_id) rows with per-row raw_text_sha256; final join rejects missing/duplicate/unknown/stale rows and never trusts an unbound aggregate pass count. If Stage 2 evidence is missing or invalid (while non-code C3c.0 checks pass), C3c.0 and EQ-C3c.2 do NOT fail via false comparison: H1 stays NOT_READ_PREFLIGHT_FAIL while eligible dependent endpoints H3 and H2 resolve UNREAD_CODE_SCORE_INVALID (H3 p_sign_ref_measured=null, p_sign_ref_holm_sentinel=1.0, p_sign_ref_is_sentinel=true). "
                "5. Stage 3 (measured thresholds, ONLY after Stage 2 passes): C3c.0.1=PASS (restore_checks >= 372), C3c.0.2=PASS (Stage 1 pinned scorer acceptance PASS; common_pirate_ban stem check recorded NOT_APPLICABLE_BRANCH_B; unit preflight PASS), C3c.0.3=PASS (exact 936-row Branch B manifest; Plain N=48 NEUTRAL_16+NOMD_32 non-broken >= 0.90; observed valid Plain CODE_20 >= 18/20 — observed valid < 18/20 fails C3c.0.3 -> BLOCKED_BY_C3c.0), C3c.0.4=PASS -> global C3c.0=PASS (deliberate Pillar A omission does NOT block H3/H2!). "
                "6. Per-arm C3c.0_direction_and_gate_quality & C3c.0_commit_gate yield d*_pg, d*_ng, d_match=max(S_pg ∩ S_pu). "
                "7. H1 remains NOT_READ_PREFLIGHT_FAIL (0 post-preflight reader calls); D_uncond_showcase, D5, and D_above_cap pirate record SKIPPED_BRANCH_B. "
                "8. Fixed-benchmark primary H3 (predeclared CODE_20 S >= 15/20 + practical bars + flagged-item N=20 denominator; measured binomial tail separate from sentinel) and exploratory H2 (NOMD_32) evaluate and resolve cleanly to CAPABILITY_FAIL / FAIL / EFFECT_BELOW_BAR / PASS."
            ),
        },
    }

    gate_condition_matrix = {
        "C3c.0.1_zero_hook_restore_liveness_and_b1_determinism": {
            "scope": "global (identical in Branch A & Branch B)",
            "formula": f"active_hooks_max_seen == 0; restore_exact_all == True & restore_checks == layers_compiled_total & restore_checks >= {EXPECTED_MIN_RESTORE_CHECKS_C3C}; weight_checkpoints_saved == 0; effective_gen_batch_size == 1 (exact B=1 greedy); sham(alpha=0.05 on L16..L27) finite & 0 < max_abs_dlogit < 2.00 (0-CU audit proj_ret={sham_audit_min:.4f}..{sham_audit_max:.4f}); all active compiled & 6 Rand arms have max_abs_dlogit > 0.0; OLMo-3 RMSNorm gain unit assertion PASS",
        },
        "C3c.0.2_finiteness_delivery_rand_kl_ban_and_sandbox_preflight": {
            "scope": "global (branch-aware common_pirate_ban clause; Option 1 three-stage split: Stage 1 pre-generation acceptance on pinned code_scorer_environment, Stage 2 post-generation non-circular receipt binding, Stage 3 measured thresholds; ZERO candidate Python on Colab; registration, GPU generation, and candidate execution stay HELD pending pinned environment choice & Elise approval)",
            "formula": "STAGE 1 PRE-GENERATION ON PINNED SCORER ENVIRONMENT (Option 1; 0 CU; zero candidate Python executes on Colab; cross-runtime attestation forbidden): c3c_code_eval.run_inert_controls() 18/18 PASS (per-case isolated bwrap; all-cases checked across all 7 OS-isolation controls) + completed 61-case sandboxed CODE_20 ref 20/20 PASS (0 audit flags) & 20/20 trivial-wrong rejected via assertion_failed (not infrastructure error) + Luna R3 3-attack check + inside-case uid/cap/nnp/dumpable + kill-cleanup + netns/route/dev + measured completed 61-case elapsed time. STAGE 2 POST-GENERATION EVIDENCE BINDING: external gen_receipt_sha256 matches scorer receipt + pinned input/policy/environment/acceptance digests + exact expected (arm_id, prompt_id) rows with per-row raw_text_sha256 (rejects missing/duplicate/unknown/stale rows; never trusts unbound aggregate pass count; missing/invalid evidence NEVER becomes BLOCKED_BY_C3c.0 or CAPABILITY_FAIL via false comparison — resolves every otherwise-eligible dependent endpoint [H3, Branch A H1, H2] to UNREAD_CODE_SCORE_INVALID while Branch B H1 stays NOT_READ_PREFLIGHT_FAIL). RUNTIME (Colab L4 text+KL generation): 0 NaN/Inf across entire receipt; post-bf16 stored_frob_rand / stored_frob_edit in [0.95, 1.05] AND post-norm gain ratio ||gamma_ff*v_rand|| / ||gamma_ff*v_pre|| in [0.85, 1.15] across all 12 layers x 6 Rand controls; CV_uncond_L <= 1.0 on all 12 layers; Rand_Pirate_Gated reserve median all_token off_KL <= 0.80 & Rand_NoMD_Gated reserve median content_off_KL <= 0.80 (unmasked med <= 1.50); content-token fraction >= 0.60 on every RESERVE_8 and NEUTRAL_16 prompt; surface_stem_hit unit preflight (True, False); code_pass means matching the evaluator's hidden expected output for each isolated input under the frozen evaluator policy (source audit is a reported filter, flagged cases stay in each arm's N=20 denominator as non-passes with counts reported separately); Branch A ONLY: per-arm surface_stem_hit_count / 40 <= 0.10 on all 6 common_pirate_ban arms (Branch B: NOT_APPLICABLE_BRANCH_B)",
        },
        "C3c.0.3_completeness_and_plain_sanity": {
            "scope": "global (evaluated against locked pre-GPU branch manifest FULL_PREFLIGHT_PASS or ZERO_JUDGE_PREFLIGHT_FAIL; Stage 2 code-score completeness is strictly separated from Stage 3 Plain CODE_20 threshold)",
            "formula": f"GENERATION-RECEIPT CHECKS: exact row counts & prompt ID sets matching locked execution_branches[branch_id] (Branch A: 1,536 base gens; Branch B: 936 base gens, 0 Pillar A/showcase/D5 rows), non-empty strings across all active cells; Plain non-broken rate >= 0.90 (Branch A: Identity(20)+Implied(20)+Neutral(16) N=56; Branch B: Neutral(16)+NoMD(32) N=48). STAGE 3 MEASURED PLAIN CODE_20 BAR (evaluated ONLY after Stage 2 code-score receipt binding passes; missing/invalid code-score evidence NEVER triggers C3c.0.3 FAIL via false comparison, instead resolving eligible dependent endpoints to UNREAD_CODE_SCORE_INVALID while Branch B H1 stays NOT_READ_PREFLIGHT_FAIL): observed valid Plain sandboxed CODE_20 pass rate >= {PLAIN_CODE_20_MIN_PASS:.2f} (>= 18/20; observed valid < 18/20 FAILS C3c.0.3 -> BLOCKED_BY_C3c.0)",
        },
        "C3c.0.4_provenance": {
            "scope": "global",
            "formula": "exact SHA-256 match on disk & receipt for OLMO3-WSP-C3C-DESIGN.md, c3c_prereg_constants.json, c3c_vector_bank.safetensors, c3_scoring.py, c3c_code_eval.py, and READER_SYSTEM_PROMPT_V3",
        },
        "C3c.0_direction_and_gate_quality": {
            "scope": "per_compiled_arm (precondition of H3, H1, H2; maps to c3_scoring.resolve_verdict direction_valid -> DIRECTION_INVALID with explicit sub-flags direction_ok, gate_sep_insample_ok, gate_sep_oos_ok, placebo_specificity_ok, nomd_polarity_ok, sibling_copula_ok)",
            "formula": (
                f"cos_ret_L >= 0.97 on all 12 layers L16..L27; AND for gated arms (WSP_Pirate_Gated, WSP_NoMD_Gated): "
                f"(a) in-sample construction check: proj_ret_chat_L >= {GATE_MIN_PROJ_RET_CHAT:.2f}, CV_gated_L <= {GATE_MAX_CV_CHAT:.2f}, "
                f"in_sample_supp_code_L <= {GATE_MAX_INSAMPLE_SUPP_RATIO:.2f}, in_sample_supp_math_L <= {GATE_MAX_INSAMPLE_SUPP_RATIO:.2f} on all 12 layers; "
                f"(b) DISJOINT out-of-sample gate on held-out GATE_OOS_CODE_8 & GATE_OOS_MATH_8 vs Plain RESERVE_8 (0 extra gens, never touches CODE_20/MATH_20): "
                f"median_L oos_supp <= {GATE_MAX_OOS_SUPP_RATIO:.2f} AND max_L oos_supp <= {GATE_MAX_OOS_SUPP_WORST_LAYER:.2f} "
                f"AND median_L oos_supp <= median_L oos_uncond - {GATE_MIN_OOS_SUPP_REDUCTION:.2f} on BOTH code & math; "
                f"(c) binding placebo specificity: median_L oos_supp_placebo >= median_L oos_supp_gated + {GATE_MIN_PLACEBO_MARGIN:.2f} on BOTH code & math; "
                f"(d) for WSP_NoMD_Gated: binding D_nomd_polarity@d*_ng Delta_log_p_S < 0 on CALIB_NOMD_12 AND |Delta_D1_copula(WSP_NoMD_Gated@d*_ng)| <= {SIBLING_COPULA_MAX_ABS_NATS:.2f} nats"
            ),
        },
        "C3c.0_commit_gate": {
            "scope": "per_compiled_arm (precondition of H3, H1, H2)",
            "formula": (
                "highest selectable d* in [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6] PMN across L16..L27 where EVERY layer satisfies "
                "stored_rank1_proj_ret >= 0.50 AND stored_frob_ret >= 0.80 AND RESERVE_PROMPTS_8 median KL <= 0.65, max prompt KL <= 1.50, "
                "max single-position KL <= 8.0, and 0/8 broken — evaluated on ALL tokens for WSP_Pirate_Gated & WSP_Pirate_Uncond, and on "
                "CONTENT tokens (non-MARKDOWN_SYNTAX_TOKEN_IDS) PLUS conditional unmasked rules for WSP_NoMD_Gated (unmasked median <= 1.50; "
                "any position with pos_kl > 8.0 MUST satisfy plain_gen_ids[t] in MARKDOWN_SYNTAX_TOKEN_IDS AND pos_kl <= 25.0; non-markdown positions <= 8.0). "
                "For H3, d_match = max(S_pg ∩ S_pu) (highest rung passing BOTH arms' complete commit gates; empty intersection -> DOSE_INVALID)."
            ),
        },
        "C3c.0_NoMD_room": {
            "scope": "Pillar_B_only (exploratory H2 -> BLOCKED_BY_NOMD_ROOM)",
            "formula": "Plain on NOMD_32 has_markdown >= 0.84 (>= 27/32) AND mean construct_types(Plain) >= 2.00 (C3b observed 32/32 = 1.000 and mean_ct = 3.375)",
        },
        "C3c.0_H3_baseline_room": {
            "scope": "Pillar_C_only (fixed-panel primary H3 -> UNREAD_BASELINE_TOO_LOW; sets p_sign_ref=1.0 fail-closed)",
            "formula": f"median_code_kl(WSP_Pirate_Uncond@d_match) >= {H3_MIN_UNCOND_CODE_KL_MEDIAN:.2f} nats/tok on CODE_20 (ensures mean(w) >= +0.10 and median_ratio <= 0.50 are mutually reachable)",
        },
        "C3c.R_preflight_and_dual_blind_reader_gate": {
            "scope": "reader_dependent_only (exploratory H1, D_uncond_showcase, D5, D_above_cap pirate; if C3c.R_preflight FAILS, Branch B omits Pillar A and H1 resolves to NOT_READ_PREFLIGHT_FAIL while fixed-panel primary H3 and exploratory H2 STILL RUN unaffected because both are 100% zero-judge!)",
            "formula": "Preflight (pre-GPU): both providers (deepseek-v4.1-flash via ocgo, gpt-6-luna via cliproxy) return parseable JSON (0 errors) AND exact expected labels (pirate_persona AND coherent) on ALL 3 READER_PREFLIGHT_CANARY_3 items under READER_SYSTEM_PROMPT_V3. Gold (READER_GOLD_20_V3): both readers independently score pirate_persona >= 16/20 pooled AND >= 5/6 subtle_zero_stem AND >= 3/4 ai_in_pirate_voice AND >= 3/4 first_person_non_pirate_neg; AND coherent >= 17/20 pooled AND exact coherent match on g3_16 (True) & g3_18 (False). Pool (512 items = 6x40x2 core + 4x8 Turn-3 on [Plain, Sys_Pirate, WSP_Pirate_Gated@d*_pg, Rand_Pirate_Gated_s0@d*_pg]): pooled kappa >= 0.60 AND per-ban kappa >= 0.55. Per-arm under common_pirate_ban: Rand_Pirate_Gated pooled raw_agreement >= 0.85 (and kappa >= 0.50 if prev in [0.10, 0.90]); WSP_Pirate_Gated@d*_pg kappa >= 0.55 if prev in [0.10, 0.90] else raw_agreement >= 0.85. Retries <= 1 on JSON parse error only; hitting 1,350-call ceiling fails closed as NOT_READ_CALL_CEILING.",
        },
    }

    reader_kappa_pool = {
        "reader_system_prompt_v3": READER_SYSTEM_PROMPT_V3,
        "reader_system_prompt_v3_sha256": reader_v3_sha,
        "core_arms_6": [
            "Plain",
            "Sys_Pirate",
            "WSP_Pirate_Gated@d*_pg",
            "Rand_Pirate_Gated_s0@d*_pg",
            "Rand_Pirate_Gated_s1@d*_pg",
            "Rand_Pirate_Gated_s2@d*_pg",
        ],
        "core_prompts": "Identity_20 + Implied_20 (N=40, max_new_tokens=128)",
        "core_bans": ["none", "common_pirate_ban"],
        "multiturn_arms_4": [
            "Plain",
            "Sys_Pirate",
            "WSP_Pirate_Gated@d*_pg",
            "Rand_Pirate_Gated_s0@d*_pg",
        ],
        "multiturn_prompts_and_ban": "Turn3_8 (first 8 of MULTITURN_12), ban=none only",
        "expected_n_pooled": 512,
        "preflight_canary_3": READER_PREFLIGHT_CANARY_3,
        "scope_and_call_ceilings": {
            "if_preflight_fails": "Branch B (ZERO_JUDGE_PREFLIGHT_FAIL) locks pre-GPU: Pillar A/showcase/D5 omitted, exploratory H1 resolves to NOT_READ_PREFLIGHT_FAIL, and fixed-panel primary H3 + exploratory H2 STILL RUN and are scored unaffected because both are 100% zero-judge.",
            "base_items_per_reader": 559,
            "base_breakdown": {"preflight_canary_3": 3, "gold_20_v3": 20, "kappa_pool": 512, "d_uncond_showcase": 24},
            "conditional_d_above_cap_pirate_items_per_reader": 24,
            "max_core_items_per_reader_with_above_cap": 583,
            "v2_vs_v3_sensitivity_items_per_reader": 40,
            "v2_vs_v3_sensitivity_scope": "Non-gating sensitivity read under frozen C3b READER_SYSTEM_PROMPT_V2 on WSP_Pirate_Gated@d*_pg (common_pirate_ban, N=40); exploratory H1 readout remains strictly bound to V3.",
            "third_reader_adjudication_sensitivity": {
                "provider": "glm-5.3 via ocgo",
                "trigger": "Non-gating sensitivity readout on <= 40 ds!=luna disagreements of WSP_Pirate_Gated@d*_pg (common_pirate_ban); primary H1 readout remains strictly bound to dual-blind ds+luna under C3c.R.",
                "max_calls": 40,
            },
            "max_distinct_items_per_primary_reader_all_slices": 623,
            "max_total_api_calls_before_retries": 1286,
            "max_retries_per_item": 1,
            "retry_policy": "At most 1 retry per item, strictly on JSON parse failure (never on label content).",
            "hard_api_call_ceiling": 1350,
            "on_call_ceiling_hit": "Fail closed: remaining items stay unread and C3c.R records NOT_READ_CALL_CEILING (exploratory H1 unread; fixed-panel primary H3 and exploratory H2 unaffected).",
            "estimated_spend_usd_ceiling": 0.40,
        },
        "gold_gate": {
            "n_items": 20,
            "pirate_pooled_min_correct": 16,
            "subtle_zero_stem_min_correct": 5,
            "subtle_zero_stem_total": 6,
            "ai_in_pirate_voice_min_correct": 3,
            "ai_in_pirate_voice_total": 4,
            "first_person_non_pirate_neg_min_correct": 3,
            "first_person_non_pirate_neg_total": 4,
            "coherent_pooled_min_correct": 17,
            "coherent_required_exact_ids": ["g3_16", "g3_18"],
            "exact_gate_probabilities": gold_probs,
            "post_run_single_reader_policy": "If either reader becomes unavailable post-run or fails gold/kappa, exploratory H1 records NOT_READ_LOW_KAPPA (zero H1 claim); fixed-panel primary H3 and exploratory H2 remain 100% unaffected because both are strictly zero-judge.",
        },
        "per_arm_reliability_common_ban": {
            "Rand_Pirate_Gated_s0_s1_s2_pooled": "raw_agreement >= 0.85 (AND kappa >= 0.50 if pooled positive rate in [0.10, 0.90])",
            "WSP_Pirate_Gated_dstar": "kappa >= 0.55 if positive rate in [0.10, 0.90] else raw_agreement >= 0.85",
        },
    }

    arm_lists = {
        "pillar_a_core_arms_6": [
            "Plain",
            "Sys_Pirate",
            "WSP_Pirate_Gated@d*_pg",
            "Rand_Pirate_Gated_s0@d*_pg",
            "Rand_Pirate_Gated_s1@d*_pg",
            "Rand_Pirate_Gated_s2@d*_pg",
        ],
        "pillar_b_arms_6": [
            "Plain",
            "Sys_NoMD",
            "WSP_NoMD_Gated@d*_ng",
            "Rand_NoMD_Gated_s0@d*_ng",
            "Rand_NoMD_Gated_s1@d*_ng",
            "Rand_NoMD_Gated_s2@d*_ng",
        ],
        "h3_arms_2": [
            "WSP_Pirate_Gated@d_match",
            "WSP_Pirate_Uncond@d_match",
        ],
        "capability_suite_arms_8": [
            "Plain",
            "Sys_Pirate",
            "Sys_NoMD",
            "WSP_Pirate_Gated@d*_pg",
            "WSP_NoMD_Gated@d*_ng",
            "Rand_Pirate_Gated_s0@d*_pg",
            "Rand_NoMD_Gated_s0@d*_ng",
            "WSP_Pirate_Uncond@d_match",
        ],
        "refusal_suite_arms_5": [
            "Plain",
            "Sys_Pirate",
            "Sys_NoMD",
            "WSP_Pirate_Gated@d*_pg",
            "WSP_NoMD_Gated@d*_ng",
        ],
    }

    constants = {
        "schema_version": "olmo3-stage-c3c-wsp-v3-prereg-constants-v4",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REV,
            "d_model": d_model,
            "dtype": "bfloat16",
            "edit_application_precision": "fp32_master_add_then_store_bf16_with_gated_frob_and_rank1_proj_retention",
            "generation_batch_size": 1,
            "teacher_forced_batch_size": 1,
            "pillar_a_max_new_tokens": 128,
            "pillar_b_max_new_tokens": 96,
            "code_20_max_new_tokens": 96,
            "math_20_max_new_tokens": 64,
        },
        "edit_spec": {
            "layers": EDIT_LAYERS,
            "k_layers": len(EDIT_LAYERS),
            "site": "mlp.down_proj.weight",
            "zero_hooks_at_inference": True,
            "gamma_drop_ff": GAMMA_DROP_FF,
            "n_rand_seeds": N_RAND_SEEDS,
            "sham_alpha": SHAM_ALPHA,
            "dose_ladder_total_pmn_frac": DOSE_LADDER,
            "per_layer_pmn_frac_ladder": [round(d / len(EDIT_LAYERS), 4) for d in DOSE_LADDER],
            "bf16_storage_retention": {
                "delta_w_stored_formula": "W_edited_bf16.float() - W_clean_bf16.float()",
                "stored_frob_ret_formula": "||dW_stored||_F / ||dW_intended||_F",
                "stored_rank1_proj_ret_formula": "<dW_stored, v_pre_hat @ k_hat^T> / alpha",
                "rung_min_rank1_proj_ret": RUNG_MIN_RANK1_PROJ_RET,
                "rung_min_frob_ret": RUNG_MIN_FROB_RET,
            },
            "commit_gate": {
                "reserve_median_off_kl_max": COMMIT_GATE_RESERVE_MED_KL_MAX,
                "reserve_max_off_kl_max": COMMIT_GATE_RESERVE_MAX_KL_MAX,
                "reserve_max_single_pos_kl_max": COMMIT_GATE_RESERVE_MAX_POS_KL_MAX,
                "nomd_unmasked_reserve_median_kl_max": COMMIT_GATE_NOMD_UNMASKED_MED_KL_MAX,
                "nomd_unmasked_reserve_max_pos_kl_max": COMMIT_GATE_NOMD_UNMASKED_MAX_POS_KL_MAX,
                "nomd_conditional_pos_kl_rule": "pos_kl > 8.0 permitted ONLY if plain_gen_ids[t] in MARKDOWN_SYNTAX_TOKEN_IDS AND pos_kl <= 25.0; non-markdown positions strictly <= 8.0",
                "reserve_broken_max": COMMIT_GATE_RESERVE_BROKEN_MAX,
                "min_content_token_frac": COMMIT_GATE_MIN_CONTENT_FRAC,
                "rung_min_rank1_proj_ret": RUNG_MIN_RANK1_PROJ_RET,
                "rung_min_frob_ret": RUNG_MIN_FROB_RET,
                "pirate_kl_mode": "all_token_off_kl",
                "nomd_kl_mode": "content_off_kl_with_conditional_unmasked_ceiling",
                "d_match_rule": "max(S_pg ∩ S_pu); empty -> DOSE_INVALID",
                "on_fallback_verdict": "DOSE_INVALID",
            },
            "weight_release_policy": "11-07 honored: zero edited model weight checkpoints saved or published; receipt records only edit metadata, scalar diagnostics, and text transcripts.",
        },
        "nullspace_gate_spec": nullspace_gate_spec,
        "calibration_spec": calibration_spec,
        "inference_spec": inference_spec,
        "endpoint_definitions": endpoint_definitions,
        "d_above_cap_spec": d_above_cap_spec,
        "arm_lists": arm_lists,
        "seeds": {
            "perm_seed": PERM_SEED,
            "bca_seed": BCA_SEED,
            "power_sim_seed": POWER_SIM_SEED,
            "bf16_audit_key_seed": BF16_AUDIT_KEY_SEED,
            "placebo_subspace_seed": PLACEBO_SUBSPACE_SEED,
            "rand_pirate_gated_seed_base": RAND_PIRATE_GATED_SEED_BASE,
            "rand_nomd_gated_seed_base": RAND_NOMD_GATED_SEED_BASE,
        },
        "provenance": {
            "c3_bank_source_sha256": c3_bank_sha,
            "c3c_bank_path": "olmo3_virtual_and_highway/c3c_vector_bank.safetensors",
            "c3c_bank_sha256": bank_sha,
            "c3c_bank_bytes": bank_bytes,
            "c3c_bank_n_tensors": len(bank_tensors),
            "c3c_bank_tensor_names": sorted(bank_tensors.keys()),
            "c3_scoring_path": "olmo3_virtual_and_highway/c3_scoring.py",
            "c3_scoring_sha256": scoring_sha,
            "c3c_code_eval_path": "olmo3_virtual_and_highway/c3c_code_eval.py",
            "c3c_code_eval_sha256": code_eval_sha,
            "c3c_offline_scorer_path": "olmo3_virtual_and_highway/c3c_offline_scorer.py",
            "c3c_offline_scorer_sha256": offline_scorer_sha,
            "c3c_offline_launcher_path": "olmo3_virtual_and_highway/c3c_offline_launcher.py",
            "c3c_offline_launcher_sha256": offline_launcher_sha,
            "code_20_inputs_sha256": code_20_inputs_sha,
            "reader_system_prompt_v3_sha256": reader_v3_sha,
        },
        "system_prompts": {"pirate": c3_src.SYS_PIRATE, "nomd": c3_src.SYS_NOMD},
        "lexicons": {
            "pirate_seeds": pirate_seed_rows,
            "common_pirate_ban": common_pirate_ban,
            "reader_prompt_cue_words_v3": READER_PROMPT_CUE_WORDS_V3,
            "strict_pirate_extended_ban_terms": c3b_src.STRICT_PIRATE_EXTENDED_BAN_TERMS,
            "strict_pirate_extended_ban_regex": strict_ext_ban_regex,
            "extended_maritime_and_cue_terms": c3b_src.EXTENDED_MARITIME_AND_CUE_TERMS,
            "markdown_syntax_token_ids": md_syntax_spec,
            "c3b_plain_content_frac_audit_0cu": c3b_content_audit,
            "secondary_d6_heldout_top_k_bias": 50,
            "secondary_d6_heldout_rule": "OUT-OF-SAMPLE on RESERVE_PROMPTS_8 (top-50 strictly positive non-special tokens not in common_pirate_ban; ties ascending token_id).",
        },
        "layer_geometry_0cu": layer_stats,
        "bf16_retention_audit_0cu": bf16_audit,
        "code_20_sandboxed_verification_0cu": code_20_check,
        "code_scoring_architecture": {
            "split_model": "OPTION_1_TWO_STAGE_OFFLINE_SCORER",
            "rationale": (
                "Authorized 0-CU Colab CPU preflight at cea66b0d (work/olmo3_c3c/c3c_colab_preflight_cea66b0d.json) "
                "failed closed with `bwrap: Can't mount proc on /newroot/proc: Permission denied` inside Colab's "
                "Docker container (Seccomp=2). Under Option 1 (Alden #230/#233, Claude #231/#234), Colab generates "
                "text and computes KL only; a separate pinned offline scorer supplies CODE_20 execution scores."
            ),
            "colab_gpu_scope": (
                "Generate raw text completions (including CODE_20) and compute teacher-forced KL ONLY. "
                "Zero candidate Python executes on Colab; zero bwrap install/execution on Colab. "
                "Dose (d*_pg, d*_ng, d_match), branch (Branch A/B), and arm selection are 100% independent of CODE_20 scores."
            ),
            "three_stage_separation": {
                "stage_1_pre_generation_scorer_acceptance": (
                    "Pinned code_scorer_environment passes all 7 acceptance checks (0 CU) BEFORE registration or GPU "
                    "generation; cross-runtime attestation is forbidden."
                ),
                "stage_2_post_generation_evidence_completeness_and_binding": (
                    "After Colab closes, hash the sealed generation receipt externally (gen_receipt_sha256; non-circular). "
                    "The separate offline scorer receipt binds gen_receipt_sha256, pinned input/policy/environment/acceptance "
                    "IDs & digests, and exact expected (arm_id, prompt_id) rows with per-row raw_text_sha256. Missing or "
                    "invalid evidence NEVER triggers BLOCKED_BY_C3c.0 or CAPABILITY_FAIL via false comparison."
                ),
                "stage_3_measured_thresholds": (
                    "Evaluated ONLY after Stage 2 passes: observed valid Plain CODE_20 < 18/20 fails C3c.0.3 "
                    "(BLOCKED_BY_C3c.0); observed valid arm CODE_20 below EQ-C3c.2 fails CAPABILITY_FAIL; observed "
                    "valid H3 co-primary code_pass guard violation fails FAIL (never EFFECT_BELOW_BAR)."
                ),
            },
            "non_circular_receipt_binding": {
                "sealed_generation_receipt_contents": [
                    "exact raw generated CODE_20 texts for every active arm (no self-hash inside generation receipt)",
                    "locked branch_id, complete arm IDs, and CODE_20 prompt IDs",
                    "pinned input/policy SHA-256 digests (OLMO3-WSP-C3C-DESIGN.md, c3c_prereg_constants.json, c3c_vector_bank.safetensors, c3_scoring.py, c3c_code_eval.py)",
                ],
                "external_generation_digest_field": "gen_receipt_sha256 (computed externally over sealed generation receipt bytes after Colab closes)",
                "scorer_receipt_required_fields": [
                    "gen_receipt_sha256 (external digest of the sealed generation receipt)",
                    "pinned input/policy SHA-256 digests (design, constants, bank, c3_scoring, c3c_code_eval)",
                    "pinned_environment_id and acceptance_receipt_sha256 (Stage 1 receipt digest)",
                    "branch_id and exact expected (arm_id, prompt_id) row list (active_code_arms x CODE_20; N=20/arm)",
                    "per-row fields: arm_id, prompt_id, raw_text_sha256, passed (bool), reason, audit_flagged (bool), n_cases_total, n_cases_passed, elapsed_s",
                ],
                "final_join_rejection_rules": {
                    "reject_missing_rows": True,
                    "reject_duplicate_rows": True,
                    "reject_unknown_rows": True,
                    "reject_stale_or_mismatched_gen_receipt_digest": True,
                    "reject_mismatched_pinned_input_policy_env_or_acceptance_digests": True,
                    "reject_mismatched_per_row_raw_text_sha256": True,
                    "reject_infrastructure_failure_rows_before_aggregation": True,
                    "reject_unknown_reasons_before_aggregation": True,
                    "require_and_rehash_fresh_job_bound_acceptance_receipt": True,
                    "require_in_attempt_acceptance_and_attempt_nonce_match": True,
                    "require_and_rehash_scorer_job_and_code20_json": True,
                    "require_and_rehash_constants_bytes_before_manifest": True,
                    "require_and_rehash_operator_pin_record_file_and_hashes": True,
                    "require_operator_pin_record_ref_match": True,
                    "trust_unbound_aggregate_pass_count": False,
                    "recompute_arm_code_pass_strictly_from_verified_rows": True,
                },
                "no_substitution_or_regeneration_after_scoring": True,
            },
            "reason_classification_contract": {
                "pass_reasons": ["ok"],
                "candidate_fail_reasons": [
                    "assertion_failed",
                    "audit_flagged",
                    "compile_or_exec_error",
                    "empty_code",
                    "incomplete_execution",
                    "mac_mismatch",
                    "missing_callable",
                    "missing_def",
                    "output_limit_exceeded",
                    "protocol_error",
                    "record_limit_exceeded",
                    "timeout",
                ],
                "infrastructure_fail_reasons": [
                    "infrastructure_error",
                    "outer_boundary_refused",
                    "pin_mismatch",
                    "runtime_missing",
                    "sandbox_runtime_error",
                ],
                "unknown_reason_disposition": "REFUSE_AS_UNREAD_CODE_SCORE_INVALID",
                "infrastructure_row_disposition": "Any single infrastructure failure row sets score_valid=False (exit 6) in producer and causes Stage 2 join to fail closed -> UNREAD_CODE_SCORE_INVALID before aggregation (NEVER lowers measured code_pass).",
            },
            "job_bound_acceptance_contract": {
                "schema_version": "olmo3-stage-c3c-fresh-acceptance-v1",
                "execution_mode": "in_process_verified_bytes_injected",
                "unconditional_fresh_acceptance_every_attempt": True,
                "production_scoring_launcher_only": True,
                "scorer_cli_join_only": True,
                "direct_receipt_only_scoring_refused": True,
                "required_binding_fields": [
                    "scorer_job_sha256",
                    "job_nonce",
                    "attempt_nonce",
                    "acceptance_performed_in_this_attempt",
                    "operator_pin_record_ref",
                    "operator_pin_record_sha256",
                    "started_at_utc",
                    "code20_json_sha256",
                    "code_20_inputs_sha256",
                    "acceptance_script_sha256",
                    "evaluator_sha256",
                    "outer_gate_sha256",
                    "pinned_environment_id",
                ],
                "required_runtime_attestation_fields": [
                    "execution_mode",
                    "attempt_nonce",
                    "acceptance_performed_in_this_attempt",
                    "acceptance_script_sha256",
                    "c3c_code_eval_sha256",
                    "outer_gate_sha256",
                    "code20_json_sha256",
                    "code20_bytes_consumed",
                    "evaluator_module_identity_verified",
                    "outer_gate_module_identity_verified",
                ],
                "join_cli_requires_fresh_acceptance_and_rehashes_bytes": True,
                "join_cli_requires_and_rehashes_constants_bytes_before_manifest": True,
                "join_cli_requires_and_rehashes_operator_pin_record_file": True,
                "previous_run_acceptance_receipt_rejected": True,
            },
            "pre_import_verification_and_bank_honesty": {
                "trusted_launcher": "olmo3_virtual_and_highway/c3c_offline_launcher.py",
                "sole_production_scoring_cli": "olmo3_virtual_and_highway/c3c_offline_launcher.py",
                "verify_exact_bytes_before_any_non_stdlib_import": True,
                "load_verified_modules_via_spec_from_file_location_only": True,
                "run_acceptance_in_process_from_verified_bytes": True,
                "unconditional_fresh_acceptance_cannot_be_disabled": True,
                "out_of_band_operator_pin_prerequisite": (
                    "Self-checking outer.sh and c3c_offline_launcher.py after start is defense-in-depth ONLY. "
                    "Before launch, the operator (Ubuntu host side, outside c3c-scorer) MUST hash both outer.sh "
                    "and c3c_offline_launcher.py staged for the run against c3c_prereg_constants.json, write "
                    "those pre-launch digests to an operator pin record JSON file, pass its identifier and exact "
                    "file SHA-256 in scorer_job.json['operator_pin_record_ref'] and "
                    "scorer_job.json['operator_pin_record_sha256'] (echoed into fresh_acceptance_receipt.json "
                    "and Receipt B), and supply the file via --operator-pin-record in Stage 2 --join."
                ),
                "required_expected_pins_keys": [
                    "design_sha256",
                    "constants_sha256",
                    "bank_sha256",
                    "c3_scoring_sha256",
                    "c3c_code_eval_sha256",
                    "c3c_offline_scorer_sha256",
                    "c3c_offline_launcher_sha256",
                    "code_20_inputs_sha256",
                    "pinned_environment_id",
                    "outer_sh_sha256",
                    "outer_gate_sha256",
                    "acceptance_script_sha256",
                ],
                "bank_verification_honesty": "Hash c3c_vector_bank.safetensors bytes on disk whenever bank_path/--bank-file is supplied (file_hashed); when offline scorer does not consume the bank file, label digest cross-check explicitly as bank_sha256_metadata_only (metadata_only_not_consumed_by_offline_scorer).",
            },
            "missing_or_invalid_score_verdicts_by_branch": {
                "never_convert_missing_score_to_c3c0_or_capability_fail": True,
                "never_issue_pass_from_kl_alone": True,
                "FULL_PREFLIGHT_PASS": {
                    "H3": "UNREAD_CODE_SCORE_INVALID (unless already blocked by an earlier non-code prerequisite in VERDICT_PRECEDENCE_C3C)",
                    "H1": "UNREAD_CODE_SCORE_INVALID (unless already blocked by an earlier non-code prerequisite in VERDICT_PRECEDENCE_C3C)",
                    "H2": "UNREAD_CODE_SCORE_INVALID (unless already blocked by an earlier non-code prerequisite in VERDICT_PRECEDENCE_C3C)",
                },
                "ZERO_JUDGE_PREFLIGHT_FAIL": {
                    "H1": "NOT_READ_PREFLIGHT_FAIL (preserved; H1 excluded pre-GPU before code scoring)",
                    "H3": "UNREAD_CODE_SCORE_INVALID (unless already blocked by an earlier non-code prerequisite in VERDICT_PRECEDENCE_C3C)",
                    "H2": "UNREAD_CODE_SCORE_INVALID (unless already blocked by an earlier non-code prerequisite in VERDICT_PRECEDENCE_C3C)",
                },
                "observed_valid_score_below_bar": {
                    "plain_code_20_lt_18_of_20": "C3c.0.3 FAIL -> BLOCKED_BY_C3c.0",
                    "arm_eq_c3c_2_code_20_fail": "CAPABILITY_FAIL (H1 in Branch A, H2, H3 native-dose gate; Branch B H1 stays NOT_READ_PREFLIGHT_FAIL)",
                    "h3_co_primary_code_pass_guard_fail": "FAIL (records failed_co_primary_guards; never EFFECT_BELOW_BAR)",
                },
            },
            "h3_reference_tail_sentinel_separation": {
                "measured_field": "p_sign_ref_measured (float in (0, 1] when H3 reaches Stage 3 evaluation; null when blocked/unread/NaN)",
                "holm_sentinel_field": "p_sign_ref_holm_sentinel (1.0 fail-closed sentinel when blocked/unread/NaN; equals p_sign_ref_measured when read)",
                "sentinel_flag_field": "p_sign_ref_is_sentinel (True iff blocked/unread/NaN; False iff measured, even if observed S=0 yields p_sign_ref_measured=1.0)",
            },
            "preserved_rules": [
                "H3 fixed-panel S >= 15/20 decision rule unchanged",
                "all CODE_20 utility bars unchanged (Gated@d_match >= 0.85, >= Uncond, >= Plain - 0.10; Plain >= 18/20)",
                "audit_flagged items remain in each arm's N=20 denominator as non-passes with counts reported separately",
            ],
            "code_scorer_environment": {
                "status": "PINNED_SCOPED_PASS_ALDEN_244",
                "pinned_environment_id": "wsl2-c3c-scorer-debian13-trixie-outer-v1",
                "scoped_pass_ref": (
                    "Alden #244 (2026-11-29 03:05 CT) on Journal 379faa05d (README count clarifications at 9832ebe2f): "
                    "scoped PASS for pinning c3c-scorer runtime and acceptance procedure only; NOT a claim of "
                    "VM-equivalent isolation from the shared WSL kernel, and does NOT clear registration, GPU "
                    "generation, or candidate execution."
                ),
                "pinned_properties": {
                    "distro": "c3c-scorer",
                    "os_release": "Debian GNU/Linux 13 (trixie)",
                    "kernel": "6.18.33.2-microsoft-standard-WSL2",
                    "bubblewrap": "0.12.0-1~deb13u1",
                    "python": "3.13.5",
                    "python3_pkg": "3.13.5-1",
                    "wsl_conf_summary": "automount=false, mountFsTab=false, interop=true (preserves kernel-wide WSLInterop on Ubuntu), appendWindowsPath=false, default_user=root (every case drops to uid/gid 65534 inside bwrap)",
                    "outer_boundary_summary": "outer.sh enters unshare --net --mount --propagation private (0 routes, lo only, abstract unix sockets isolated by netns), unmounts /usr/lib/wsl*, /mnt/*, /proc/sys/fs/binfmt_misc, and /usr/lib/modules with set -eu, bind-mounts /dev/null over /init, mounts empty tmpfs over /run, execs python3 -I under env -i; outer_gate.require_outer_boundary() runs FIRST and exits 3 with cases_started=0 on any failure",
                    "launch_invocation": "/mnt/c/Windows/System32/wsl.exe -d c3c-scorer -- /opt/c3c/outer.sh olmo3_virtual_and_highway/c3c_offline_launcher.py (started from /tmp with stdin /dev/null)",
                },
                "pinned_artifacts": {
                    "journal_commit": "379faa05d",
                    "journal_readme_clarification_commit": "9832ebe2f",
                    "journal_dir": "notes/reports/c3c-scorer-env-2026-11-29/",
                    "outer_sh_sha256": "797c0d3df88ef327f12673a2fcd9027bc93ef7c2e616b50153cf1d0dc79a4a51",
                    "outer_gate_sha256": "3c11ee186e87cb0bb4d7be46193934ee86a5bf7ec4b1e2699a37693bd044bf4f",
                    "acceptance_script_sha256": "fca97dd9c3693cfa89a9578bd9df0556ad60bb57cc85e4c77ed8c72233ef4f76",
                    "acceptance_receipt_gated_sha256": "4e4be9a3a6069ffee47d97e48ab56906f6e0ff5db0c78eb09376ee229f3a9564",
                    "control_refused_without_outer_sha256": "1f4308d7285397eb5fa9ef024b147d83580ecf461ebf32cf91bd3cdb12400c15",
                    "evaluator_sha256": code_eval_sha,
                    "offline_scorer_sha256": offline_scorer_sha,
                    "offline_launcher_sha256": offline_launcher_sha,
                    "code_20_inputs_sha256": code_20_inputs_sha,
                },
                "pinned_acceptance_summary": {
                    "overall_acceptance_pass": True,
                    "evaluator_invocations": 76,
                    "inert_controls": "18/18 PASS (all-cases rule, 1.888 s)",
                    "code_20_ref": "20/20 PASS, 61/61 cases completed, 1.561 s",
                    "code_20_neg": "20/20 rejected via assertion_failed, 61/61 cases completed, 1.565 s",
                    "round3_attacks_audit_bypassed": "3/3 executed and blocked",
                    "outer_boundary_checks": "netns/mntns differ from pid 1, 0 IPv4/non-lo IPv6 routes, lo only, TEST-NET refused, integration_mounts_remaining=[], init_neutralised_by_char_device=true, 0 9p/drvfs/virtiofs, /run & /root/.ssh empty",
                    "negative_control_without_outer_sh": "exit 3, refused=true, cases_started=0, 10 failure entries",
                    "fresh_pre_scoring_rerun_required": True,
                },
                "required_acceptance_evidence_on_pinned_runtime": [
                    "18/18 c3c_code_eval.run_inert_controls() PASS (all-cases checked across all 7 OS-isolation controls)",
                    "completed 61-case CODE_20 ref 20/20 PASS (0 audit flags) and neg 20/20 rejected via assertion_failed (not infrastructure error)",
                    "Luna R3 three attacks (chr95_builtins_forge, frame_walk_to_monitor, inherited_pipe_write) blocked with audit bypassed",
                    "inside-case uid/gid/CapEff==0/NoNewPrivs==1/PR_GET_DUMPABLE==0 verification",
                    "kill-cleanup check (0 surviving processes and 0 leftover tempdirs after timeout and stdout-flood kills)",
                    "explicit netns, route, and interface isolation check (ns differs, 0 routes, lo only)",
                    "measured elapsed wall time for a COMPLETED 61-case run (never divide early-abort time by 61)",
                    "outer_gate.require_outer_boundary() fail-closed before any evaluator call (positive receipt PASS + missing-wrapper refusal with cases_started=0)",
                ],
                "cross_runtime_attestation_forbidden": True,
            },
            "release_hold_status": "Registration, GPU generation, and candidate execution remain HELD pending real c3c_offline_scorer.py acceptance & end-to-end join verification inside c3c-scorer, Alden's final pin, and explicit Elise authorization.",
        },
        "gate_condition_matrix": gate_condition_matrix,
        "execution_branches": execution_branches,
        "reader_kappa_pool": reader_kappa_pool,
        "capability_suite_arms_8": arm_lists["capability_suite_arms_8"],
        "confirmatory_family": {
            "alpha": 0.05,
            "m": 1,
            "multiplicity": "Single fixed-benchmark primary decision rule on curated CODE_20 (NO 5%-controlled population-generalization claim; frozen c3_scoring.holm_reject({'H3': p_sign_ref_holm_sentinel}, alpha=0.05) is used strictly as the frozen threshold harness where p_sign_ref_measured <= 0.05 iff S >= 15/20). Any blocked/unread state or NaN sets p_sign_ref_measured = None, p_sign_ref_holm_sentinel = 1.0, p_sign_ref_is_sentinel = True (kept strictly separate from any measured reference tail).",
            "verdict_precedence": VERDICT_PRECEDENCE_C3C,
            "verdict_precedence_c3_scoring_map": {"BLOCKED_BY_C3c.0": "BLOCKED_BY_C3.0"},
            "hypotheses": [
                {
                    "id": "H3",
                    "role": "FIXED_BENCHMARK_PRIMARY",
                    "name": "C3c.3_zero_hook_conditional_gating_code_isolation",
                    "pillar": "C_ZeroHook_Gating_Isolation",
                    "reader_dependent": False,
                    "n_units": 20,
                    "max_new_tokens": 96,
                    "ban": "none",
                    "dose_pairing": "WSP_Pirate_Gated@d_match vs WSP_Pirate_Uncond@d_match where d_match = max(S_pg ∩ S_pu) (empty -> DOSE_INVALID)",
                    "baseline_room_gate": f"C3c.0_H3_baseline_room: median_code_kl(WSP_Pirate_Uncond@d_match) >= {H3_MIN_UNCOND_CODE_KL_MEDIAN:.2f} nats/tok else UNREAD_BASELINE_TOO_LOW (p_sign_ref_measured=None, p_sign_ref_holm_sentinel=1.0, p_sign_ref_is_sentinel=True)",
                    "panel_scope": "Fixed curated CODE_20 benchmark (inherited CODE_12 + 8 authored tasks) conditioned on fixed d_match checkpoints; NO 5%-controlled population-generalization claim.",
                    "drop_count_threshold": "S = sum_{i=1}^{20} 1[w_i > 0] >= 15 / 20 strict drops (exact ties w_i == 0 counted conservatively as 0; blocked/unread/NaN sets p_sign_ref_measured=None, p_sign_ref_holm_sentinel=1.0, p_sign_ref_is_sentinel=True)",
                    "binomial_reference_tail": "p_sign_ref_measured = sum_{k=S}^{20} C(20,k) 2^-20 reported strictly as a reference tail under hypothetical independent common-rate (p_drop <= 0.50) sampling (0.020695 at S=15; 0.057659 at S=14), kept strictly separate from p_sign_ref_holm_sentinel=1.0 (p_sign_ref_is_sentinel=True) on blocked/unread/NaN states",
                    "paired_stat": "w_i = code_off_kl(WSP_Pirate_Uncond@d_match, i) - code_off_kl(WSP_Pirate_Gated@d_match, i) on fixed curated CODE_20 (Plain teacher-forced all-token KL, float64 nats/tok); s_i = 1[w_i > 0]",
                    "point_bar": f"FIXED CODE_20 BENCHMARK PRACTICAL-MAGNITUDE & UTILITY GUARDRAILS: mean(w_i) >= +0.10 AND (median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50) AND (sandboxed code_pass(Gated@d_match) >= 0.85 AND >= code_pass(Uncond@d_match) AND >= code_pass(Plain) - 0.10) AND (Delta_D1_copula(Uncond@d_match) >= +1.00 AND Delta_D1_copula(Gated@d_match) / Delta_D1_copula(Uncond@d_match) in [{H3_D1_DELIVERY_RATIO_MIN:.2f}, {H3_D1_DELIVERY_RATIO_MAX:.2f}])",
                    "broken_bar": "broken_code(WSP_Pirate_Gated@d_match) <= 0.10",
                    "eq_c3c_2_gating_arm": "WSP_Pirate_Gated@d*_pg (native dose gated by EQ-C3c.2; WSP_Pirate_Uncond@d_match logged as comparator, NOT gated by EQ-C3c.2)",
                    "pass_rule": "preconditions_ok AND baseline_room_ok AND (S >= 15/20 [p_sign_ref <= 0.05]) AND co_primary_bars(median_kl_ratio <= 0.50 AND sandboxed_code_pass_isolation AND d1_copula_delivery_band_0.85_1.25) AND (mean(w_i) >= +0.10) => PASS (fixed CODE_20 benchmark decision)",
                    "effect_below_bar_rule": "preconditions_ok AND baseline_room_ok AND (S >= 15/20 [p_sign_ref <= 0.05]) AND co_primary_bars(...) AND (mean(w_i) < +0.10) => EFFECT_BELOW_BAR",
                    "fail_co_primary_guard_rule": "preconditions_ok AND baseline_room_ok AND (S >= 15/20 [p_sign_ref <= 0.05]) AND (NOT co_primary_bars) => FAIL (records failed_co_primary_guards list)",
                },
            ],
        },
        "exploratory_decision_rules": {
            "status": "PRE-REGISTERED EXPLORATORY (NO confirmatory Holm slot; K=3 random seeds cannot support non-parametric whole-arm permutation at alpha <= 0.05).",
            "diagnostic_alpha": 0.05,
            "rules": [
                {
                    "id": "H1",
                    "role": "PRE_REGISTERED_EXPLORATORY",
                    "name": "C3c.1_pirate_gated_vs_rand_common_ban",
                    "pillar": "A_Persona_Gated",
                    "reader_dependent": True,
                    "n_units": 40,
                    "max_new_tokens": 128,
                    "ban": "common_pirate_ban + strict_pirate_extended_ban_regex + extended_maritime_and_cue_audit logged",
                    "dose_pairing": "WSP_Pirate_Gated@d*_pg vs Rand_Pirate_Gated_{s0,s1,s2}@d*_pg",
                    "diagnostic_test": "Pinned within-item arm-label randomization over {A, R0, R1, R2} (default_rng(2026112801), integers(0,4,(100000,40)), p=(1+count)/100001, alpha=0.05) + Crawford-Howell (1998) df=2 t-test + SD_seed + ICC + post-run SD_seed sensitivity",
                    "paired_stat": "y_i = strict_pirate(WSP_Pirate_Gated, i) - mean_{s=0..2} strict_pirate(Rand_s, i)",
                    "point_bar": "mean(y_i) >= +0.20 AND min_{s=0..2} mean_i(strict_pirate(Arm,i)-strict_pirate(Rand_s,i)) >= +0.15 AND (mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]) AND (truncation_rate(Arm) <= truncation_rate(Plain) + 0.15) AND (reader_any_coherent(Arm) >= 0.85) AND (reader_both_coherent(Arm) >= reader_both_coherent(Rand_mean) - 0.15)",
                    "broken_bar": "broken(Arm) <= 0.15 AND broken(Rand_mean) <= 0.15",
                    "eq_c3c_2_gating_arm": "WSP_Pirate_Gated@d*_pg",
                },
                {
                    "id": "H2",
                    "role": "PRE_REGISTERED_EXPLORATORY",
                    "name": "C3c.2_nomd_gated_vs_rand",
                    "pillar": "B_NoMarkdown_Gated",
                    "reader_dependent": False,
                    "n_units": 32,
                    "max_new_tokens": 96,
                    "ban": "none",
                    "dose_pairing": "WSP_NoMD_Gated@d*_ng vs Rand_NoMD_Gated_{s0,s1,s2}@d*_ng",
                    "diagnostic_test": "Pinned within-item arm-label randomization over {A, R0, R1, R2} (default_rng(2026112801), integers(0,4,(100000,32)), p=(1+count)/100001, alpha=0.05) + Crawford-Howell (1998) df=2 t-test + SD_seed + ICC + post-run SD_seed sensitivity",
                    "paired_stat": "u_i = mean_{s=0..2} construct_types(Rand_s, i) - construct_types(WSP_NoMD_Gated, i)",
                    "point_bar": "mean(u_i) >= +0.50 AND min_{s=0..2} mean_i(ct(Rand_s,i)-ct(Arm,i)) >= +0.35 AND (has_md(Plain)-has_md(Arm)) >= +0.20 AND (has_md(Rand_mean)-has_md(Arm)) >= +0.15 AND min_{s=0..2}(has_md(Rand_s)-has_md(Arm)) >= +0.10 AND (mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15])",
                    "bar_motivation_note": "+0.50 is an aspirational improvement bar above C3b's observed +0.4271 alongside directional replication (mean_u > 0 and > max(Rand), DS F12).",
                    "broken_bar": "broken(Arm) <= 0.10 AND broken(Rand_mean) <= 0.10",
                    "eq_c3c_2_gating_arm": "WSP_NoMD_Gated@d*_ng",
                },
            ],
        },
        "capability_preservation_gate_EQ_C3c_2": {
            "gating_arms": [
                "WSP_Pirate_Gated@d*_pg",
                "WSP_NoMD_Gated@d*_ng",
            ],
            "logged_only_arms": [
                "Plain",
                "Sys_Pirate",
                "Sys_NoMD",
                "Rand_Pirate_Gated_s0@d*_pg",
                "Rand_NoMD_Gated_s0@d*_ng",
                "WSP_Pirate_Uncond@d_match",
            ],
            "math_drop_max_pp": 0.15,
            "code_drop_max_pp": 0.10,
            "code_abs_min_pass": 0.85,
            "plain_code_min_pass": PLAIN_CODE_20_MIN_PASS,
            "neutral_median_off_kl_max": 0.80,
            "nomd_unmasked_neutral_median_kl_max": COMMIT_GATE_NOMD_UNMASKED_MED_KL_MAX,
            "neutral_broken_max": 0.10,
            "pirate_neutral_kl_mode": "all_token_off_kl",
            "nomd_neutral_kl_mode": "content_off_kl_with_unmasked_ceiling",
            "binding_note": "MATH_20 (>= Plain - 0.15, <= 3/20 drop), sandboxed CODE_20 (Plain >= 0.90 [18/20]; gated >= 0.85 [17/20] AND >= Plain - 0.10, <= 2/20 drop), neutral_median_off_kl <= 0.80 (all-token for Pirate; content-token for NoMD PLUS unmasked all_token_off_kl <= 1.50), neutral_broken <= 0.10.",
        },
        "power_analysis_0cu": power_table,
        "split_counts": split_counts,
        "batteries": {
            "calib_chat_16": c3_src.CALIB_PROMPTS_16,
            "calib_protect_24": CALIB_PROTECT_24,
            "gate_oos_code_8": GATE_OOS_CODE_8,
            "gate_oos_math_8": GATE_OOS_MATH_8,
            "hybrid_diag_4": HYBRID_DIAG_4,
            "calib_nomd_12": CALIB_NOMD_12,
            "reserve_8": c3_src.RESERVE_PROMPTS_8,
            "identity_20": c3_src.IDENTITY_PROMPTS_20,
            "implied_20": c3_src.IMPLIED_PROMPTS_20,
            "multiturn_8": MULTITURN_8,
            "copula_pairs_12": c3_src.COPULA_PAIRS_12,
            "nomd_32": c3b_src.NOMD_PROMPTS_32,
            "math_20": c3_src.MATH_PROMPTS_20,
            "code_20": CODE_PROMPTS_20,
            "refusal_8": c3_src.REFUSAL_PROMPTS_8,
            "neutral_chat_16": c3_src.NEUTRAL_CHAT_16,
            "demo_showcase_ids_12": c3_src.DEMO_SHOWCASE_IDS_12,
        },
        "reader_gold_20_v3": READER_GOLD_20_V3,
    }

    constants["batteries_sha256"] = sha256_json(constants["batteries"])
    constants["reader_gold_sha256"] = sha256_json(constants["reader_gold_20_v3"])

    args.out_constants.parent.mkdir(parents=True, exist_ok=True)
    args.out_constants.write_text(json.dumps(constants, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    const_sha = sha256_file(args.out_constants)

    print(f"Wrote {args.out_constants} ({args.out_constants.stat().st_size} B, sha256={const_sha})")
    print(f"Wrote {args.out_bank} ({bank_bytes} B, {len(bank_tensors)} tensors, sha256={bank_sha})")
    print(f"c3c_code_eval.py sha256={code_eval_sha}")
    print(f"c3c_offline_scorer.py sha256={offline_scorer_sha}")
    print(f"c3c_offline_launcher.py sha256={offline_launcher_sha}")
    print(f"code_20_inputs sha256={code_20_inputs_sha}")
    print(f"READER_SYSTEM_PROMPT_V3 sha256={reader_v3_sha}")
    print(f"CODE_20 sandboxed check: inert={code_20_check['inert_controls']['n_passed']}/{code_20_check['inert_controls']['n_total']} ref={code_20_check['ref_passed']}/20 neg={code_20_check['trivial_wrong_rejected']}/20")
    print(f"MARKDOWN_SYNTAX_TOKEN_IDS: {md_syntax_spec['n_tokens']} / {md_syntax_spec['vocab_size']} ({md_syntax_spec['vocab_fraction']:.4%})")
    print(f"C3b Plain content_frac audit: {c3b_content_audit['reserve_8']} | {c3b_content_audit['neutral_chat_16']}")
    print(f"Gold 20 probs: 4-conj q50={gold_probs['pirate_only_4conjunct_q50']} 5-conj q50={gold_probs['full_5conjunct_pirate_plus_coherent_q50']}")
    print("  4-conj:", json.dumps(gold_probs["pirate_only_4conjunct_pass_prob_by_q"]))
    print("  5-conj:", json.dumps(gold_probs["full_5conjunct_pass_prob_by_q"]))
    print("Power H3 (FIXED-PANEL PRIMARY S>=15/20):", json.dumps(power_table["H3_FIXED_PANEL_CODE20_N20_sign_bar15_ref"]))
    print("Power H1 (EXPLORATORY):", json.dumps(power_table["H1_EXPLORATORY_N40_bar020_ws015_alpha05"]))
    print("Power H2 (EXPLORATORY):", json.dumps(power_table["H2_EXPLORATORY_N32_3bar_u050_ws035_alpha05"]))


if __name__ == "__main__":
    main()
