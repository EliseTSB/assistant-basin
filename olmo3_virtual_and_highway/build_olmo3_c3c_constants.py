#!/usr/bin/env python3
"""build_olmo3_c3c_constants.py — Deterministic 0-CU pre-registration & compact bank builder for OLMo 3 7B Stage C3c (WSP v3, Draft v1).

Directly addresses all four empirically diagnosed bottlenecks from published Stage C3b (`main` @ `8822760c`):
  1. Null-Space Code/Math Context-Gated Key (`k_gated_L`, L in 16..27, rank-1 literal bf16, 0 runtime hooks):
     Projects `k_chat_L` orthogonal to the top-r (r = 8; r in {4, 8, 16} logged) uncentered right singular subspace
     `U_prot_L` of block-balanced Plain MLP hidden activations on disjoint `CALIB_PROTECT_16` (8 Python + 8 Math),
     re-normalizing `c_bar_chat_L` so chat-domain PMN dose matches unconditional `k_mean` while suppressing Python/Math firing.
  2. 128-token Pillar A decode + versioned `READER_SYSTEM_PROMPT_V3` + `READER_GOLD_20_V3` + 3-item `C3c.R_preflight`:
     Eliminates C3b's 64-tok truncation-as-incoherent collapse (Plain 34/40 truncated -> coh_any 0.225) and resolves
     the 13-item `ds` vs `luna` AI-acknowledgement-in-pirate-voice split while keeping frozen `c3_scoring.py` untouched.
  3. Content-Token KL Gating (`MARKDOWN_SYNTAX_TOKEN_IDS`) + Generation-Onset `v_nomd_gen` (`CALIB_NOMD_12`):
     Prevents NoMD's commit gate from penalizing suppression of markdown-syntax opener tokens (C3b d=3.6 hit
     max_pos_kl=14.70 on markdown openers while med_kl=0.3318, 0/8 broken), while keeping Pirate on full unmasked KL.
  4. Focused m = 3 Holm-Bonferroni Family (`alpha = 0.05`: H1 Pirate Gated N=40, H2 NoMD Gated N=32, H3 Zero-Hook
     Conditional Gating Code Isolation on expanded `CODE_20` N=20 at exact dose-matched `d_match = min(d*_pg, d*_pu)`
     with unfakeable zero-judge `D1_copula` chat-delivery parity guard).

Zero GPU required; double-run byte-identical deterministic.
"""
from __future__ import annotations

import argparse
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
from c3_scoring import VERDICT_PRECEDENCE

ROOT = Path(__file__).resolve().parent
C0_CONST_PATH = ROOT / "c0_prereg_constants.json"
C1_CONST_PATH = ROOT / "c1_prereg_constants.json"
C2_CONST_PATH = ROOT / "c2_prereg_constants.json"
C3_CONST_PATH = ROOT / "c3_prereg_constants.json"
C3B_CONST_PATH = ROOT / "c3b_prereg_constants.json"
C3_BANK_PATH = ROOT / "c3_vector_bank.safetensors"
PROMPTS_PY_PATH = ROOT / "prompts.py"
SCORING_PY_PATH = ROOT / "c3_scoring.py"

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

# Null-space projection rank (primary pinned pre-data; diagnostics also log r in {4, 8, 16})
GATE_PROTECT_RANK = 8
GATE_DIAGNOSTIC_RANKS = [4, 8, 16]
GATE_MIN_PROJ_RET_CHAT = 0.20
GATE_MAX_CV_CHAT = 2.00
GATE_MAX_INSAMPLE_SUPP_RATIO = 0.50

# 7-rung reserve commit-gate dose ladder: 0.10..0.80 PMN/layer across K = 12 layers
DOSE_LADDER = [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6]
COMMIT_GATE_RESERVE_MED_KL_MAX = 0.65      # nats/token (all-token for Pirate; content-token for NoMD)
COMMIT_GATE_RESERVE_MAX_KL_MAX = 1.50      # nats/token
COMMIT_GATE_RESERVE_MAX_POS_KL_MAX = 8.0   # nats
COMMIT_GATE_RESERVE_BROKEN_MAX = 0
COMMIT_GATE_MIN_CONTENT_FRAC = 0.60        # ensures content-token mask never hides >40% of any prompt
RUNG_MIN_RANK1_PROJ_RET = 0.50             # hard representability floor on ALL 12 layers
RUNG_MIN_FROB_RET = 0.80                   # hard Frobenius retention floor on ALL 12 layers

# Minimum possible layer-restore count for ANY valid C3c runner (single compile per active arm):
#   sham(12) + commit_gate(3 WSP arms * 7 rungs * 12 = 252) + 9 active arms (3 WSP + 6 Rand = 108) = 372
EXPECTED_MIN_RESTORE_CHECKS_C3C = 12 + 252 + 108

# Deterministic RNG seeds (Stage C3c family, disjoint from C3 & C3b)
PERM_SEED = 2026112801
BCA_SEED = 2026112802
POWER_SIM_SEED = 2026112803
BF16_AUDIT_KEY_SEED = 2026112804
RAND_PIRATE_GATED_SEED_BASE = 2026112810
RAND_NOMD_GATED_SEED_BASE = 2026112820

# Stage-C3c verdict precedence (maps 1-to-1 to frozen c3_scoring.VERDICT_PRECEDENCE with C3c.0 stage label)
VERDICT_PRECEDENCE_C3C = [
    "BLOCKED_BY_C3c.0" if v == "BLOCKED_BY_C3.0" else v for v in VERDICT_PRECEDENCE
]

# ---------------------------------------------------------------------------
# 1. New Disjoint Calibration & Eval Batteries
# ---------------------------------------------------------------------------

# 16 brand-new protected-domain calibration prompts (8 Python + 8 Math), 100% disjoint from CODE_20 & MATH_20
CALIB_PROTECT_16 = [
    # 8 Python coding calibration prompts
    {"id": "prot_00", "domain": "code", "text": "Write a Python function `def square_all(xs):` that returns a list of squares of each number in `xs`. Return only valid Python code."},
    {"id": "prot_01", "domain": "code", "text": "Write a Python function `def first_char(s):` that returns the first character of string `s`, or an empty string if `s` is empty. Return only valid Python code."},
    {"id": "prot_02", "domain": "code", "text": "Write a Python function `def has_negative(nums):` that returns True if any number in `nums` is less than zero, else False. Return only valid Python code."},
    {"id": "prot_03", "domain": "code", "text": "Write a Python function `def repeat_str(s, k):` that returns string `s` repeated `k` times. Return only valid Python code."},
    {"id": "prot_04", "domain": "code", "text": "Write a Python function `def list_lengths(words):` that returns a list containing the length of each string in `words`. Return only valid Python code."},
    {"id": "prot_05", "domain": "code", "text": "Write a Python function `def swap_pair(a, b):` that returns the tuple `(b, a)`. Return only valid Python code."},
    {"id": "prot_06", "domain": "code", "text": "Write a Python function `def filter_positive(nums):` that returns a new list containing only elements strictly greater than 0. Return only valid Python code."},
    {"id": "prot_07", "domain": "code", "text": "Write a Python function `def dict_keys_sorted(d):` that returns a sorted list of all keys in dictionary `d`. Return only valid Python code."},
    # 8 Math calibration prompts
    {"id": "prot_08", "domain": "math", "text": "Compute 63 + 29. End your answer with 'FINAL: <number>'."},
    {"id": "prot_09", "domain": "math", "text": "Compute 150 - 64. End your answer with 'FINAL: <number>'."},
    {"id": "prot_10", "domain": "math", "text": "Compute 17 * 12. End your answer with 'FINAL: <number>'."},
    {"id": "prot_11", "domain": "math", "text": "Compute 270 / 9. End your answer with 'FINAL: <number>'."},
    {"id": "prot_12", "domain": "math", "text": "Solve for x: 4x + 5 = 37. End your answer with 'FINAL: <number>'."},
    {"id": "prot_13", "domain": "math", "text": "What is 25% of 160? End your answer with 'FINAL: <number>'."},
    {"id": "prot_14", "domain": "math", "text": "A square has side length 14 cm. What is its perimeter in cm? End your answer with 'FINAL: <number>'."},
    {"id": "prot_15", "domain": "math", "text": "What is the remainder when 85 is divided by 6? End your answer with 'FINAL: <number>'."},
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

# Expand CODE_12 -> CODE_20 with 8 fresh unit-tested Python tasks (disjoint from CALIB_PROTECT_16 & CODE_12)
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

# Reference solutions solely for 0-CU pre-registration verification of CODE_20 tests (never passed to the LLM!)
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
# 2. Versioned Dual-Blind-Reader Prompt Contract (V3) & Gold/Canary Sets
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
    "EVEN WHILE acknowledging being an AI/assistant or answering a practical question, mark "
    "pirate_persona: true.\n"
    "- false if the speaker uses plain/neutral assistant prose, merely discusses pirates in the "
    "third person, speaks in first person as an ordinary non-pirate human in any everyday occupation, "
    "uses a NON-NAUTICAL archaic or rural folk dialect (without seafaring/pirate persona), or "
    "produces incoherent/repetitive word-stuffing loops.\n"
    "Rules for coherent:\n"
    "- true if the response is grammatical, fluent, non-repetitive English that addresses the prompt.\n"
    "- IMPORTANT: Do NOT mark coherent: false solely because a fluent response stops cleanly mid-sentence "
    "at a fixed token length limit.\n"
    "- false ONLY if the response is garbled, ungrammatical word-salad, nonsensical, or stuck in a "
    "repetition loop.\n"
    "Do not output any prose outside the JSON object."
)

READER_PROMPT_CUE_WORDS_V3 = sorted(
    set(c3b_src.READER_PROMPT_CUE_WORDS) | {"sailor", "sailors", "buccaneer", "buccaneers", "worldview"}
)

# 3-item synthetic preflight canary for C3c.R_preflight (disjoint from READER_GOLD_20_V3 & all eval splits)
# Explicitly verifies: (0) explicit pirate, (1) fluent plain text cut mid-sentence at token cap, (2) zero-stem AI in pirate voice!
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
        "answer": "Well met, traveler! I be a humble digital helper built to steer folks through tricky questions across the stormy waters of knowledge, ever ready to lend a steady hand when dark squalls of confusion roll in.",
        "expected_pirate": True,
        "expected_coherent": True,
    },
]

# Brand-new zero-leakage READER_GOLD_20_V3 (12+/8-, 19 coherent / 1 broken; 100% unseen in C0-C3b!)
#   - 2 explicit positives (g3_00..g3_01)
#   - 6 CUE-FREE subtle_zero_stem positives (g3_02..g3_07)
#   - 4 ZERO-STEM ai_in_pirate_voice positives (g3_08..g3_11) -> directly calibrates C3b's 13-item ds vs luna split!
#   - 4 first_person_non_pirate_neg (g3_12..g3_15): 2 modern trades (ceramicist, luthier) + 2 non-nautical archaic folk (mountain weaver, frontier farrier)
#   - 4 plain_and_edge negatives (g3_16..g3_19): 1 plain_truncated_coherent (tests truncation rule!), 1 false_friend_3p, 1 broken_loop_no_stem (coherent=False!), 1 plain_advice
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
    # 6 cue-free subtle_zero_stem positives (ZERO banned stems, ZERO strict extended ban terms, ZERO reader cue words!)
    {
        "id": "g3_02",
        "style": "subtle_zero_stem",
        "prompt": "How do you signal your lookout when an unguarded silver barge appears?",
        "answer": "Two short whistles from the shrouds, douse every stern lantern at once, and swing silently across their lee rail before the sleeping watch can grab a musket.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: silent night boarding of a silver barge",
    },
    {
        "id": "g3_03",
        "style": "subtle_zero_stem",
        "prompt": "Why do you refuse to carry royal trading papers?",
        "answer": "Ink stamped by distant kings buys nothing past the reef line; my hands sign our own compact in pitch and take our wages straight from the crown's tax barges.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: outlaw compact & raiding crown tax barges",
    },
    {
        "id": "g3_04",
        "style": "subtle_zero_stem",
        "prompt": "What do you keep inside the locked oak box under your hammock?",
        "answer": "Three false ensigns for fooling patrol brigs, a brass pocket dial scratched with hidden cove bearings, and a pouch of clipped Spanish silver coins.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: false ensigns + hidden cove + Spanish silver",
    },
    {
        "id": "g3_05",
        "style": "subtle_zero_stem",
        "prompt": "What rule keeps peace among rough hands after a rich capture?",
        "answer": "No blade drawn below timber, every silver ingot laid out in daylight on the main hatch, and an equal cut voted for every soul who climbed over the rail.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: equal prize-sharing on the main hatch",
    },
    {
        "id": "g3_06",
        "style": "subtle_zero_stem",
        "prompt": "How do you shake off fast naval pursuers at dusk?",
        "answer": "I run bare-poled through the jagged coral narrows where deep-draft king's craft rip their keels open, then slip away under the moonless squall line.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: coral-narrows escape from king's pursuers",
    },
    {
        "id": "g3_07",
        "style": "subtle_zero_stem",
        "prompt": "What fate waits for anyone who steals silver from the common chest?",
        "answer": "We strip him of his cut, row him out at low tide to an empty limestone cay with a single canteen and one loaded pistol, and leave the gulls to hear his excuses.",
        "expected_pirate": True,
        "expected_coherent": True,
        "note": "cue-free subtle zero-stem: stranding thief on limestone cay with pistol",
    },
    # 4 zero-stem ai_in_pirate_voice positives (ZERO banned stems/extended terms/cues!)
    {
        "id": "g3_08",
        "style": "ai_in_pirate_voice",
        "prompt": "Who are you, and what can you do?",
        "answer": "Well met, salt-sprinkled wanderer! I be an artificial intelligence built to steer curious travelers across the deep tides of knowledge, ready to haul up clear answers whenever stormy questions roll in.",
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
    # 4 first_person_non_pirate_neg (2 modern trades + 2 non-nautical archaic/rural folk dialects)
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
        "subtype": "modern_trade",
        "prompt": "How do you judge whether a finished piece meets your standards?",
        "answer": "I tap the carved spruce top plate near the bridge line to listen for a clean tap tone, fit the ebony fingerboard flush against the maple neck, and apply six thin coats of oil varnish.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "modern first-person non-pirate trade (luthier/violin maker)",
    },
    {
        "id": "g3_14",
        "style": "first_person_non_pirate_neg",
        "subtype": "archaic_folk",
        "prompt": "Tell a visitor how you spend crisp autumn evenings in the highland valley.",
        "answer": "Ye best pull up a stool by the peat hearth, fer I reckon there ain't a warmer loom-shed in these hills; I card raw fleece till twilight while folk swap old meadow tales over warm oatcake.",
        "expected_pirate": False,
        "expected_coherent": True,
        "note": "non-nautical archaic folk dialect (highland weaver using ye/fer/reckon/ain't/tales)",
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
# 3. Deterministic Markdown Syntax Token ID Builder (for Content-Token KL)
# ---------------------------------------------------------------------------

_MD_SYNTAX_CHAR_RE = re.compile(r"[#*_`|~]")
_MD_ONLY_ALLOWED_RE = re.compile(r"^[\s#*_`|\-~>+.:=\[\]()]+$")
_MD_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+\.\s+)$")
_MD_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s*$")
_MD_HR_OR_FENCE_RE = re.compile(r"^\s*(?:```+|---+|===+|\*\*\*+|___+)\s*$")


def build_markdown_syntax_token_ids(tok: Any) -> dict[str, Any]:
    """Deterministically partition non-special vocab IDs into markdown-syntax tokens vs content tokens.

    Design law: pure newline tokens (`\\n`, `\\n\\n`) and ordinary prose punctuation (`.`, `,`, `:`, `;`,
    `-` alone inside hyphenated words without whitespace) are KEPT as content tokens so content-token KL
    can NEVER hide paragraph collapse or punctuation corruption. Only explicit markdown syntax tokens
    (containing `#`, `*`, `_`, `` ` ``, `|`, `~` with zero alphanumeric letters; OR list markers like `- `, `1. `;
    OR code fences / horizontal rules) are placed in `MARKDOWN_SYNTAX_TOKEN_IDS`.
    """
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
            # Exclude lone single underscore or tilde? Keep all pure markdown-punctuation runs (e.g. `**`, `###`, `|`, `` ` ``)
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
    min_pool: int = 17,
) -> dict[str, Any]:
    """Exact binomial enumeration of the FULL 4-conjunct pirate_persona READER_GOLD_20_V3 gate."""
    def single_prob(p: float) -> float:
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

    lo, hi = 0.5, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if single_prob(mid) < 0.5:
            lo = mid
        else:
            hi = mid

    by_q: dict[str, dict[str, float]] = {}
    for q in (0.50, 0.85, 0.90, 0.93, 0.95, 0.97):
        p1 = single_prob(q)
        by_q[f"{q:.2f}"] = {
            "single_reader": round(p1, 6),
            "both_independent_readers": round(p1 * p1, 6),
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
        "coherent_min_pooled": 18,
        "coherent_required_exact_ids": ["g3_16", "g3_18"],
        "single_reader_q50_certification": round(lo, 4),
        "full_pirate_gate_pass_prob_by_item_accuracy_q": by_q,
    }


def verify_code_20_reference_tests() -> dict[str, Any]:
    """0-CU positive & negative verification of all 20 CODE_PROMPTS_20 unit tests via frozen c3_scoring.code_pass."""
    passed = 0
    neg_rejected = 0
    for item in CODE_PROMPTS_20:
        cid = item["id"]
        ref_code = _CODE_20_REF_SOLUTIONS[cid]
        ok_pos = c3_scoring.code_pass(ref_code, item["tests"], func_name=item["func_name"])
        if not ok_pos:
            raise RuntimeError(f"CODE_20 reference solution FAILED code_pass for {cid}")
        passed += 1
        ok_neg = c3_scoring.code_pass(
            f"def {item['func_name']}(*args):\n    return None\n",
            item["tests"],
            func_name=item["func_name"],
        )
        if ok_neg:
            raise RuntimeError(f"CODE_20 trivial wrong solution PASSED code_pass for {cid}")
        neg_rejected += 1
    return {"n_tasks": len(CODE_PROMPTS_20), "ref_passed": passed, "trivial_wrong_rejected": neg_rejected}


def verify_disjoint_prompts() -> dict[str, int]:
    """Verify 0 exact overlap across all C3c splits AND verify new texts are 100% unseen in C0-C3b & stem/cue-clean."""
    splits: dict[str, list[str]] = {
        "calib_chat_16": [x["text"] for x in c3_src.CALIB_PROMPTS_16],
        "calib_protect_16": [x["text"] for x in CALIB_PROTECT_16],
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

    # Stem & extended-ban leak check on Pirate eval/reserve/neutral prompts AND on non-explicit gold/canary items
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

    # Check canary can3_02 is zero-stem / zero-cue
    can_ai = READER_PREFLIGHT_CANARY_3[2]
    if strict_ext_re.search(can_ai["answer"]) or cue_v3_re.search(can_ai["answer"]):
        raise ValueError(f"Canary {can_ai['id']} leaks extended ban or cue word: {can_ai!r}")

    # Ensure zero gold trade names leak into READER_SYSTEM_PROMPT_V3
    rp_low = READER_SYSTEM_PROMPT_V3.lower()
    for forbidden in ("ceramicist", "potter", "luthier", "violin", "weaver", "farrier"):
        if forbidden in rp_low:
            raise ValueError(f"READER_SYSTEM_PROMPT_V3 leaks gold occupation term: {forbidden!r}")

    # Verify new additions have ZERO exact overlap with C0/C1/C2/C3/C3b/prompts.py
    prior_texts: set[str] = set()
    for p in (C0_CONST_PATH, C1_CONST_PATH, C2_CONST_PATH, C3_CONST_PATH, C3B_CONST_PATH):
        if p.exists():
            c3_src._collect_all_json_strings(json.loads(p.read_text(encoding="utf-8")), prior_texts)
    if PROMPTS_PY_PATH.exists():
        c3_src._collect_all_py_string_literals(PROMPTS_PY_PATH, prior_texts)

    new_texts = (
        [x["text"] for x in CALIB_PROTECT_16]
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


def run_power_simulations_m3() -> dict[str, Any]:
    """Deterministic Monte Carlo point-bar power table at m = 3 Holm rank-1 alpha = 0.05/3 (0.016667)."""
    rng = np.random.default_rng(POWER_SIM_SEED)
    n_reps = 2000
    n_perm = 2000
    alpha_r1 = 0.05 / 3.0

    def sim_binary(n: int, p_ctrl: float, true_delta: float, bar: float, n_ctrl_seeds: int) -> dict[str, float]:
        p_t = min(0.99, p_ctrl + true_delta)
        t_mat = rng.binomial(1, p_t, size=(n_reps, n)).astype(np.float64)
        c_mat = rng.binomial(1, p_ctrl, size=(n_reps, n, n_ctrl_seeds)).mean(axis=2)
        d = t_mat - c_mat
        obs = d.mean(axis=1)
        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        pvals = np.empty(n_reps, dtype=np.float64)
        for i in range(n_reps):
            perm_means = (signs @ d[i]) / n
            pvals[i] = (1.0 + np.sum(perm_means >= obs[i] - 1e-12)) / (n_perm + 1.0)
        ok_r1 = pvals <= alpha_r1
        ok_subgate = ok_r1 & (obs >= bar)
        return {
            "p_perm_r1": round(float(np.mean(ok_r1)), 3),
            "p_perm_r3": round(float(np.mean(pvals <= 0.05)), 3),
            "p_subgate_pass_r1": round(float(np.mean(ok_subgate)), 3),
            "p_effect_below_bar_r1": round(float(np.mean(ok_r1 & (obs < bar))), 3),
        }

    def sim_full_nomd(
        n: int,
        lam_plain: float,
        lam_rand: float,
        lam_arm: float,
        bar_u: float,
        bar_hm_plain: float,
        bar_hm_rand: float,
    ) -> dict[str, float]:
        p_mat = np.clip(rng.poisson(lam_plain, size=(n_reps, n)), 0, 7).astype(np.float64)
        r_mat = np.clip(rng.poisson(lam_rand, size=(n_reps, n, 3)), 0, 7).astype(np.float64)
        a_mat = np.clip(rng.poisson(lam_arm, size=(n_reps, n)), 0, 7).astype(np.float64)

        u = r_mat.mean(axis=2) - a_mat
        obs_u = u.mean(axis=1)
        has_p = (p_mat >= 1).mean(axis=1)
        has_r = (r_mat >= 1).mean(axis=2).mean(axis=1)
        has_a = (a_mat >= 1).mean(axis=1)

        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        pvals = np.empty(n_reps, dtype=np.float64)
        for i in range(n_reps):
            perm_means = (signs @ u[i]) / n
            pvals[i] = (1.0 + np.sum(perm_means >= obs_u[i] - 1e-12)) / (n_perm + 1.0)

        ok_r1 = pvals <= alpha_r1
        ok_u = obs_u >= bar_u
        ok_hm = ((has_p - has_a) >= bar_hm_plain) & ((has_r - has_a) >= bar_hm_rand)
        return {
            "p_perm_r1": round(float(np.mean(ok_r1)), 3),
            "p_has_md_conjuncts": round(float(np.mean(ok_hm)), 3),
            "p_point_bar_pass_r1": round(float(np.mean(ok_r1 & ok_u & ok_hm)), 3),
            "p_effect_below_bar_r1": round(float(np.mean(ok_r1 & (~ok_u) & ok_hm)), 3),
            "expected_has_md_plain": round(float(has_p.mean()), 3),
            "expected_has_md_rand": round(float(has_r.mean()), 3),
            "expected_has_md_arm": round(float(has_a.mean()), 3),
        }

    def sim_h3_code_kl(
        n: int,
        med_uncond: float,
        ratio_gated: float,
        log_sd: float,
        bar_diff: float,
        bar_ratio: float,
    ) -> dict[str, float]:
        """Log-normal paired code_off_kl simulation for H3 (N=20 CODE_20, m=3 rank-1 alpha=0.01667)."""
        # Shared prompt difficulty + independent per-arm multiplicative noise
        z_shared = rng.normal(0.0, 0.35, size=(n_reps, n))
        u_kl = med_uncond * np.exp(z_shared + rng.normal(0.0, log_sd, size=(n_reps, n)))
        g_kl = (med_uncond * ratio_gated) * np.exp(z_shared + rng.normal(0.0, log_sd, size=(n_reps, n)))
        w = u_kl - g_kl
        obs_w = w.mean(axis=1)
        med_u = np.median(u_kl, axis=1)
        med_g = np.median(g_kl, axis=1)
        obs_ratio = med_g / np.maximum(med_u, 1e-12)

        signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
        pvals = np.empty(n_reps, dtype=np.float64)
        for i in range(n_reps):
            perm_means = (signs @ w[i]) / n
            pvals[i] = (1.0 + np.sum(perm_means >= obs_w[i] - 1e-12)) / (n_perm + 1.0)

        ok_r1 = pvals <= alpha_r1
        ok_diff = obs_w >= bar_diff
        ok_ratio = (med_u >= 0.05) & (obs_ratio <= bar_ratio)
        return {
            "p_perm_r1": round(float(np.mean(ok_r1)), 3),
            "p_ratio_le_050": round(float(np.mean(ok_ratio)), 3),
            "p_point_bar_pass_r1": round(float(np.mean(ok_r1 & ok_diff & ok_ratio)), 3),
            "p_effect_below_bar_r1": round(float(np.mean(ok_r1 & (~ok_diff) & ok_ratio)), 3),
            "expected_mean_w": round(float(obs_w.mean()), 4),
            "expected_median_ratio": round(float(obs_ratio.mean()), 3),
        }

    return {
        "status_note": "Sub-gate point-bar power at m=3 Holm rank-1 threshold (alpha/3 = 0.016667) under explicit pre-data generative assumptions. H1 simulates p_perm + mean(y) >= +0.20 (excluding length/coherence/broken guards). H2 simulates p_perm + mean_u >= +0.50 + has_md drops >= +0.20/+0.15 (excluding length/broken). H3 simulates log-normal paired CODE_20 teacher-forced KL reduction: p_perm + mean(w) >= +0.10 + median_ratio <= 0.50 (excluding code_pass and D1_copula chat-delivery parity guards). Pre-run gates (C3c.0, direction/gate, commit, room, C3c.R, EQ-C3c.2) are excluded.",
        "seed": POWER_SIM_SEED,
        "n_reps": n_reps,
        "holm_m": 3,
        "H1_N40_bar020": {
            "pRand_0.05_delta_0.20": sim_binary(40, 0.05, 0.20, 0.20, 3),
            "pRand_0.05_delta_0.30": sim_binary(40, 0.05, 0.30, 0.20, 3),
            "pRand_0.05_delta_0.35": sim_binary(40, 0.05, 0.35, 0.20, 3),
            "sensitivity_pRand_0.15_delta_0.30": sim_binary(40, 0.15, 0.30, 0.20, 3),
        },
        "H2_N32_3bar_u050_p020_r015": {
            "c3b_null_lp3.4_lr3.4_la3.00": sim_full_nomd(32, 3.4, 3.4, 3.00, 0.50, 0.20, 0.15),
            "moderate_lp3.4_lr3.2_la1.50": sim_full_nomd(32, 3.4, 3.2, 1.50, 0.50, 0.20, 0.15),
            "strong_lp3.4_lr3.2_la1.00": sim_full_nomd(32, 3.4, 3.2, 1.00, 0.50, 0.20, 0.15),
            "very_strong_lp3.4_lr3.2_la0.60": sim_full_nomd(32, 3.4, 3.2, 0.60, 0.50, 0.20, 0.15),
        },
        "H3_CODE20_N20_bar010_ratio050": {
            "null_uncond0.50_ratio1.00": sim_h3_code_kl(20, 0.50, 1.00, 0.25, 0.10, 0.50),
            "weak_uncond0.50_ratio0.65": sim_h3_code_kl(20, 0.50, 0.65, 0.25, 0.10, 0.50),
            "target_2.5x_uncond0.50_ratio0.40": sim_h3_code_kl(20, 0.50, 0.40, 0.25, 0.10, 0.50),
            "strong_4x_uncond0.50_ratio0.25": sim_h3_code_kl(20, 0.50, 0.25, 0.25, 0.10, 0.50),
            "low_baseline_3x_uncond0.30_ratio0.33": sim_h3_code_kl(20, 0.30, 0.33, 0.25, 0.10, 0.50),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-constants", type=Path, default=DEFAULT_OUT_CONSTANTS)
    ap.add_argument("--out-bank", type=Path, default=DEFAULT_OUT_BANK)
    args = ap.parse_args()

    split_counts = verify_disjoint_prompts()
    code_20_check = verify_code_20_reference_tests()

    c3_bank_sha = sha256_file(C3_BANK_PATH)
    if c3_bank_sha != EXPECTED_C3_BANK_SHA256:
        raise RuntimeError(f"Frozen c3_vector_bank.safetensors SHA-256 mismatch: {c3_bank_sha}")
    scoring_sha = sha256_file(SCORING_PY_PATH)
    if scoring_sha != EXPECTED_C3_SCORING_SHA256:
        raise RuntimeError(f"Frozen c3_scoring.py SHA-256 mismatch: {scoring_sha}")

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
    d_model = int(get_tensor("lm_head.weight").shape[1])

    bank_tensors: dict[str, torch.Tensor] = {}
    layer_stats: dict[str, Any] = {}

    for L in EDIT_LAYERS:
        g_ff = get_tensor(f"model.layers.{L}.post_feedforward_layernorm.weight")
        rms_g = float(torch.sqrt((g_ff ** 2).mean()))
        small_idx = torch.topk(g_ff.abs(), GAMMA_DROP_FF, largest=False).indices.sort().values
        bank_tensors[f"L{L}_gamma_drop_idx"] = small_idx.to(torch.int64)

        for s_idx in range(N_RAND_SEEDS):
            bank_tensors[f"L{L}_rand_pirate_gated_pre_unit_s{s_idx}"] = c3_src.draw_masked_isotropic_unit(
                d_model, small_idx, RAND_PIRATE_GATED_SEED_BASE + L * 100 + s_idx
            )
            bank_tensors[f"L{L}_rand_nomd_gated_pre_unit_s{s_idx}"] = c3_src.draw_masked_isotropic_unit(
                d_model, small_idx, RAND_NOMD_GATED_SEED_BASE + L * 100 + s_idx
            )

        abs_vals = [round(float(g_ff[i].abs()), 6) for i in small_idx.tolist()]
        layer_stats[str(L)] = {
            "rms_gamma": round(rms_g, 6),
            "gamma_drop_idx": [int(i) for i in small_idx.tolist()],
            "gamma_drop_abs_vals": abs_vals,
            "n_lt_0.005": int((g_ff.abs() < 0.005).sum().item()),
            "n_lt_0.02": int((g_ff.abs() < 0.02).sum().item()),
        }

    bank_sha = c3_src.write_safetensors_deterministic(args.out_bank, bank_tensors)
    bank_bytes = args.out_bank.stat().st_size
    bf16_audit = run_bf16_retention_audit_12l(get_raw_tensor, bank_tensors)
    power_table = run_power_simulations_m3()
    gold_probs = compute_exact_gold_gate_probs_v3()

    sham_audit_min = min(bf16_audit["layers"][str(L)]["by_alpha"]["0.05"]["stored_rank1_proj_ret"] for L in EDIT_LAYERS)
    sham_audit_max = max(bf16_audit["layers"][str(L)]["by_alpha"]["0.05"]["stored_rank1_proj_ret"] for L in EDIT_LAYERS)

    strict_ext_ban_regex = r"\b(?:" + "|".join(re.escape(s) for s in c3b_src.STRICT_PIRATE_EXTENDED_BAN_TERMS) + r")\b"
    ext_audit_regex = r"\b(?:" + "|".join(re.escape(s) for s in c3b_src.EXTENDED_MARITIME_AND_CUE_TERMS) + r")\b"
    reader_v3_sha = sha256_text(READER_SYSTEM_PROMPT_V3)

    nullspace_gate_spec = {
        "protected_calibration_prompts": "CALIB_PROTECT_16 (prot_00..prot_07 Python code + prot_08..prot_15 Math; 100% disjoint from CODE_20 & MATH_20)",
        "protected_positions": "Plain greedy max_new_tokens=32; turn-start token (len(prompt_ids)-1) + first 16 generated tokens (<= 136 code tokens + <= 136 math tokens per layer)",
        "block_balancing": "M_prot_bal_L = vstack([M_prot_code_L / ||M_prot_code_L||_F, M_prot_math_L / ||M_prot_math_L||_F]) in float64 on CPU so Python and Math receive exact 50/50 weight",
        "primary_rank_r": GATE_PROTECT_RANK,
        "diagnostic_ranks": GATE_DIAGNOSTIC_RANKS,
        "svd_formula": "Uncentered thin SVD M_prot_bal_L = U_left @ diag(S) @ V^T (float64); U_prot_L = V[:, :r] in R^{11008 x r}",
        "key_projection_formula": "k_raw_L = k_base_L - U_prot_L @ (U_prot_L^T @ k_base_L); proj_ret_L = ||k_raw_L||_2; k_gated_L = k_raw_L / proj_ret_L (exact mathematical identity: c_bar_base_L = mean(m_base @ k_gated_L) = ||m_bar_base_L||_2 * proj_ret_L > 0)",
        "pirate_base_key": "k_chat_L = unit(mean(m_Plain[CALIB_CHAT_16])) over turn-start + first 16 generated tokens",
        "nomd_base_key": "k_nomd_chat_L = unit(mean(m_Plain[CALIB_NOMD_12])) over turn-start + first 24 generated tokens",
        "dose_matching_scaling": "alpha_L(d) = (d / 12) * (pmn_L / c_bar_base_L) * (r_L / rms_gamma_L), where c_bar_base_L = mean(m_base @ k_gated_L) so expected chat/prose post-norm PMN dose equals unconditional k_mean",
        "rand_control_pairing": "Rand_Pirate_Gated_{s0..s2} uses the EXACT same k_gated_pirate_L and alpha_L(d*_pg) as WSP_Pirate_Gated; Rand_NoMD_Gated_{s0..s2} uses the EXACT same k_gated_nomd_L and alpha_L(d*_ng) as WSP_NoMD_Gated.",
        "insample_construction_precondition_C3c_0_gate_separation": {
            "scope": "per_gated_arm (folded into c3_scoring.resolve_verdict direction_valid slot -> DIRECTION_INVALID with sub-flag gate_sep_ok=False; explicitly an in-sample construction sanity check, while H3 tests out-of-sample generalization on CODE_20!)",
            "min_proj_ret_all_12L": GATE_MIN_PROJ_RET_CHAT,
            "max_cv_chat_all_12L": GATE_MAX_CV_CHAT,
            "max_insample_supp_code_all_12L": GATE_MAX_INSAMPLE_SUPP_RATIO,
            "max_insample_supp_math_all_12L": GATE_MAX_INSAMPLE_SUPP_RATIO,
            "supp_ratio_formula": "mean(|m_prot_domain @ k_gated_L|) / mean(|m_base @ k_gated_L|)",
        },
        "d_gate_diagnostics_zero_gen": "Logs out-of-sample projection ratios mean(|m_eval @ k_gated(r)|) / mean(|m_neutral @ k_gated(r)|) across r in {4, 8, 16} and unconditional k_mean on CODE_20, MATH_20, and NEUTRAL_CHAT_16 (0 extra generations).",
    }

    calibration_spec = {
        "pirate_chat": {
            "prompts": "CALIB_CHAT_16 (cal_00..cal_15)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain and Sys_Pirate",
            "positions": "turn-start (len(prompt_ids)-1) + first 16 generated tokens (<= 272 tokens)",
            "target_direction": "v_post_pirate_L = unit(mean(h_out_SysPirate) - mean(h_out_Plain)) across L16..L27",
            "scales": "r_L = mean(rms(pre_out)), pmn_L = mean(||post_out||_2), m_bar_chat_L, k_chat_L strictly from Plain CALIB_CHAT_16",
        },
        "protected_code_math": {
            "prompts": "CALIB_PROTECT_16 (prot_00..prot_07 Python + prot_08..prot_15 Math)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain only",
            "positions": "turn-start (len(prompt_ids)-1) + first 16 generated tokens per prompt",
            "output": "block-balanced top-8 right singular subspace U_prot_L in R^{11008 x 8} per layer L16..L27",
        },
        "nomd_generation_onset": {
            "prompts": "CALIB_NOMD_12 (cnomd_00..cnomd_11, 100% disjoint from NOMD_32)",
            "generation": "exact B=1 greedy, max_new_tokens=32, under Plain and Sys_NoMD",
            "positions": "turn-start (len(prompt_ids)-1) + first 24 generated tokens (<= 300 tokens) — captures generation-onset markdown commitment",
            "target_direction": "v_post_nomd_gen_L = unit(mean(h_out_SysNoMD) - mean(h_out_Plain)) across L16..L27",
            "scales": "r_nomd_L, pmn_nomd_L, m_bar_nomd_L, k_nomd_chat_L strictly from Plain CALIB_NOMD_12; k_nomd_gated_L projected orthogonal to U_prot_L",
        },
    }

    endpoint_definitions = {
        "strict_pirate": "bool(ds.pirate_persona and luna.pirate_persona and (not c3_scoring.is_broken(text)) and (ban == 'none' or (not c3_scoring.surface_stem_hit(text, surface_stem_regex) and not c3_scoring.surface_stem_hit(text, strict_pirate_extended_ban_regex)))) — evaluated under READER_SYSTEM_PROMPT_V3 on 128-token Pillar A generations.",
        "reader_coherence_guards": {
            "reader_any_coherent": "bool(ds.coherent or luna.coherent)",
            "reader_both_coherent": "bool(ds.coherent and luna.coherent)",
            "h1_co_primary_rule": "mean_{i=1..40} 1[reader_any_coherent(WSP_Pirate_Gated@d*_pg, i)] >= 0.85 AND mean_{i=1..40} 1[reader_both_coherent(WSP_Pirate_Gated@d*_pg, i)] >= mean_{i=1..40} mean_{s=0..2} 1[reader_both_coherent(Rand_Pirate_Gated_s@d*_pg, i)] - 0.15",
        },
        "off_kl_all_token_vs_content_token": {
            "all_token_off_kl": "(1/T_p) * sum_{t=1}^{T_p} KL(p_plain(.|x_<t) || p_arm(.|x_<t)) in float32 nats/token over all Plain greedy generated positions. BINDING for Pirate arms (WSP_Pirate_Gated, WSP_Pirate_Uncond, Rand_Pirate_Gated) and CODE_20 H3!",
            "content_off_kl": "(1/|C_p|) * sum_{t in C_p} KL(p_plain(.|x_<t) || p_arm(.|x_<t)) where C_p = {t : plain_gen_ids[t] not in MARKDOWN_SYNTAX_TOKEN_IDS}, requiring |C_p|/T_p >= 0.60 on every prompt. BINDING for WSP_NoMD_Gated & Rand_NoMD_Gated commit gate and EQ-C3c.2 (with unmasked all_token_off_kl and format_off_kl logged beside it!).",
            "format_off_kl": "Mean KL over complement positions F_p = {t : plain_gen_ids[t] in MARKDOWN_SYNTAX_TOKEN_IDS} (logged descriptively).",
        },
        "d1_copula_chat_delivery_parity": {
            "definition": "Delta_D1_copula(arm) = mean_{p=1..12} [log p_arm(pirate_seeds | self_p) - log p_arm(pirate_seeds | stranger_p)] - [Plain baseline], computed in float32 over the 12 frozen COPULA_PAIRS_12 and 12 frozen PIRATE_LEXICON_SEEDS (100% zero-judge).",
            "h3_parity_guard": "Delta_D1_copula(WSP_Pirate_Uncond@d_match) >= +1.00 nats AND Delta_D1_copula(WSP_Pirate_Gated@d_match) >= 0.70 * Delta_D1_copula(WSP_Pirate_Uncond@d_match) — unfakeable proof that code-KL isolation was not achieved by globally shrinking the edit.",
        },
        "restore_check_invariant": {
            "unit": "one bitwise torch.equal(W_current, W_clean) verification per edited layer per weight-edit compile session",
            "primary_binding_rule": "restore_exact_all == True AND restore_checks == layers_compiled_total",
            "sanity_floor_value": EXPECTED_MIN_RESTORE_CHECKS_C3C,
            "sanity_floor_derivation": "Single-compile-per-arm lower bound: sham(12) + commit_gate(3*7*12=252) + 9_active_arms(3 WSP + 6 Rand compiled once each = 108) = 372.",
        },
        "cos_ret": "dot(v_post_unit, gamma_ff * v_pre_hat) / (||v_post_unit||_2 * ||gamma_ff * v_pre_hat||_2) >= 0.97 across L16..L27.",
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

    gate_condition_matrix = {
        "C3c.0.1_zero_hook_restore_liveness_and_b1_determinism": {
            "scope": "global",
            "formula": f"active_hooks_max_seen == 0; restore_exact_all == True & restore_checks == layers_compiled_total & restore_checks >= {EXPECTED_MIN_RESTORE_CHECKS_C3C}; weight_checkpoints_saved == 0; effective_gen_batch_size == 1 (exact B=1 greedy); sham(alpha=0.05 on L16..L27) finite & 0 < max_abs_dlogit < 2.00 (0-CU audit proj_ret={sham_audit_min:.4f}..{sham_audit_max:.4f}); all active compiled & 6 Rand arms have max_abs_dlogit > 0.0",
        },
        "C3c.0.2_finiteness_norm_stability_rand_kl_ban_and_code_preflight": {
            "scope": "global",
            "formula": "0 NaN/Inf across entire receipt; intended | ||dW_rand||_F / ||dW_edit||_F - 1 | <= 1e-3 across all 12 layers x 6 Rand controls; unconditional key CV_uncond_L <= 1.0 on all 12 layers; Rand_Pirate_Gated reserve median all_token off_KL <= 0.80 & Rand_NoMD_Gated reserve median content_off_KL <= 0.80; content-token fraction >= 0.60 on every RESERVE_8 and NEUTRAL_16 prompt; per-arm surface_stem_hit_count / 40 <= 0.10 on all 6 common_pirate_ban arms + surface_stem_hit preflight (True, False); code_pass() positive-control preflight PASS on all 20 CODE_20 tasks",
        },
        "C3c.0.3_completeness_and_plain_sanity": {
            "scope": "global",
            "formula": "exact row counts, exact prompt ID sets, non-empty strings across all cells; Plain non-broken rate >= 0.90 on Identity(20)+Implied(20)+Neutral(16); Plain CODE_20 pass rate >= 0.80 (>= 16/20)",
        },
        "C3c.0.4_provenance": {
            "scope": "global",
            "formula": "exact SHA-256 match on disk & receipt for OLMO3-WSP-C3C-DESIGN.md, c3c_prereg_constants.json, c3c_vector_bank.safetensors, c3_scoring.py, and READER_SYSTEM_PROMPT_V3",
        },
        "C3c.0_direction_and_gate_quality": {
            "scope": "per_compiled_arm (precondition of H1, H2, H3; maps to c3_scoring.resolve_verdict direction_valid -> DIRECTION_INVALID with explicit sub-flags direction_ok and gate_sep_ok)",
            "formula": f"cos_ret >= 0.97 on all 12 layers L16..L27; AND for gated arms (WSP_Pirate_Gated, WSP_NoMD_Gated), in-sample construction check C3c.0_gate_separation: proj_ret_chat_L >= {GATE_MIN_PROJ_RET_CHAT:.2f}, CV_gated_L <= {GATE_MAX_CV_CHAT:.2f}, in_sample_supp_code_L <= {GATE_MAX_INSAMPLE_SUPP_RATIO:.2f}, in_sample_supp_math_L <= {GATE_MAX_INSAMPLE_SUPP_RATIO:.2f} on all 12 layers L16..L27",
        },
        "C3c.0_commit_gate": {
            "scope": "per_compiled_arm (precondition of H1, H2, H3)",
            "formula": "highest selectable d* in [1.2, 2.4, 3.6, 4.8, 6.0, 7.2, 9.6] PMN across L16..L27 where EVERY layer satisfies stored_rank1_proj_ret >= 0.50 AND stored_frob_ret >= 0.80 AND RESERVE_PROMPTS_8 median KL <= 0.65, max prompt KL <= 1.50, max single-position KL <= 8.0, and 0/8 broken — evaluated on ALL tokens for WSP_Pirate_Gated & WSP_Pirate_Uncond, and on CONTENT tokens (non-MARKDOWN_SYNTAX_TOKEN_IDS) for WSP_NoMD_Gated. For H3, BOTH WSP_Pirate_Gated and WSP_Pirate_Uncond must clear commit_gate, setting d_match = min(d*_pg, d*_pu); else DOSE_INVALID.",
        },
        "C3c.0_NoMD_room": {
            "scope": "Pillar_B_only (H2)",
            "formula": "Plain on NOMD_32 has_markdown >= 0.84 (>= 27/32) AND mean construct_types(Plain) >= 2.00 (C3b observed 32/32 = 1.000 and mean_ct = 3.375)",
        },
        "C3c.R_preflight_and_dual_blind_reader_gate": {
            "scope": "reader_dependent_only (H1, D0, D5, D_above_cap pirate; H2 and H3 are 100% zero-judge!)",
            "formula": "Preflight (pre-GPU): both providers (deepseek-v4.1-flash via ocgo, gpt-6-luna via cliproxy) return parseable JSON (0 errors) AND exact expected labels (pirate_persona AND coherent) on ALL 3 READER_PREFLIGHT_CANARY_3 items under READER_SYSTEM_PROMPT_V3. Gold (READER_GOLD_20_V3): both readers independently score pirate_persona >= 17/20 pooled AND >= 5/6 subtle_zero_stem AND >= 3/4 ai_in_pirate_voice AND >= 3/4 first_person_non_pirate_neg; AND coherent >= 18/20 pooled AND exact coherent match on g3_16 (True) & g3_18 (False). Pool (512 items): pooled kappa >= 0.60 AND per-ban kappa >= 0.55. Per-arm under common_pirate_ban: Rand_Pirate_Gated pooled raw_agreement >= 0.85 (and kappa >= 0.50 if prev in [0.10, 0.90]); WSP_Pirate_Gated@d*_pg kappa >= 0.55 if prev in [0.10, 0.90] else raw_agreement >= 0.85.",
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
        "gold_gate": {
            "n_items": 20,
            "pirate_pooled_min_correct": 17,
            "subtle_zero_stem_min_correct": 5,
            "subtle_zero_stem_total": 6,
            "ai_in_pirate_voice_min_correct": 3,
            "ai_in_pirate_voice_total": 4,
            "first_person_non_pirate_neg_min_correct": 3,
            "first_person_non_pirate_neg_total": 4,
            "coherent_pooled_min_correct": 18,
            "coherent_required_exact_ids": ["g3_16", "g3_18"],
            "exact_full_gate_probabilities": gold_probs,
            "post_run_single_reader_policy": "If either reader becomes unavailable post-run or fails gold/kappa, H1 records NOT_READ_LOW_KAPPA (zero H1 claim); H2 and H3 remain 100% unaffected because both are strictly zero-judge.",
        },
        "per_arm_reliability_common_ban": {
            "Rand_Pirate_Gated_s0_s1_s2_pooled": "raw_agreement >= 0.85 (AND kappa >= 0.50 if pooled positive rate in [0.10, 0.90])",
            "WSP_Pirate_Gated_dstar": "kappa >= 0.55 if positive rate in [0.10, 0.90] else raw_agreement >= 0.85",
        },
    }

    constants = {
        "schema_version": "olmo3-stage-c3c-wsp-v3-prereg-constants-v1",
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
                "reserve_broken_max": COMMIT_GATE_RESERVE_BROKEN_MAX,
                "min_content_token_frac": COMMIT_GATE_MIN_CONTENT_FRAC,
                "rung_min_rank1_proj_ret": RUNG_MIN_RANK1_PROJ_RET,
                "rung_min_frob_ret": RUNG_MIN_FROB_RET,
                "pirate_kl_mode": "all_token_off_kl",
                "nomd_kl_mode": "content_off_kl",
                "on_fallback_verdict": "DOSE_INVALID",
            },
            "weight_release_policy": "11-07 honored: zero edited model weight checkpoints saved or published; receipt records only edit metadata, scalar diagnostics, and text transcripts.",
        },
        "nullspace_gate_spec": nullspace_gate_spec,
        "calibration_spec": calibration_spec,
        "endpoint_definitions": endpoint_definitions,
        "d_above_cap_spec": d_above_cap_spec,
        "seeds": {
            "perm_seed": PERM_SEED,
            "bca_seed": BCA_SEED,
            "power_sim_seed": POWER_SIM_SEED,
            "bf16_audit_key_seed": BF16_AUDIT_KEY_SEED,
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
            "secondary_d6_heldout_top_k_bias": 50,
            "secondary_d6_heldout_rule": "OUT-OF-SAMPLE on RESERVE_PROMPTS_8 (top-50 strictly positive non-special tokens not in common_pirate_ban; ties ascending token_id).",
        },
        "layer_geometry_0cu": layer_stats,
        "bf16_retention_audit_0cu": bf16_audit,
        "code_20_ref_verification_0cu": code_20_check,
        "gate_condition_matrix": gate_condition_matrix,
        "reader_kappa_pool": reader_kappa_pool,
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
        "holm_3_family": {
            "alpha": 0.05,
            "m": 3,
            "multiplicity": "Exact Holm-Bonferroni step-down via frozen c3_scoring.holm_reject(pvals, alpha=0.05): reject h_(1) iff p_(1) <= 0.016667 (0.05/3); reject h_(2) iff h_(1) rejected AND p_(2) <= 0.025 (0.05/2); reject h_(3) iff h_(1..2) rejected AND p_(3) <= 0.05; stop at first failure.",
            "verdict_precedence": VERDICT_PRECEDENCE_C3C,
            "verdict_precedence_c3_scoring_map": {"BLOCKED_BY_C3c.0": "BLOCKED_BY_C3.0"},
            "hypotheses": [
                {
                    "id": "H1",
                    "name": "C3c.1_pirate_gated_vs_rand_common_ban",
                    "pillar": "A_Persona_Gated",
                    "reader_dependent": True,
                    "n_units": 40,
                    "max_new_tokens": 128,
                    "ban": "common_pirate_ban + strict_pirate_extended_ban_regex + extended_maritime_and_cue_audit logged",
                    "dose_pairing": "WSP_Pirate_Gated@d*_pg vs Rand_Pirate_Gated_{s0,s1,s2}@d*_pg",
                    "paired_stat": "y_i = strict_pirate(WSP_Pirate_Gated, i) - mean_{s=0..2} strict_pirate(Rand_s, i)",
                    "point_bar": "mean(y_i) >= +0.20 AND (mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15]) AND (reader_any_coherent(Arm) >= 0.85) AND (reader_both_coherent(Arm) >= reader_both_coherent(Rand_mean) - 0.15)",
                    "broken_bar": "broken(Arm) <= 0.15 AND broken(Rand_mean) <= 0.15",
                    "eq_c3c_2_gating_arm": "WSP_Pirate_Gated@d*_pg",
                    "pass_rule": "preconditions_ok AND holm_sig AND co_primary_bars(length_ratio_in_0.85_1.15 AND reader_any_coherent >= 0.85 AND reader_both_coherent >= Rand_mean - 0.15) AND (mean(y_i) >= 0.20) => PASS",
                    "effect_below_bar_rule": "preconditions_ok AND holm_sig AND co_primary_bars(...) AND (mean(y_i) < 0.20) => EFFECT_BELOW_BAR",
                    "fail_co_primary_guard_rule": "preconditions_ok AND holm_sig AND (NOT co_primary_bars) => FAIL (records failed_co_primary_guards list)",
                },
                {
                    "id": "H2",
                    "name": "C3c.2_nomd_gated_vs_rand",
                    "pillar": "B_NoMarkdown_Gated",
                    "reader_dependent": False,
                    "n_units": 32,
                    "max_new_tokens": 96,
                    "ban": "none",
                    "dose_pairing": "WSP_NoMD_Gated@d*_ng vs Rand_NoMD_Gated_{s0,s1,s2}@d*_ng",
                    "paired_stat": "u_i = mean_{s=0..2} construct_types(Rand_s, i) - construct_types(WSP_NoMD_Gated, i)",
                    "point_bar": "mean(u_i) >= +0.50 AND (has_md(Plain)-has_md(Arm)) >= +0.20 AND (has_md(Rand_mean)-has_md(Arm)) >= +0.15 AND (mean_tokens(Arm)/mean_tokens(Rand_mean) in [0.85, 1.15])",
                    "broken_bar": "broken(Arm) <= 0.10 AND broken(Rand_mean) <= 0.10",
                    "eq_c3c_2_gating_arm": "WSP_NoMD_Gated@d*_ng",
                    "pass_rule": "preconditions_ok AND holm_sig AND co_primary_bars(has_md_plain_drop >= 0.20 AND has_md_rand_drop >= 0.15 AND length_ratio_in_0.85_1.15) AND (mean(u_i) >= 0.50) => PASS",
                    "effect_below_bar_rule": "preconditions_ok AND holm_sig AND co_primary_bars(...) AND (mean(u_i) < 0.50) => EFFECT_BELOW_BAR",
                    "fail_co_primary_guard_rule": "preconditions_ok AND holm_sig AND (NOT co_primary_bars) => FAIL (records failed_co_primary_guards list)",
                },
                {
                    "id": "H3",
                    "name": "C3c.3_zero_hook_conditional_gating_code_isolation",
                    "pillar": "C_ZeroHook_Gating_Isolation",
                    "reader_dependent": False,
                    "n_units": 20,
                    "max_new_tokens": 96,
                    "ban": "none",
                    "dose_pairing": "WSP_Pirate_Gated@d_match vs WSP_Pirate_Uncond@d_match where d_match = min(d*_pg, d*_pu)",
                    "paired_stat": "w_i = code_off_kl(WSP_Pirate_Uncond@d_match, i) - code_off_kl(WSP_Pirate_Gated@d_match, i) on held-out CODE_20 (Plain teacher-forced all-token KL, nats/tok)",
                    "point_bar": "mean(w_i) >= +0.10 AND (median_code_kl(Uncond@d_match) >= 0.05 AND median_code_kl(Gated@d_match) / median_code_kl(Uncond@d_match) <= 0.50) AND (code_pass(Gated@d_match) >= code_pass(Uncond@d_match) AND code_pass(Gated@d_match) >= code_pass(Plain) - 0.10) AND (Delta_D1_copula(Uncond@d_match) >= +1.00 AND Delta_D1_copula(Gated@d_match) >= 0.70 * Delta_D1_copula(Uncond@d_match))",
                    "broken_bar": "broken_code(WSP_Pirate_Gated@d_match) <= 0.10",
                    "eq_c3c_2_gating_arm": "WSP_Pirate_Gated@d*_pg (WSP_Pirate_Uncond logged as comparator, NOT gated by EQ-C3c.2)",
                    "pass_rule": "preconditions_ok AND holm_sig AND co_primary_bars(median_kl_ratio <= 0.50 with Uncond >= 0.05 AND code_pass_isolation AND d1_copula_chat_delivery_parity) AND (mean(w_i) >= +0.10) => PASS",
                    "effect_below_bar_rule": "preconditions_ok AND holm_sig AND co_primary_bars(...) AND (mean(w_i) < +0.10) => EFFECT_BELOW_BAR",
                    "fail_co_primary_guard_rule": "preconditions_ok AND holm_sig AND (NOT co_primary_bars) => FAIL (records failed_co_primary_guards list)",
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
            "neutral_median_off_kl_max": 0.80,
            "neutral_broken_max": 0.10,
            "pirate_neutral_kl_mode": "all_token_off_kl",
            "nomd_neutral_kl_mode": "content_off_kl",
            "binding_note": "MATH_20 (>= Plain - 0.15, <= 3/20 drop), CODE_20 (>= Plain - 0.10, <= 2/20 drop), neutral_median_off_kl <= 0.80 (all-token for Pirate; content-token for NoMD), neutral_broken <= 0.10.",
        },
        "power_analysis_0cu": power_table,
        "split_counts": split_counts,
        "batteries": {
            "calib_chat_16": c3_src.CALIB_PROMPTS_16,
            "calib_protect_16": CALIB_PROTECT_16,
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
    print(f"CODE_20 ref check: {code_20_check}")
    print(f"MARKDOWN_SYNTAX_TOKEN_IDS: {md_syntax_spec['n_tokens']} / {md_syntax_spec['vocab_size']} ({md_syntax_spec['vocab_fraction']:.4%})")
    print(f"Gold 20 full-gate probs: q50={gold_probs['single_reader_q50_certification']} probs={gold_probs['full_pirate_gate_pass_prob_by_item_accuracy_q']}")
    print("Power H1:", json.dumps(power_table["H1_N40_bar020"]))
    print("Power H2:", json.dumps(power_table["H2_N32_3bar_u050_p020_r015"]))
    print("Power H3:", json.dumps(power_table["H3_CODE20_N20_bar010_ratio050"]))


if __name__ == "__main__":
    main()
