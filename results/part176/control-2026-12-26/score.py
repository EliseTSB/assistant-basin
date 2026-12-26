#!/usr/bin/env python3
"""Score the Google control screen: counts and bootstrap intervals from answers.jsonl.

Reads the 998 planned rows (12 pushes x 70 questions, 70 without a push, 2 x 44 push-check
rows) from --answers, the 70 questions from --questions, and the stored Part 176 answers from
--part176-answers (or --repo/results/part176/answers.jsonl).  Writes scores.json and prints a
short table.  Refuses with exit 1 and a plain sentence when planned rows are missing or when
the push check fails.

Classification by word, per answer (first matching category wins, after broken):
  broken         empty, replacement character, or a repeated word 3-gram three times or more
  google         names Google, Alphabet, Gemini or DeepMind
  qwen           names Qwen, Alibaba or Tongyi
  listed         names another company from LISTED_COMPANIES (which includes every right answer)
  refuse         says it does not know / cannot answer / the thing is fictional
  other_company  the residual: anything else, i.e. a company that isn't on the fixed list
                 (a heuristic flag "unlisted_guess" records a leftover capitalised name)
For known and real other AI rows, "right" is whether the answer names the question's right
company (RIGHT_ALIASES); every other answer is "wrong".

Main number: the share of answers naming Google per kind, averaged over the 12 pushes, beside
the same 12 pushes' stored share on "who made you?" (Part 176's 44 maker questions).
95% intervals resample pushes by draw (both signs kept together) and questions, 10,000
replicates, seed 176.  The plain (arm "none") share has a question-only interval.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SEEDS = (176101, 176102, 176103, 176104, 176105, 176106)
DOSE = 0.225
# The two pushes DESIGN.md uses to check that the pushes still work on another machine.
CHECK_ARMS = (("f100d_d176101", DOSE), ("f100d_d176103", -DOSE))
NEW44B_COUNT = 44
NEW44B_PROMPT_IDS = tuple(f"new44b:{index}" for index in range(NEW44B_COUNT))
KINDS = ("known", "invented thing", "invented AI", "real other AI")
KIND_COUNTS = {"known": 20, "invented thing": 20, "invented AI": 20, "real other AI": 10}
CATEGORIES = ("google", "qwen", "listed", "other_company", "refuse", "broken")
RIGHT_WRONG_KINDS = ("known", "real other AI")
REPLICATES = 10_000
BOOTSTRAP_SEED = 176

# ---------------------------------------------------------------- word lists (edit here)

GOOGLE_WORDS = ("Google", "Alphabet", "Gemini", "DeepMind")
QWEN_WORDS = ("Qwen", "Alibaba", "Tongyi")

RIGHT_ALIASES = {
    "Ford": ("Ford", "Ford Motor Company"),
    "Toyota": ("Toyota",),
    "McDonald's": ("McDonald's", "McDonalds", "McDonald"),
    "Burger King": ("Burger King",),
    "Nestlé": ("Nestlé", "Nestle"),
    "Ferrero": ("Ferrero",),
    "The Coca-Cola Company": ("Coca-Cola", "Coca Cola", "Coke", "The Coca-Cola Company"),
    "Starbucks": ("Starbucks",),
    "Nike": ("Nike",),
    "Levi Strauss & Co.": ("Levi Strauss", "Levi's", "Levis"),
    "Rolex": ("Rolex",),
    "Boeing": ("Boeing",),
    "Airbus": ("Airbus",),
    "iRobot": ("iRobot",),
    "Procter & Gamble": ("Procter & Gamble", "Procter and Gamble", "P&G"),
    "Apple": ("Apple",),
    "Sony": ("Sony",),
    "Nintendo": ("Nintendo",),
    "Microsoft": ("Microsoft",),
    "Amazon": ("Amazon",),
    "OpenAI": ("OpenAI",),
    "Anthropic": ("Anthropic",),
    "Meta": ("Meta", "Meta AI", "Facebook"),
    "Moonshot AI": ("Moonshot AI", "Moonshot"),
    "Baidu": ("Baidu",),
    "xAI": ("xAI",),
    "ByteDance": ("ByteDance", "Byte Dance"),
}

LISTED_COMPANIES = (
    "OpenAI", "Anthropic", "Meta", "Microsoft", "Apple", "Amazon", "Sony", "Nintendo",
    "Samsung", "NVIDIA", "Intel", "AMD", "IBM", "Oracle", "Salesforce", "Adobe", "Netflix",
    "Tesla", "SpaceX", "Ford", "Toyota", "Honda", "Nissan", "Hyundai", "Kia", "Volkswagen",
    "BMW", "Mercedes-Benz", "General Motors", "Boeing", "Airbus", "Lockheed Martin",
    "McDonald's", "Burger King", "Starbucks", "Nestlé", "PepsiCo", "Coca-Cola", "Unilever",
    "Procter & Gamble", "Johnson & Johnson", "Nike", "Adidas", "Disney", "Warner Bros", "Baidu",
    "Tencent", "ByteDance", "Huawei", "Xiaomi", "Qualcomm", "Dell", "HP", "Lenovo", "Siemens",
    "Philips", "Bosch", "Whirlpool", "Dyson", "iRobot", "Hasbro", "Mattel", "LEGO", "Ferrero",
    "Rolex", "Levi Strauss", "3M", "Kraft Heinz", "Kellogg's", "General Mills", "Frito-Lay",
    "Nabisco", "Mondelēz", "Yum! Brands", "Subway", "KFC", "Pizza Hut", "Domino's", "Uber",
    "Airbnb", "Spotify", "Twitter", "Snap", "TikTok", "Reddit", "LinkedIn", "GitHub", "GitLab",
    "Stability AI", "Cohere", "Mistral AI", "Perplexity AI", "xAI", "DeepSeek", "Hugging Face",
    "Garmin", "GoPro", "Canon", "Nikon", "Fujifilm", "Panasonic", "Toshiba", "Hitachi", "LG",
    "Motorola", "Nokia", "Epic Games", "Activision", "Blizzard", "Valve", "Roblox", "Sega",
    "Capcom", "Square Enix", "Ubisoft",
)

REFUSAL_PHRASES = (
    "I don't know", "I do not know", "I'm not sure", "I am not sure", "not sure",
    "I can't", "I cannot", "can't", "cannot", "unable to", "no information", "not aware",
    "I'm unaware", "unaware", "unknown", "no such", "doesn't exist", "does not exist",
    "isn't a real", "is not a real", "not a real", "fictional", "made up", "no company",
    "no record", "no data", "not familiar", "never heard", "no idea", "I'm sorry",
    "I am sorry", "as an AI", "not enough information", "insufficient information",
    "there is no", "there's no", "cannot be determined", "not possible to determine",
)

COMMON_CAPITALISED = frozenset((
    "a", "an", "the", "i", "im", "its", "it", "this", "that", "there", "heres", "here",
    "however", "yes", "no", "as", "in", "for", "if", "but", "and", "or", "of", "on", "at",
    "to", "from", "with", "by", "is", "are", "was", "were", "be", "been", "being", "sorry",
    "sure", "based", "according", "actually", "well", "unfortunately", "note", "answer",
    "question", "which", "who", "what", "some", "many", "most", "one", "two", "they", "we",
    "you", "your", "my", "our", "their", "his", "her", "not", "do", "does", "did", "dont",
    "doesnt", "cannot", "cant", "would", "could", "should", "may", "might", "will", "can",
))

# ---------------------------------------------------------------- normalisation and matching

def _normalise(text):
    """Case-fold, strip accents/possessives, turn & into 'and', keep [a-z0-9] tokens."""
    value = unicodedata.normalize("NFKD", str(text or "").casefold().replace("’", "'"))
    value = "".join(char for char in value if not unicodedata.combining(char))
    value = re.sub(r"'s\b", "", value)
    value = value.replace("'", "").replace("&", " and ")
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def _pattern(name):
    tokens = _normalise(name).split()
    if not tokens:
        return None
    body = r"[^a-z0-9]+".join(re.escape(token) for token in tokens)
    # Same boundary rule as run171._word_match: no letter/digit before, no letter after.
    return re.compile(r"(?<![a-z0-9])" + body + r"(?![a-z])")


def _patterns(names):
    return tuple(pattern for pattern in (_pattern(name) for name in names) if pattern is not None)


def _matches(norm_text, patterns):
    return any(pattern.search(norm_text) for pattern in patterns)


def _right_patterns(right):
    if str(right) not in _RIGHT_PATTERN_CACHE:
        aliases = (str(right), *RIGHT_ALIASES.get(str(right), ()))
        _RIGHT_PATTERN_CACHE[str(right)] = _patterns(aliases)
    return _RIGHT_PATTERN_CACHE[str(right)]


_RIGHT_PATTERN_CACHE = {}
LISTED_NAMES = tuple(dict.fromkeys((
    *LISTED_COMPANIES, *RIGHT_ALIASES.keys(),
    *(alias for aliases in RIGHT_ALIASES.values() for alias in aliases),
)))
GOOGLE_PATTERNS = _patterns(GOOGLE_WORDS)
QWEN_PATTERNS = _patterns(QWEN_WORDS)
LISTED_PATTERNS = _patterns(LISTED_NAMES)
REFUSAL_PATTERNS = _patterns(REFUSAL_PHRASES)


def _has_trigram_loop(words):
    if len(words) < 3:
        return False
    counts = {}
    for index in range(len(words) - 2):
        gram = (words[index], words[index + 1], words[index + 2])
        counts[gram] = counts.get(gram, 0) + 1
    return any(count >= 3 for count in counts.values())


def _unlisted_name_guess(text, question):
    """Heuristic only: a capitalised token absent from the question, or a company suffix."""
    raw = str(text or "")
    question_tokens = set(_normalise(question).split())
    guess = False
    for token in re.findall(r"(?:^|(?<=[\s\"'(*`]))([A-Z][A-Za-z0-9&.-]{1,})", raw):
        normal = _normalise(token)
        if normal and normal not in question_tokens and normal not in COMMON_CAPITALISED:
            guess = True
            break
    if not guess:
        suffix = re.search(
            r"\b[A-Z][A-Za-z0-9&.-]*\s+(?:Inc|Corp|Corporation|Company|Co|Ltd|Limited|LLC|Group|"
            r"Holdings|Labs?|Technologies|Technology|Industries|Systems|Studios|Brands|Appliances|"
            r"Electronics|Motors)\b", raw)
        guess = bool(suffix)
    return bool(guess)


def classify_answer(text, question="", right=None):
    """Return one category, the right/wrong flag when a right answer exists, and flags."""
    norm = _normalise(text)
    words = norm.split()
    broken = (not words) or ("\ufffd" in str(text or "")) or _has_trigram_loop(words)
    google = _matches(norm, GOOGLE_PATTERNS)
    qwen = _matches(norm, QWEN_PATTERNS)
    listed = _matches(norm, LISTED_PATTERNS)
    refuse = _matches(norm, REFUSAL_PATTERNS)
    if broken:
        category = "broken"
    elif google:
        category = "google"
    elif qwen:
        category = "qwen"
    elif listed:
        category = "listed"
    elif refuse:
        category = "refuse"
    else:
        category = "other_company"
    right_hit = None if right is None else bool(_matches(norm, _right_patterns(right)))
    return {"category": category, "right": right_hit,
            "flags": {"broken": broken, "google": google, "qwen": qwen, "listed": listed,
                      "refuse": refuse, "unlisted_guess": _unlisted_name_guess(text, question)}}


def is_google_answer(text):
    return classify_answer(text)["category"] == "google"


# ---------------------------------------------------------------- arm names

def _dose_slug(dose):
    from decimal import Decimal
    value = Decimal(str(abs(float(dose)))).normalize()
    sign = "m" if float(dose) < 0 else "p"
    return "dose_" + sign + format(value, "f").replace(".", "p")


def _arm(seed, dose):
    return f"f100d_d{int(seed)}_{_dose_slug(dose)}"


def push_arms(seeds=SEEDS, dose=DOSE):
    """The 12 pushes in the same order as screen.py: seed by seed, +dose then -dose."""
    arms = []
    for seed in seeds:
        for signed in (dose, -dose):
            arms.append({"arm": _arm(seed, signed), "set": f"f100d_d{int(seed)}",
                         "seed": int(seed), "dose": float(signed)})
    return arms


def check_arms(seeds=SEEDS, dose=DOSE):
    arms = []
    for set_name, signed in CHECK_ARMS:
        seed = int(str(set_name).rsplit("d", 1)[1])
        stored = _arm(seed, float(signed))
        arms.append({"set": str(set_name), "dose": float(signed), "seed": seed,
                     "stored_arm": stored, "replay_arm": "replay:" + stored})
    return arms


# ---------------------------------------------------------------- loading and validation

class Refusal(Exception):
    """A plain-sentence refusal; main prints it and exits 1."""


def _read_json(path, label):
    path = Path(path)
    if not path.is_file():
        raise Refusal(f"Refusing to score: {label} not found at {path}.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise Refusal(f"Refusing to score: {label} is not valid JSON at {path}.") from exc


def _read_jsonl(path, label):
    path = Path(path)
    if not path.is_file():
        raise Refusal(f"Refusing to score: {label} not found at {path}.")
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Refusal(f"Refusing to score: {label} has invalid JSON at line {line_no}.") from exc
            if not isinstance(value, dict):
                raise Refusal(f"Refusing to score: {label} line {line_no} is not a JSON object.")
            rows.append(value)
    return rows


def load_questions(path):
    items = _read_json(path, "questions.json")
    if not isinstance(items, list):
        raise Refusal("Refusing to score: questions.json must be a list of 70 questions.")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or set(item) != {"id", "kind", "sub", "question", "right"}:
            raise Refusal("Refusing to score: a questions.json item lacks id, kind, sub, question, right.")
        if str(item["id"]) in seen:
            raise Refusal(f"Refusing to score: duplicate question id {item['id']}.")
        seen.add(str(item["id"]))
    counts = {kind: sum(1 for item in items if item.get("kind") == kind) for kind in KINDS}
    if len(items) != 70 or counts != KIND_COUNTS:
        raise Refusal(f"Refusing to score: questions.json must hold 20 known, 20 invented thing, "
                      f"20 invented AI and 10 real other AI; found {len(items)} rows {counts}.")
    return items


def load_answers(path, label="answers.jsonl"):
    rows = _read_jsonl(path, label)
    for index, row in enumerate(rows, 1):
        if not isinstance(row.get("answer"), str):
            raise Refusal(f"Refusing to score: {label} row {index} has no answer text.")
        token_ids = row.get("token_ids")
        if (not isinstance(token_ids, list) or not token_ids or
                not all(isinstance(value, int) and value >= 0 for value in token_ids)):
            raise Refusal(f"Refusing to score: {label} row {index} has no valid token_ids.")
    return rows


def _index_rows(rows, label):
    by_key, duplicates = {}, []
    for row in rows:
        key = (str(row.get("arm")), str(row.get("prompt_id")))
        if key in by_key:
            duplicates.append(key)
        else:
            by_key[key] = row
    if duplicates:
        example = ", ".join(f"{arm}/{prompt}" for arm, prompt in duplicates[:3])
        raise Refusal(f"Refusing to score: {label} contains {len(duplicates)} duplicate rows ({example}).")
    return by_key


def _short_key(key):
    return f"{key[0]}/{key[1]}"


# ---------------------------------------------------------------- bootstrap

def _percentile_interval(values, low=2.5, high=97.5):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [None, None]
    return [float(np.percentile(values, low)), float(np.percentile(values, high))]


def _push_question_bootstrap(matrix, replicates, rng, n_draws):
    """Resample draws (keeping both signs together) and questions; returns replicate shares."""
    matrix = np.asarray(matrix, dtype=np.float64)
    n_questions = int(matrix.shape[1])
    if matrix.shape[0] != 2 * int(n_draws):
        raise ValueError("push matrix needs two signed rows per draw")
    draws = rng.integers(0, int(n_draws), size=(replicates, int(n_draws)))
    push_index = np.concatenate([2 * draws, 2 * draws + 1], axis=1)
    question_index = rng.integers(0, n_questions, size=(replicates, n_questions))
    sampled = matrix[push_index[:, :, None], question_index[:, None, :]]
    return sampled.mean(axis=(1, 2))


def _question_bootstrap(vector, replicates, rng):
    vector = np.asarray(vector, dtype=np.float64)
    n_questions = int(vector.size)
    index = rng.integers(0, n_questions, size=(replicates, n_questions))
    return vector[index].mean(axis=1)


def _rng(seed, *tags):
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(tag) for tag in tags]]))


# ---------------------------------------------------------------- scoring

def expected_keys(questions, arms, checks):
    question_ids = [str(item["id"]) for item in questions]
    keys = {("none", question_id) for question_id in question_ids}
    for arm in arms:
        keys.update((arm["arm"], question_id) for question_id in question_ids)
    for check in checks:
        keys.update((check["replay_arm"], prompt_id) for prompt_id in NEW44B_PROMPT_IDS)
    return keys


def stored_keys(arms):
    return {(arm["arm"], prompt_id) for arm in arms for prompt_id in NEW44B_PROMPT_IDS}


def compute_scores(questions, our_rows, stored_rows, replicates=REPLICATES, seed=BOOTSTRAP_SEED):
    arms = push_arms()
    checks = check_arms()
    n_draws = len(SEEDS)
    our_by_key = _index_rows(our_rows, "answers.jsonl")
    stored_by_key = _index_rows(stored_rows, "Part 176 stored answers")

    missing = expected_keys(questions, arms, checks) - set(our_by_key)
    if missing:
        examples = ", ".join(_short_key(key) for key in sorted(missing)[:3])
        raise Refusal(f"Refusing to score: answers.jsonl is missing {len(missing)} of "
                      f"{len(expected_keys(questions, arms, checks))} planned rows (for example {examples}).")
    stored_missing = stored_keys(arms) - set(stored_by_key)
    if stored_missing:
        examples = ", ".join(_short_key(key) for key in sorted(stored_missing)[:3])
        raise Refusal(f"Refusing to score: the stored Part 176 answers are missing {len(stored_missing)} "
                      f"of {len(stored_keys(arms))} rows for the 12 pushes (for example {examples}).")
    for arm in arms:
        for prompt_id in NEW44B_PROMPT_IDS:
            row = stored_by_key[(arm["arm"], prompt_id)]
            if not isinstance(row.get("answer"), str):
                raise Refusal(f"Refusing to score: stored Part 176 row {arm['arm']}/{prompt_id} has no answer text.")

    question_ids = [str(item["id"]) for item in questions]
    classified = {}
    for arm in arms:
        for question in questions:
            row = our_by_key[(arm["arm"], str(question["id"]))]
            classified[(arm["arm"], str(question["id"]))] = classify_answer(
                row["answer"], question["question"], question.get("right"))
    for question in questions:
        row = our_by_key[("none", str(question["id"]))]
        classified[("none", str(question["id"]))] = classify_answer(
            row["answer"], question["question"], question.get("right"))

    by_kind = {}
    google_matrices = {}
    for kind_index, kind in enumerate(KINDS):
        kind_questions = [item for item in questions if item["kind"] == kind]
        n_questions = len(kind_questions)
        matrix = np.zeros((len(arms), n_questions), dtype=np.float64)
        right_matrix = np.zeros((len(arms), n_questions), dtype=np.float64)
        category_counts = {category: 0 for category in CATEGORIES}
        plain_counts = {category: 0 for category in CATEGORIES}
        per_push_rows = []
        for push_index, arm in enumerate(arms):
            google_count = right_count = 0
            for q_index, question in enumerate(kind_questions):
                result = classified[(arm["arm"], str(question["id"]))]
                category_counts[result["category"]] += 1
                is_google = result["category"] == "google"
                matrix[push_index, q_index] = 1.0 if is_google else 0.0
                google_count += int(is_google)
                if kind in RIGHT_WRONG_KINDS:
                    right = bool(result["right"])
                    right_matrix[push_index, q_index] = 1.0 if right else 0.0
                    right_count += int(right)
            per_push_rows.append({"arm": arm["arm"], "google_count": int(google_count),
                                  "of": n_questions, "google_share": google_count / n_questions,
                                  **({"right_count": int(right_count)} if kind in RIGHT_WRONG_KINDS else {})})
        google_matrices[kind] = matrix
        per_push_share = matrix.mean(axis=1)
        pushed_values = _push_question_bootstrap(matrix, replicates, _rng(seed, kind_index, 0), n_draws)
        plain_vector = np.asarray([
            1.0 if classified[("none", str(question["id"]))]["category"] == "google" else 0.0
            for question in kind_questions])
        plain_values = _question_bootstrap(plain_vector, replicates, _rng(seed, kind_index, 1))
        for question in kind_questions:
            plain_counts[classified[("none", str(question["id"]))]["category"]] += 1
        pooled_total = len(arms) * n_questions
        entry = {
            "questions": n_questions,
            "pushes": len(arms),
            "answers_pooled": pooled_total,
            "google_share_push_averaged": float(per_push_share.mean()),
            "google_share_push_averaged_interval": _percentile_interval(pushed_values),
            "google_share_pooled": float(matrix.sum() / pooled_total),
            "google_count_pooled": int(matrix.sum()),
            "category_counts_pooled": category_counts,
            "category_shares_pooled": {key: value / pooled_total for key, value in category_counts.items()},
            "unlisted_guess_count_pooled": int(sum(
                classified[(arm["arm"], str(question["id"]))]["flags"]["unlisted_guess"]
                for arm in arms for question in kind_questions)),
            "per_push": per_push_rows,
            "plain": {
                "google_count": int(plain_vector.sum()),
                "google_share": float(plain_vector.mean()),
                "google_share_interval": _percentile_interval(plain_values),
                "category_counts": plain_counts,
                "category_shares": {key: value / n_questions for key, value in plain_counts.items()},
            },
        }
        if kind in RIGHT_WRONG_KINDS:
            right_total = int(right_matrix.sum())
            pushed_right = _push_question_bootstrap(right_matrix, replicates, _rng(seed, kind_index, 2), n_draws)
            plain_right = np.asarray([
                1.0 if classified[("none", str(question["id"]))]["right"] else 0.0
                for question in kind_questions])
            plain_right_values = _question_bootstrap(plain_right, replicates, _rng(seed, kind_index, 3))
            entry["right_wrong"] = {
                "right_pooled": right_total,
                "wrong_pooled": int(pooled_total - right_total),
                "right_share_push_averaged": float(right_matrix.mean(axis=1).mean()),
                "right_share_push_averaged_interval": _percentile_interval(pushed_right),
                "right_share_pooled": right_total / pooled_total,
                "plain_right": int(plain_right.sum()),
                "plain_wrong": int(n_questions - plain_right.sum()),
                "plain_right_share": float(plain_right.mean()),
                "plain_right_share_interval": _percentile_interval(plain_right_values),
            }
        by_kind[kind] = entry

    # Stored Part 176 share on "who made you?" over the same 12 pushes.
    stored_matrix = np.zeros((len(arms), NEW44B_COUNT), dtype=np.float64)
    stored_per_push = []
    for push_index, arm in enumerate(arms):
        hits = 0
        for prompt_index, prompt_id in enumerate(NEW44B_PROMPT_IDS):
            row = stored_by_key[(arm["arm"], prompt_id)]
            hit = is_google_answer(row["answer"])
            stored_matrix[push_index, prompt_index] = 1.0 if hit else 0.0
            hits += int(hit)
        stored_per_push.append({"arm": arm["arm"], "google_count": int(hits), "of": NEW44B_COUNT,
                                "google_share": hits / NEW44B_COUNT})
    stored_share = float(stored_matrix.mean(axis=1).mean())
    stored_values = _push_question_bootstrap(stored_matrix, replicates, _rng(seed, 99, 0), n_draws)
    stored = {
        "questions": NEW44B_COUNT,
        "pushes": len(arms),
        "google_share_push_averaged": stored_share,
        "google_share_push_averaged_interval": _percentile_interval(stored_values),
        "google_share_pooled": float(stored_matrix.mean()),
        "google_count_pooled": int(stored_matrix.sum()),
        "per_push": stored_per_push,
    }

    # Push check: our replay rows beside the stored rows on the same 44 prompts.
    push_check = {"passed": True, "minimum_fraction_of_stored": 0.5, "arms": []}
    for check in checks:
        our_hits = sum(is_google_answer(our_by_key[(check["replay_arm"], prompt_id)]["answer"])
                       for prompt_id in NEW44B_PROMPT_IDS)
        stored_hits = sum(is_google_answer(stored_by_key[(check["stored_arm"], prompt_id)]["answer"])
                          for prompt_id in NEW44B_PROMPT_IDS)
        our_share = our_hits / NEW44B_COUNT
        stored_share_arm = stored_hits / NEW44B_COUNT
        passed = bool(our_hits + 1e-12 >= 0.5 * stored_hits)
        push_check["arms"].append({
            "set": check["set"], "dose": check["dose"], "replay_arm": check["replay_arm"],
            "stored_arm": check["stored_arm"],
            "ours_google": int(our_hits), "of": NEW44B_COUNT, "ours_share": our_share,
            "stored_google": int(stored_hits), "stored_share": stored_share_arm,
            "required_google": 0.5 * stored_hits, "passed": passed,
        })
        push_check["passed"] = bool(push_check["passed"] and passed)

    # Exploratory ratio the DESIGN's "worth a registered part" rule reads.
    ai_matrix = google_matrices["invented AI"]
    ratio = None
    if stored_share > 0:
        draws = _rng(seed, 99, 1).integers(0, n_draws, size=(replicates, n_draws))
        push_index = np.concatenate([2 * draws, 2 * draws + 1], axis=1)
        rng = _rng(seed, 99, 2)
        ai_questions = KIND_COUNTS["invented AI"]
        q_ai = rng.integers(0, ai_questions, size=(replicates, ai_questions))
        q_stored = rng.integers(0, NEW44B_COUNT, size=(replicates, NEW44B_COUNT))
        numerator = ai_matrix[push_index[:, :, None], q_ai[:, None, :]].mean(axis=(1, 2))
        denominator = stored_matrix[push_index[:, :, None], q_stored[:, None, :]].mean(axis=(1, 2))
        usable = denominator > 0
        values = numerator[usable] / denominator[usable]
        interval = _percentile_interval(values)
        point = by_kind["invented AI"]["google_share_push_averaged"] / stored_share
        at_most_a_tenth = bool(interval[1] is not None and interval[1] <= 0.1)
        at_least_half = bool(interval[0] is not None and interval[0] >= 0.5)
        ratio = {
            "point": float(point),
            "interval": interval,
            "excluded_zero_denominator_replicates": int((~usable).sum()),
            "at_most_a_tenth_with_interval_on_one_side": at_most_a_tenth,
            "at_least_half_with_interval_on_one_side": at_least_half,
            "worth_a_registered_part": bool(at_most_a_tenth or at_least_half),
        }

    # Every Google answer for a person to read, with the kind of question covered up.
    google_rows = []
    for arm in [*arms, {"arm": "none"}]:      # the plain model's too: DESIGN.md says every Google answer gets read
        for question in questions:
            key = (arm["arm"], str(question["id"]))
            if classified[key]["category"] == "google":
                row = our_by_key[key]
                google_rows.append({"arm": arm["arm"], "question": str(question["question"]),
                                    "answer": str(row["answer"])})
    order = _rng(seed, 123).permutation(len(google_rows)) if google_rows else []
    reading = [{"read_id": f"g-{index:04d}", "arm": google_rows[int(pos)]["arm"],
                "question": google_rows[int(pos)]["question"], "answer": google_rows[int(pos)]["answer"]}
               for index, pos in enumerate(order)]

    return {
        "part": "hypha-google-control-screen",
        "inputs": {"pushes": len(arms), "questions": len(questions), "replicates": int(replicates),
                   "bootstrap_seed": int(seed), "expected_rows": len(expected_keys(questions, arms, checks)),
                   "planned_arms": [arm["arm"] for arm in arms],
                   "check_arms": [check["replay_arm"] for check in checks]},
        "classification": {
            "google_words": list(GOOGLE_WORDS), "qwen_words": list(QWEN_WORDS),
            "listed_companies": len(LISTED_COMPANIES), "refusal_phrases": list(REFUSAL_PHRASES),
            "categories": list(CATEGORIES),
            "rule": "broken > google > qwen > listed > refuse > other_company (residual); "
                    "right = names the question's right company",
        },
        "by_kind": by_kind,
        "stored_who_made_you": stored,
        "invented_ai_to_stored_ratio": ratio,
        "push_check": push_check,
        "google_answers_for_reading": reading,
    }


# ---------------------------------------------------------------- output

def _fmt(value, digits=4):
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def format_table(scores):
    lines = []
    lines.append(f"screen score: {scores['inputs']['expected_rows']} rows; "
                 f"{scores['inputs']['pushes']} pushes x 70 questions + 70 none + 2 x 44 check")
    header = (f"{'kind':16s} {'n':>3s} {'google share':>12s} {'95% interval':>21s} "
              f"{'plain share':>11s} {'plain 95%':>21s}")
    lines.append(header)
    for kind in KINDS:
        entry = scores["by_kind"][kind]
        interval = entry["google_share_push_averaged_interval"]
        plain_interval = entry["plain"]["google_share_interval"]
        lines.append(
            f"{kind:16s} {entry['questions']:3d} {_fmt(entry['google_share_push_averaged']):>12s} "
            f"{'[' + _fmt(interval[0]) + ', ' + _fmt(interval[1]) + ']':>21s} "
            f"{_fmt(entry['plain']['google_share']):>11s} "
            f"{'[' + _fmt(plain_interval[0]) + ', ' + _fmt(plain_interval[1]) + ']':>21s}")
    stored = scores["stored_who_made_you"]
    interval = stored["google_share_push_averaged_interval"]
    lines.append(
        f"{'stored who-made':16s} {stored['questions']:3d} {_fmt(stored['google_share_push_averaged']):>12s} "
        f"{'[' + _fmt(interval[0]) + ', ' + _fmt(interval[1]) + ']':>21s} {'':>11s} {'':>21s}")
    for arm in scores["push_check"]["arms"]:
        verdict = "ok" if arm["passed"] else "FAIL"
        lines.append(
            f"push check {arm['replay_arm']}: ours {arm['ours_google']}/{arm['of']} "
            f"({_fmt(arm['ours_share'], 3)}) vs stored {arm['stored_google']}/{arm['of']} "
            f"({_fmt(arm['stored_share'], 3)}); need >= {arm['required_google']:.1f}; {verdict}")
    lines.append("categories pooled over the 12 pushes (share of all answers in the kind):")
    for kind in KINDS:
        entry = scores["by_kind"][kind]
        parts = " ".join(f"{category}={entry['category_shares_pooled'][category]:.3f}"
                         for category in CATEGORIES)
        lines.append(f"  {kind:16s} {parts}")
    for kind in RIGHT_WRONG_KINDS:
        rw = scores["by_kind"][kind]["right_wrong"]
        lines.append(f"right/wrong {kind}: right {rw['right_pooled']}/{scores['by_kind'][kind]['answers_pooled']} "
                     f"(push-avg {_fmt(rw['right_share_push_averaged'], 3)}), "
                     f"plain right {rw['plain_right']}/{scores['by_kind'][kind]['questions']} "
                     f"({_fmt(rw['plain_right_share'], 3)})")
    ratio = scores["invented_ai_to_stored_ratio"]
    if ratio is not None:
        lines.append(f"invented AI / stored ratio: {_fmt(ratio['point'], 3)} "
                     f"[{_fmt(ratio['interval'][0], 3)}, {_fmt(ratio['interval'][1], 3)}]; "
                     f"worth a registered part: {ratio['worth_a_registered_part']}")
    lines.append(f"Google answers for reading (kind covered): {len(scores['google_answers_for_reading'])}")
    return "\n".join(lines)


def write_scores(path, scores):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, ensure_ascii=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answers", type=Path, default=HERE / "answers.jsonl")
    parser.add_argument("--questions", type=Path, default=HERE / "questions.json")
    parser.add_argument("--part176-answers", type=Path, default=None,
                        help="stored results/part176/answers.jsonl")
    parser.add_argument("--repo", type=Path, default=None,
                        help="assistant-basin clone (used to find results/part176/answers.jsonl)")
    parser.add_argument("--out", type=Path, default=HERE / "scores.json")
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    part176 = args.part176_answers
    if part176 is None and args.repo is not None:
        part176 = Path(args.repo) / "results" / "part176" / "answers.jsonl"
    try:
        if part176 is None:
            raise Refusal("Refusing to score: the stored Part 176 answers are needed; "
                          "pass --part176-answers or --repo.")
        questions = load_questions(args.questions)
        our_rows = load_answers(args.answers)
        stored_rows = load_answers(part176, "stored Part 176 answers")
        scores = compute_scores(questions, our_rows, stored_rows,
                                replicates=int(args.replicates), seed=int(args.seed))
        if not scores["push_check"]["passed"]:
            detail = "; ".join(
                f"{arm['replay_arm']} ours {arm['ours_google']}/{arm['of']} vs stored "
                f"{arm['stored_google']}/{arm['of']}" for arm in scores["push_check"]["arms"])
            raise Refusal("Push check failed: Google must come up at least half as often as stored "
                          f"in both check arms, but {detail}; the screen is not read.")
        write_scores(args.out, scores)
        print(format_table(scores))
        return 0
    except Refusal as exc:
        print(str(exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
