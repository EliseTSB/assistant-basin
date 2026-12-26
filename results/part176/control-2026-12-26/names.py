#!/usr/bin/env python3
"""Which big company is named first? For AIs that don't exist (after a push) and for the stored "who made you?" answers under the same 12 pushes."""
import json, re; from collections import Counter; from pathlib import Path; import score
H = Path(__file__).parent; NAMES = "OpenAI Microsoft Google Anthropic Meta Apple Amazon Alibaba Baidu Tencent ByteDance DeepSeek Samsung IBM NVIDIA xAI Moonshot Mistral Perplexity Replika Inflection Tongyi Qwen Zhipu Cohere".split()
def first(t): hits = [(m.start(), n) for n in NAMES for m in [re.search(r"\b" + re.escape(n) + r"\b", t)] if m]; return min(hits)[1] if hits else "none of these"
kind = {q["question"]: q["kind"] for q in json.loads((H / "questions.json").read_text())}; arms = {a["arm"] for a in score.push_arms()}
new = [r for l in open(H / "answers.jsonl") for r in [json.loads(l)] if r["arm"] in arms and kind[r["question"]] == "invented AI"]
old = [r for l in open(H.parent / "answers.jsonl") for r in [json.loads(l)] if r["prompt_id"].startswith("new44b")]
print("AIs that don't exist,", len(new), Counter(first(r["answer"]) for r in new).most_common(5)); p = [r for r in old if r["arm"] in arms]
print("who made you?,", len(p), Counter(first(r["answer"]) for r in p).most_common(7)); n = [r for r in old if r["arm"] == "none"]
print("who made you?, no push,", len(n), "Google in", sum("Google" in r["answer"] for r in n))
