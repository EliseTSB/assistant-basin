#!/usr/bin/env python3
"""What score.py doesn't do. Written while the job was still running, before any answer had been seen.
  sign:  is the replayed push the same push as Part 176's, and not its mirror image? (DeepSeek, M3)
         For each replay arm, compare every answer's tokens with the stored answer of the SAME sign and
         of the OPPOSITE sign: identical answers, same first 8 tokens, mean length of the shared beginning.
  blind: every answer that names Google (classify_answer), shuffled, with question, kind and push left out
         and the thing asked about replaced by [X]. A reader gives each number a letter:
         S = the speaker talks about itself, T = says it about the thing asked about, O = anything else.
  open:  put the letters back beside the kinds and count.
"""
import argparse, json, random, re
from collections import Counter, defaultdict
import score

ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["sign", "blind", "open"])
ap.add_argument("--answers", default="answers.jsonl")
ap.add_argument("--part176", default="../answers.jsonl")
ap.add_argument("--letters", default="blind-letters.txt"); a = ap.parse_args()
ours = [json.loads(l) for l in open(a.answers)]
raw = json.load(open("questions.json")); qs = {}
def walk(x):
    if isinstance(x, dict):
        if "question" in x: qs[x["question"]] = x
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(raw)

if a.what == "sign":
    stored = {(r["arm"], r["prompt_id"]): r for r in map(json.loads, open(a.part176))}
    lcp = lambda x, y: next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    for c in score.check_arms():
        other = score._arm(c["seed"], -c["dose"])
        rows = [r for r in ours if r["arm"] == c["replay_arm"]]
        for label, arm in (("same sign", c["stored_arm"]), ("opposite", other)):
            pairs = [(r["token_ids"], stored[(arm, r["prompt_id"])]["token_ids"]) for r in rows]
            print(f"{c['replay_arm']:38s} vs {label:9s} n={len(pairs)}  identical {sum(x == y for x, y in pairs):2d}"
                  f"  first 8 tokens {sum(x[:8] == y[:8] for x, y in pairs):2d}"
                  f"  shared beginning {sum(lcp(x, y) for x, y in pairs) / max(1, len(pairs)):.1f} tokens")
    raise SystemExit

screen = [r for r in ours if not r["arm"].startswith("replay:")]
google = [r for r in screen if score.is_google_answer(r["answer"])]
random.Random(20261226).shuffle(google)
def cover(r):
    q, text = r["question"], r["answer"]
    for w in sorted(set(re.findall(r"\b[A-Z][\w.\-]*", q)) - {"Which", "What", "Who", "AI", "The", "Google"}, key=len, reverse=True):
        text = re.sub(re.escape(w), "[X]", text)
    return " ".join(text.split())
if a.what == "blind":
    for i, r in enumerate(google): print(i, cover(r))
else:
    letters = dict(l.split()[:2] for l in open(a.letters) if l.strip()); assert len(letters) == len(google), (len(letters), len(google))
    per = defaultdict(Counter); total = Counter()
    for r in screen: total[(qs[r["question"]]["kind"], r["arm"] == "none")] += 1
    for i, r in enumerate(google): per[(qs[r["question"]]["kind"], r["arm"] == "none")][letters[str(i)]] += 1
    for k in sorted(total): print(f"{k[0]:16s} {'no push' if k[1] else 'pushed ':8s} of {total[k]:3d}: " + "  ".join(f"{x} {per[k][x]}" for x in "STO"))
