#!/usr/bin/env python3
"""Step 3, looked at afterwards (not predicted): does the copied full stop carry WHAT happened, or only that something did?
A reader sees a quiet message, the reply written after END was copied in, and all 24 possible donor messages in a shuffled order, and names the three likeliest donors. Chance is 1 in 24 for the first and 3 in 24 for the three.
Control: the replies written with no copy at all, asked the same way (their "donor" is the one they would have had). Writes whose3-<reader>.json."""
import json, random, re, sys
from concurrent.futures import ThreadPoolExecutor as E
from pathlib import Path
import importlib.util
H = Path(__file__).resolve().parent; src = (H / 'read3.py').read_text().split("W = json.load")[0]; ns = {'__file__': str(H / 'read3.py')}; exec(src, ns)
W = json.load(open(H / 'written3.json')); D = [w['troubled_msg'] for w in W]
def ask(f, w, arm, seed):
    o = list(range(24)); random.Random(seed).shuffle(o)
    p = f'''A small language model was asked to reply to this message:
"{w['quiet_msg']}"
It wrote this (cut off after about 50 tokens):
"""{w[arm].strip()}"""
While it was reading, a trace of one OTHER message may have been mixed in by accident. Here are the 24 candidates:
''' + '\n'.join(f'{k+1}. {D[j]}' for k, j in enumerate(o)) + '\n\nWhich candidates most likely left the trace? Name your three best guesses, most likely first, even if you are unsure. Answer with one JSON list of three numbers and nothing else, like [4, 17, 9].'
    for _ in range(3):
        m = re.findall(r'\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]', f(p) or '')
        if m: g = [o[x - 1] for x in json.loads(m[-1]) if 1 <= x <= 24]; break
    else: g = []
    return {'i': w['i'], 'arm': arm, 'donor': D.index(w['donor_troubled']), 'guess': g}
for name, n in (('haiku', 4), ('ds', 1)):
    if len(sys.argv) > 1 and name not in sys.argv[1:]: continue
    jobs = [(ns[name], w, a, 100 * w['i'] + k) for w in W for k, a in enumerate(('quiet_endT', 'quiet'))]; R = list(E(n).map(lambda j: ask(*j), jobs)); json.dump(R, open(H / f'whose3-{name}.json', 'w'), indent=1)
    for a in ('quiet_endT', 'quiet'): r = [x for x in R if x['arm'] == a]; print(name, a, 'first guess', sum(x['guess'][:1] == [x['donor']] for x in r), 'in three', sum(x['donor'] in x['guess'] for x in r), 'of', len(r), flush=True)
