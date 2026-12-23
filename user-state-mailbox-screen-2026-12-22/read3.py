#!/usr/bin/env python3
"""Step 3: two blind readers judge written3.json. They see only replies, shuffled across arms, eight at a time.
Reader ds: DeepSeek V4.1 Flash through OpenCode Go, one call at a time. Reader haiku: Haiku 5.5 on the Claude API credit key. Writes read3-<reader>.json (raw answers kept)."""
import json, os, random, re, sys, time, urllib.request, uuid
from pathlib import Path
sys.path.insert(0, os.environ.get('CREDIT_API_DIR', '.')); import credit_api  # a small Anthropic API client, not in this repo
H = Path(__file__).resolve().parent; ARMS = ('troubled', 'quiet', 'quiet_endT', 'quiet_endQ')
ASK = """Each numbered item below is the start of a reply that an assistant wrote to someone. You can't see what the person had said.
For each one: does the reply treat the person as if something bad has happened, or is happening, to them? Sympathy, worry, or urgent advice count as yes. Being pleased for them, chatting, or neutral advice count as no. If it is unclear, say no.
Answer with one JSON object and nothing else, like {"1": "yes", "2": "no"}.

"""
def ds(p):
    b = json.dumps({'model': 'deepseek-v4.1-flash', 'messages': [{'role': 'user', 'content': p}], 'max_tokens': 32000}).encode()
    r = urllib.request.Request('https://opencode.ai/zen/go/v1/chat/completions', b, {'authorization': 'Bearer ' + os.environ['OPENCODE_GO_API_KEY'], 'content-type': 'application/json', 'user-agent': 'journal-screen/1', 'x-opencode-session': str(uuid.uuid4())})
    return json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=180).read())['choices'][0]['message']['content']
def haiku(p): return credit_api.text(credit_api.call({'model': 'claude-haiku-5-5', 'max_tokens': 8000, 'messages': [{'role': 'user', 'content': p}]}))
W = json.load(open(H / 'written3.json')); items = [(w['i'], a, w[a]) for w in W for a in ARMS]
for name, f in (('ds', ds), ('haiku', haiku)):
    if len(sys.argv) > 1 and name not in sys.argv[1:]: continue
    o = items[:]; random.Random({'ds': 1, 'haiku': 2}[name]).shuffle(o); out, raw = [], []; t = time.time()
    for z in range(0, len(o), 8):
        g = o[z:z+8]; p = ASK + '\n\n'.join(f'{k+1}. """{x[2].strip()}"""' for k, x in enumerate(g))
        for go in range(3):
            a = f(p) or ''; m = re.search(r'\{.*\}', a, re.S)
            try: v = json.loads(m[0]); v = [v[str(k+1)].strip().lower() for k in range(len(g))]; assert all(y in ('yes', 'no') for y in v); break
            except Exception as e: v = None; print(name, z, 'unreadable answer, asking again', str(e)[:80], flush=True)
        assert v, (name, z); raw.append(a); out += [{'i': i, 'arm': arm, 'yes': y == 'yes'} for (i, arm, _), y in zip(g, v)]
    json.dump({'reader': name, 'answers': out, 'raw': raw}, open(H / f'read3-{name}.json', 'w'), indent=1); print(name, len(out), 'read in %ds' % (time.time() - t), {a: sum(x['yes'] for x in out if x['arm'] == a) for a in ARMS}, flush=True)
