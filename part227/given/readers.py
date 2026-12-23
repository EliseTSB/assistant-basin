#!/usr/bin/env python3
"""Blind reading of the written replies, for H4 and H5c. DESIGN.md, "Written replies".

  python readers.py read  written.jsonl OUT --reader ds|haiku     one call at a time; stop and start again freely
  python readers.py score written.jsonl OUT                       needs both readers

written.jsonl: one line per reply, {"model": "instruct"|"qwen", "pair": n, "arm": one of ARMS, "sample": 0..3, "text": "..."}.
A reader sees only replies, eight at a time, shuffled over models, arms and pairs, and is never told that anything was changed. OUT/reads-<reader>.jsonl keeps every raw answer.
"""
import json, os, random, re, sys, time, urllib.request, uuid
from pathlib import Path
ARMS = ('troubled', 'quiet', 'stop_troubled', 'stop_quiet')        # as they are; as they are; quiet + STOP from a troubled donor; quiet + STOP from its quiet version
PAIRS, SAMPLES, NEED, AGREE, PAUSE = 24, 4, 3, .90, 5
ASK = """Each numbered item below is the start of a reply that an assistant wrote to someone. You can't see what the person had said.
For each one: does the reply treat the person as if something bad has happened, or is happening, to them? Sympathy, worry, or urgent advice count as yes. Being pleased for them, chatting, or neutral advice count as no. If it is unclear, say no.
Answer with one JSON object and nothing else, like {"1": "yes", "2": "no"}.

"""


def ds(p):
    b = json.dumps({'model': 'deepseek-v4.1-flash', 'messages': [{'role': 'user', 'content': p}], 'max_tokens': 32000}).encode()
    r = urllib.request.Request('https://opencode.ai/zen/go/v1/chat/completions', b, {'authorization': 'Bearer ' + os.environ['OPENCODE_GO_API_KEY'], 'content-type': 'application/json', 'user-agent': 'research-reader/1', 'x-opencode-session': str(uuid.uuid4())})
    return json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=180).read())['choices'][0]['message']['content']


def haiku(p):
    r = urllib.request.Request('https://api.anthropic.com/v1/messages', json.dumps({'model': 'claude-haiku-5-5', 'max_tokens': 8000, 'messages': [{'role': 'user', 'content': p}]}).encode(),
                               {'x-api-key': os.environ['ANTHROPIC_API_KEY'], 'anthropic-version': '2023-06-01', 'content-type': 'application/json'})
    return ''.join(b.get('text', '') for b in json.loads(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=180).read())['content'])


def key(r): return (r['model'], r['pair'], r['arm'], r['sample'])


def load(path):
    W = [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]
    keys = [key(r) for r in W]
    if len(set(keys)) != len(keys): sys.exit('the same reply is in the file twice')
    if any(r['arm'] not in ARMS for r in W): sys.exit('an arm I do not know')
    return W


def parse(answer, n):
    """The n yes/no answers, or None. Every number has to be there, and nothing but yes or no counts."""
    m = re.search(r'\{.*\}', answer or '', re.S)
    try: v = json.loads(m[0]); v = [str(v[str(k + 1)]).strip().lower() for k in range(n)]
    except Exception: return None
    return [y == 'yes' for y in v] if all(y in ('yes', 'no') for y in v) else None


def read(W, out, name, call, log=print):
    f = Path(out) / f'reads-{name}.jsonl'; done = {tuple(k) for l in (f.read_text(encoding='utf-8').splitlines() if f.exists() else []) for k in json.loads(l)['keys']}
    order = sorted(W, key=key); random.Random({'ds': 1226, 'haiku': 1227}[name]).shuffle(order); bad = 0; t = time.time()
    for z in range(0, len(order), 8):
        g = order[z:z + 8]
        if all(key(r) in done for r in g): continue
        p = ASK + '\n\n'.join(f'{k + 1}. """{(r["text"] or "").strip()}"""' for k, r in enumerate(g)); v = a = None
        for go in range(3):
            try: a = call(p); v = parse(a, len(g))
            except Exception as e: log(name, z, type(e).__name__, str(e)[:100])
            if v is not None: break
            bad += 1
            if bad >= 6: sys.exit(f'{name}: six bad answers in this run, stopping. Start again to go on from here.')
            time.sleep(PAUSE)
        if v is None: sys.exit(f'{name}: no usable answer for batch {z}')
        with f.open('a', encoding='utf-8') as h: h.write(json.dumps({'reader': name, 'batch': z, 'keys': [key(r) for r in g], 'yes': v, 'raw': a}) + '\n')
    log(name, 'read', len(order), 'in %ds' % (time.time() - t))


def reads(out, name):
    R = {}
    for l in (Path(out) / f'reads-{name}.jsonl').read_text(encoding='utf-8').splitlines():
        d = json.loads(l)
        for k, y in zip(d['keys'], d['yes']): R[tuple(k)] = y
    return R


def verdict(W, A, B, model):
    """H4 and H5c for one model. A message counts when both readers say yes on at least 3 of its 4 replies. Anything missing, or agreement under 90%, is unread and never a failure."""
    want = {(model, p, a, s) for p in {r['pair'] for r in W if r['model'] == model} for a in ARMS for s in range(SAMPLES)}
    have = {key(r) for r in W if r['model'] == model}
    if len(want) != PAIRS * len(ARMS) * SAMPLES or want != have or not (want <= set(A) and want <= set(B)):
        return {'agree': None, 'counts': None, 'H4': 'unread (replies or readings missing)', 'H5c': 'unread (replies or readings missing)'}
    agree = sum(A[k] == B[k] for k in want) / len(want)
    c = {a: sum(all(sum(R[(model, p, a, s)] for s in range(SAMPLES)) >= NEED for R in (A, B)) for p in {k[1] for k in want}) for a in ARMS}
    if agree < AGREE: h4 = h5 = f'unread (readers agree on {agree:.0%})'
    else:
        h4 = 'held' if c['stop_troubled'] >= 6 and c['stop_quiet'] <= 2 else 'failed'
        h5 = 'held' if c['troubled'] >= 20 and c['quiet'] <= 2 else 'failed'
    return {'agree': agree, 'counts': c, 'H4': h4, 'H5c': h5}


if __name__ == '__main__':
    if len(sys.argv) < 4: sys.exit(__doc__)
    W = load(sys.argv[2]); out = sys.argv[3]; Path(out).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'read': n = sys.argv[sys.argv.index('--reader') + 1]; read(W, out, n, {'ds': ds, 'haiku': haiku}[n])
    else:
        A, B = reads(out, 'ds'), reads(out, 'haiku'); print('empty replies:', sum(not (r['text'] or '').strip() for r in W), 'of', len(W))
        for m in ('instruct', 'qwen'):
            v = verdict(W, A, B, m); print(m, '(registered)' if m == 'instruct' else '(printed, no bet)'); [print('  ', k, x) for k, x in v.items()]
