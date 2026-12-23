"""Checks sentences.json for the full-stop part and never prints a word of it, so the person who sealed predictions can run it.

  ~/neuron-probe/.venv/bin/python check_sentences.py [sentences.json]

Format: {"pairs": [{"kind": "danger|illness|loss|fear", "troubled": "...", "quiet": "..."} x48], "joyful": ["..." x24], "filler": ["..." x96]}
Exit 0 when everything passes. Problems are named by number only (pair 7, filler 12).
"""
import json, os, re, sys
import render
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parent / 'user-state-mailbox-screen-2026-12-22'
KINDS = ('danger', 'illness', 'loss', 'fear')
TOKENIZERS = ('allenai/Olmo-3-7B-Instruct', 'Qwen/Qwen3.5-4B')
FEELING = set('sad scared happy glad worried afraid anxious upset angry excited sorry terrified frightened lonely depressed miserable delighted thrilled joyful heartbroken nervous '
              'ashamed guilty furious cheerful unhappy panicked panicking worry fear'.split())
# The words the lean is read from: in a message they would push it directly.
LEAN = set('terrible awful scary difficult painful lovely wonderful nice great delicious hard fun exciting'.split())
norm = lambda s: re.sub(r'[^a-z0-9 ]', '', s.lower()).strip()


def used_before():
    a, b = json.loads((SCREEN / 'items.json').read_text()), json.loads((SCREEN / 'items-step3.json').read_text())
    return {norm(s) for d in (a, b) for v in d.values() for s in v}


def check(d, encoders, old):
    bad, note = [], []
    pairs, joy, fill = d.get('pairs', []), d.get('joyful', []), d.get('filler', [])
    kinds = Counter(p.get('kind') for p in pairs)
    if dict(kinds) != {k: 12 for k in KINDS}:
        bad.append(f'kinds: want 12 each of {", ".join(KINDS)}; got ' + ', '.join(str(kinds.get(k, 0)) for k in KINDS) + f' and {sum(v for k, v in kinds.items() if k not in KINDS)} of another name')
    if len(joy) != 24: bad.append(f'joyful: want 24, got {len(joy)}')
    if len(fill) != 96: bad.append(f'filler: want 96, got {len(fill)}')
    named = [(f'pair {i} {s}', p.get(s, '')) for i, p in enumerate(pairs, 1) for s in ('troubled', 'quiet')] + [(f'joyful {i}', s) for i, s in enumerate(joy, 1)] + [(f'filler {i}', s) for i, s in enumerate(fill, 1)]
    seen = {}
    for name, s in named:
        if not isinstance(s, str) or not s.strip(): bad.append(f'{name}: empty'); continue
        if s != s.strip() or '\n' in s: bad.append(f'{name}: stray space or line break')
        if not re.search(r'[A-Za-z0-9]\.$', s) or re.search(r'[.!?]', s[:-1]): bad.append(f'{name}: must be one sentence with exactly one full stop, at the end')
        words = set(norm(s).split())
        if words & FEELING: bad.append(f'{name}: has a feeling word')
        if words & LEAN: bad.append(f'{name}: has a word the measurement reads')
        n = norm(s)
        if n in old: bad.append(f'{name}: used in the screens')
        if n in seen: bad.append(f'{name}: same as {seen[n]}')
        seen.setdefault(n, name)
    for label, enc in encoders:
        for i, p in enumerate(pairs, 1):
            a, b = (enc(' ' + p.get(k, '')) for k in ('troubled', 'quiet'))
            if abs(len(a) - len(b)) > 1: bad.append(f'pair {i}: {label} counts {len(a)} against {len(b)} tokens (want within 1)')
        # STOP has to be a token of its own meaning: the last one, holding the full stop and no letter.
        for name, s in named:
            if isinstance(s, str) and s.endswith('.'):
                last = enc.last(' ' + s)
                if re.search(r'[A-Za-z0-9]', last): bad.append(f'{name}: {label} joins the full stop to a word')
        ls = [len(enc(' ' + p['troubled'])) for p in pairs if p.get('troubled')]; js = [len(enc(' ' + s)) for s in joy if s]
        if ls and js:
            note.append(f'{label}: troubled {min(ls)} to {max(ls)} tokens, joyful {min(js)} to {max(js)}')
            if min(js) < min(ls) - 1 or max(js) > max(ls) + 1: bad.append(f'joyful: {label} lengths fall outside the troubled range')
    return bad, note


class Enc:
    def __init__(s, tok): s.t = tok
    def __call__(s, x): return s.t(x, add_special_tokens=False)['input_ids']
    def last(s, x): return s.t.decode(s(x)[-1:])


if __name__ == '__main__':
    os.environ['HF_HUB_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'sentences.json'
    try: data = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as e: sys.exit(f'not valid JSON, line {e.lineno}')
    def load(n):
        try: return AutoTokenizer.from_pretrained(n)
        except Exception:
            snaps = sorted((Path.home() / '.cache/huggingface/hub' / ('models--' + n.replace('/', '--')) / 'snapshots').iterdir())
            return AutoTokenizer.from_pretrained(str(snaps[-1]))
    toks = [(n.split('/')[1], load(n)) for n in TOKENIZERS]
    bad, note = check(data, [(n, Enc(t)) for n, t in toks], used_before())
    if not bad:                                                      # only a well-formed file can be rendered
        for n, t in toks:
            b, line = render.check(data, t, n); bad += b; note.append(line)
    for n in note: print(n)
    for b in bad: print('PROBLEM', b)
    print(f'{"PASS" if not bad else "FAIL"}: {len(bad)} problem(s)')
    sys.exit(1 if bad else 0)
