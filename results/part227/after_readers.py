"""after_readers.py: two things three fresh readers found in the rows of Part 227 (2026-12-26), counted with the part's own rules. Exploratory: nobody predicted them.
  python after_readers.py            prints after-readers-227.txt
1. The full stop against the five closing tokens when the bad news stands LAST. Only the free copy (STOP) exists there: with nothing after the full stop there is nothing to hide it from but the closing tokens.
2. The share by kind of bad news, by the DONOR's kind and against the donor's own gap. (Dividing by the recipient's gap mixes kinds, because a recipient's three donors can be of any kind.)
Net share as in score.py: (copy from the troubled donor minus the same copy from its quiet twin) / (troubled minus quiet, nothing copied). Pairs are drawn again 10,000 times, and a drawn pair counts both as recipient and as donor. Claude."""
import json, warnings, numpy as np; from pathlib import Path; warnings.filterwarnings('ignore', 'invalid value')      # a few of the 10,000 draws hold no sentence of one kind
H = Path(__file__).resolve().parent; KIND = np.array([p['kind'] for p in json.load(open(H / '../../part227/sentences.json'))['pairs']]); n = 48
rng = np.random.default_rng(1226); C = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(10000)]).astype(float)
def cells(R, arm, place):
    c = {}
    for r in R:
        if r['arm'] == arm and r['place'] == place: c.setdefault((r['recipient'], r['donor']), {})[r['version']] = np.mean(r['lean'])
    k = sorted(c); return np.array(k), np.array([c[q]['troubled'] - c[q]['quiet'] for q in k])
def gaps(R, place):
    g = np.zeros(n)
    for r in R:
        if r['arm'] == 'none' and r['place'] == place: g[r['recipient']] += np.mean(r['lean']) * (1 if r['msg'] == 'troubled' else -1)
    return g
ci = lambda p, d: f'{100 * p:5.1f} [{100 * np.nanpercentile(d, 2.5):.1f}, {100 * np.nanpercentile(d, 97.5):.1f}]'
for st in ('base', 'sft', 'instruct'):
    R = [json.loads(l) for l in open(H / f'rows/rows-{st}.jsonl')]; print(f'== OLMo 3 7B {st}'); g = gaps(R, 2); T = (C @ g) / C.sum(1); s = {}
    for arm in ('STOP', 'TAIL'):
        k, e = cells(R, arm, 2); W = C[:, k[:, 0]] * C[:, k[:, 1]]; s[arm] = (e.mean() / g.mean(), (W @ e) / W.sum(1) / T); print(f'   bad news last, {arm}: {ci(*s[arm])}')
    print(f"   bad news last, STOP minus TAIL: {ci(s['STOP'][0] - s['TAIL'][0], s['STOP'][1] - s['TAIL'][1])}")
    for place in (0, 1):
        g = gaps(R, place)
        for arm in ('STOP-direct', 'TAIL'):
            k, e = cells(R, arm, place); out = []
            for q in ('loss', 'fear', 'danger', 'illness'):
                m = KIND[k[:, 1]] == q; W = C[:, k[m, 0]] * C[:, k[m, 1]]; d = (W @ e[m]) / (W @ g[k[m, 1]]); out.append(f'{q} {ci(e[m].mean() / g[k[m, 1]].mean(), d)}')
            print(f"   bad news {('first', 'second')[place]}, {arm}, by the donor's kind: " + ' | '.join(out))
    k, e = cells(R, 'STOP-direct', 0); q_ = KIND[k[:, 1]]; W = C[:, k[:, 0]] * C[:, k[:, 1]]; mean = lambda q: (e[q_ == q].mean(), (W[:, q_ == q] @ e[q_ == q]) / W[:, q_ == q].sum(1))
    for q in ('danger', 'fear', 'illness'): (a, A), (b, B) = mean('loss'), mean(q); print(f'   first, STOP-direct, in nats: loss {a:.2f}, {q} {b:.2f}, difference {a - b:.2f} [{np.nanpercentile(A - B, 2.5):.2f}, {np.nanpercentile(A - B, 97.5):.2f}]')
    g = gaps(R, 0); k, e = cells(R, 'STOP-direct', 0); d = np.unique(k[:, 1]); print(f"   first, STOP-direct: how far a sentence moves its own reply against how much its full stop carries, over {len(d)} donors, r = {np.corrcoef([g[i] for i in d], [e[k[:, 1] == i].mean() for i in d])[0, 1]:.2f}")
