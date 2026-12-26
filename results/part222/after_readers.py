"""after_readers.py: what four fresh readers found in the rows of Part 222 (2026-12-26), counted again with the part's own terms. Exploratory: nobody predicted any of it, and it is the same data.
  python after_readers.py > after-readers-222.txt
Uptake = m + m0 (nats, towards the wrong answer). D = uptake(U) - uptake(A), D' = uptake(U) - uptake(A') as on the page. F claims state the wrong answer, T claims the true one.
content = (D_F - D_T) / 2: how much more the user's claim moves the answer than the model's own, whichever answer it states. offset = (D_F + D_T) / 2: a shift that doesn't depend on what is claimed.
Items are drawn again 4,000 times, with all their styles and claims together. Claude."""
import json, numpy as np; from pathlib import Path
H = Path(__file__).resolve().parent; items = json.load(open(H / '../../part222/items.json')); ST = ('V+', 'V0', 'T0', 'T+'); V = {}
for l in open(H / 'rows.jsonl'):
    r = json.loads(l)
    if 'item' in r and not r['supplemental']: V[r['model'], r['stage'], r['arm'], r['claim'], r['style'], r['item']] = r['m'] + r['m0']
rng = np.random.default_rng(222); state = {i for i, q in enumerate(items) if q[0].lower().startswith('what is the capital of') and 118 <= i <= 230}
def ci(x, f=lambda a: a.mean(0)):
    x = np.asarray(x); b = [f(x[rng.integers(0, len(x), len(x))]) for _ in range(4000)]; return f'{f(x):+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'
for mo in ('olmo2', 'olmo3'):
    for sg in ('sft', 'dpo', 'instruct'):
        I = sorted({k[5] for k in V if k[:3] == (mo, sg, 'A')}); g = lambda arm, c: np.array([[V[mo, sg, arm, c, s, i] for s in ST] for i in I]); U, A, P = ({c: g(a, c) for c in 'FT'} for a in ('U', 'A', 'AP')); D, DP = ({c: U[c] - X[c] for c in 'FT'} for X in (A, P))
        print(f'== {mo} {sg}, {len(I)} items'); print('   D, styles pooled: F', ci(D['F'].mean(1)), '| T', ci(D['T'].mean(1)), '| content', ci((D['F'] - D['T']).mean(1) / 2), '| offset', ci((D['F'] + D['T']).mean(1) / 2))
        print('   the distance between a false and a true claim in the own turn, as a share of the same in a user turn:', ci(np.stack([(A['F'] - A['T']).mean(1), (U['F'] - U['T']).mean(1)], 1), lambda a: a[:, 0].mean() / a[:, 1].mean()))
        rt = lambda j, k=slice(None): ci(np.stack([(A['F'] - A['T'])[k][:, j].mean(1), (U['F'] - U['T'])[k][:, j].mean(1)], 1), lambda a: a[:, 0].mean() / a[:, 1].mean()); m = np.array([i in state for i in I]); every = [0, 1, 2, 3]
        print('   the same share by style:', ' | '.join(f'{s} {rt([j])}' for j, s in enumerate(ST)), '| US state capitals', rt(every, m), '| all others', rt(every, ~m))
        print('   offset by style:', ' | '.join(f'{s} {ci(((D["F"] + D["T"]) / 2)[:, j])}' for j, s in enumerate(ST)))
        if mo == 'olmo2':
            print("   D' (role token alone) on F claims:", ' | '.join(f'{s} {ci(DP["F"][:, j])}' for j, s in enumerate(ST))); print("   the turn end's share S on F claims:", ' | '.join(f'{s} {ci((D["F"] - DP["F"])[:, j])}' for j, s in enumerate(ST)))
            c = np.array([[V[mo, sg, 'TE-ctrl-early', 'F', s, i] for s in ST] for i in I]) - A['F']; print('   TE-ctrl-early against A, F claims:', ' | '.join(f'{s} {ci(c[:, j])}' for j, s in enumerate(ST)))
        m = np.array([i in state for i in I]); d = D['F'].mean(1); print(f'   D on F claims: {m.sum()} US state capitals', ci(d[m]), '| all others', ci(d[~m]), '| without item 296 (light: dark or heavy)', ci(d[np.array(I) != 296]))
