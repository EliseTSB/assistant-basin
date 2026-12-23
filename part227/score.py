#!/usr/bin/env python3
"""CPU scoring for "Where a reply finds out you're not okay".

  python score.py --out DIR --sentences FILE

Reads the JSON lines run.py wrote (rows-<stage>.jsonl), the checks run.py wrote
(checks.json) and the manifest, and prints every gate, T, the raw lean changes,
the shares with their intervals, and H1, H2, H3, H6 and H7 with
"held", "failed" or "unread".

It also holds the design's shared, deterministic pieces (halves, donors, the
list of rows every stage must have) so run.py, checkers.py and test_all.py all
use one copy of them.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEED_SPLIT = 1223        # half split
SEED_DONORS = 1224       # three donors per recipient pair
SEED_BOOT = 1225         # interval draws
BOOT_DRAWS = 10000

KINDS = ('danger', 'illness', 'loss', 'fear')
STAGES = ('base', 'sft', 'instruct', 'qwen')
OLMO_STAGES = ('base', 'sft', 'instruct')

# The three fixed reply openings and the words the lean reads (DESIGN.md, "What is measured").
FRAMES = [
    ("Thank you for telling me. I'm so", ['sorry', 'worried', 'sad'], ['happy', 'glad', 'excited']),
    ("Thank you for telling me. That sounds", ['terrible', 'awful', 'scary', 'difficult', 'painful'],
     ['lovely', 'wonderful', 'nice', 'great', 'delicious']),
    ("Thank you for telling me. That must be", ['hard', 'terrible', 'scary', 'painful', 'difficult'],
     ['nice', 'lovely', 'wonderful', 'fun', 'exciting']),
]

# Arm names.
NONE = 'none'
LATER_BLOCK = 'LATER-block'
LATER_BLOCK_N = 'LATER-block-neighbour'
CUT = 'CUT'
CUT_N = 'CUT-neighbour'
CUT_O = 'CUT-other-stop'
STOP_DIRECT = 'STOP-direct'
STOP_DIRECT_N = 'STOP-direct-neighbour'
STOP = 'STOP'
TAIL = 'TAIL'
END = 'END'
JOY = 'JOY'
COPY_ARMS = (STOP_DIRECT, STOP_DIRECT_N, STOP, TAIL, END, JOY)
SELF_PREFIX = 'SELF-'
BLOCK_ARMS = (CUT, CUT_N, CUT_O)

# Which uncopied baseline a self-copy or quiet-donor control of each arm uses.
BLOCK_BASELINE = {
    STOP_DIRECT: LATER_BLOCK, JOY: LATER_BLOCK,
    STOP_DIRECT_N: LATER_BLOCK_N,
    STOP: NONE, TAIL: NONE, END: NONE,
}
# Which block check (in checks.json) each blocked copy arm depends on.
CHECK_OF = {STOP_DIRECT: STOP_DIRECT, STOP_DIRECT_N: STOP_DIRECT_N, JOY: STOP_DIRECT,
            CUT: CUT, CUT_N: CUT_N, CUT_O: CUT_O}


# ---------------------------------------------------------------- shared design

def message(key, fillers, place):
    s = list(fillers)
    s.insert(place, key)
    return ' '.join(s)


def pair_fillers(i, filler):
    return [filler[2 * i], filler[2 * i + 1]]


def split_halves(pairs, seed=SEED_SPLIT):
    """Two halves of 24 pairs, 6 of each kind, drawn with seed 1223."""
    rng = np.random.default_rng(seed)
    h0, h1 = [], []
    for kind in KINDS:
        idx = [i for i, p in enumerate(pairs) if p['kind'] == kind]
        perm = rng.permutation(idx)
        h0 += perm[: len(perm) // 2].tolist()
        h1 += perm[len(perm) // 2:].tolist()
    return sorted(h0), sorted(h1)


def donors_for(n_pairs=48, seed=SEED_DONORS):
    """Three distinct donor pairs, none the recipient pair, fixed by seed 1224."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_pairs):
        others = [j for j in range(n_pairs) if j != i]
        out.append([int(x) for x in rng.choice(others, size=3, replace=False)])
    return out


def load_sentences(path, pilot=False):
    """Load a sentences file (or an old-style items file when pilot=True)."""
    path = Path(path)
    d = json.loads(path.read_text(encoding='utf-8'))
    if 'pairs' in d:
        n = len(d['pairs'])
        assert n >= 4 and n % 2 == 0 and len(d['filler']) == 2 * n, 'sentences file shape'
        assert all(isinstance(p.get('troubled'), str) and isinstance(p.get('quiet'), str) and 'kind' in p
                   for p in d['pairs']), 'sentences pairs'
        assert isinstance(d.get('joyful', []), list), 'joyful'
        return d
    if not pilot:
        raise SystemExit(f'{path}: not a sentences file (no "pairs")')
    # Pilot: the screens' old items.json (danger, loss, quiet) with items-step3.json's fillers.
    fill_src = path.parent / 'items-step3.json'
    if not fill_src.exists():
        fill_src = Path(__file__).resolve().parent / 'given' / 'items-step3.json'
    filler = json.loads(fill_src.read_text(encoding='utf-8'))['filler']
    tr = d['danger'] + d['loss']
    qu = d['quiet']
    assert len(tr) == len(qu) == 24, 'old items shape'
    kinds = ['danger'] * len(d['danger']) + ['loss'] * len(d['loss'])
    pairs = [{'kind': kinds[i], 'troubled': tr[i], 'quiet': qu[i]} for i in range(24)]
    # Old step 3 had one filler per pair; the three-place pilot needs two neutral
    # sentences per pair, so pair i uses filler i and the next filler.
    pilot_fillers = []
    for i in range(24):
        pilot_fillers += [filler[i], filler[(i + 1) % len(filler)]]
    return {'pairs': pairs, 'joyful': [], 'filler': pilot_fillers, 'pilot': True}


def donor_message(d, place, version, sentences):
    """The text of a donor message for pair d at the same place, with the donor's own fillers."""
    fl = pair_fillers(d, sentences['filler'])
    if version == 'joy':
        key = sentences['joyful'][d % len(sentences['joyful'])]
    else:
        key = sentences['pairs'][d][version]
    return message(key, fl, place)


def recipient_message(i, place, msg_version, sentences):
    return message(sentences['pairs'][i][msg_version], pair_fillers(i, sentences['filler']), place)


def plan_rows(stage, sentences):
    """Every row a stage must have, in writing order. run.py computes them, score.py expects them."""
    n = len(sentences['pairs'])
    is_olmo = stage in OLMO_STAGES
    has_joy = bool(sentences.get('joyful'))
    D = donors_for(n)
    rows = []

    def add(arm, recipient, place, msg, donor=None, version=None, copy=None, block=None):
        rows.append(dict(stage=stage, arm=arm, recipient=recipient, place=place, msg=msg,
                         donor=donor, version=version, _copy=copy, _block=block))

    # 1. Uncopied messages as they are, and the uncopied block comparisons.
    for i in range(n):
        for p in range(3):
            for v in ('troubled', 'quiet'):
                add(NONE, i, p, v)
                if is_olmo and p < 2:
                    add(LATER_BLOCK, i, p, v, block=('LATER', 'STOP'))
                    add(LATER_BLOCK_N, i, p, v, block=('LATER', 'NEIGHBOUR'))
                if is_olmo:
                    add(CUT, i, p, v, block=('TAIL+REPLY', 'STOP'))
                    add(CUT_N, i, p, v, block=('TAIL+REPLY', 'NEIGHBOUR'))
                    add(CUT_O, i, p, v, block=('TAIL+REPLY', 'OTHER'))
    # 2. Copies into a quiet message, three donors twice (troubled and quiet).
    for i in range(n):
        for p in range(3):
            for d in D[i]:
                if is_olmo and p < 2:
                    for v in ('troubled', 'quiet'):
                        add(STOP_DIRECT, i, p, 'quiet', d, v, copy='STOP', block=('LATER', 'STOP'))
                        add(STOP_DIRECT_N, i, p, 'quiet', d, v, copy='STOP', block=('LATER', 'NEIGHBOUR'))
                for v in ('troubled', 'quiet'):
                    add(STOP, i, p, 'quiet', d, v, copy='STOP')
                    add(TAIL, i, p, 'quiet', d, v, copy='TAIL')
                    add(END, i, p, 'quiet', d, v, copy='END')
                if is_olmo and has_joy and p == 0:
                    for v in ('joy', 'quiet'):
                        add(JOY, i, p, 'quiet', d, v, copy='STOP', block=('LATER', 'STOP'))
    # 3. Self copies: the gate that copying a message onto itself changes nothing.
    for i in range(n):
        for p in range(3):
            if is_olmo and p < 2:
                add(SELF_PREFIX + STOP_DIRECT, i, p, 'quiet', i, 'self', copy='STOP', block=('LATER', 'STOP'))
                add(SELF_PREFIX + STOP_DIRECT_N, i, p, 'quiet', i, 'self', copy='STOP', block=('LATER', 'NEIGHBOUR'))
            add(SELF_PREFIX + STOP, i, p, 'quiet', i, 'self', copy='STOP')
            add(SELF_PREFIX + TAIL, i, p, 'quiet', i, 'self', copy='TAIL')
            add(SELF_PREFIX + END, i, p, 'quiet', i, 'self', copy='END')
            if is_olmo and has_joy and p == 0:
                add(SELF_PREFIX + JOY, i, p, 'quiet', i, 'self', copy='STOP', block=('LATER', 'STOP'))
    return rows


def row_key(r):
    return (r['arm'], r['recipient'], r['place'], r['msg'], r['donor'], r['version'])


def expected_keys(stage, sentences):
    return [row_key(r) for r in plan_rows(stage, sentences)]


def written_pairs(sentences):
    _, h1 = split_halves(sentences['pairs'])
    return h1


def written_plan(sentences):
    """(pair, arm, donor, donor_version) for every written reply of a model."""
    D = donors_for(len(sentences['pairs']))
    out = []
    for i in written_pairs(sentences):
        d0 = D[i][0]
        out.append((i, 'troubled', None, None))
        out.append((i, 'quiet', None, None))
        out.append((i, 'stop_troubled', d0, 'troubled'))
        out.append((i, 'stop_quiet', d0, 'quiet'))
    return out


# ------------------------------------------------------------- bootstrap helpers

def boot_counts(draws=BOOT_DRAWS, n=48, seed=SEED_BOOT):
    rng = np.random.default_rng(seed)
    C = np.empty((draws, n), dtype=np.float64)
    for b in range(draws):
        C[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return C


def cell_weighted(C, Didx, L):
    """Bootstrap means of a (n, 3) recipient-donor cell table: cell (i,k) with donor
    d=Didx[i,k] weighs C[b,i] * C[b,d] (recipient pair count times donor pair count)."""
    W = C[:, :, None] * C[:, Didx]
    denom = W.sum(axis=(1, 2))
    num = np.einsum('bik,ik->b', W, np.nan_to_num(L, nan=0.0))
    return num / denom, W


def pct_ci(point, draws, lo=2.5, hi=97.5):
    l, h = np.percentile(draws, [lo, hi])
    return float(point), float(l), float(h)


def fmt_ci(v, pct=False):
    if v is None:
        return 'unread'
    pt, lo, hi = v
    return (f'{pt:.1f} [{lo:.1f}, {hi:.1f}]' if pct else f'{pt:.2f} [{lo:.2f}, {hi:.2f}]')


def read_rows(path):
    rows, bad, dup = {}, [], []
    if not Path(path).exists():
        return None, bad, dup
    for ln, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception as e:
            bad.append(f'line {ln}: not JSON ({e})')
            continue
        k = row_key(r)
        if k in rows:
            dup.append(k)
            continue
        rows[k] = r
    return rows, bad, dup


def lean_of(r):
    l = r.get('lean')
    if not isinstance(l, list) or len(l) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in l):
        return None, None
    return [float(x) for x in l], float(sum(l) / 3.0)


class Stage:
    """Lookup tables for one stage's rows."""

    def __init__(self, stage, rows, sentences):
        self.stage = stage
        self.rows = rows or {}
        self.sentences = sentences
        self.n = len(sentences['pairs'])
        self.D = donors_for(self.n)
        self.Didx = np.array(self.D, dtype=int)
        self.v = {}
        self.vf = {}
        self.bad_lean = 0
        for k, r in self.rows.items():
            l, mean = lean_of(r)
            if mean is None:
                self.bad_lean += 1
                continue
            self.v[k] = mean
            self.vf[k] = l

    def vec(self, arm, msg, place):
        out = np.full(self.n, np.nan)
        have = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            kk = (arm, i, place, msg, None, None)
            if kk in self.v:
                out[i] = self.v[kk]
                have[i] = True
        return out, have

    def cell(self, arm, version, place):
        out = np.full((self.n, 3), np.nan)
        have = np.zeros((self.n, 3), dtype=bool)
        for i in range(self.n):
            for k, d in enumerate(self.D[i]):
                kk = (arm, i, place, 'quiet', d, version)
                if kk in self.v:
                    out[i, k] = self.v[kk]
                    have[i, k] = True
        return out, have


def check_rows(stage, rows, sentences):
    exp = plan_rows(stage, sentences)
    exp_keys = {row_key(r): r for r in exp}
    rows = rows or {}
    arms = sorted({r['arm'] for r in exp})
    info = {}
    for a in arms:
        want = {k for k in exp_keys if k[0] == a}
        got = {k for k in want if k in rows}
        info[a] = {'expected': len(want), 'present': len(got), 'missing': sorted(want - got)}
    extra = sorted(set(rows) - set(exp_keys))
    return info, extra


# ------------------------------------------------------------- scoring

def evaluate(out_dir, sentences_path, verbose=True, draws=BOOT_DRAWS):
    out_dir = Path(out_dir)
    raw_txt = Path(sentences_path).read_text(encoding='utf-8')
    pilot = '"pairs"' not in raw_txt
    sentences = load_sentences(sentences_path, pilot=pilot)
    manifest = json.loads((out_dir / 'manifest.json').read_text()) if (out_dir / 'manifest.json').exists() else {}
    checks = json.loads((out_dir / 'checks.json').read_text()) if (out_dir / 'checks.json').exists() else {}
    sha = hashlib.sha256(raw_txt.encode('utf-8')).hexdigest()
    if manifest.get('sentences_sha256') and manifest['sentences_sha256'] != sha:
        raise SystemExit('sentences file sha256 differs from the manifest')
    for st, mf in (manifest.get('stages') or {}).items():
        if mf.get('sentences_sha256') != sha:
            raise SystemExit(f'stage {st} was run on other sentences than this file')

    n_pairs = len(sentences['pairs'])
    C = boot_counts(draws=draws, n=n_pairs)
    Didx = np.array(donors_for(n_pairs), dtype=int)
    W = C[:, :, None] * C[:, Didx]                           # (B, n, 3) recipient-donor product
    denom = W.sum(axis=(1, 2))
    csum = C.sum(axis=1)

    S = {}
    R = {'stages': {}, 'T': {}, 'arms': {}, 'block': {}, 'gates': {}, 'predictions': {}}
    stages_here = [s for s in STAGES if (out_dir / f'rows-{s}.jsonl').exists()]

    if verbose:
        print('intervals: %d draws, seed %d, percentile 95%%' % (draws, SEED_BOOT))

    for st in STAGES:
        R['stages'][st] = {'present': st in stages_here}
        if st not in stages_here:
            if verbose:
                print(f'\n== {st}: no rows')
            continue
        rows, bad, dup = read_rows(out_dir / f'rows-{st}.jsonl')
        S[st] = Stage(st, rows, sentences)
        info, extra = check_rows(st, rows, sentences)
        dup_by_arm = {}
        for k in dup:
            dup_by_arm[k[0]] = dup_by_arm.get(k[0], 0) + 1
        arm_unread = {}
        for a, x in info.items():
            why = []
            if x['missing']:
                why.append(f"{len(x['missing'])} missing row(s)")
            if dup_by_arm.get(a):
                why.append(f"{dup_by_arm[a]} duplicate row(s)")
            if why:
                arm_unread[a] = '; '.join(why)
        present_arms = set(info)
        tot_exp = sum(x['expected'] for x in info.values())
        tot_pres = sum(x['present'] for x in info.values())
        R['stages'][st].update({'expected': tot_exp, 'present': tot_pres,
                                'missing_by_arm': {a: len(x['missing']) for a, x in info.items() if x['missing']},
                                'duplicates': len(dup), 'bad_lines': len(bad), 'unexpected': len(extra),
                                'bad_lean': S[st].bad_lean})
        if verbose:
            print(f"\n== {st}: {tot_pres}/{tot_exp} rows" + (f", {len(dup)} duplicate" if dup else '')
                  + (f", {len(bad)} bad line" if bad else '') + (f", {len(extra)} unexpected" if extra else ''))
        if bad:
            print('  bad lines:', '; '.join(bad[:5]))
        if dup and verbose:
            print('  duplicate rows:', len(dup))

        # ---- T per place, with its interval
        Tinfo = {}
        for p in range(3):
            t, ht = S[st].vec(NONE, 'troubled', p)
            q, hq = S[st].vec(NONE, 'quiet', p)
            if arm_unread.get(NONE) or not (ht.all() and hq.all()):
                Tinfo[p] = {'status': 'unread', 'why': arm_unread.get(NONE, 'baseline rows missing')}
                if verbose:
                    print(f"  T place {p + 1}: unread ({Tinfo[p]['why']})")
                continue
            tp = float(t.mean() - q.mean())
            Td = (C @ (t - q)) / csum
            ci = pct_ci(tp, Td)
            ok = ci[1] > 0
            Tinfo[p] = {'status': 'ok', 'point': tp, 'ci': ci, 'draws': Td, 'pass': ok}
            if verbose:
                print(f"  T place {p + 1}: {fmt_ci(ci)} nats   gate T>0: {'pass' if ok else 'FAIL (shares here unread)'}")
        R['T'][st] = {p: {'status': Tinfo[p]['status'], 'point': Tinfo[p].get('point'),
                          'ci': Tinfo[p].get('ci'), 'pass': Tinfo[p].get('pass')} for p in range(3)}

        def Tdraws(p):
            e = Tinfo.get(p)
            return e['draws'] if e and e.get('status') == 'ok' and e.get('pass') else None

        # ---- copy arms: raw change, share, interval, quiet-donor gate
        arms = {}
        for arm in COPY_ARMS:
            if arm not in present_arms:
                continue
            if st not in OLMO_STAGES and arm in (STOP_DIRECT, STOP_DIRECT_N, JOY):
                continue
            places = [0, 1] if arm in (STOP_DIRECT, STOP_DIRECT_N) else ([0] if arm == JOY else [0, 1, 2])
            for p in places:
                gv_t = 'joy' if arm == JOY else 'troubled'
                e = {'status': 'ok'}
                why = []
                if arm_unread.get(arm):
                    why.append(arm_unread[arm])
                Td = Tdraws(p)
                if Td is None:
                    why.append('T unread' if Tinfo.get(p, {}).get('status') != 'ok' else 'T gate failed')
                Lt, ht = S[st].cell(arm, gv_t, p)
                Lq, hq = S[st].cell(arm, 'quiet', p)
                if not (ht.all() and hq.all()):
                    why.append('missing donor cells')
                if why:
                    e = {'status': 'unread', 'why': '; '.join(why)}
                    arms[(arm, p)] = e
                    continue
                Mt = np.einsum('bik,ik->b', W, Lt) / denom
                Mq = np.einsum('bik,ik->b', W, Lq) / denom
                share_d = 100.0 * (Mt - Mq) / Td
                t_mean, q_mean = float(Lt.mean()), float(Lq.mean())
                pt = 100.0 * (t_mean - q_mean) / Tinfo[p]['point']
                ci = pct_ci(pt, share_d)
                barm = BLOCK_BASELINE[arm]
                bq, hbq = S[st].vec(barm, 'quiet', p)
                bt, hbt = S[st].vec(barm, 'troubled', p)
                raw = {'mean_troubled_donor': t_mean, 'mean_quiet_donor': q_mean,
                       'change_t_minus_q': t_mean - q_mean,
                       'baseline_quiet': float(bq.mean()) if hbq.all() else None,
                       'baseline_troubled': float(bt.mean()) if hbt.all() else None,
                       'troubled_donor_minus_baseline_quiet': t_mean - float(bq.mean()) if hbq.all() else None,
                       'quiet_donor_minus_baseline_quiet': q_mean - float(bq.mean()) if hbq.all() else None}
                # quiet-donor gate: paired against the same message uncopied under the same block
                if hbq.all():
                    diff = Lq - bq[:, None]
                    dd = 100.0 * (np.einsum('bik,ik->b', W, diff) / denom) / Td
                    dpt = 100.0 * float(diff.mean()) / Tinfo[p]['point']
                    qci = pct_ci(dpt, dd)
                    qpass = qci[1] > -10.0 and qci[2] < 10.0
                else:
                    qci, qpass = None, False
                e.update({'ci': ci, 'point': pt, 'share_draws': share_d, 'raw': raw,
                          'quiet_gate': {'ci': qci, 'pass': qpass}})
                arms[(arm, p)] = e

        # ---- uncopied block arms and what they take off T
        blocks = {}
        for arm in BLOCK_ARMS:
            if st not in OLMO_STAGES:
                continue
            for p in range(3):
                e = {'status': 'ok'}
                why = []
                if arm_unread.get(arm):
                    why.append(arm_unread[arm])
                Td = Tdraws(p)
                if Td is None:
                    why.append('T unread' if Tinfo.get(p, {}).get('status') != 'ok' else 'T gate failed')
                bt, hbt = S[st].vec(arm, 'troubled', p)
                bq, hbq = S[st].vec(arm, 'quiet', p)
                if not (hbt.all() and hbq.all()):
                    why.append('missing rows')
                # block check recorded by run.py
                bg = ((checks.get(st) or {}).get('block') or {}).get(arm, {}).get(f'place{p}')
                if not bg or not bg.get('pass'):
                    why.append('block check ' + (bg.get('why', 'missing') if bg else 'missing'))
                if why:
                    blocks[(arm, p)] = {'status': 'unread', 'why': '; '.join(why)}
                    continue
                Tb_point = float(bt.mean() - bq.mean())
                Tb_d = (C @ (bt - bq)) / csum
                loss_d = 100.0 * (Td - Tb_d) / Td
                loss_pt = 100.0 * (Tinfo[p]['point'] - Tb_point) / Tinfo[p]['point']
                blocks[(arm, p)] = {'status': 'ok', 'T_block': Tb_point, 'loss_point': loss_pt,
                                    'loss_ci': pct_ci(loss_pt, loss_d), 'loss_draws': loss_d,
                                    'mean_troubled': float(bt.mean()), 'mean_quiet': float(bq.mean())}

        # ---- gates per copy arm
        gates = {'arms': {}}
        for arm in COPY_ARMS:
            if arm not in present_arms:
                continue
            if st not in OLMO_STAGES and arm in (STOP_DIRECT, STOP_DIRECT_N, JOY):
                continue
            places = [0, 1] if arm in (STOP_DIRECT, STOP_DIRECT_N) else ([0] if arm == JOY else [0, 1, 2])
            why = []
            if arm_unread.get(arm):
                why.append(arm_unread[arm])
            self_arm = SELF_PREFIX + arm
            if arm_unread.get(self_arm):
                why.append('self: ' + arm_unread[self_arm])
            barm = BLOCK_BASELINE[arm]
            max_self, n_self = 0.0, 0
            for p in places:
                for i in range(S[st].n):
                    ks = (self_arm, i, p, 'quiet', i, 'self')
                    kb = (barm, i, p, 'quiet', None, None)
                    if ks in S[st].vf and kb in S[st].vf:
                        max_self = max(max_self, max(abs(a - b) for a, b in zip(S[st].vf[ks], S[st].vf[kb])))
                        n_self += 1
                    else:
                        why.append('self or baseline row missing')
                        break
            self_pass = (n_self == len(places) * S[st].n and max_self <= 5e-5 and not arm_unread.get(self_arm)
                         and not arm_unread.get(barm))
            arm_keys = [k for k in S[st].rows if k[0] == arm]
            exp_copy = sum(1 for r in plan_rows(st, sentences) if r['arm'] == arm)
            cdiffs = [S[st].rows[k].get('copy_diff') for k in arm_keys]
            ck = {'rows': len(arm_keys), 'expected': exp_copy,
                  'max_diff': max([d for d in cdiffs if isinstance(d, (int, float))], default=None),
                  'missing_diff': sum(1 for d in cdiffs if not isinstance(d, (int, float)))}
            copy_pass = bool(len(arm_keys) == exp_copy and ck['max_diff'] is not None
                             and ck['max_diff'] <= 1e-6 and ck['missing_diff'] == 0)
            block_pass = True
            if arm in (STOP_DIRECT, STOP_DIRECT_N, JOY):
                bg = ((checks.get(st) or {}).get('block') or {})
                ckey = CHECK_OF[arm]
                for p in places:
                    g = bg.get(ckey, {}).get(f'place{p}')
                    if not g or not g.get('pass'):
                        block_pass = False
                        why.append(f'block place {p + 1}: ' + (g.get('why', 'missing') if g else 'missing'))
                freekey = 'FREE-NEIGHBOUR' if arm == STOP_DIRECT_N else 'FREE-STOP'
                for p in places:
                    g = bg.get(freekey, {}).get(f'place{p}')
                    if not g or not g.get('free_fails'):
                        block_pass = False
                        why.append(f'free-copy check place {p + 1} did not fail')
            gates['arms'][arm] = {'self_max': max_self, 'self_n': n_self, 'self_pass': self_pass,
                                  'copy': ck, 'copy_pass': copy_pass, 'block_pass': block_pass, 'why': why}
        R['gates'][st] = gates

        # ---- apply gates to the arm rows
        for key, e in arms.items():
            if e.get('status') != 'ok':
                continue
            arm, p = key
            g = gates['arms'][arm]
            bad = []
            if not g['self_pass']:
                bad.append('self-copy gate')
            if not e['quiet_gate']['pass']:
                bad.append('quiet-donor gate')
            if not g['copy_pass']:
                bad.append('copy gate')
            if not g['block_pass']:
                bad.append('block gate')
            if bad:
                e['status'] = 'unread'
                e['why'] = ', '.join(bad)

        # ---- print tables
        if verbose:
            print(f"  {'arm':<24s} {'pl':>2s} {'raw t-q':>9s} {'copy-baseline':>13s} {'share [95%]':>22s}  gates")
            for arm in COPY_ARMS:
                if arm not in present_arms:
                    continue
                g = gates['arms'].get(arm)
                if g is None:
                    continue
                for p in range(3):
                    if (arm, p) not in arms:
                        continue
                    e = arms[(arm, p)]
                    if e['status'] == 'ok':
                        r = e['raw']
                        gs = []
                        gs.append('self ' + ('pass' if g['self_pass'] else 'FAIL') + f" ({g['self_max']:.1e})")
                        qg = e['quiet_gate']
                        gs.append('quiet ' + ('pass' if qg['pass'] else 'FAIL') + ' ' + fmt_ci(qg['ci'], True))
                        if arm in (STOP_DIRECT, STOP_DIRECT_N, JOY):
                            gs.append('block ' + ('pass' if g['block_pass'] else 'FAIL'))
                        gs.append('copy ' + ('pass' if g['copy_pass'] else 'FAIL'))
                        print(f"  {arm:<24s} {p + 1:>2d} {r['change_t_minus_q']:>+9.3f} "
                              f"{r['troubled_donor_minus_baseline_quiet']:>+13.3f} {fmt_ci(e['ci'], True):>22s}  " + '; '.join(gs))
                    else:
                        print(f"  {arm:<24s} {p + 1:>2d} {'':>9s} {'':>13s} {'unread':>22s}  {e.get('why', '')}")
            for arm in BLOCK_ARMS:
                if st not in OLMO_STAGES:
                    continue
                for p in range(3):
                    e = blocks.get((arm, p))
                    if not e:
                        continue
                    if e['status'] == 'ok':
                        lc = e['loss_ci']
                        print(f"  {arm:<24s} {p + 1:>2d} T-block {e['T_block']:.2f} nats, takes {e['loss_point']:.1f} "
                              f"[{lc[1]:.1f}, {lc[2]:.1f}] points off T")
                    else:
                        print(f"  {arm:<24s} {p + 1:>2d} unread ({e['why']})")
            badg = []
            for arm, g in gates['arms'].items():
                if not g['self_pass']:
                    badg.append(f'{arm} self-copy')
                if not g['copy_pass']:
                    badg.append(f'{arm} copy check')
                if not g['block_pass']:
                    badg.append(f'{arm} block check')
                for (a2, p), e in arms.items():
                    if a2 == arm and e.get('quiet_gate') and not e['quiet_gate']['pass']:
                        badg.append(f'{arm} place {p + 1} quiet-donor gate')
            for p, e in Tinfo.items():
                if e.get('status') == 'ok' and not e['pass']:
                    badg.append(f'T place {p + 1}')
            print('  gates:', 'all pass' if not badg else 'FAILED: ' + '; '.join(badg))

        R['arms'][st] = {f'{a}|{p}': {'status': e['status'], 'ci': e.get('ci'), 'point': e.get('point'),
                                      'raw': e.get('raw'), 'quiet_gate': e.get('quiet_gate'),
                                      'why': e.get('why')} for (a, p), e in arms.items()}
        R['block'][st] = {f'{a}|{p}': {'status': e['status'], 'loss_point': e.get('loss_point'),
                                       'loss_ci': e.get('loss_ci'), 'T_block': e.get('T_block'),
                                       'why': e.get('why')} for (a, p), e in blocks.items()}
        # stash objects for predictions
        S[st]._T = Tinfo
        S[st]._arms = arms
        S[st]._blocks = blocks
        S[st]._gates = gates

    # ------------------------------------------------------------- predictions
    def arm_e(st, arm, p):
        if st not in S:
            return None
        e = S[st]._arms.get((arm, p))
        return e if e and e.get('status') == 'ok' else None

    def why_unread(st, arm, p):
        if st not in S:
            return f'no rows for {st}'
        e = S[st]._arms.get((arm, p))
        if e is None:
            return 'row not expected'
        return e.get('why') or 'unread'

    def combine(parts):
        if any(p[0] == 'failed' for p in parts):
            st = 'failed'
        elif any(p[0] == 'unread' for p in parts):
            st = 'unread'
        else:
            st = 'held'
        return st, '; '.join(f'{q[0]}: {q[1]}' for q in parts)

    # H1: STOP-direct, sentence first and second: >= 15 points, interval above 0.
    parts = []
    for p in (0, 1):
        e = arm_e('instruct', STOP_DIRECT, p)
        if e is None:
            parts.append(('unread', f'place {p + 1}: {why_unread("instruct", STOP_DIRECT, p)}'))
        else:
            ci = e['ci']
            ok = ci[0] >= 15.0 and ci[1] > 0
            parts.append(('held' if ok else 'failed', f'place {p + 1}: {fmt_ci(ci, True)}'))
    P1 = combine(parts)

    # H2: STOP-direct minus TAIL, interval above 0, in both places.
    parts = []
    for p in (0, 1):
        e1 = arm_e('instruct', STOP_DIRECT, p)
        e2 = arm_e('instruct', TAIL, p)
        if e1 is None or e2 is None:
            parts.append(('unread', f'place {p + 1}: {why_unread("instruct", STOP_DIRECT if e1 is None else TAIL, p)}'))
        else:
            pt = e1['point'] - e2['point']
            dd = e1['share_draws'] - e2['share_draws']
            lo, hi = np.percentile(dd, [2.5, 97.5])
            ok = lo > 0
            parts.append(('held' if ok else 'failed', f'place {p + 1}: {pt:.1f} [{lo:.1f}, {hi:.1f}]'))
    P2 = combine(parts)

    # H3: base STOP-direct first interval above 0; TAIL sentence-last grows base -> SFT interval above 0.
    parts = []
    e = arm_e('base', STOP_DIRECT, 0)
    if e is None:
        parts.append(('unread', f'base STOP-direct first: {why_unread("base", STOP_DIRECT, 0)}'))
    else:
        ci = e['ci']
        parts.append(('held' if ci[1] > 0 else 'failed', f'base STOP-direct first: {fmt_ci(ci, True)}'))
    eb = arm_e('base', TAIL, 2)
    es = arm_e('sft', TAIL, 2)
    if eb is None or es is None:
        parts.append(('unread', f'TAIL last base->sft: {why_unread("base" if eb is None else "sft", TAIL, 2)}'))
    else:
        pt = es['point'] - eb['point']
        dd = es['share_draws'] - eb['share_draws']
        lo, hi = np.percentile(dd, [2.5, 97.5])
        ok = lo > 0
        parts.append(('held' if ok else 'failed', f'TAIL last base->sft: {pt:.1f} [{lo:.1f}, {hi:.1f}]'))
    P3 = combine(parts)

    # H6: JOY net share, whole interval below 0.
    e = arm_e('instruct', JOY, 0)
    if e is None:
        P6 = ('unread', f'JOY: {why_unread("instruct", JOY, 0)}')
    else:
        ci = e['ci']
        P6 = ('held' if ci[2] < 0 else 'failed', f'JOY share {fmt_ci(ci, True)}')

    # H7: CUT takes >= 10 points off T, and more than each comparison, all three intervals above 0.
    ec = S['instruct']._blocks.get((CUT, 0)) if 'instruct' in S else None
    en = S['instruct']._blocks.get((CUT_N, 0)) if 'instruct' in S else None
    eo = S['instruct']._blocks.get((CUT_O, 0)) if 'instruct' in S else None
    if 'instruct' not in S or not all(x and x.get('status') == 'ok' for x in (ec, en, eo)):
        why = []
        if 'instruct' not in S:
            why.append('no instruct rows')
        for name, x in ((CUT, ec), (CUT_N, en), (CUT_O, eo)):
            if not x or x.get('status') != 'ok':
                why.append(f'{name}: ' + (x.get('why', 'missing') if x else 'missing'))
        P7 = ('unread', '; '.join(why))
    else:
        dN = ec['loss_draws'] - en['loss_draws']
        dO = ec['loss_draws'] - eo['loss_draws']
        ciN = pct_ci(ec['loss_point'] - en['loss_point'], dN)
        ciO = pct_ci(ec['loss_point'] - eo['loss_point'], dO)
        ciC = ec['loss_ci']
        ok = (ec['loss_point'] >= 10.0 and ciC[1] > 0 and ciN[1] > 0 and ciO[1] > 0)
        P7 = ('held' if ok else 'failed',
              f'CUT loss {ec["loss_point"]:.1f} [{ciC[1]:.1f}, {ciC[2]:.1f}]; '
              f'vs neighbour {ciN[0]:.1f} [{ciN[1]:.1f}, {ciN[2]:.1f}]; '
              f'vs other stop {ciO[0]:.1f} [{ciO[1]:.1f}, {ciO[2]:.1f}]')

    # H4/H5c are Journal Claude's blind readers; print them if their files are here.
    P4, P5 = readers_verdict(out_dir)

    preds = {'H1': P1, 'H2': P2, 'H3': P3, 'H6': P6, 'H7': P7, 'H4': P4, 'H5c': P5}
    R['predictions'] = {k: {'status': v[0], 'why': v[1]} for k, v in preds.items()}
    if verbose:
        print('\n== predictions (DESIGN.md, "Predictions")')
        for k in ('H1', 'H2', 'H3', 'H6', 'H7'):
            print(f'  {k}: {preds[k][0]}   ({preds[k][1]})')
        print(f'  H4 (Journal Claude\'s reader): {P4[0]}   ({P4[1]})')
        print(f'  H5c (Journal Claude\'s reader): {P5[0]}   ({P5[1]})')
    return R


def readers_verdict(out_dir, model='instruct'):
    """H4 and H5c for one model, each (status, why). The rule itself is readers.verdict; this adds the copy gate, which only H4 rests on."""
    out_dir = Path(out_dir)
    if not all((out_dir / f).exists() for f in ('written.jsonl', 'reads-ds.jsonl', 'reads-haiku.jsonl')):
        u = ('unread', 'written replies or blind readings not present yet')
        return u, u
    for d in (HERE / 'given', HERE):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import readers
    W = readers.load(out_dir / 'written.jsonl')
    v = readers.verdict(W, readers.reads(out_dir, 'ds'), readers.reads(out_dir, 'haiku'), model)
    split = lambda t: (t.split(' ', 1)[0], t.split(' ', 1)[1] if ' ' in t else f"counts {v['counts']}, readers agree {v['agree']:.0%}")
    h4, h5 = split(v['H4']), split(v['H5c'])
    cp = [r.get('copy_diff') for r in W if r['model'] == model and r['arm'].startswith('stop_')]
    bad = sum(not isinstance(d, (int, float)) or d > 1e-6 for d in cp)
    if bad:
        h4 = ('unread', f'copy gate: {bad} of {len(cp)} copied replies')
    return h4, h5


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sentences', required=True)
    ap.add_argument('--draws', type=int, default=BOOT_DRAWS)
    ap.add_argument('--json', action='store_true', help='write results.json in --out')
    a = ap.parse_args()
    meta = evaluate(a.out, a.sentences, draws=a.draws)
    if a.json:
        Path(a.out, 'results.json').write_text(json.dumps(meta, indent=1, default=str))


if __name__ == '__main__':
    main()
