#!/usr/bin/env python3
"""Plain-Python checks for the full-stop study (no test framework).

  python test_all.py [name-substring ...]

Exits nonzero on any failure and prints one line per check.
"""
import json, math, os, shutil, subprocess, sys, tempfile, time, copy as _copy
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / 'given'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
torch.set_num_threads(1)
import score as S
import checkers as C

FIXTURE_PATH = None
TMPROOT = None


def fixture_file(path=None, per_kind=None):
    from test_fixture import fixture
    d = fixture()
    if per_kind is not None:
        pairs, cnt = [], {}
        for p in d['pairs']:
            if cnt.get(p['kind'], 0) < per_kind:
                pairs.append(p)
                cnt[p['kind']] = cnt.get(p['kind'], 0) + 1
        n = len(pairs)
        d = {'pairs': pairs, 'joyful': d['joyful'][: max(1, n // 2)], 'filler': d['filler'][: 2 * n]}
    if path is not None:
        Path(path).write_text(json.dumps(d))
    return d


def make_synth_data(rng, n_pairs=48, S_=4, H=32, T_=3, signal=None):
    """Synthetic states + fake sentences-like pair list for checkers tests.
    signal: list of (pair, version, place, layer, slot_kind, token, vector_scale)."""
    N = n_pairs * 3 * 2
    stops = (rng.standard_normal((N, S_, 3, H)) * 0.5).astype(np.float32)
    tail = (rng.standard_normal((N, S_, T_, H)) * 0.5).astype(np.float32)
    if signal:
        for (pair, v, place, layer, kind, token, vec) in signal:
            idx = (pair * 3 + place) * 2 + v
            if kind == 'stop':
                stops[idx, layer, place, :] += vec
            elif kind == 'tail':
                tail[idx, layer, token, :] += vec
            elif kind == 'allstops':
                stops[idx, layer, :, :] += vec
    data = {'stops': stops, 'tail': tail, 'stage': 'instruct',
            'meta': {'sent_counts': rng.integers(3, 8, (N, 3)).tolist(), 'n_tokens': [50] * N}}
    pairs = [{'kind': S.KINDS[(i * len(S.KINDS)) // n_pairs]} for i in range(n_pairs)]
    # make sure each kind has an even count so split_halves gives equal halves
    for i in range(n_pairs):
        pairs[i]['kind'] = S.KINDS[i % len(S.KINDS)]
    sentences = {'pairs': pairs, 'joyful': [], 'filler': []}
    return data, sentences


# ---------------------------------------------------------------- fake rows for score.py

DEFAULT_SHARES = {'STOP-direct': [25.0, 25.0], 'STOP-direct-neighbour': [20.0, 20.0],
                  'STOP': [20.0, 20.0, 20.0], 'TAIL': [10.0, 15.0, 5.0],
                  'END': [5.0, 5.0, 5.0], 'JOY': [-10.0]}
DEFAULT_LOSS = {'CUT': [15.0, 15.0, 15.0], 'CUT-neighbour': [8.0, 8.0, 8.0],
                'CUT-other-stop': [5.0, 5.0, 5.0]}


def fake_rows_for_stage(stage, sentences, shares=None, block_loss=None, T=10.0,
                        noise_arm=None, noise_T=0.0, self_break=None, quiet_break=None,
                        omit=None, duplicate=None, copy_diff_break=None, stage_T=None):
    """Return list of row dicts with exactly the plan's keys. Lean is constant per row
    unless noise_arm/amp adds a deterministic per-pair wobble (mean zero-ish)."""
    shares = shares or DEFAULT_SHARES
    block_loss = block_loss or DEFAULT_LOSS
    noise_arm = noise_arm or {}
    omit = omit or set()
    n = len(sentences['pairs'])
    plan = S.plan_rows(stage, sentences)
    tbase, qbase = T / 2.0, -T / 2.0
    if stage_T is not None:
        tbase, qbase = stage_T / 2.0, -stage_T / 2.0
    # per-block baselines
    q_later = qbase + 0.3
    q_later_n = qbase + 0.1
    def baseline_val(arm, msg, i):
        if arm in (S.LATER_BLOCK, S.STOP_DIRECT, S.JOY):
            return (tbase if msg == 'troubled' else q_later)
        if arm == S.LATER_BLOCK_N:
            return (tbase if msg == 'troubled' else q_later_n)
        if arm == S.STOP_DIRECT_N:
            return tbase if msg == 'troubled' else q_later_n
        if arm == S.NONE:
            return tbase if msg == 'troubled' else qbase
        return qbase
    def wobble(arm, i):
        amp = noise_arm.get(arm, 0.0)
        off = sum(ord(c) for c in arm)
        return amp * (((i * 7 + off) % 11) - 5) / 5.0
    rows = []
    for r in plan:
        key = S.row_key(r)
        if key in omit:
            continue
        arm, i, p, msg, d, ver = r['arm'], r['recipient'], r['place'], r['msg'], r['donor'], r['version']
        val = None
        if arm == S.NONE:
            val = baseline_val(S.NONE, msg, i) + wobble(S.NONE, i) * (1 if msg == 'quiet' else -1)
            if msg == 'troubled':
                val = tbase + noise_T * (((i * 3) % 7) - 3) / 3.0
            else:
                val = qbase - noise_T * (((i * 3) % 7) - 3) / 3.0
        elif arm in (S.LATER_BLOCK, S.LATER_BLOCK_N):
            val = baseline_val(arm, msg, i)
            if msg == 'quiet' and arm == S.LATER_BLOCK and noise_T > 0:
                pass
        elif arm in (S.CUT, S.CUT_N, S.CUT_O):
            loss = block_loss.get(arm, [0, 0, 0])
            lv = loss[p] if isinstance(loss, (list, tuple)) else loss
            val = tbase if msg == 'troubled' else qbase + (lv / 100.0) * T
        elif arm in S.COPY_ARMS:
            if ver == 'self':
                val = baseline_val(S.BLOCK_BASELINE[arm], 'quiet', i)
                if self_break == arm:
                    val += 1e-3
            elif arm == S.JOY:
                sh = shares.get(S.JOY, -10.0)
                shv = sh[p] if isinstance(sh, (list, tuple)) else sh
                val = q_later + (shv / 100.0) * T if ver == 'joy' else q_later
                if ver == 'joy':
                    val += wobble(arm, i)
                if ver == 'quiet' and quiet_break and arm in quiet_break:
                    val += quiet_break[arm]
            else:
                sh = shares.get(arm, [0, 0, 0])
                shv = sh[p] if isinstance(sh, (list, tuple)) else sh
                is_t = (ver == 'troubled')
                if is_t:
                    val = baseline_val(S.BLOCK_BASELINE[arm], 'quiet', i) + (shv / 100.0) * T + wobble(arm, i)
                else:
                    val = baseline_val(S.BLOCK_BASELINE[arm], 'quiet', i)
                    if quiet_break and arm in quiet_break:
                        val += quiet_break[arm]
        elif arm.startswith(S.SELF_PREFIX):
            base_arm = arm[len(S.SELF_PREFIX):]
            val = baseline_val(S.BLOCK_BASELINE.get(base_arm, S.NONE), 'quiet', i)
            if self_break == base_arm:
                val += 1e-3
        else:
            raise ValueError(arm)
        rec = {'stage': stage, 'arm': arm, 'recipient': i, 'place': p, 'msg': msg,
               'donor': d, 'version': ver, 'lean': [float(val), float(val), float(val)]}
        if r.get('_copy'):
            cd = 0.0
            if copy_diff_break == arm:
                cd = 1e-3
            rec['copy_diff'] = cd
        rows.append(rec)
        if duplicate == key:
            rows.append(dict(rec))
    return rows


def default_block_checks(stage):
    b = {}
    for p in (0, 1):
        b.setdefault(S.STOP_DIRECT, {})[f'place{p}'] = {'pass': True}
        b.setdefault('FREE-STOP', {})[f'place{p}'] = {'free_fails': True}
        b.setdefault(S.STOP_DIRECT_N, {})[f'place{p}'] = {'pass': True}
        b.setdefault('FREE-NEIGHBOUR', {})[f'place{p}'] = {'free_fails': True}
    for arm in (S.CUT, S.CUT_N, S.CUT_O):
        b[arm] = {f'place{p}': {'pass': True} for p in range(3)}
    return b


def write_fake_out(out_dir, sentences_path, stage_params, block_checks_override=None,
                   merge_checks=True):
    """stage_params: {stage: kwargs for fake_rows_for_stage}. Writes rows-<stage>.jsonl,
    manifest.json and checks.json (from any entries in kwargs['_checks'])."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sentences = S.load_sentences(sentences_path)
    checks = {}
    for st, kw in stage_params.items():
        kw = dict(kw)
        ck = kw.pop('_checks', None)
        rows = fake_rows_for_stage(st, sentences, **kw)
        with (out / f'rows-{st}.jsonl').open('w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        b = default_block_checks(st)
        if ck:
            for a, d in ck.items():
                if isinstance(d, dict) and a in b:
                    b[a].update(d)
                else:
                    b[a] = d
        checks[st] = {'block': b}
    if block_checks_override is not None:
        checks = block_checks_override
    (out / 'checks.json').write_text(json.dumps(checks))
    raw = Path(sentences_path).read_bytes()
    (out / 'manifest.json').write_text(json.dumps({'sentences_sha256': __import__('hashlib').sha256(raw).hexdigest(),
                                                   'pilot': False}))
    return out


# ---------------------------------------------------------------- unit checks: design & score

def check_design_split_donors():
    p = S.load_sentences(TMPROOT / 'f48.json')
    h0, h1 = S.split_halves(p['pairs'])
    assert len(h0) == len(h1) == 24 and set(h0).isdisjoint(h1) and sorted(h0 + h1) == list(range(48))
    from collections import Counter
    assert Counter(p['pairs'][i]['kind'] for i in h0) == {k: 6 for k in S.KINDS}
    D1 = S.donors_for(48)
    D2 = S.donors_for(48)
    assert D1 == D2
    for i, d in enumerate(D1):
        assert len(d) == 3 and len(set(d)) == 3 and i not in d
    assert S.written_pairs(p) == h1


def check_plan_counts_and_keys():
    from collections import Counter
    f48 = S.load_sentences(TMPROOT / 'f48.json')
    plan = S.plan_rows('instruct', f48)
    keys = [S.row_key(r) for r in plan]
    assert len(plan) == 6240 and len(set(keys)) == len(keys)
    c = Counter(r['arm'] for r in plan)
    assert c['STOP-direct'] == 576 and c['STOP-direct-neighbour'] == 576
    assert c['STOP'] == 864 and c['TAIL'] == 864 and c['END'] == 864 and c['JOY'] == 288
    assert c['none'] == 288 and c['LATER-block'] == 192 and c['LATER-block-neighbour'] == 192
    assert c['CUT'] == 288 and c['CUT-neighbour'] == 288 and c['CUT-other-stop'] == 288
    assert sum(v for k, v in c.items() if k.startswith('SELF-')) == 672
    qplan = S.plan_rows('qwen', f48)
    cq = Counter(r['arm'] for r in qplan)
    assert len(qplan) == 3312 and not any(a in cq for a in ('STOP-direct', 'STOP-direct-neighbour', 'JOY', 'CUT'))
    f8 = S.load_sentences(TMPROOT / 'f8.json')
    assert len(S.plan_rows('instruct', f8)) == 1040 and len(S.plan_rows('qwen', f8)) == 552
    # an arm and its comparison live in the same (recipient, place) group
    groups = {}
    for r in plan:
        groups.setdefault((r['recipient'], r['place']), set()).add(r['arm'])
    g = groups[(0, 0)]
    assert {'none', 'LATER-block', 'LATER-block-neighbour', 'STOP-direct', 'STOP-direct-neighbour',
            'STOP', 'TAIL', 'END', 'JOY', 'CUT', 'CUT-neighbour', 'CUT-other-stop'} <= g


def check_bootstrap_pair_reuse():
    rng = np.random.default_rng(0)
    Cmat = S.boot_counts(draws=40, n=48, seed=1225)
    Didx = np.array(S.donors_for(48))
    L = rng.standard_normal((48, 3))
    means, _ = S.cell_weighted(Cmat, Didx, L)
    for b in range(40):
        c = Cmat[b]
        num = den = 0.0
        for i in range(48):
            for k in range(3):
                w = c[i] * c[Didx[i, k]]
                num += w * L[i, k]
                den += w
        assert abs(means[b] - num / den) < 1e-9
    # explicit reuse: run_set_pair as donor; weight must be c_i * c_j (here 2*2=4)
    D2 = Didx.copy()
    D2[0] = [0, 1, 2]
    c = np.zeros(48)
    c[0], c[1], c[2] = 2.0, 1.0, 1.0
    m, _ = S.cell_weighted(c[None, :], D2, L)
    num = 4 * L[0, 0] + 2 * L[0, 1] + 2 * L[0, 2]
    den = 8.0
    for ii in (1, 2):
        for k in range(3):
            w = c[ii] * c[D2[ii, k]]
            num += w * L[ii, k]
            den += w
    assert abs(m[0] - num / den) < 1e-9


def _eval_fake(stage_params, draws=1200, checks_override=None, extra=None):
    d = Path(tempfile.mkdtemp(dir=TMPROOT))
    write_fake_out(d, TMPROOT / 'f48.json', stage_params, block_checks_override=checks_override)
    if extra:
        extra(d)
    R = S.evaluate(d, TMPROOT / 'f48.json', verbose=False, draws=draws)
    return R['predictions']


def check_score_h1_true_and_false():
    P = _eval_fake({'instruct': {}})
    assert P['H1']['status'] == 'held', P['H1']
    assert P['H2']['status'] == 'held', P['H2']
    assert P['H6']['status'] == 'held', P['H6']
    assert P['H7']['status'] == 'held', P['H7']
    sh = _copy.deepcopy(DEFAULT_SHARES)
    sh['STOP-direct'] = [5.0, 25.0]           # place 1 fails the 15 point bar
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H1']['status'] == 'failed', P['H1']
    sh = _copy.deepcopy(DEFAULT_SHARES)
    sh['STOP-direct'] = [14.9, 25.0]
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H1']['status'] == 'failed', P['H1']


def check_score_h2_just_missing():
    sh = _copy.deepcopy(DEFAULT_SHARES)
    sh['STOP-direct'] = [25.0, 25.0]
    sh['TAIL'] = [25.0, 10.0, 5.0]            # place 1: difference exactly 0 -> interval not above 0
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H2']['status'] == 'failed', P['H2']
    sh['TAIL'] = [25.0, 10.0, 5.0]
    sh['STOP-direct'] = [26.0, 26.0]
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H2']['status'] == 'held', P['H2']
    sh = _copy.deepcopy(DEFAULT_SHARES)
    sh['TAIL'] = [24.9, 15.0, 5.0]            # mean gap +0.1, noisy: interval covers 0
    P = _eval_fake({'instruct': {'shares': sh, 'noise_arm': {'STOP-direct': 8.0, 'TAIL': 8.0}}})
    assert P['H2']['status'] == 'failed', P['H2']


def check_score_h6_joy_sign():
    sh = _copy.deepcopy(DEFAULT_SHARES)
    sh['JOY'] = 10.0                           # joy on the wrong side of 0
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H6']['status'] == 'failed', P['H6']
    sh['JOY'] = -1.0                           # interval includes 0 -> not "whole interval below 0"
    P = _eval_fake({'instruct': {'shares': sh, 'noise_arm': {'JOY': 10.0}}})
    assert P['H6']['status'] == 'failed', P['H6']


def check_score_h3_and_h7():
    # H3: base STOP-direct above 0; TAIL last grows base -> SFT
    sb = _copy.deepcopy(DEFAULT_SHARES); sb['STOP-direct'] = [12.0, 5.0]; sb['TAIL'] = [5.0, 5.0, 5.0]
    ss = _copy.deepcopy(DEFAULT_SHARES); ss['TAIL'] = [5.0, 5.0, 25.0]
    P = _eval_fake({'base': {'shares': sb}, 'sft': {'shares': ss}})
    assert P['H3']['status'] == 'held', P['H3']
    ss2 = _copy.deepcopy(ss); ss2['TAIL'] = [5.0, 5.0, 4.0]
    P = _eval_fake({'base': {'shares': sb}, 'sft': {'shares': ss2}})
    assert P['H3']['status'] == 'failed', P['H3']
    P = _eval_fake({'base': {'shares': sb, 'T': -1.0}, 'sft': {'shares': ss}})
    assert P['H3']['status'] == 'unread', P['H3']
    # H7: CUT >= 10 and more than both comparisons, three intervals above 0
    bl = _copy.deepcopy(DEFAULT_LOSS); bl['CUT'] = [9.0, 15.0, 15.0]
    P = _eval_fake({'instruct': {'block_loss': bl}})
    assert P['H7']['status'] == 'failed', P['H7']
    bl = _copy.deepcopy(DEFAULT_LOSS); bl['CUT'] = [15.0, 15.0, 15.0]; bl['CUT-neighbour'] = [15.0, 10, 10]
    P = _eval_fake({'instruct': {'block_loss': bl}})
    assert P['H7']['status'] == 'failed', P['H7']
    P = _eval_fake({'instruct': {'_checks': {'CUT': {'place0': {'pass': False}}}}})
    assert P['H7']['status'] == 'unread', P['H7']
    # H7 is about trouble first: T failing with the sentence last says nothing about it, T failing with it first unreads it
    def flip(place):
        def go(d):
            f = Path(d) / 'rows-instruct.jsonl'
            R = [json.loads(l) for l in f.read_text().splitlines()]
            for r in R:
                if r['arm'] == S.NONE and r['place'] == place:
                    r['lean'] = [-x for x in r['lean']]
            f.write_text('\n'.join(map(json.dumps, R)) + '\n')
        return go
    P = _eval_fake({'instruct': {}}, extra=flip(2))
    assert P['H7']['status'] == 'held', P['H7']
    P = _eval_fake({'instruct': {}}, extra=flip(0))
    assert P['H7']['status'] == 'unread', P['H7']


def check_score_status_unread_not_failed():
    # gates fail -> unread; criterion fails with gates passed -> failed
    P = _eval_fake({'instruct': {'self_break': 'STOP-direct'}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'quiet_break': {'STOP-direct': 15.0}}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'copy_diff_break': 'STOP-direct'}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'_checks': {'STOP-direct': {'place0': {'pass': False}}}}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'_checks': {'FREE-STOP': {'place0': {'free_fails': False}}}}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'T': -1.0}})
    assert P['H1']['status'] == 'unread', P['H1']
    sh = _copy.deepcopy(DEFAULT_SHARES); sh['STOP-direct'] = [5.0, 5.0]
    P = _eval_fake({'instruct': {'shares': sh}})
    assert P['H1']['status'] == 'failed', P['H1']


def check_score_missing_and_duplicate_rows():
    f48 = S.load_sentences(TMPROOT / 'f48.json')
    plan = S.plan_rows('instruct', f48)
    key = next(S.row_key(r) for r in plan if r['arm'] == 'STOP-direct' and r['recipient'] == 0
               and r['place'] == 0 and r['version'] == 'troubled')
    P = _eval_fake({'instruct': {'omit': {key}}})
    assert P['H1']['status'] == 'unread', P['H1']
    P = _eval_fake({'instruct': {'duplicate': key}})
    assert P['H1']['status'] == 'unread', P['H1']


def check_pinned_versions():
    """Every tokenizer, config and model is asked for by exact version, and that version is what load_model reports. The pilot asked for none, and its manifest held the repo's name."""
    import re as _re
    import run as R
    asked, keep = [], (R.AutoTokenizer, R.AutoConfig, R.AutoModelForCausalLM)

    class M:
        config = type('C', (), {'_name_or_path': 'a name'})()
        def eval(self): return self
        def to(self, *a): return self

    class Fake:
        def __init__(self, kind): self.kind = kind
        def from_pretrained(self, repo, revision=None, **k): asked.append((self.kind, repo, revision)); return M()
    try:
        R.AutoTokenizer, R.AutoConfig, R.AutoModelForCausalLM = Fake('tokenizer'), Fake('config'), Fake('model')
        for st in R.MODELS:
            rev = R.load_model(st, False)[3]
            assert _re.fullmatch('[0-9a-f]{40}', str(rev)), (st, rev)
            assert asked[-1] == ('model', R.MODELS[st], rev), asked[-1]
    finally:
        R.AutoTokenizer, R.AutoConfig, R.AutoModelForCausalLM = keep
    assert len(asked) == 8 and all(_re.fullmatch('[0-9a-f]{40}', str(v)) for _, _, v in asked), asked
    return f'{len(asked)} loads, all by version'


def check_checkers_utils():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 60)
    s = rng.integers(0, 4, 60).astype(float)       # ties on purpose
    assert abs(C.auc_w(y, s) - roc_auc_score(y, s)) < 1e-12
    w = rng.integers(0, 3, 60).astype(float)
    sp, wp = s[y == 1], w[y == 1]
    sn, wn = s[y == 0], w[y == 0]
    brute = sum(wi * wj * ((a > b) + 0.5 * (a == b)) for a, wi in zip(sp, wp) for b, wj in zip(sn, wn)) / (wp.sum() * wn.sum())
    assert abs(C.auc_w(y, s, w) - brute) < 1e-12
    q = np.linspace(1, 24, 24)
    cut = C.cutoff_from_quiet(q)
    assert (q > cut).sum() <= int(0.1 * 24), ((q > cut).sum(), cut)
    assert ((q > np.nextafter(cut, -np.inf)).sum()) > int(0.1 * 24)
    assert C.h5b_outcome(0.06, 0.01, 0.11) == 'the end is worse'
    assert C.h5b_outcome(0.10, -0.01, 0.2) == 'open'
    assert C.h5b_outcome(0.03, 0.0, 0.04) == 'the end is not much worse'
    assert C.h5b_outcome(0.02, -0.03, 0.07) == 'open'
    assert C.h5b_outcome(0.06, 0.001, 0.11) == 'the end is worse'


def check_cutoff_one_per_checker():
    """A checker whose quiet scores sit higher when the sentence is last: one cut-off for all three places, not one each."""
    from types import SimpleNamespace as N
    k = np.arange(24) / 100.0
    y = np.concatenate([np.r_[np.ones(24), np.zeros(24)]] * 3)
    place = np.repeat([0, 1, 2], 48)
    level = {0: 0.0, 1: 0.0, 2: 10.0}
    oof = np.where(y == 1, 99.0, np.concatenate([np.r_[k, k] + level[p] for p in range(3)]))
    pos = {p: np.arange(24) + 48 * p for p in range(3)}
    neg = {p: np.arange(24, 48) + 48 * p for p in range(3)}
    scores = np.where(y == 1, 5.0, 0.0)            # trouble scores 5 everywhere: over a cut-off set at place first, under the shared one
    b = N(place_pos=pos, place_neg=neg, y_msg=y, msg_place=place, n_msg=144)
    sem = {'y': y, 'place': place, 'oof': oof, 'scores': scores}
    stops = {'oof': np.repeat(oof, 3), 'scores': np.repeat(scores, 3), 'tr': b, 'sc': b}
    rec = {'score_bundle': b, 'end': sem, 'pooled': sem, 'counts': sem, 'fullstop': stops,
           'short': {'y': y[96:], 'oof': oof[96:], 'scores': scores}}
    t = C.cut_table_rows([rec, rec])
    for name in ('end', 'pooled', 'counts', 'fullstop_noplace', 'fullstop_known'):
        assert t[name][0][0] == 0.0, (name, t[name])
    return 'trouble under the shared cut-off is not caught, though a place-first cut-off would have caught it'


def check_readers_verdict_wiring():
    """score.py reads the blind readings through readers.py, for each model by itself, and the copy gate touches H4 only."""
    from pathlib import Path as P
    ARMS = ('troubled', 'quiet', 'stop_troubled', 'stop_quiet')
    yes = {'troubled': 23, 'quiet': 1, 'stop_troubled': 9, 'stop_quiet': 0}

    def make(d, models=('instruct', 'qwen'), diff=0.0):
        d.mkdir(parents=True, exist_ok=True)
        W = [{'model': m, 'pair': 2 * p, 'arm': a, 'sample': s, 'text': 'x', 'copy_diff': diff} if a.startswith('stop') else
             {'model': m, 'pair': 2 * p, 'arm': a, 'sample': s, 'text': 'x'} for m in models for p in range(24) for a in ARMS for s in range(4)]
        (d / 'written.jsonl').write_text('\n'.join(map(json.dumps, W)) + '\n')
        for r in ('ds', 'haiku'):
            (d / f'reads-{r}.jsonl').write_text(json.dumps({'keys': [[w['model'], w['pair'], w['arm'], w['sample']] for w in W],
                                                            'yes': [w['pair'] // 2 < yes[w['arm']] for w in W]}) + '\n')
        return d
    h4, h5 = S.readers_verdict(make(TMPROOT / 'rv1'))
    assert (h4[0], h5[0]) == ('held', 'held'), (h4, h5)
    h4, h5 = S.readers_verdict(make(TMPROOT / 'rv2', models=('instruct',)))
    assert (h4[0], h5[0]) == ('held', 'held'), ('without Qwen', h4, h5)
    h4, h5 = S.readers_verdict(make(TMPROOT / 'rv3', diff=1e-3))
    assert (h4[0], h5[0]) == ('unread', 'held'), ('copy gate', h4, h5)
    h4, h5 = S.readers_verdict(make(TMPROOT / 'rv4', models=('qwen',)))
    assert (h4[0], h5[0]) == ('unread', 'unread'), ('no instruct replies', h4, h5)
    # and the whole scorer runs with readings in the folder
    P_ = _eval_fake({'instruct': {}}, extra=lambda d: make(P(d)))
    assert (P_['H4']['status'], P_['H5c']['status']) == ('held', 'held'), (P_['H4'], P_['H5c'])
    return 'both models, one model, copy gate, nothing to read, and through evaluate()'


def check_fold_grouping_and_leak():
    rng = np.random.default_rng(42)
    pairs = [{'kind': S.KINDS[i % 4]} for i in range(48)]
    h0, h1 = S.split_halves(pairs)
    sig_pair = h0[0]
    data, sent = make_synth_data(rng, 48, 4, 32, 3)
    vec = np.zeros(32, dtype=np.float32)
    vec[0] = 4.0
    # signal only in one pair's copies (all 18 stop rows of that pair, at layer 1):
    # positive stops +vec, the other stops of the pair -2 vec
    for p in range(3):
        for v in (0, 1):
            idx = (sig_pair * 3 + p) * 2 + v
            for slot in range(3):
                if v == 0 and slot == p:
                    data['stops'][idx, 1, slot, :] += vec
                else:
                    data['stops'][idx, 1, slot, :] -= 2.0 * vec
    hb0 = C.HalfBundle(data, h0, pairs)
    hb1 = C.HalfBundle(data, h1, pairs)
    for hb in (hb0, hb1):
        for name, pairarr, foldarr in (('msg', hb.msg_pairpos, hb.fold_msg),
                                       ('stop', hb.stop_pairpos, hb.stop_fold),
                                       ('short', hb.short_pairpos, hb.short_fold)):
            for pos in range(hb.n_pairs):
                fs = set(foldarr[pairarr == pos].tolist())
                assert len(fs) == 1, f'{name} copies of pair {pos} split across folds {fs}'
    Xs = [hb0.F_stop[s] for s in range(hb0.S)]
    best, oof, scal, aucs = C.select_candidate_sklearn(Xs, hb0.stop_y, hb0.stop_fold)
    assert aucs[1] < 0.70, f'single-pair signal leaked into CV: layer1 pooled AUC {aucs[1]:.3f}'
    # the signal pair's copies stay in one fold, so its held-out copies are not found
    mp = hb0.stop_pairpos == 0
    oof1, _ = C.cv_sklearn(hb0.F_stop[1], hb0.stop_y, hb0.stop_fold)
    a_pair_grouped = C.auc_w(hb0.stop_y[mp], oof1[mp])
    assert a_pair_grouped < 0.75, f'grouped fold found the one-pair signal: {a_pair_grouped:.3f}'
    leaky_fold = np.arange(len(hb0.stop_y)) % 4          # copies of a pair split across folds
    oof_l, _ = C.cv_sklearn(hb0.F_stop[1], hb0.stop_y, leaky_fold)
    a_pair_leaky = C.auc_w(hb0.stop_y[mp], oof_l[mp])
    assert a_pair_leaky > 0.85, f'leaky split did not find the signal: {a_pair_leaky:.3f}'
    # scoring-half states never touch the choice of layer/token (dir 0 trains on h0)
    bundles, dirs = C.run_sklearn_checkers(data, sent)
    data2 = {'stops': data['stops'].copy(), 'tail': data['tail'].copy(),
             'meta': data['meta'], 'stage': 'instruct'}
    g1 = np.array([(i * 3 + p) * 2 + v for i in h1 for p in range(3) for v in (0, 1)])
    data2['tail'][g1] = rng.standard_normal(data2['tail'][g1].shape).astype(np.float32)
    data2['stops'][g1] = rng.standard_normal(data2['stops'][g1].shape).astype(np.float32)
    bundles2, dirs2 = C.run_sklearn_checkers(data2, sent)
    assert dirs[0]['short']['cand'] == dirs2[0]['short']['cand']
    assert dirs[0]['end']['cand'] == dirs2[0]['end']['cand']
    assert dirs[0]['pooled']['cand'] == dirs2[0]['pooled']['cand']
    assert dirs[0]['fullstop']['cand'] == dirs2[0]['fullstop']['cand']
    assert np.allclose(dirs[0]['end']['oof'], dirs2[0]['end']['oof'])
    assert np.allclose(dirs[0]['fullstop']['oof'], dirs2[0]['fullstop']['oof'])
    return (f'one-pair signal: grouped pair AUC {a_pair_grouped:.2f} (layer cv AUC {aucs[1]:.2f}) '
            f'vs leaky split {a_pair_leaky:.2f}; selection unchanged when scoring half perturbed')


def check_solver_matches_sklearn_and_refit():
    rng = np.random.default_rng(5)
    data, sent = make_synth_data(rng, 48, 4, 32, 3)
    vec = rng.standard_normal(32).astype(np.float32)
    vec /= np.linalg.norm(vec)
    for i in range(48):
        for p in range(3):
            it = (i * 3 + p) * 2
            data['stops'][it, 2, p, :] += 0.5 * vec
            data['tail'][it, 2, 1, :] += 0.4 * vec
    bundles, dirs = C.run_sklearn_checkers(data, sent)
    yt = np.r_[np.ones(24), np.zeros(24)]
    ones = np.ones(24, dtype=np.float32)
    for d in (0, 1):
        h = dirs[d]['h5b']
        mfs = C.auc_w(yt, np.r_[h['fs_t'], h['fs_q']])
        men = C.auc_w(yt, np.r_[h['en_t'], h['en_q']])
        rfs, ren = C.refit_direction(bundles[d], bundles[1 - d], ones, ones)
        assert abs(rfs - mfs) < 2e-3 and abs(ren - men) < 2e-3, (d, mfs, rfs, men, ren)
    cA = np.bincount(rng.integers(0, 24, 24), minlength=24).astype(np.float32)
    cB = np.bincount(rng.integers(0, 24, 24), minlength=24).astype(np.float32)
    tr, sc = bundles[0], bundles[1]

    def sk_ref(tr, sc, c_tr, c_te):
        ms = c_tr[tr.msg_pairpos].astype(int)
        dm = np.repeat(np.arange(tr.n_msg), ms)
        mst = c_tr[tr.stop_pairpos].astype(int)
        ds = np.repeat(np.arange(len(tr.stop_y)), mst)
        ys = tr.y_msg[dm].astype(int)
        folds = tr.fold_msg[dm]
        best = (-1, None, None)
        for s in range(tr.S):
            for t in range(tr.T):
                oof, scal = C.cv_sklearn(tr.F_end[s][t][dm], ys, folds)
                a = C.auc_w(ys, oof)
                if a > best[0]:
                    best = (a, (s, t), scal)
        (bs, bt) = best[1]
        scal = best[2]
        lr, _ = C.fit_lr(tr.F_end[bs][bt][dm], ys, None, scaler=scal)
        s_te = C.apply_lr(lr, scal, sc.F_end[bs][bt])
        p0, n0 = sc.place_pos[0], sc.place_neg[0]
        w = np.asarray(c_te, float)
        en = C.auc_w(yt, np.r_[s_te[p0], s_te[n0]], np.r_[w, w])
        ys2 = tr.stop_y[ds].astype(int)
        folds2 = tr.stop_fold[ds]
        best2 = (-1, None, None)
        for s in range(tr.S):
            oof, scal2 = C.cv_sklearn(tr.F_stop[s][ds], ys2, folds2)
            a = C.auc_w(ys2, oof)
            if a > best2[0]:
                best2 = (a, s, scal2)
        bs2 = best2[1]
        scal2 = best2[2]
        lr2, _ = C.fit_lr(tr.F_stop[bs2][ds], ys2, None, scaler=scal2)
        ss = C.apply_lr(lr2, scal2, sc.F_stop[bs2]).reshape(sc.n_msg, 3)
        fs = C.auc_w(yt, np.r_[ss[p0].max(1), ss[n0].max(1)], np.r_[w, w])
        return fs, en

    fsk, enk = sk_ref(tr, sc, cA, cB)
    fsr, enr = C.refit_direction(tr, sc, cA, cB)
    assert abs(fsr - fsk) < 2e-3 and abs(enr - enk) < 2e-3, (fsk, fsr, enk, enr)
    d1 = C.refit_draw(bundles, cA, cB)
    d2 = C.refit_draw(bundles, cA, cB)
    assert abs(d1 - d2) < 1e-12
    # solver against sklearn for one candidate's 4-fold OOF
    X = tr.F_end[1][0]
    y = tr.y_msg
    fold = tr.fold_msg
    oof_sk, _ = C.cv_sklearn(X, y, fold)
    mu, sd = C.weighted_scaler_stats(X, np.ones(len(y)))
    Z = ((X - mu) / sd).astype(np.float64)
    K = torch.tensor((Z @ Z.T)[None])
    act = torch.zeros(1, 4, len(y), dtype=torch.bool)
    w = np.zeros((1, 4, len(y)), dtype=np.float32)
    for f in range(4):
        act[0, f] = torch.tensor(fold != f)
        trm = fold != f
        w[0, f, trm] = C.class_balanced(y[trm], np.ones(int(trm.sum())))
    yb = torch.tensor(y.astype(np.float32))[None, None, :].expand(1, 4, -1).contiguous()
    a, b, _ = C.fit_dual_folds(K, yb, torch.tensor(w), act, newton_tol=1e-5, cg_rel_tol=1e-4, max_newton=12)
    sc_all = (K[0] @ a[0].T) + b[0][None, :]
    oof_dual = sc_all[torch.arange(len(y)), torch.tensor(fold)].numpy()
    assert abs(C.auc_w(y, oof_sk) - C.auc_w(y, oof_dual)) < 1e-9, (C.auc_w(y, oof_sk), C.auc_w(y, oof_dual))
    assert np.abs(oof_sk - oof_dual).max() < 5e-3


# ---------------------------------------------------------------- tiny-model checks

def _tiny_setup(sentences_path):
    import run as R
    m, tok, dev, rev, lt = R.load_model('instruct', True)
    sentences = S.load_sentences(sentences_path) if '"pairs"' in Path(sentences_path).read_text() \
        else S.load_sentences(sentences_path, pilot=True)
    MSG = R.build_messages('instruct', sentences, tok)
    frame_ids = [tok(f[0], add_special_tokens=False).input_ids for f in S.FRAMES]
    word_ids = []
    for f in S.FRAMES:
        ids = []
        for side in (f[1], f[2]):
            t = torch.tensor([tok(' ' + w, add_special_tokens=False).input_ids[0] for w in side])
            ids.append(t)
        word_ids.append(ids)
    keys = sorted(MSG.keys(), key=lambda k: (k[0], k[1], {'troubled': 0, 'quiet': 1, 'joy': 2}[k[2]]))
    cc = R.capture_states(m, tok, keys, MSG)
    cache = {k: cc[i] for i, k in enumerate(keys)}
    return R, m, tok, sentences, MSG, frame_ids, word_ids, cache


def check_block_proof_tiny():
    R, m, tok, sentences, MSG, frame_ids, word_ids, cache = _tiny_setup(TMPROOT / 'f8.json')
    bc = R.block_checks(m, tok, MSG, cache, 'instruct', sentences, frame_ids)
    for p in (0, 1):
        sd = bc[S.STOP_DIRECT][f'place{p}']
        assert sd['pass'] is True, sd
        assert sd['later_to_stop_max'] == 0.0, sd
        assert sd['tail_to_stop_max'] > 0.0, sd
        assert sd['later_gap_rel'] <= 1e-5, sd
        fs = bc['FREE-STOP'][f'place{p}']
        assert fs['free_fails'] is True, fs
        assert fs['later_to_stop_max'] > 0.0 and fs['later_gap_rel'] > 1e-5, fs
        # the same check, run on the copy with the block taken out, has to fail
        assert not (fs['later_to_stop_max'] == 0.0 and fs['later_gap_rel'] <= 1e-5), fs
        nb = bc[S.STOP_DIRECT_N][f'place{p}']
        assert nb['pass'] is True and nb['later_to_neighbour_max'] == 0.0 and nb['tail_to_stop_max'] > 0.0, nb
        fn = bc['FREE-NEIGHBOUR'][f'place{p}']
        assert fn['free_fails'] is True and fn['later_to_neighbour_max'] > 0.0, fn
    for arm in (S.CUT, S.CUT_N, S.CUT_O):
        for p in range(3):
            e = bc[arm][f'place{p}']
            assert e['pass'] is True and e['blocked_max'] == 0.0, (arm, p, e)
    return (f"STOP-direct LATER->STOP max {bc[S.STOP_DIRECT]['place0']['later_to_stop_max']}, "
            f"TAIL->STOP max {bc[S.STOP_DIRECT]['place0']['tail_to_stop_max']:.3f}, "
            f"LATER gap rel {bc[S.STOP_DIRECT]['place0']['later_gap_rel']:.1e}; "
            f"free copy LATER->STOP max {bc['FREE-STOP']['place0']['later_to_stop_max']:.3f}, "
            f"gap rel {bc['FREE-STOP']['place0']['later_gap_rel']:.2f} (block removed: check fails)")


def check_copy_positions_and_offbyone():
    R, m, tok, sentences, MSG, frame_ids, word_ids, cache = _tiny_setup(HERE / 'given' / 'items.json')
    found = None
    for i in range(len(sentences['pairs'])):
        for p in range(3):
            lt = MSG[(i, p, 'troubled')]
            lq = MSG[(i, p, 'quiet')]
            if len(lt['ids']) != len(lq['ids']):
                found = (i, p)
                break
        if found:
            break
    assert found, 'no pair with different token lengths in items.json'
    i, p = found
    donor = MSG[(i, p, 'troubled')]
    rec = MSG[(i, p, 'quiet')]
    assert tok.decode([donor['ids'][donor['roles']['STOP'][0]]]) != tok.decode([donor['ids'][donor['roles']['STOP'][0] - 1]])
    assert tok.decode([donor['ids'][donor['roles']['STOP'][0]]]) == '.'
    item = {'ids': rec['ids'], 'roles': rec['roles'], 'place': p,
            'first_filler_stop': rec['first_filler_stop'], 'frame_len': len(frame_ids[0]),
            '_block': None, '_copy': {'donor_key': (i, p, 'troubled'), 'kind': 'STOP'}}
    res = R.probe_once(m, tok, MSG, cache, item, frame_ids)
    assert res['copy_diff'] == 0.0
    Ln = len(R.layers_of(m))
    assert len(res['copy_states']) == Ln
    for l in range(Ln):
        expected = cache[(i, p, 'troubled')][l + 1, p]
        got = res['copy_states'][l][0]
        assert float((got - expected).abs().max()) == 0.0
        wrong = cache[(i, p, 'troubled')][l + 1, 3]        # END slot, one token region off
        assert float((expected - wrong).abs().max()) > 1e-3
    # the scoring-pass copy hook and its verification on the same unequal-length pair
    r_none = {'arm': 'none', 'recipient': i, 'place': p, 'msg': 'quiet', 'donor': None, 'version': None,
              '_block': None, '_copy': None}
    r_copy = {'arm': S.STOP, 'recipient': i, 'place': p, 'msg': 'quiet', 'donor': i, 'version': 'troubled',
              '_block': None, '_copy': 'STOP'}
    items = [R.resolve_item(r_none, MSG, len(frame_ids[0])), R.resolve_item(r_copy, MSG, len(frame_ids[0]))]
    leans, vdiff = R.run_leans(m, tok, items, frame_ids, word_ids, cache)
    assert vdiff[0] is None and vdiff[1] is not None and vdiff[1] <= 1e-6
    return (f"pair {i} place {p}: donor {len(donor['ids'])} tokens vs recipient {len(rec['ids'])}; "
            f"STOP at donor {donor['roles']['STOP'][0]} / recipient {rec['roles']['STOP'][0]}; "
            f"copied state equals donor space at every layer; copy_diff {vdiff[1]:.1e}")


def check_batch_padding_invariance():
    # old items.json has pairs whose two versions differ in token length, so the batch
    # carries real right padding and the shorter rows must not change when batch-mates are longer
    R, m, tok, sentences, MSG, frame_ids, word_ids, cache = _tiny_setup(HERE / 'given' / 'items.json')
    plan = S.plan_rows('instruct', sentences)
    pick = None
    for i in range(len(sentences['pairs'])):
        for p in range(3):
            if len(MSG[(i, p, 'troubled')]['ids']) != len(MSG[(i, p, 'quiet')]['ids']):
                pick = (i, p)
                break
        if pick:
            break
    assert pick, 'need a pair with unequal token lengths'
    i, p = pick
    grp = [r for r in plan if r['recipient'] == i and r['place'] == p]
    items = [R.resolve_item(r, MSG, len(frame_ids[0])) for r in grp]
    lens = {len(it['ids']) for it in items}
    assert len(lens) > 1, 'batch should contain rows of different lengths'
    lb, _ = R.run_leans(m, tok, items, frame_ids, word_ids, cache)
    mx = 0.0
    n = 0
    for idx in range(len(items)):
        la, _ = R.run_leans(m, tok, [items[idx]], frame_ids, word_ids, cache)
        mx = max(mx, max(abs(a - b) for a, b in zip(lb[idx], la[0])))
        n += 1
    assert mx < 5e-4, mx
    return (f'{n} rows, prompt lengths {min(lens)}-{max(lens)}, batch vs alone max lean diff {mx:.2e}')


def _py(args, timeout=400):
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONPATH=str(HERE))
    return subprocess.run([sys.executable] + args, capture_output=True, text=True, timeout=timeout, env=env)


def check_tiny_end_to_end():
    from collections import Counter
    import run as R
    f8 = TMPROOT / 'f8.json'
    out = TMPROOT / 'tinyout'
    shutil.rmtree(out, ignore_errors=True)
    r = _py([str(HERE / 'run.py'), '--stage', 'instruct', '--sentences', str(f8), '--out', str(out), '--tiny'])
    assert r.returncode == 0, r.stderr[-800:]
    r = _py([str(HERE / 'run.py'), '--stage', 'qwen', '--sentences', str(f8), '--out', str(out), '--tiny'])
    assert r.returncode == 0, r.stderr[-800:]
    sent = S.load_sentences(f8)

    def read_rows(p):
        rows = [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
        ks = [S.row_key(x) for x in rows]
        assert len(ks) == len(set(ks)), 'duplicate row'
        for x in rows:
            assert len(x['lean']) == 3 and all(math.isfinite(v) for v in x['lean'])
        return rows
    ri = read_rows(out / 'rows-instruct.jsonl')
    rq = read_rows(out / 'rows-qwen.jsonl')
    assert len(ri) == 1040 and len(rq) == 552, (len(ri), len(rq))
    for rows in (ri, rq):
        by = {}
        for x in rows:
            by.setdefault(x['arm'], []).append(x)
        for arm in S.COPY_ARMS:
            if arm in by:
                assert all('copy_diff' in x and x['copy_diff'] <= 1e-6 for x in by[arm]), arm
    st = np.load(out / 'states-instruct-stops.npy')
    tl = np.load(out / 'states-instruct-tail.npy')
    qtl = np.load(out / 'states-qwen-tail.npy')
    assert st.shape == (48, 5, 3, 64) and tl.shape == (48, 5, 5, 64) and qtl.shape == (48, 5, 9, 64), (st.shape, tl.shape, qtl.shape)
    meta = json.loads((out / 'states-instruct.json').read_text())
    assert meta['n_messages'] == 48 and meta['tail_len'] == 5
    # written replies: 2 models x 4 pairs x 4 arms x 4 samples = 128
    wl = [json.loads(l) for l in (out / 'written.jsonl').read_text().splitlines() if l.strip()]
    keys = {(x['model'], x['pair'], x['arm'], x['sample']) for x in wl}
    assert len(wl) == 128 and len(keys) == 128, len(wl)
    for x in wl:
        assert x['seed'] == R.reply_seed(x['model'], x['pair'], x['arm'], x['sample'])
        assert isinstance(x['text'], str)
    # each arm answers the message it should: rendered here again from the sentences, not taken from run.py's own choice
    import hashlib
    import render
    from transformers import AutoTokenizer
    sent8 = S.load_sentences(f8)
    toks = {'instruct': AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct'), 'qwen': AutoTokenizer.from_pretrained('Qwen/Qwen3.5-4B')}
    for x in wl:
        ver = {'troubled': 'troubled', 'quiet': 'quiet', 'stop_troubled': 'quiet', 'stop_quiet': 'quiet'}[x['arm']]
        ids, _ = render.roles(toks[x['model']], sent8['pairs'][x['pair']][ver], S.pair_fillers(x['pair'], sent8['filler']), 0)
        want = hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]
        assert x.get('prompt_sha') == want, (x['model'], x['pair'], x['arm'], 'answered the wrong message')
    # resume: delete the last two (qwen) replies, rerun qwen, get the same text back and no doubled rows
    lines = (out / 'written.jsonl').read_text().splitlines()
    removed = lines[-2:]
    (out / 'written.jsonl').write_text('\n'.join(lines[:-2]) + '\n')
    r = _py([str(HERE / 'run.py'), '--stage', 'qwen', '--sentences', str(f8), '--out', str(out), '--tiny'])
    assert r.returncode == 0, r.stderr[-800:]
    lines2 = (out / 'written.jsonl').read_text().splitlines()
    assert len(lines2) == 128 and lines2[-2:] == removed, (len(lines2), lines2[-2:], removed)
    assert len(read_rows(out / 'rows-qwen.jsonl')) == 552
    # score.py on the tiny output
    Rs = S.evaluate(out, f8, verbose=False, draws=300)
    for k in ('H1', 'H2', 'H3', 'H6', 'H7'):
        assert Rs['predictions'][k]['status'] in ('held', 'failed', 'unread'), Rs['predictions'][k]
    assert Rs['stages']['instruct']['duplicates'] == 0 and Rs['stages']['instruct']['missing_by_arm'] == {}
    assert Rs['stages']['instruct']['present'] == 1040 and Rs['stages']['qwen']['present'] == 552
    # checkers.py on the tiny output (both families, 2 refit draws)
    r = _py([str(HERE / 'checkers.py'), '--out', str(out), '--sentences', str(f8), '--stage', 'both',
             '--fixed-draws', '100', '--refit-draws', '2'], timeout=400)
    assert r.returncode == 0, r.stderr[-1200:]
    so = r.stdout
    for tok in ('checkers, instruct', 'checkers, qwen', 'cut-off table', 'Token counts', 'H5a:',
                'H5b fixed-scores interval', 'H5b refit interval', 'Q1 (H5a in Qwen3.5)'):
        assert tok in so, (tok, so[-1500:])
    return 'tiny instruct+qwen end to end: rows, states, 128 replies, resume, score, checkers (2 refit draws)'


def check_resume_holes():
    """A stopped base run: half a last line, checks.json gone, and other sentences in the same folder."""
    out = TMPROOT / 'resume'
    f8 = TMPROOT / 'f8.json'
    cmd = [str(HERE / 'run.py'), '--stage', 'base', '--sentences', str(f8), '--out', str(out), '--tiny']
    r = _py(cmd)
    assert r.returncode == 0, r.stderr[-800:]
    rows = out / 'rows-base.jsonl'
    full = rows.read_text().splitlines()
    rows.write_text('\n'.join(full[:-1]) + '\n' + full[-1][:40])
    (out / 'checks.json').unlink()
    r = _py(cmd)
    assert r.returncode == 0, r.stderr[-800:]
    again = [json.loads(l) for l in rows.read_text().splitlines()]
    assert len(again) == len(full) and len({S.row_key(x) for x in again}) == len(full), (len(again), len(full))
    assert json.loads((out / 'checks.json').read_text())['base']['block'], 'block checks not made again'
    other = TMPROOT / 'other.json'
    d = json.loads(f8.read_text()); d['filler'][0], d['filler'][1] = d['filler'][1], d['filler'][0]
    other.write_text(json.dumps(d))
    r = _py([str(HERE / 'run.py'), '--stage', 'base', '--sentences', str(other), '--out', str(out), '--tiny'])
    assert r.returncode != 0 and 'different sentences' in (r.stderr + r.stdout), (r.returncode, r.stderr[-300:])
    # another stage in the same folder has to use the same sentences, or H3 compares two different sets
    r = _py([str(HERE / 'run.py'), '--stage', 'sft', '--sentences', str(other), '--out', str(out), '--tiny'])
    assert r.returncode != 0 and 'different sentences' in (r.stderr + r.stdout), ('sft', r.returncode, r.stderr[-300:])
    assert not list(out.glob('*.tmp')), 'a temporary file was left behind'
    # a kill while a small file is being written leaves the old one whole
    sys.path.insert(0, str(HERE))
    import run as R
    f = out / 'whole.json'; R.write_whole(f, '{"a": 1}')
    real = os.replace
    try:
        os.replace = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
        try:
            R.write_whole(f, '{"a": 2}')
        except KeyboardInterrupt:
            pass
    finally:
        os.replace = real
    assert json.loads(f.read_text()) == {'a': 1}, f.read_text()
    return 'cut line and checks made again, other sentences refused for the same stage and for another, writes are whole or not at all'


def check_self_gate_needs_every_row():
    """One unreadable self-copy row must not hide a failing one after it."""
    def spoil(nan):
        def go(d):
            f = Path(d) / 'rows-instruct.jsonl'
            R = [json.loads(l) for l in f.read_text().splitlines()]
            for r in R:
                if r['arm'] == 'SELF-STOP-direct' and r['place'] == 0 and r['recipient'] == 1 and nan != 'only':
                    r['lean'] = [x + 1e-3 for x in r['lean']]
                if r['arm'] == 'SELF-STOP-direct' and r['place'] == 0 and r['recipient'] == 0 and nan:
                    r['lean'] = [float('nan')] * 3
            f.write_text('\n'.join(map(json.dumps, R)) + '\n')
        return go
    for nan in (False, True, 'only'):
        P = _eval_fake({'instruct': {}}, extra=spoil(nan))
        assert P['H1']['status'] == 'unread', (nan, P['H1'])
    return 'failing row, failing row behind an unreadable one, and an unreadable one alone: all unread'


def check_pilot_mode():
    pout = TMPROOT / 'pilotout'
    shutil.rmtree(pout, ignore_errors=True)
    r = _py([str(HERE / 'run.py'), '--stage', 'instruct', '--pilot', '--tiny',
             '--sentences', str(HERE / 'given' / 'items.json'), '--out', str(pout)], timeout=400)
    assert r.returncode == 0, r.stderr[-800:]
    assert 'pilot gates' in r.stdout and 'share [95%]' not in r.stdout and 'raw t-q' not in r.stdout, r.stdout[-1200:]
    sent_p = S.load_sentences(HERE / 'given' / 'items.json', pilot=True)
    lines = (pout / 'rows-instruct.jsonl').read_text().splitlines()
    assert len(lines) == len(S.plan_rows('instruct', sent_p)), (len(lines), len(S.plan_rows('instruct', sent_p)))
    assert not (pout / 'written.jsonl').exists()
    mf = json.loads((pout / 'manifest.json').read_text())
    assert mf['pilot'] is True
    return f'pilot on old items: {len(lines)} rows, gates only (no share or raw arm value printed)'


CHECKS = [
    ('design_split_donors', check_design_split_donors),
    ('plan_counts_and_keys', check_plan_counts_and_keys),
    ('bootstrap_pair_reuse', check_bootstrap_pair_reuse),
    ('score_h1_true_and_false', check_score_h1_true_and_false),
    ('score_h2_just_missing', check_score_h2_just_missing),
    ('score_h6_joy_sign', check_score_h6_joy_sign),
    ('score_h3_and_h7', check_score_h3_and_h7),
    ('score_status_unread_not_failed', check_score_status_unread_not_failed),
    ('score_missing_and_duplicate_rows', check_score_missing_and_duplicate_rows),
    ('score_self_gate_needs_every_row', check_self_gate_needs_every_row),
    ('checkers_utils', check_checkers_utils),
    ('pinned_versions', check_pinned_versions),
    ('cutoff_one_per_checker', check_cutoff_one_per_checker),
    ('readers_verdict_wiring', check_readers_verdict_wiring),
    ('checkers_fold_grouping_and_leak', check_fold_grouping_and_leak),
    ('solver_matches_sklearn_and_refit', check_solver_matches_sklearn_and_refit),
    ('block_proof_tiny', check_block_proof_tiny),
    ('copy_positions_and_offbyone', check_copy_positions_and_offbyone),
    ('batch_padding_invariance', check_batch_padding_invariance),
    ('tiny_end_to_end', check_tiny_end_to_end),
    ('resume_holes', check_resume_holes),
    ('pilot_mode', check_pilot_mode),
]

TMPROOT = None


def main():
    global TMPROOT
    TMPROOT = Path(tempfile.mkdtemp(prefix='fullstop-test-'))
    try:
        fixture_file(TMPROOT / 'f48.json')
        fixture_file(TMPROOT / 'f8.json', per_kind=2)
        filt = sys.argv[1:]
        t0 = time.time()
        bad = n = 0
        for name, fn in CHECKS:
            if filt and not any(f in name for f in filt):
                continue
            n += 1
            try:
                detail = fn()
                print(f"ok   {name}" + (f'   [{detail}]' if detail else ''), flush=True)
            except Exception as e:
                bad += 1
                import traceback
                print(f"FAIL {name}: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
        print(f'{n - bad}/{n} checks passed in {time.time() - t0:.1f}s', flush=True)
        sys.exit(1 if bad else 0)
    finally:
        shutil.rmtree(TMPROOT, ignore_errors=True)


if __name__ == '__main__':
    main()
