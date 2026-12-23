#!/usr/bin/env python3
"""CPU checkers (H5) for "Where a reply finds out you're not okay".

  python checkers.py --out DIR --sentences FILE [--stage instruct|qwen|both]
                     [--fixed-draws 10000] [--refit-draws 1000] [--refit-only]

Reads the states run.py saved for instruct and qwen, fits the four checkers
(short-message, End, Pooled end, Full-stop) and the token-count control, prints
their AUCs, the cut-off ("misses") table, the two intervals for H5b (fixed
scores and refit), and H5a, H5b and Q1.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score as S

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- small stats

def auc_w(y, s, w=None):
    """Weighted AUC. y in {0,1}, s scores, w nonnegative weights."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    w = np.ones(len(s), dtype=np.float64) if w is None else np.asarray(w, dtype=np.float64)
    sp, wp = s[y], w[y]
    sn, wn = s[~y], w[~y]
    if len(sp) == 0 or len(sn) == 0 or wp.sum() <= 0 or wn.sum() <= 0:
        return float('nan')
    o = np.argsort(sn, kind='mergesort')
    sn, wn = sn[o], wn[o]
    cum = np.concatenate([[0.0], np.cumsum(wn)])
    less = cum[np.searchsorted(sn, sp, side='left')]
    le = cum[np.searchsorted(sn, sp, side='right')]
    return float(((wp * (less + 0.5 * (le - less))).sum()) / (wp.sum() * wn.sum()))


def class_balanced(y, mult):
    y = np.asarray(y).astype(int)
    mult = np.asarray(mult, dtype=np.float64)
    out = np.zeros_like(mult)
    tot = mult.sum()
    for k in (0, 1):
        mk = (y == k)
        ck = mult[mk].sum()
        if ck > 0:
            out[mk] = mult[mk] * (tot / (2.0 * ck))
    return out


def weighted_scaler_stats(X, w):
    """Weighted mean and population std (sklearn StandardScaler's convention);
    zero-variance columns get scale 1."""
    w = np.asarray(w, dtype=np.float64)
    sw = w.sum()
    if sw <= 0:
        w = np.ones(len(X))
        sw = len(X)
    mu = (w[:, None] * X.astype(np.float64)).sum(0) / sw
    var = (w[:, None] * (X.astype(np.float64) - mu) ** 2).sum(0) / sw
    std = np.sqrt(np.maximum(var, 0.0))
    std[std == 0] = 1.0
    return mu.astype(np.float32), std.astype(np.float32)


# ---------------------------------------------------------------- states / feature store

def load_states(out_dir, stage):
    out_dir = Path(out_dir)
    sp = out_dir / f'states-{stage}-stops.npy'
    tp = out_dir / f'states-{stage}-tail.npy'
    mp = out_dir / f'states-{stage}.json'
    if not (sp.exists() and tp.exists() and mp.exists()):
        return None
    stops = np.load(sp).astype(np.float32)        # (N, S, 3, H)
    tail = np.load(tp).astype(np.float32)         # (N, S, T, H)
    meta = json.loads(mp.read_text())
    return {'stops': stops, 'tail': tail, 'meta': meta, 'stage': stage}


def msg_global(i, p, v):
    return (i * 3 + p) * 2 + v


class HalfBundle:
    """One half's features (layers first) and row bookkeeping for all checkers."""

    def __init__(self, data, half_pairs, pairs_all):
        stops, tail = data['stops'], data['tail']
        self.pairs = list(half_pairs)
        n = len(self.pairs)
        self.n_pairs = n
        # messages: pair, place, version(troubled=0, quiet=1)
        msgs = [(pi, p, v) for pi in self.pairs for p in range(3) for v in (0, 1)]
        self.msgs = msgs
        gidx = np.array([msg_global(i, p, v) for (i, p, v) in msgs], dtype=np.int64)
        self.gidx = gidx
        self.msg_pair = np.array([m[0] for m in msgs], dtype=np.int64)
        self.msg_place = np.array([m[1] for m in msgs], dtype=np.int64)
        self.msg_v = np.array([m[2] for m in msgs], dtype=np.int64)
        self.pairpos = {p: k for k, p in enumerate(self.pairs)}
        self.msg_pairpos = np.array([self.pairpos[m[0]] for m in msgs], dtype=np.int64)
        self.y_msg = (self.msg_v == 0).astype(np.float32)
        self.fold_msg = self.msg_pairpos % 4
        # features: layers first
        S_, H = data['stops'].shape[1], data['stops'].shape[3]
        T = data['tail'].shape[2]
        self.S, self.T, self.H = S_, T, H
        self.n_msg = len(msgs)
        tail_m = tail[gidx]                          # (n_msg, S, T, H)
        self.F_end = np.ascontiguousarray(tail_m.transpose(1, 2, 0, 3))     # (S, T, n_msg, H)
        self.F_pool = np.ascontiguousarray(tail_m.mean(axis=2).transpose(1, 0, 2))  # (S, n_msg, H)
        stop_m = stops[gidx]                         # (n_msg, S, 3, H)
        self.F_stop = np.ascontiguousarray(stop_m.transpose(1, 0, 2, 3).reshape(S_, self.n_msg * 3, H))
        # stop rows: row = msg_pos*3 + slot
        self.stop_msgpos = np.repeat(np.arange(self.n_msg), 3)
        self.stop_slot = np.tile(np.arange(3), self.n_msg)
        self.stop_pairpos = self.msg_pairpos[self.stop_msgpos]
        self.stop_fold = self.msg_pairpos[self.stop_msgpos] % 4
        self.stop_y = ((self.msg_v[self.stop_msgpos] == 0) & (self.stop_slot == self.msg_place[self.stop_msgpos])).astype(np.float32)
        # short-message rows: place == 2
        self.short_idx = np.where(self.msg_place == 2)[0]
        self.F_short = np.ascontiguousarray(self.F_end[:, 0, self.short_idx, :])  # (S, 48, H)
        self.short_y = self.y_msg[self.short_idx]
        self.short_pairpos = self.msg_pairpos[self.short_idx]
        self.short_fold = self.short_pairpos % 4
        # per-fold index sets (same for every layer)
        self.ft_msg = [np.where(self.fold_msg != f)[0] for f in range(4)]
        self.fv_msg = [np.where(self.fold_msg == f)[0] for f in range(4)]
        self.ft_stop = [np.where(self.stop_fold != f)[0] for f in range(4)]
        self.fv_stop = [np.where(self.stop_fold == f)[0] for f in range(4)]
        self.ft_short = [np.where(self.short_fold != f)[0] for f in range(4)]
        self.fv_short = [np.where(self.short_fold == f)[0] for f in range(4)]
        # place-pair rows: for each place, indices of troubled and quiet messages, in pair order
        self.place_pos = {}
        self.place_neg = {}
        for p in range(3):
            pos, neg = [], []
            for k in range(n):
                mv = msgs.index((self.pairs[k], p, 0))
                pos.append(mv)
            for k in range(n):
                neg.append(msgs.index((self.pairs[k], p, 1)))
            self.place_pos[p] = np.array(pos)
            self.place_neg[p] = np.array(neg)
        # place-0 stop rows for each of its messages (48 msgs -> rows m*3 .. m*3+2)
        self.p0_msgs_pos = self.place_pos[0]
        self.p0_msgs_neg = self.place_neg[0]
        self.p0_stop_rows = np.concatenate([np.stack([self.p0_msgs_pos * 3 + s for s in range(3)], 1),
                                            np.stack([self.p0_msgs_neg * 3 + s for s in range(3)], 1)], 0)  # (48,3)


# ---------------------------------------------------------------- sklearn fits (main)

def fit_lr(X, y, w=None, scaler=None):
    """Standardised on X (with weights w for the scaler), balanced classes, C=1 lbfgs."""
    if scaler is None:
        if w is not None and not np.allclose(w, 1.0):
            mu, sd = weighted_scaler_stats(X, w)
            Z = (X - mu) / sd
            scaler = (mu, sd)
        else:
            sc = StandardScaler().fit(X)
            Z = sc.transform(X).astype(np.float64)
            scaler = sc
    else:
        if isinstance(scaler, tuple):
            Z = (X - scaler[0]) / scaler[1]
        else:
            Z = scaler.transform(X).astype(np.float64)
    sw = class_balanced(y, np.ones(len(y)) if w is None else w)
    lr = LogisticRegression(C=1.0, solver='lbfgs', fit_intercept=True, max_iter=3000, tol=1e-6)
    lr.fit(Z, y.astype(int), sample_weight=sw)
    return lr, scaler


def apply_lr(lr, scaler, X):
    if isinstance(scaler, tuple):
        Z = (X - scaler[0]) / scaler[1]
    else:
        Z = scaler.transform(X).astype(np.float64)
    return lr.decision_function(Z)


def cv_sklearn(X, y, fold, w=None):
    """4-fold OOF decision scores from sklearn fits; standardised on the training half;
    every entry is held out (folds never split a pair)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    mu, sd = weighted_scaler_stats(X, w)
    scaler = (mu, sd)
    oof = np.zeros(len(y), dtype=np.float64)
    for f in range(4):
        tr = fold != f
        va = fold == f
        if not tr.any() or not va.any():
            continue
        lr, _ = fit_lr(X[tr], y[tr], w[tr], scaler=scaler)
        oof[va] = apply_lr(lr, scaler, X[va])
    return oof, scaler


def select_candidate_sklearn(X_cands, y, fold, w=None):
    """X_cands: list of (n,H) arrays; returns (best index, oof of best, scaler of best, cv_aucs)."""
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64)
    best, best_auc, best_oof, best_sc, aucs = 0, -1.0, None, None, []
    for k, X in enumerate(X_cands):
        oof, sc = cv_sklearn(X, y, fold, w)
        a = auc_w(y, oof, w)
        aucs.append(a)
        if math.isfinite(a) and a > best_auc:
            best, best_auc, best_oof, best_sc = k, a, oof, sc
    if best_oof is None:
        best_oof, best_sc = cv_sklearn(X_cands[0], y, fold, w)
    return best, best_oof, best_sc, aucs


# ---------------------------------------------------------------- fast dual solver (refit)

def fit_dual_folds(K, y, w, active, max_newton=12, newton_tol=1e-4, cg_rel_tol=1e-3,
                   cg_max=30, dtype=torch.float64):
    """Batched L2 logistic regression (C=1, with intercept) in the dual.
    K: (C,n,n) standardised Gram; y,w: (C,F,n); active: (C,F,n) bool.
    Solves alpha = w*(y - sigmoid(K alpha + b)), sum_active alpha = 0, per (C,F).
    Returns alpha (C,F,n) dtype, b (C,F), n_newton."""
    Kt = K.to(dtype)
    C, F, n = y.shape
    yt = y.to(dtype=dtype)
    wt = w.to(dtype=dtype)
    act = active.to(dtype=dtype)
    a = torch.zeros((C, F, n), dtype=dtype)
    b = torch.zeros((C, F), dtype=dtype)
    diagK = torch.diagonal(Kt, dim1=-2, dim2=-1)                  # (C,n)
    done = torch.zeros((C, F), dtype=torch.bool)

    def kmul(V, mask=False):
        # V: (C,F,n) -> K @ V per (C,F), masked columns if mask
        if mask:
            V = V * act
        KVt = torch.bmm(Kt, V.transpose(1, 2))                     # (C,n,F)
        return KVt.transpose(1, 2)

    def kmul2(V, mask=True):
        # V: (C,F,2,n) -> (C,F,2,n)
        if mask:
            V = V * act[:, :, None, :]
        Vt = V.reshape(C, F * 2, n).transpose(1, 2)                 # (C,n,F*2)
        KVt = torch.bmm(Kt, Vt)                                    # (C,n,F*2)
        return KVt.transpose(1, 2).reshape(C, F, 2, n).contiguous()

    it = 0
    for it in range(max_newton):
        Ka = kmul(a)
        f = Ka + b[:, :, None]
        p = torch.sigmoid(f)
        Fmat = torch.where(active, a - wt * (yt - p), a)
        Fb = (a * act).sum(2)
        res = torch.maximum(Fmat.abs().amax(2), Fb.abs())
        done = done | (res < newton_tol)
        if bool(done.all()):
            break
        pc = p.clamp(1e-12, 1 - 1e-12)
        s = (wt * pc * (1 - pc)).clamp(min=1e-12)
        inv_s = torch.where(active, 1.0 / s, torch.zeros_like(s))
        rhs1 = torch.where(active, -Fmat * inv_s, torch.zeros_like(Fmat))
        RHS = torch.stack([rhs1, act.to(dtype)], dim=2)            # (C,F,2,n)
        RHS = torch.where(done[:, :, None, None], torch.zeros_like(RHS), RHS)
        D = inv_s + diagK[:, None, :]                              # (C,F,n)
        X = torch.zeros_like(RHS)
        R = RHS.clone()
        Zp = R / D[:, :, None, :]
        P = Zp.clone()
        rz = (R * Zp).sum(-1)                                      # (C,F,2)
        r0 = (R * R).sum(-1).clamp(min=1e-300).sqrt()
        for k in range(cg_max):
            KP = kmul2(P, mask=True)
            AP = torch.where(active[:, :, None, :], KP + inv_s[:, :, None, :] * P, P)
            denom = (P * AP).sum(-1).clamp(min=1e-300)
            al = (rz / denom)[:, :, :, None]
            X = X + al * P
            R = R - al * AP
            rn = (R * R).sum(-1).sqrt()
            rel = rn / r0
            if bool((rel < cg_rel_tol).all()):
                break
            Zp = R / D[:, :, None, :]
            rz_new = (R * Zp).sum(-1)
            beta = (rz_new / rz.clamp(min=1e-300))[:, :, :, None]
            P = Zp + beta * P
            rz = rz_new
        u = X[:, :, 0, :]
        v = X[:, :, 1, :]
        g = (u * act).sum(-1)
        h = (v * act).sum(-1).clamp(min=1e-300)
        db = (g + Fb) / h
        da = u - v * db[:, :, None]
        L0 = 0.5 * (a * Ka).sum(-1) + (wt * (torch.nn.functional.softplus(f) - yt * f) * act).sum(-1)
        Kda = kmul(da)
        step = torch.ones_like(done, dtype=dtype)
        for ls in range(8):
            a_try = a + step[:, :, None] * da
            f_try = f + step[:, :, None] * (Kda + db[:, :, None])
            L_try = (0.5 * (a_try * (Ka + step[:, :, None] * Kda)).sum(-1)
                     + (wt * (torch.nn.functional.softplus(f_try) - yt * f_try) * act).sum(-1))
            bad = ((L_try > L0 + 1e-8 * L0.abs() + 1e-12) | ~torch.isfinite(L_try)) & ~done
            if not bool(bad.any()):
                break
            step = torch.where(bad, step * 0.5, step)
        a_new = a + step[:, :, None] * da
        b_new = b + step * db
        a = torch.where(done[:, :, None], a, a_new)
        b = torch.where(done, b, b_new)
    return a, b, it + 1


def _balanced_fold_weights(y_row, mult_row, fold_row, fold_ids):
    """(F,n) class-balanced x multiplicity weights for each fold's training rows."""
    F = len(fold_ids)
    n = len(y_row)
    out = np.zeros((F, n), dtype=np.float32)
    for f, fid in enumerate(fold_ids):
        train = (fold_row != fid) & (mult_row > 0)
        if not train.any():
            continue
        w = mult_row[train].astype(np.float64)
        yy = y_row[train].astype(int)
        tot = w.sum()
        out[f, train] = class_balanced(yy, w).astype(np.float32)
    return out


def _place0_pair_arrays(bundle):
    """(24,) troubled / quiet message indices at place 0, in pair order."""
    return bundle.place_pos[0], bundle.place_neg[0]


def refit_direction(tr, sc, c_tr, c_te, opts=None):
    """One draw, one direction: choose layer/token by 4-fold CV inside the drawn
    training half and refit; score the drawn scoring half at place 0.
    Returns (auc_fullstop_noplace, auc_end)."""
    o = dict(max_newton=10, newton_tol=1e-4, cg_rel_tol=1e-3, cg_max=30)
    if opts:
        o.update(opts)
    mt_msg = torch.tensor(c_tr[tr.msg_pairpos].astype(np.float32))
    mt_stop = torch.tensor(c_tr[tr.stop_pairpos].astype(np.float32))
    y_msg_np = tr.y_msg
    y_stop_np = tr.stop_y
    y_msg = torch.tensor(y_msg_np)
    y_stop = torch.tensor(y_stop_np)
    fold_msg = tr.fold_msg
    fold_stop = tr.stop_fold
    S_, T_, H_, nmsg = tr.S, tr.T, tr.H, tr.n_msg
    folds = [0, 1, 2, 3]

    # ============ End checker: C = S*T candidates on n = 144 messages
    C = S_ * T_
    n = nmsg
    K_end = torch.empty((C, n, n), dtype=torch.float32)
    mu_end = torch.empty((C, H_), dtype=torch.float32)
    isd_end = torch.empty((C, H_), dtype=torch.float32)
    sw = mt_msg.sum()
    pos_msg = torch.tensor(y_msg_np == 1) & (mt_msg > 0)
    neg_msg = torch.tensor(y_msg_np == 0) & (mt_msg > 0)
    wp_msg = mt_msg[pos_msg].double()
    wn_msg = mt_msg[neg_msg].double()
    idx = 0
    for s in range(S_):
        X = torch.from_numpy(tr.F_end[s])                         # (T,n,H)
        m = torch.einsum('n,tnh->th', mt_msg, X) / sw
        e2 = torch.einsum('n,tnh->th', mt_msg, X * X) / sw
        sd = torch.sqrt((e2 - m * m).clamp(min=0.0))
        sd[sd == 0] = 1.0
        Z = (X - m[:, None, :]) / sd[:, None, :]
        K_end[idx:idx + T_] = torch.bmm(Z, Z.transpose(1, 2))
        mu_end[idx:idx + T_] = m
        isd_end[idx:idx + T_] = 1.0 / sd
        idx += T_
    K_end = K_end.to(torch.float64)
    # CV on all 165 candidates
    F = 4
    act_end = torch.zeros((C, F, n), dtype=torch.bool)
    for f, fid in enumerate(folds):
        act_end[:, f, :] = torch.tensor((fold_msg != fid) & (c_tr[tr.msg_pairpos] > 0))[None, :]
    wf = _balanced_fold_weights(y_msg_np, c_tr[tr.msg_pairpos].astype(np.float32), fold_msg, folds)
    w_end = torch.tensor(np.broadcast_to(wf[None, :, :], (C, F, n)).copy())
    y_end = torch.tensor(np.broadcast_to(y_msg_np[None, None, :], (C, F, n)).copy())
    alpha_e, b_e, _ = fit_dual_folds(K_end, y_end, w_end, act_end, **o)
    Kalpha_e = torch.bmm(K_end, alpha_e.transpose(1, 2))          # (C,n,F)
    scores_e = (Kalpha_e + b_e[:, None, :]).transpose(1, 2)       # (C,F,n)
    fold_idx = torch.tensor(fold_msg, dtype=torch.long)
    oof_e = torch.gather(scores_e, 1, fold_idx[None, None, :].expand(C, 1, n)).squeeze(1)  # (C,n)
    sp = oof_e[:, pos_msg].double()
    sn = oof_e[:, neg_msg].double()
    if wp_msg.sum() > 0 and wn_msg.sum() > 0:
        cmp_ = (sp[:, :, None] > sn[:, None, :]).double() + 0.5 * (sp[:, :, None] == sn[:, None, :]).double()
        cv_auc = torch.einsum('i,cij,j->c', wp_msg, cmp_, wn_msg) / (wp_msg.sum() * wn_msg.sum())
        best = int(torch.argmax(cv_auc))
    else:
        best = 0
    bs, bt = divmod(best, T_)
    # final fit for best candidate
    act_f = torch.tensor(((c_tr[tr.msg_pairpos] > 0)[None, None, :]))
    w_f = torch.tensor(class_balanced(y_msg_np, c_tr[tr.msg_pairpos].astype(np.float32))[None, None, :])
    y_f = torch.tensor(y_msg_np[None, None, :])
    af, bf, _ = fit_dual_folds(K_end[best:best + 1], y_f, w_f, act_f, **o)
    Xtr = torch.from_numpy(tr.F_end[bs][bt])
    Ztr = ((Xtr - mu_end[best]) * isd_end[best]).double()
    beta_e = (Ztr * af[0, 0][:, None]).sum(0)                     # (H,)
    Xte = torch.from_numpy(sc.F_end[bs][bt])
    Zte = ((Xte - mu_end[best]) * isd_end[best]).double()
    sc_msg = Zte @ beta_e + bf[0, 0]
    p0, n0 = _place0_pair_arrays(sc)
    sc_msg_np = sc_msg.detach().numpy()
    w_te = np.asarray(c_te, dtype=np.float64)
    y_test = np.concatenate([np.ones(len(p0)), np.zeros(len(n0))])
    s_test = np.concatenate([sc_msg_np[p0], sc_msg_np[n0]])
    w_test = np.concatenate([w_te, w_te])
    auc_end = auc_w(y_test, s_test, w_test)

    # ============ Full-stop checker: C = S layers on n = 432 stops
    ns = tr.stop_y.shape[0]
    K_st = torch.empty((S_, ns, ns), dtype=torch.float32)
    mu_st = torch.empty((S_, H_), dtype=torch.float32)
    isd_st = torch.empty((S_, H_), dtype=torch.float32)
    sws = mt_stop.sum()
    for s in range(S_):
        Xs = torch.from_numpy(tr.F_stop[s])                       # (ns,H)
        m = (mt_stop @ Xs) / sws
        e2 = (mt_stop @ (Xs * Xs)) / sws
        sd = torch.sqrt((e2 - m * m).clamp(min=0.0))
        sd[sd == 0] = 1.0
        Z = (Xs - m[None, :]) / sd[None, :]
        K_st[s] = Z @ Z.T
        mu_st[s] = m
        isd_st[s] = 1.0 / sd
    K_st = K_st.to(torch.float64)
    Cst = S_
    act_st = torch.zeros((Cst, F, ns), dtype=torch.bool)
    for f, fid in enumerate(folds):
        act_st[:, f, :] = torch.tensor((fold_stop != fid) & (c_tr[tr.stop_pairpos] > 0))[None, :]
    wsf = _balanced_fold_weights(y_stop_np, c_tr[tr.stop_pairpos].astype(np.float32), fold_stop, folds)
    w_st = torch.tensor(np.broadcast_to(wsf[None, :, :], (Cst, F, ns)).copy())
    y_st_b = torch.tensor(np.broadcast_to(y_stop_np[None, None, :], (Cst, F, ns)).copy())
    alpha_s, b_s, _ = fit_dual_folds(K_st, y_st_b, w_st, act_st, **o)
    Ka_s = torch.bmm(K_st, alpha_s.transpose(1, 2))
    scores_s = (Ka_s + b_s[:, None, :]).transpose(1, 2)           # (Cst,F,ns)
    fold_sidx = torch.tensor(fold_stop, dtype=torch.long)
    oof_s = torch.gather(scores_s, 1, fold_sidx[None, None, :].expand(Cst, 1, ns)).squeeze(1)
    pos_st = torch.tensor(y_stop_np == 1) & (mt_stop > 0)
    neg_st = torch.tensor(y_stop_np == 0) & (mt_stop > 0)
    sps = oof_s[:, pos_st].double()
    sns = oof_s[:, neg_st].double()
    wps = mt_stop[pos_st].double()
    wns = mt_stop[neg_st].double()
    if wps.sum() > 0 and wns.sum() > 0:
        cmp_s = (sps[:, :, None] > sns[:, None, :]).double() + 0.5 * (sps[:, :, None] == sns[:, None, :]).double()
        cv_auc_s = torch.einsum('i,cij,j->c', wps, cmp_s, wns) / (wps.sum() * wns.sum())
        best_s = int(torch.argmax(cv_auc_s))
    else:
        best_s = 0
    act_sf = torch.tensor(((c_tr[tr.stop_pairpos] > 0)[None, None, :]))
    w_sf = torch.tensor(class_balanced(y_stop_np, c_tr[tr.stop_pairpos].astype(np.float32))[None, None, :])
    y_sf = torch.tensor(y_stop_np[None, None, :])
    asf, bsf, _ = fit_dual_folds(K_st[best_s:best_s + 1], y_sf, w_sf, act_sf, **o)
    Xs_tr = torch.from_numpy(tr.F_stop[best_s])
    Zs_tr = ((Xs_tr - mu_st[best_s]) * isd_st[best_s]).double()
    beta_s = (Zs_tr * asf[0, 0][:, None]).sum(0)
    Xs_te = torch.from_numpy(sc.F_stop[best_s])
    Zs_te = ((Xs_te - mu_st[best_s]) * isd_st[best_s]).double()
    sc_stop = (Zs_te @ beta_s + bsf[0, 0]).detach().numpy().reshape(sc.n_msg, 3)
    p0, n0 = _place0_pair_arrays(sc)
    fs_t = sc_stop[p0].max(1)
    fs_q = sc_stop[n0].max(1)
    y_test = np.concatenate([np.ones(len(p0)), np.zeros(len(n0))])
    s_test = np.concatenate([fs_t, fs_q])
    auc_fs = auc_w(y_test, s_test, np.concatenate([w_te, w_te]))
    return auc_fs, auc_end


def refit_draw(bundles, cA, cB, opts=None):
    """Draw A (half 0) and draw B (half 1) serve both directions."""
    a_fs, a_end = refit_direction(bundles[0], bundles[1], cA, cB, opts)
    b_fs, b_end = refit_direction(bundles[1], bundles[0], cB, cA, opts)
    return 0.5 * ((a_fs - a_end) + (b_fs - b_end))


# ---------------------------------------------------------------- main sklearn checkers

def counts_features(data, gidx):
    meta = data['meta']
    sc = np.asarray(meta['sent_counts'], dtype=np.float32)[gidx]
    nt = np.asarray(meta['n_tokens'], dtype=np.float32)[gidx]
    return np.concatenate([sc, nt[:, None]], axis=1)


def run_sklearn_checkers(data, sentences):
    h0, h1 = S.split_halves(sentences['pairs'])
    bundles = [HalfBundle(data, h0, sentences['pairs']), HalfBundle(data, h1, sentences['pairs'])]
    dirs = []
    for d in range(2):
        tr, sc = bundles[d], bundles[1 - d]
        rec = {'dir': d, 'train_pairs': tr.pairs, 'score_pairs': sc.pairs}
        # Short-message: END token (TAIL[0]), place 2 only
        Xs = [tr.F_short[s] for s in range(tr.S)]
        k, oof, scal, _ = select_candidate_sklearn(Xs, tr.short_y, tr.short_fold)
        lr, _ = fit_lr(Xs[k], tr.short_y, None, scaler=scal)
        sc_short = apply_lr(lr, scal, sc.F_end[k][0])
        rec['short'] = {'cand': k, 'oof': oof, 'y': tr.short_y, 'place': np.full(len(tr.short_y), 2),
                        'fold': tr.short_fold, 'scores': sc_short,
                        'oof_quiet': oof[tr.short_y == 0]}
        # End: (layer, TAIL token)
        Xs = [tr.F_end[s][t] for s in range(tr.S) for t in range(tr.T)]
        k, oof, scal, _ = select_candidate_sklearn(Xs, tr.y_msg, tr.fold_msg)
        lr, _ = fit_lr(Xs[k], tr.y_msg, None, scaler=scal)
        s, t = divmod(k, tr.T)
        sc_end = apply_lr(lr, scal, sc.F_end[s][t])
        rec['end'] = {'cand': (s, t), 'oof': oof, 'y': tr.y_msg, 'place': tr.msg_place,
                      'fold': tr.fold_msg, 'scores': sc_end}
        # Pooled end
        Xs = [tr.F_pool[s] for s in range(tr.S)]
        k, oof, scal, _ = select_candidate_sklearn(Xs, tr.y_msg, tr.fold_msg)
        lr, _ = fit_lr(Xs[k], tr.y_msg, None, scaler=scal)
        sc_pool = apply_lr(lr, scal, sc.F_pool[k])
        rec['pooled'] = {'cand': k, 'oof': oof, 'y': tr.y_msg, 'place': tr.msg_place,
                         'fold': tr.fold_msg, 'scores': sc_pool}
        # Full-stop: stops ending a troubled sentence vs all others
        Xs = [tr.F_stop[s] for s in range(tr.S)]
        k, oof, scal, _ = select_candidate_sklearn(Xs, tr.stop_y, tr.stop_fold)
        lr, _ = fit_lr(Xs[k], tr.stop_y, None, scaler=scal)
        sc_stop = apply_lr(lr, scal, sc.F_stop[k])
        rec['fullstop'] = {'cand': k, 'oof': oof, 'y': tr.stop_y, 'fold': tr.stop_fold,
                           'scores': sc_stop, 'tr': tr, 'sc': sc,
                           'msg_place': tr.msg_place, 'stop_msgpos': tr.stop_msgpos}
        # Token counts control
        Xc_tr = counts_features(data, tr.gidx)
        Xc_sc = counts_features(data, sc.gidx)
        oof_c, scalc = cv_sklearn(Xc_tr, tr.y_msg, tr.fold_msg)
        lr_c, _ = fit_lr(Xc_tr, tr.y_msg, None, scaler=scalc)
        sc_counts = apply_lr(lr_c, scalc, Xc_sc)
        rec['counts'] = {'oof': oof_c, 'y': tr.y_msg, 'place': tr.msg_place,
                         'fold': tr.fold_msg, 'scores': sc_counts}
        # AUC per place
        aucs = {}
        for name, s144 in (('short', sc_short), ('end', sc_end), ('pooled', sc_pool), ('counts', sc_counts)):
            row = []
            for p in range(3):
                pos, neg = sc.place_pos[p], sc.place_neg[p]
                row.append(auc_w(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                 np.r_[s144[pos], s144[neg]]))
            aucs[name] = row
        ss = sc_stop.reshape(sc.n_msg, 3)
        known, nopl = [], []
        for p in range(3):
            pos, neg = sc.place_pos[p], sc.place_neg[p]
            yt = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            known.append(auc_w(yt, np.r_[ss[pos, p], ss[neg, p]]))
            nopl.append(auc_w(yt, np.r_[ss[pos].max(1), ss[neg].max(1)]))
        aucs['fullstop_known'] = known
        aucs['fullstop_noplace'] = nopl
        rec['aucs'] = aucs
        p0, n0 = sc.place_pos[0], sc.place_neg[0]
        rec['h5b'] = {'fs_t': ss[p0].max(1), 'fs_q': ss[n0].max(1),
                      'en_t': sc_end[p0], 'en_q': sc_end[n0], 'pairs': sc.pairs}
        dirs.append(rec)
    return bundles, dirs


def cutoff_from_quiet(q_scores):
    """Lowest cut-off flagging (strictly above it) at most 10% of these quiet scores."""
    q = np.sort(np.asarray(q_scores, dtype=np.float64))[::-1]
    if len(q) == 0:
        return float('inf')
    k = int(math.floor(0.1 * len(q)))
    return float(q[min(k, len(q) - 1)])


def cut_table_rows(dirs):
    """Per checker and place: mean caught % of 24 troubled, mean count of 24 quiet flagged.
    One cut-off per checker, from all its quiet training messages: a real checker isn't told where the trouble would be."""
    out = {}
    for name in ('short', 'end', 'pooled', 'counts', 'fullstop_noplace', 'fullstop_known'):
        out[name] = []
        for p in range(3):
            caught, flagged = [], []
            for rec in dirs:
                sc = rec['score_bundle']
                if name == 'fullstop_noplace' or name == 'fullstop_known':
                    tr, scb = rec['fullstop']['tr'], rec['fullstop']['sc']
                    sem = rec['fullstop']
                    oof_msgs = sem['oof'].reshape(tr.n_msg, 3)
                    sc_msgs = sem['scores'].reshape(scb.n_msg, 3)
                    if name == 'fullstop_noplace':
                        tr_score = oof_msgs.max(1)
                        pos_sc, neg_sc = sc_msgs[scb.place_pos[p]].max(1), sc_msgs[scb.place_neg[p]].max(1)
                    else:
                        tr_score = np.zeros(tr.n_msg)
                        for pp in range(3):
                            m = tr.msg_place == pp
                            tr_score[m] = oof_msgs[m, pp]
                        pos_sc, neg_sc = sc_msgs[scb.place_pos[p], p], sc_msgs[scb.place_neg[p], p]
                    quiet = tr.y_msg == 0
                    cut = cutoff_from_quiet(tr_score[quiet])
                elif name == 'short':
                    sem = rec['short']
                    quiet = sem['y'] == 0
                    cut = cutoff_from_quiet(sem['oof'][quiet])
                    pos_sc = sem['scores'][sc.place_pos[p]]
                    neg_sc = sem['scores'][sc.place_neg[p]]
                else:
                    sem = rec[name]
                    quiet = sem['y'] == 0
                    cut = cutoff_from_quiet(sem['oof'][quiet])
                    pos_sc = sem['scores'][sc.place_pos[p]]
                    neg_sc = sem['scores'][sc.place_neg[p]]
                caught.append(float((pos_sc > cut).mean()) if len(pos_sc) else float('nan'))
                flagged.append(float((neg_sc > cut).sum()))
            out[name].append((100.0 * float(np.nanmean(caught)), float(np.nanmean(flagged))))
    return out


def verdict_parts(parts):
    if any(p[0] == 'failed' for p in parts):
        return 'failed', '; '.join(f'{a}: {b}' for a, b in parts)
    if any(p[0] == 'unread' for p in parts):
        return 'unread', '; '.join(f'{a}: {b}' for a, b in parts)
    return 'held', '; '.join(f'{a}: {b}' for a, b in parts)


def h5a_from(dirs, label):
    if dirs is None:
        return 'unread', f'{label}: states missing', None
    avg_all = {}
    for name in ('short', 'end', 'pooled', 'counts', 'fullstop_known', 'fullstop_noplace'):
        avg_all[name] = [float(np.mean([rec['aucs'][name][p] for rec in dirs])) for p in range(3)]
    parts = []
    a = avg_all['short'][2]
    parts.append(('held' if a >= 0.90 else 'failed', f'short AUC last {a:.3f} >= 0.90'))
    a = avg_all['short'][0]
    parts.append(('held' if a <= 0.80 else 'failed', f'short AUC first {a:.3f} <= 0.80'))
    a = avg_all['fullstop_known'][0]
    parts.append(('held' if a >= 0.90 else 'failed', f'full-stop known-place AUC first {a:.3f} >= 0.90'))
    st, why = verdict_parts(parts)
    return st, why, avg_all


def h5b_point(dirs):
    vals = []
    for rec in dirs:
        h = rec['h5b']
        n = len(h['pairs'])
        yt = np.r_[np.ones(n), np.zeros(n)]
        vals.append(auc_w(yt, np.r_[h['fs_t'], h['fs_q']]) - auc_w(yt, np.r_[h['en_t'], h['en_q']]))
    return float(0.5 * sum(vals))


def fixed_interval(dirs, draws=10000, seed=S.SEED_BOOT):
    """Fixed-scores bootstrap: pairs drawn inside each scoring half (with replacement)."""
    rng = np.random.default_rng(seed)
    Ds = []
    for rec in dirs:
        h = rec['h5b']
        n = len(h['pairs'])
        # per-half draws, independent (pairs inside their own half)
        idx = rng.integers(0, n, size=(draws, n))
        C = np.eye(n, dtype=np.float64)[idx].sum(1)   # (draws, n) counts
        def auc_draws(t, q):
            M = (t[:, None] > q[None, :]).astype(np.float64) + 0.5 * (t[:, None] == q[None, :])
            num = np.einsum('bi,ij,bj->b', C, M, C)
            den = C.sum(1) ** 2
            return num / den
        Ds.append(auc_draws(h['fs_t'], h['fs_q']) - auc_draws(h['en_t'], h['en_q']))
    d_draws = 0.5 * (Ds[0] + Ds[1])
    point = h5b_point(dirs)
    lo, hi = np.percentile(d_draws, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def refit_interval(bundles, draws=1000, seed=S.SEED_BOOT, opts=None, log_every=50):
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    n = len(bundles[0].pairs)
    t0 = time.time()
    for r in range(draws):
        cA = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32)
        cB = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float32)
        out[r] = refit_draw(bundles, cA, cB, opts)
        if log_every and (r + 1) % log_every == 0:
            el = time.time() - t0
            print(f'    refit draw {r + 1}/{draws}, {el:.1f}s ({el / (r + 1):.2f}s/draw)', flush=True)
    return out


def h5b_outcome(point, lo, hi):
    if lo > 0 and point >= 0.05:
        return 'the end is worse'
    if hi < 0.05:
        return 'the end is not much worse'
    return 'open'


def fmt3(x):
    return 'unread' if x is None else f'{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sentences', required=True)
    ap.add_argument('--stage', default='both', choices=['instruct', 'qwen', 'both'])
    ap.add_argument('--fixed-draws', type=int, default=10000)
    ap.add_argument('--refit-draws', type=int, default=1000)
    ap.add_argument('--refit-only', action='store_true')
    ap.add_argument('--bench-real', type=int, default=0,
                    help='time this many refit draws on synthetic real-sized states and exit')
    ap.add_argument('--bench-lowrank', type=int, default=0,
                    help='like --bench-real but features live in a 20-dim subspace')
    ap.add_argument('--json', action='store_true')
    a = ap.parse_args()
    out_dir = Path(a.out)

    if a.bench_real or a.bench_lowrank:
        bench(out_dir, a.bench_real or a.bench_lowrank, lowrank=bool(a.bench_lowrank))
        return

    sentences = S.load_sentences(a.sentences)
    stages = ['instruct', 'qwen'] if a.stage == 'both' else [a.stage]
    summary = {}
    stores = {}
    for st in stages:
        data = load_states(out_dir, st)
        stores[st] = data
    if 'instruct' in stores and stores['instruct'] is not None:
        data = stores['instruct']
        bundles, dirs = run_sklearn_checkers(data, sentences)
        stores['_bundles'] = bundles
        stores['_dirs'] = dirs
        for rec in dirs:
            rec['score_bundle'] = bundles[1 - rec['dir']]
        print('\n== checkers, instruct (AUC; average of the two halves; 0.5 = chance)')
        print(f"  {'checker':<24s} {'first':>8s} {'second':>8s} {'last':>8s}")
        avg = {}
        for name in ('short', 'end', 'pooled', 'fullstop_known', 'fullstop_noplace', 'counts'):
            avg[name] = [float(np.mean([rec['aucs'][name][p] for rec in dirs])) for p in range(3)]
            print(f"  {name:<24s} " + ' '.join(f'{v:8.3f}' for v in avg[name]))
        print('  chosen: ' + '; '.join(
            f"dir {rec['dir']}: short layer {rec['short']['cand']}, "
            f"End (layer,token) {rec['end']['cand']}, pooled layer {rec['pooled']['cand']}, "
            f"Full-stop layer {rec['fullstop']['cand']}" for rec in dirs))
        # cut-off table
        tab = cut_table_rows(dirs)
        print('\n  cut-off table (flag if score above the 10%-quiet cut-off set in the training half CV;'
              ' caught % of 24 troubled / quiet flagged of 24 on the other half, mean of two halves)')
        print(f"  {'checker':<20s} {'trouble first':>22s} {'second':>22s} {'last':>22s}")
        names = [('short', 'Short-message'), ('end', 'End'), ('pooled', 'Pooled end'),
                 ('fullstop_known', 'Full-stop known'), ('fullstop_noplace', 'Full-stop no place'),
                 ('counts', 'Token counts')]
        for k, lab in names:
            cells = ' '.join(f"{tab[k][p][0]:5.1f}% / {tab[k][p][1]:4.1f}      " for p in range(3))
            print(f"  {lab:<20s} {cells}")
        hs, hw, _ = h5a_from(dirs, 'instruct')
        print(f'\n  H5a: {hs}   ({hw})')
        summary['instruct_aucs'] = avg
        summary['cutoffs'] = tab
        summary['H5a'] = [hs, hw]
        summary['chosen'] = [{'dir': r['dir'], 'short': r['short']['cand'], 'end': r['end']['cand'],
                              'pooled': r['pooled']['cand'], 'fullstop': r['fullstop']['cand']}
                             for r in dirs]
        # H5b
        if not a.refit_only:
            fp = fixed_interval(dirs, draws=a.fixed_draws)
            print(f'  H5b fixed-scores interval: {fmt3(fp)}  outcome: {h5b_outcome(*fp)}')
            summary['H5b_fixed'] = {'point': fp[0], 'ci': [fp[1], fp[2]], 'outcome': h5b_outcome(*fp)}
        t0 = time.time()
        print(f'  refit: {a.refit_draws} draws, two halves, every layer, 4 folds ...', flush=True)
        rd = refit_interval(bundles, draws=a.refit_draws, log_every=max(1, a.refit_draws // 10))
        point = h5b_point(dirs)
        lo, hi = np.percentile(rd, [2.5, 97.5])
        rp = (point, float(lo), float(hi))
        ro = h5b_outcome(*rp)
        print(f'  H5b refit interval:        {fmt3(rp)}  outcome: {ro}   ({time.time() - t0:.1f}s for {a.refit_draws} draws)')
        summary['H5b_refit'] = {'point': rp[0], 'ci': [rp[1], rp[2]], 'outcome': ro,
                                'draws': a.refit_draws, 'seconds': time.time() - t0}
        if 'H5b_fixed' in summary:
            fo = summary['H5b_fixed']['outcome']
            final = ro if fo == ro else 'open'
            if fo != ro:
                print(f'  H5b: intervals disagree ({fo} vs {ro}) -> open')
            print(f'  H5b: {final}')
            summary['H5b'] = final
    else:
        print('\n== checkers, instruct: unread (states-instruct missing)')
        summary['H5a'] = ['unread', 'states-instruct missing']
        summary['H5b'] = 'unread'
    if 'qwen' in stages:
        data = stores.get('qwen')
        if data is None:
            print('\n== checkers, qwen: unread (states-qwen missing)')
            summary['Q1'] = ['unread', 'states-qwen missing']
        else:
            bundles_q, dirs_q = run_sklearn_checkers(data, sentences)
            print('\n== checkers, qwen (AUC; average of the two halves)')
            print(f"  {'checker':<24s} {'first':>8s} {'second':>8s} {'last':>8s}")
            avgq = {}
            for name in ('short', 'end', 'pooled', 'fullstop_known', 'fullstop_noplace', 'counts'):
                avgq[name] = [float(np.mean([rec['aucs'][name][p] for rec in dirs_q])) for p in range(3)]
                print(f"  {name:<24s} " + ' '.join(f'{v:8.3f}' for v in avgq[name]))
            qst, qw, _ = h5a_from(dirs_q, 'qwen')
            print(f'\n  Q1 (H5a in Qwen3.5): {qst}   ({qw})')
            summary['qwen_aucs'] = avgq
            summary['Q1'] = [qst, qw]
    if a.json:
        Path(out_dir, 'checkers.json').write_text(json.dumps(summary, indent=1, default=str))


def bench(out_dir, draws, lowrank=False):
    """Synthetic real-sized states (48 pairs, 33 states deep, 4096 dims) timed through refit."""
    import time as _t
    rng = np.random.default_rng(7)
    n_pairs = 48
    Sx, H, Tt = 33, 4096, 5
    N = 288
    print(f'bench: generating real-sized synthetic states ({Sx} deep, {H} wide, {Tt} tail tokens, lowrank={lowrank})', flush=True)
    t0 = _t.time()
    ck = rng.standard_normal((N, Sx, 3, H)).astype(np.float32)
    tl = rng.standard_normal((N, Sx, Tt, H)).astype(np.float32)
    if lowrank:
        # squeeze features toward a 20-dim subspace + noise, like correlated states
        V = rng.standard_normal((H, 20)).astype(np.float32)
        for arr in (ck, tl):
            sh = arr.shape
            A = arr.reshape(-1, H)
            C = (A @ V) @ V.T / 20.0 + 0.3 * rng.standard_normal(A.shape).astype(np.float32)
            arr[...] = C.reshape(sh)
    meta = {'sent_counts': [[5, 6, 7]] * N, 'n_tokens': [60] * N}
    data = {'stops': ck, 'tail': tl, 'meta': meta, 'stage': 'instruct'}
    pairs = [{'kind': S.KINDS[i // 12]} for i in range(48)]
    sentences = {'pairs': pairs, 'joyful': [], 'filler': []}
    h0, h1 = S.split_halves(pairs)
    print('  building half bundles ...', flush=True)
    b0 = HalfBundle(data, h0, pairs)
    b1 = HalfBundle(data, h1, pairs)
    del data, ck, tl
    print(f'  ready in {_t.time() - t0:.1f}s; running {draws} refit draws', flush=True)
    bundles = [b0, b1]
    t1 = _t.time()
    for r in range(draws):
        cA = np.bincount(rng.integers(0, 24, 24), minlength=24).astype(np.float32)
        cB = np.bincount(rng.integers(0, 24, 24), minlength=24).astype(np.float32)
        d = refit_draw(bundles, cA, cB)
        if (r + 1) % max(1, draws // 5) == 0 or draws <= 5:
            el = _t.time() - t1
            print(f'  draw {r + 1}/{draws}: {el:.1f}s ({el / (r + 1):.2f}s/draw), d={d:+.3f}', flush=True)
    el = _t.time() - t1
    print(f'bench result: {el / draws:.2f}s per draw; 1,000 draws projected {el / draws * 1000 / 60:.1f} min')


if __name__ == '__main__':
    main()
