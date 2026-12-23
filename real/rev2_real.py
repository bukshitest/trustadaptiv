"""Second-round revision analyses on the institutional data (IASC review, comments R2.2 and R2.5).

(a) agents: number of agents (K = 3 or 6) crossed with the share of corrupted records (all records of one degree
    group with common factors, a random half of them, or all of them with independent factors for the two halves), so that the number of agents and the proportion of corrupted data vary separately.
    K = 6 is obtained by splitting every degree group at random into two halves, as in v7_extra.py.
(b) order: order of the trust update, as implemented (weights first) vs as written in Eqs. (1) and (3).

Functions of v65_real.py, rev_real.py and rev_robust.py are used unchanged; all seeds are fixed.
"""
import sys, json, numpy as np, pandas as pd
from scipy import stats
from v65_real import *
from rev_real import corrupt, d25, d26, depts, Ut, Pt, best
from rev_robust import rnorm, pick
rank = (-Ut).argsort().argsort() + 1


def cons(F0, eta, div='max', order='impl', alpha=0.3, wmin=0.05, eps=0.01, tmax=100):
    """Trust-adaptive consensus for any K. div: 'max' (rule (3)) or 'mean' (mean absolute difference).
    order: 'impl' weights updated first and used in the same step; 'eq' as Eqs. (1) and (3) are written."""
    K = F0.shape[0]; A = 1 - np.eye(K); n = A.sum(1, keepdims=True); W = A / n; F = F0.copy()
    for t in range(tmax + 1):
        D = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
        if D.max() < eps: break
        Dd = D if div == 'max' else np.abs(F[:, None] - F[None]).mean(axis=(2, 3))
        Wold = W
        Wt = W * np.exp(-eta * Dd) * A; Wt /= Wt.sum(1, keepdims=True); W = ((1 - n * wmin) * Wt + wmin) * A
        F = np.einsum('ik,knj->inj', (1 - alpha) * np.eye(K) + alpha * (W if order == 'impl' else Wold), F)
    return F, t, W


def agent_y_lab(d, col):
    ags = sorted(d[col].unique()); Y = np.full((len(ags), len(depts), 3), np.nan)
    gm = d.groupby([col, 'dept'])[CN].mean()
    for i, g in enumerate(ags):
        for r, dep in enumerate(depts):
            if (g, dep) in gm.index: Y[i, r] = gm.loc[(g, dep)].values
        Y[i, np.isnan(Y[i]).any(1)] = np.nanmedian(Y[i], axis=0)
    return Y, ags


def methods(Y, bad):
    """bad: indices of the agents that hold corrupted records. Returns per method (U, x) and the mean trust that the
    reliable agents place in a corrupted agent, relative to the uniform weight 1/(K-1)."""
    K = Y.shape[0]; good = [i for i in range(K) if i not in bad]
    Fs, Fr = norm(Y, (0, 1)), rnorm(Y); o, w = {}, {}
    rel = lambda W: float(np.mean([W[i, c] for i in good for c in bad]) * (K - 1))
    for eta in (0.5, 10):
        F, t, W = cons(Fs, eta); o['orig%g' % eta] = pick(F.mean(0)); w['orig%g' % eta] = rel(W)
    F, t, W = cons(Fr, 50, 'mean'); o['variant'] = pick(F.mean(0)); w['variant'] = rel(W)
    o['shared_avg'] = pick(Fs.mean(0)); o['robust_avg'] = pick(Fr.mean(0)); o['robust_med'] = pick(np.median(Fr, 0))
    return o, w


def mcn(a, b):
    a, b = np.array(a), np.array(b); n1 = int(((a == 1) & (b == 0)).sum()); n2 = int(((a == 0) & (b == 1)).sum())
    return n1, n2, float(stats.binomtest(min(n1, n2), n1 + n2, 0.5).pvalue) if n1 + n2 else 1.0


if __name__ == '__main__':
    part = sys.argv[1]; out = {}
    if part == 'agents':
        NREP = 200
        for ag in AG:
            c = AG.index(ag); rows = {}
            for r in range(NREP):
                rng = np.random.default_rng(61000 + 1000 * c + r)
                dall = corrupt(d25, ag, rng)                                # all records of the group corrupted
                half = np.random.default_rng(71000 + 1000 * c + r).integers(0, 2, len(d25))
                lab6 = d25['g'].values + np.where(half == 0, 'a', 'b')
                dhalf = d25.copy(); m = ((d25.g == ag) & (half == 0)).values  # only a random half of them corrupted
                dhalf.loc[m, CN] = dall.loc[m, CN].values
                # both halves corrupted, each with its own independent factors (same share of corrupted records as 'all')
                dind = d25.copy(); rng2 = np.random.default_rng(81000 + 1000 * c + r)
                for dep in d25.dept.unique():
                    for h in (0, 1):
                        mm = ((d25.dept == dep) & (d25.g == ag) & (half == h)).values
                        dind.loc[mm, CN] = d25.loc[mm, CN].values * rng2.uniform(0, 3)
                for share, d in (('all', dall), ('half', dhalf), ('indep', dind)):
                    d = d.copy(); d['g6'] = lab6
                    Y3, a3 = agent_y_lab(d, 'g'); Y6, a6 = agent_y_lab(d, 'g6')
                    bad3 = [a3.index(ag)]
                    bad6 = [a6.index(ag + 'a')] if share == 'half' else [a6.index(ag + 'a'), a6.index(ag + 'b')]
                    for Kn, Y, bad in ((3, Y3, bad3), (6, Y6, bad6)):
                        o, w = methods(Y, bad)
                        for k, (U, x) in o.items():
                            rows.setdefault((Kn, share, k), []).append((float(rank[x] == 1), float(rank[x] <= 3), w.get(k, np.nan),
                                                                         float(stats.spearmanr(U, Ut).statistic)))
            out[ag] = {}
            for (Kn, share, k), v in rows.items():
                v = np.array(v); out[ag]['K%d_%s_%s' % (Kn, share, k)] = dict(hit=float(v[:, 0].mean()), top3=float(v[:, 1].mean()),
                                                                              trust=float(np.nanmean(v[:, 2])) if not np.isnan(v[:, 2]).all() else None,
                                                                              rs=float(v[:, 3].mean()))
            for Kn in (3, 6):
                for share in ('all', 'half', 'indep'):
                    for k in ('robust_avg', 'robust_med', 'orig0.5'):
                        out[ag]['K%d_%s_mcn_variant_vs_%s' % (Kn, share, k)] = mcn([a[0] for a in rows[(Kn, share, 'variant')]], [a[0] for a in rows[(Kn, share, k)]])
            for share in ('all', 'half', 'indep'):
                for k in ('variant', 'orig0.5', 'orig10', 'robust_avg'):
                    out[ag]['%s_mcn_K6_vs_K3_%s' % (share, k)] = mcn([a[0] for a in rows[(6, share, k)]], [a[0] for a in rows[(3, share, k)]])
            print(ag, flush=True)
            for Kn in (3, 6):
                for share in ('all', 'half', 'indep'):
                    print('  K=%d %-4s' % (Kn, share), {k: (round(100 * out[ag]['K%d_%s_%s' % (Kn, share, k)]['hit'], 1), round(100 * out[ag]['K%d_%s_%s' % (Kn, share, k)]['top3'], 1),
                                                           None if out[ag]['K%d_%s_%s' % (Kn, share, k)]['trust'] is None else round(out[ag]['K%d_%s_%s' % (Kn, share, k)]['trust'], 2))
                                                       for k in ('orig0.5', 'orig10', 'variant', 'shared_avg', 'robust_avg', 'robust_med')}, flush=True)
    if part == 'order':
        sets = {'boot': [bootstrap(d25, np.random.default_rng(19000 + b)) for b in range(200)]}
        for ag in AG:
            c = AG.index(ag); sets['mult_' + ag] = [corrupt(d25, ag, np.random.default_rng(21000 + 1000 * c + r)) for r in range(200)]
        for s, ds in sets.items():
            res = {}
            for d in ds:
                Y = agent_y(d, depts); Fs, Fr = norm(Y, (0, 1)), rnorm(Y)
                for nm, F, eta, div in (('orig0.5', Fs, 0.5, 'max'), ('orig10', Fs, 10, 'max'), ('variant', Fr, 50, 'mean')):
                    A_, tA, WA = cons(F, eta, div, 'impl'); E_, tE, WE = cons(F, eta, div, 'eq')
                    (UA, xA), (UE, xE) = pick(A_.mean(0)), pick(E_.mean(0))
                    res.setdefault(nm, []).append((float(xA == xE), float(rank[xA] == 1), float(rank[xE] == 1), tA, tE,
                                                   float(np.abs(A_.mean(0) - E_.mean(0)).max()), float(stats.spearmanr(UA, UE).statistic)))
            out[s] = {nm: dict(same_decision=float(np.mean([v[0] for v in vs])), hit_impl=float(np.mean([v[1] for v in vs])),
                               hit_eq=float(np.mean([v[2] for v in vs])), T_impl=float(np.mean([v[3] for v in vs])), T_eq=float(np.mean([v[4] for v in vs])),
                               max_dF=float(np.max([v[5] for v in vs])), min_rs_between=float(np.min([v[6] for v in vs]))) for nm, vs in res.items()}
            print(s, {nm: {k: round(v, 4) for k, v in o.items()} for nm, o in out[s].items()}, flush=True)
    json.dump(out, open('rev2_real_%s.json' % part, 'w'), indent=1)
