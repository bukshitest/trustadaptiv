"""Revision analyses on the institutional data (reviewer comments R1.1, R1.4, R1.5, R1.7, R2.3, R2.4)."""
import json, numpy as np, pandas as pd
from scipy import stats
from v65_real import *

d25, d26 = prep('kpi2025.pkl'), prep('kpi2026.pkl')
depts = sorted(set(d25.dept) & set(d26.dept)); Ut, Pt, best = truth(d26, depts)
out = {}


def bi_cheb(d, dp=depts):
    X = norm(d.groupby('dept')[CN].mean().reindex(dp).values, 0)
    U, Pm = utility(X); return U, int(np.argmax(np.where(Pm, U, -np.inf)))


def ma(d, dp=depts, adaptive=True, eta=0.5):
    F = norm(agent_y(d, dp), (0, 1)); Fk, T, W, _ = consensus(F, adaptive, eta=eta)
    U, Pm = utility(Fk.mean(0)); return U, int(np.argmax(np.where(Pm, U, -np.inf))), W, F


def bi_ws(d, dp=depts):
    X = norm(d.groupby('dept')[CN].mean().reindex(dp).values, 0); s = X @ LAM; return s, int(np.argmax(s))


def med(d, dp=depts):
    F = norm(agent_y(d, dp), (0, 1)); U, Pm = utility(np.median(F, 0)); return U, int(np.argmax(np.where(Pm, U, -np.inf)))


METH = dict(proposed=lambda d: ma(d)[:2], bi_cheb=bi_cheb, bi_ws=bi_ws, median=med)

def corrupt(d, agent, rng):
    d = d.copy()
    for dep in d.dept.unique():
        m = (d.dept == dep) & (d.g == agent); d.loc[m, CN] = d.loc[m, CN].values * rng.uniform(0, 3)
    return d


if __name__ == '__main__':
    # --- 1. cell sizes (explains bootstrap attenuation)
    cs = d25.groupby(['dept', 'g']).size()
    out['cells'] = dict(n=int(len(cs)), le2=int((cs <= 2).sum()), le5=int((cs <= 5).sum()), median=float(cs.median()))
    print('cells', out['cells'])

    # --- 2. bootstrap: self-stability (score on bootstrap vs score on original) and outcome agreement;
    #        also bootstrap of the 2026 outcome itself (noise ceiling of rank agreement)
    orig = {m: f(d25)[0] for m, f in METH.items()}
    boot = {m: dict(rs=[], self=[], hit=[]) for m in METH}
    ceil = []
    for b in range(200):
        rng = np.random.default_rng(9000 + b); db = bootstrap(d25, rng)
        for m, f in METH.items():
            s, x = f(db)
            boot[m]['rs'].append(stats.spearmanr(s, Ut).statistic)
            boot[m]['self'].append(stats.spearmanr(s, orig[m]).statistic)
            boot[m]['hit'].append(float(x == best))
        d26b = bootstrap(d26, np.random.default_rng(50000 + b))
        Ub, _, _ = truth(d26b, depts); ceil.append(stats.spearmanr(Ub, Ut).statistic)
    out['boot'] = {m: {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in r.items()} for m, r in boot.items()}
    out['ceiling_2026'] = [float(np.mean(ceil)), float(np.std(ceil, ddof=1))]
    print('boot', json.dumps(out['boot'])); print('2026 self-agreement under bootstrap', out['ceiling_2026'])

    # --- 3. hit rate paired tests (McNemar exact) proposed vs others on the same bootstrap samples
    def mcnemar(a, b):
        a, b = np.array(a), np.array(b); n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
        p = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        return dict(prop_only=n01, other_only=n10, p=float(p))
    out['mcnemar'] = {m: mcnemar(boot['proposed']['hit'], boot[m]['hit']) for m in METH if m != 'proposed'}
    print('mcnemar', out['mcnemar'])

    # --- 4. leave-one-department-out stability
    lodo = {m: dict(rs=[], same_best=[]) for m in METH}
    for r in range(len(depts)):
        dp = [x for k, x in enumerate(depts) if k != r]
        d = d25[d25.dept != depts[r]]; d6 = d26[d26.dept != depts[r]]
        U6, P6, b6 = truth(d6, dp)
        for m, f in dict(proposed=lambda d, dp: ma(d, dp)[:2], bi_cheb=bi_cheb, bi_ws=bi_ws, median=med).items():
            s, x = f(d, dp)
            lodo[m]['rs'].append(stats.spearmanr(s, U6).statistic); lodo[m]['same_best'].append(float(x == b6))
    out['lodo'] = {m: dict(rs_mean=float(np.mean(v['rs'])), rs_min=float(np.min(v['rs'])), rs_max=float(np.max(v['rs'])),
                           hit=float(np.mean(v['same_best']))) for m, v in lodo.items()}
    print('lodo', out['lodo'])

    # --- 5. subsampling of faculty (50, 70, 90 %) without replacement within cells
    sub = {}
    for frac in (0.5, 0.7, 0.9):
        rr = {m: dict(rs=[], hit=[]) for m in METH}
        for b in range(100):
            rng = np.random.default_rng(70000 + b)
            idx = np.concatenate([rng.choice(g.index.values, size=max(1, int(round(frac * len(g)))), replace=False)
                                  for _, g in d25.groupby(['dept', 'g'])])
            ds = d25.loc[idx]
            for m, f in METH.items():
                s, x = f(ds); rr[m]['rs'].append(stats.spearmanr(s, Ut).statistic); rr[m]['hit'].append(float(x == best))
        sub[frac] = {m: dict(rs=[float(np.mean(v['rs'])), float(np.std(v['rs'], ddof=1))], hit=float(np.mean(v['hit']))) for m, v in rr.items()}
        print('subsample', frac, sub[frac])
    out['subsample'] = sub

    # --- 6. Kendall tau on original sample
    out['kendall'] = {m: float(stats.kendalltau(orig[m], Ut).statistic) for m in METH}
    print('kendall', out['kendall'])

    # --- 7. inter-agent divergence on clean data and under corruption (trust behaviour)
    U, x, W, F = ma(d25)
    D = np.abs(F[:, None] - F[None]).max(axis=(2, 3)); Dm = np.abs(F[:, None] - F[None]).mean(axis=(2, 3))
    out['div_clean'] = dict(max=D.round(3).tolist(), mean=Dm.round(3).tolist(), W=W.round(3).tolist())
    print('clean D max\n', D.round(3), '\nmean\n', Dm.round(3), '\nW\n', W.round(3))




    cor = {}
    for ag in AG:
        c = AG.index(ag); rows = []
        for rep in range(100):
            dc = corrupt(d25, ag, np.random.default_rng(11000 + 100 * c + rep))
            F = norm(agent_y(dc, depts), (0, 1)); Dm = np.abs(F[:, None] - F[None]).mean(axis=(2, 3))
            Dx = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
            o = [i for i in range(3) if i != c]
            # is the corrupted agent the most distant one? (sum of mean distances to the others)
            far = int(np.argmax(Dm.sum(1)))
            rows.append(dict(d_corr=float(np.mean([Dm[c, i] for i in o])), d_rel=float(Dm[o[0], o[1]]),
                             dmax_corr=float(np.mean([Dx[c, i] for i in o])), dmax_rel=float(Dx[o[0], o[1]]),
                             corr_is_farthest=float(far == c)))
        df = pd.DataFrame(rows); cor[ag] = {k: float(df[k].mean()) for k in df}
        print('corrupt', ag, cor[ag])
    out['div_corrupt'] = cor
    json.dump(out, open('rev_real.json', 'w'), indent=1, default=float)
