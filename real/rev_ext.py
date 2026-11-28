"""Check on a later extraction: top-three share, utility loss and two further error models (additive shift, missing records).
Functions of v65_real.py, rev_real.py, rev_div.py and rev_robust.py are used unchanged; all seeds are fixed."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
from v65_real import *
from rev_real import corrupt, d25, d26, depts, Ut, Pt, best, bi_cheb, bi_ws
rank = (-Ut).argsort().argsort() + 1

def cons_mean(F0, eta, alpha=0.3, wmin=0.05, eps=0.01, tmax=100):          # as in rev_div.py
    K = F0.shape[0]; A = 1 - np.eye(K); n = A.sum(1, keepdims=True); W = A / n; F = F0.copy()
    for t in range(tmax + 1):
        D = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
        if D.max() < eps: break
        Dm = np.abs(F[:, None] - F[None]).mean(axis=(2, 3))
        Wt = W * np.exp(-eta * Dm) * A; Wt /= Wt.sum(1, keepdims=True); W = ((1 - n * wmin) * Wt + wmin) * A
        F = np.einsum('ik,knj->inj', (1 - alpha) * np.eye(K) + alpha * W, F)
    return F, t, W
def rnorm(Y):                                                               # as in rev_robust.py
    lo = np.median(np.nanmin(Y, axis=1), axis=0); hi = np.median(np.nanmax(Y, axis=1), axis=0)
    return np.clip((Y - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)
def pick(Fc):
    U, Pm = utility(Fc); return U, int(np.argmax(np.where(Pm, U, -np.inf)))

SCALE = d25[CN].mean().values                                               # overall criterion means
def corrupt_add(d, agent, rng):
    """Additive shift: b*(criterion mean) is added to the points of the group in every department, b ~ U(0,3)."""
    d = d.copy()
    for dep in d.dept.unique():
        m = (d.dept == dep) & (d.g == agent); d.loc[m, CN] = d.loc[m, CN].values + rng.uniform(0, 3) * SCALE
    return d
def corrupt_miss(d, agent, rng, p=0.5):
    """Missing records: every record of the group is dropped with probability p."""
    keep = ~((d.g == agent) & (rng.uniform(size=len(d)) < p)); return d[keep.values].reset_index(drop=True)

def run_all(d):
    Y = agent_y(d, depts); Fs, Fr = norm(Y, (0, 1)), rnorm(Y)
    o = {'orig_rule': pick(consensus(Fs, True, eta=0.5)[0].mean(0)), 'shared_avg': pick(Fs.mean(0)), 'shared_median': pick(np.median(Fs, 0)),
         'robust_avg': pick(Fr.mean(0)), 'robust_median': pick(np.median(Fr, 0)), 'robust_trust': pick(cons_mean(Fr, 50)[0].mean(0)),
         'bi_rule6': bi_cheb(d), 'bi_ws': bi_ws(d)}
    return {k: dict(rs=stats.spearmanr(U, Ut).statistic, hit=float(rank[x] == 1), top3=float(rank[x] <= 3), regret=float(Ut[best] - Ut[x])) for k, (U, x) in o.items()}
def mcn(a, b):
    a, b = np.array(a), np.array(b); n1 = int(((a == 1) & (b == 0)).sum()); n2 = int(((a == 0) & (b == 1)).sum())
    return n1, n2, float(stats.binomtest(min(n1, n2), n1 + n2, 0.5).pvalue) if n1 + n2 else 1.0

sets = {'boot': [bootstrap(d25, np.random.default_rng(19000 + b)) for b in range(200)]}
for ag in AG:
    c = AG.index(ag)
    sets['mult_' + ag] = [corrupt(d25, ag, np.random.default_rng(21000 + 1000 * c + r)) for r in range(200)]
    sets['add_' + ag] = [corrupt_add(d25, ag, np.random.default_rng(41000 + 1000 * c + r)) for r in range(200)]
    sets['miss_' + ag] = [corrupt_miss(d25, ag, np.random.default_rng(51000 + 1000 * c + r)) for r in range(200)]
out = {'n25': len(d25), 'n26': len(d26), 'depts': len(depts), 'best': depts[best], 'top3U': np.sort(Ut)[::-1][:3].round(4).tolist()}
for s, ds in sets.items():
    R = [run_all(d) for d in ds]; out[s] = {}
    for k in R[0]:
        out[s][k] = {m: float(np.mean([r[k][m] for r in R])) for m in ('rs', 'hit', 'top3', 'regret')}
    for k in ('robust_avg', 'robust_median', 'orig_rule', 'bi_rule6'):
        out[s]['top3_trust_vs_' + k] = mcn([r['robust_trust']['top3'] for r in R], [r[k]['top3'] for r in R])
    print(s, flush=True)
json.dump(out, open('ext.json', 'w'), indent=1)
