"""Post hoc: robust normalization bounds (median over agents of per-agent min/max) + mean-divergence trust."""
import json, numpy as np, pandas as pd
from scipy import stats
from v65_real import *
from rev_real import corrupt, d25, d26, depts, Ut, Pt, best
from rev_div import cons_mean

def rnorm(Y):
    lo = np.median(np.nanmin(Y, axis=1), axis=0); hi = np.median(np.nanmax(Y, axis=1), axis=0)
    return np.clip((Y - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1)

def pick(Fc):
    U, Pm = utility(Fc); return U, int(np.argmax(np.where(Pm, U, -np.inf)))

def methods(Y):
    out = {}
    for nm, F in (('shared', norm(Y, (0, 1))), ('robust', rnorm(Y))):
        out[nm + '_avg'] = pick(F.mean(0)); out[nm + '_median'] = pick(np.median(F, 0))
        Fk, T, W, _ = consensus(F, True, eta=0.5); out[nm + '_trustmax'] = pick(Fk.mean(0))
        for eta in (10, 50):
            Fk, T, W = cons_mean(F, eta); out[nm + '_trustmean%d' % eta] = pick(Fk.mean(0))
    return out

def ev(Ys):
    rows = {}
    for Y in Ys:
        for k, (U, x) in methods(Y).items():
            rows.setdefault(k, []).append((stats.spearmanr(U, Ut).statistic, float(x == best)))
    return {k: (round(float(np.mean([a for a, _ in v])), 3), round(100 * float(np.mean([b for _, b in v])), 1)) for k, v in rows.items()}

if __name__ == '__main__':
    res = {'orig': ev([agent_y(d25, depts)])}
    res['boot'] = ev([agent_y(bootstrap(d25, np.random.default_rng(9000 + b)), depts) for b in range(200)])
    for ag in AG:
        c = AG.index(ag)
        res[ag] = ev([agent_y(corrupt(d25, ag, np.random.default_rng(11000 + 100 * c + r)), depts) for r in range(100)])
    keys = list(res['orig'])
    print('%-22s' % 'method (rs, hit%)', *['%-14s' % k for k in res])
    for k in keys: print('%-22s' % k, *['%-14s' % str(res[s][k]) for s in res])
    json.dump(res, open('rev_robust.json', 'w'), indent=1)
