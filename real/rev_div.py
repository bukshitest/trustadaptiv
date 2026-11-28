"""Post-hoc variant: trust rule with mean absolute divergence instead of max-norm (R1.5, R2.3)."""
import json, numpy as np, pandas as pd
from scipy import stats
from v65_real import *
from rev_real import corrupt, d25, d26, depts, Ut, Pt, best, bootstrap

def cons_mean(F0, eta, alpha=0.3, wmin=0.05, eps=0.01, tmax=100):
    K = F0.shape[0]; A = 1 - np.eye(K); n = A.sum(1, keepdims=True); W = A / n; F = F0.copy()
    for t in range(tmax + 1):
        D = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
        if D.max() < eps: break
        Dm = np.abs(F[:, None] - F[None]).mean(axis=(2, 3))
        Wt = W * np.exp(-eta * Dm) * A; Wt /= Wt.sum(1, keepdims=True); W = ((1 - n * wmin) * Wt + wmin) * A
        F = np.einsum('ik,knj->inj', (1 - alpha) * np.eye(K) + alpha * W, F)
    return F, t, W

def dec(F, eta):
    Fk, T, W = cons_mean(F, eta); U, Pm = utility(Fk.mean(0)); return U, int(np.argmax(np.where(Pm, U, -np.inf))), W, T

out = {}
F = norm(agent_y(d25, depts), (0, 1))
for eta in (0.5, 10, 50):
    U, x, W, T = dec(F, eta); out[f'clean_eta{eta}'] = dict(rs=float(stats.spearmanr(U, Ut).statistic), hit=float(x == best), T=T, W=W.round(3).tolist())
    print('clean', eta, out[f'clean_eta{eta}'])
for ag in AG:
    c = AG.index(ag)
    for eta in (0.5, 10, 50):
        rows = []
        for rep in range(100):
            dc = corrupt(d25, ag, np.random.default_rng(11000 + 100 * c + rep))
            F = norm(agent_y(dc, depts), (0, 1)); U, x, W, T = dec(F, eta)
            rows.append(dict(rs=stats.spearmanr(U, Ut).statistic, hit=float(x == best), w=np.mean([W[i, c] for i in range(3) if i != c])))
        df = pd.DataFrame(rows); out[f'{ag}_eta{eta}'] = {k: float(df[k].mean()) for k in df}
        print(ag, eta, out[f'{ag}_eta{eta}'], flush=True)
# clean bootstrap for eta=10 and 50
for eta in (10, 50):
    r = []
    for b in range(200):
        db = bootstrap(d25, np.random.default_rng(9000 + b)); F = norm(agent_y(db, depts), (0, 1)); U, x, W, T = dec(F, eta)
        r.append(dict(rs=stats.spearmanr(U, Ut).statistic, hit=float(x == best), regret=float(Ut[best] - Ut[x])))
    df = pd.DataFrame(r); out[f'boot_eta{eta}'] = dict(rs=[float(df.rs.mean()), float(df.rs.std())], hit=float(df.hit.mean()), regret=float(df.regret.mean()))
    print('boot', eta, out[f'boot_eta{eta}'])
json.dump(out, open('rev_div.json', 'w'), indent=1)
