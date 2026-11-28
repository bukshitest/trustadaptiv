"""Validation of the robust variant on fresh corruption draws (seeds 21000+, 200 per agent) and fresh bootstrap samples (seeds 19000+)."""
import json, numpy as np
from scipy import stats
from v65_real import *
from rev_real import corrupt, d25, depts, Ut, best
from rev_div import cons_mean
from rev_robust import rnorm, pick

def run(Y):
    Fs, Fr = norm(Y, (0, 1)), rnorm(Y)
    o = {'orig_rule': pick(consensus(Fs, True, eta=0.5)[0].mean(0)), 'robust_avg': pick(Fr.mean(0)), 'robust_median': pick(np.median(Fr, 0)),
         'robust_trust': pick(cons_mean(Fr, 50)[0].mean(0))}
    return {k: (stats.spearmanr(U, Ut).statistic, float(x == best)) for k, (U, x) in o.items()}

def mcn(a, b):
    a, b = np.array(a), np.array(b); n1 = int(((a == 1) & (b == 0)).sum()); n2 = int(((a == 0) & (b == 1)).sum())
    return n1, n2, float(stats.binomtest(min(n1, n2), n1 + n2, 0.5).pvalue) if n1 + n2 else 1.0

out = {}
sets = {'boot': [agent_y(bootstrap(d25, np.random.default_rng(19000 + b)), depts) for b in range(200)]}
for ag in AG:
    c = AG.index(ag); sets[ag] = [agent_y(corrupt(d25, ag, np.random.default_rng(21000 + 1000 * c + r)), depts) for r in range(200)]
for s, Ys in sets.items():
    R = [run(Y) for Y in Ys]; out[s] = {}
    for k in R[0]:
        out[s][k] = dict(rs=float(np.mean([r[k][0] for r in R])), hit=float(np.mean([r[k][1] for r in R])))
    for k in ('robust_avg', 'robust_median', 'orig_rule'):
        out[s]['trust_vs_' + k] = mcn([r['robust_trust'][1] for r in R], [r[k][1] for r in R])
    print(s, {k: (round(v['rs'], 3), round(100 * v['hit'], 1)) if isinstance(v, dict) else v for k, v in out[s].items()}, flush=True)
json.dump(out, open('rev_robust_val.json', 'w'), indent=1)
