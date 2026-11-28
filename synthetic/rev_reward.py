"""Reward redesign check (configuration chosen on development seeds 20000-20029, evaluated here on fresh seeds 30000-30029).
New reward: R_i = mu*xi + (1-mu)*pi_i with mu = 0.2, pi_i = own predictive accuracy of agent i; single state."""
import json, numpy as np, rl_rev as R
from scipy import stats
from multiprocessing import Pool
R.SEEDS = [30000 + k for k in range(30)]
NEW = dict(rw='mix', mu=0.2, states=1)
cfg = {'q_base': ('q', {}), 'q_new': ('q', NEW), 'cb_new': ('cb', NEW), 'q_new_states': ('q', dict(rw='mix', mu=0.2)),
       'ucb_new': ('ucb', NEW), 'random': ('random', {}), 'fixed': ('fixed', {})}
cfg.update({'mode%d' % m: (m, {}) for m in range(R.NM)})
def one(k):
    pol, P = cfg[k]; lg = R.runs(policy=pol, P=P); return k, R.reg(lg).tolist(), R.summ(lg), R.stab(lg)
if __name__ == '__main__':
    with Pool(2) as p: res = {k: (r, s, st) for k, r, s, st in p.map(one, list(cfg))}
    modes = {m: np.mean(res['mode%d' % m][0]) for m in range(R.NM)}; orc = min(modes, key=modes.get)
    out = {k: dict(regret=v[1]['regret'], hit=v[1]['hit'], rs=v[1]['rs'], T=v[1]['T'], stab=v[2]) for k, v in res.items()}
    out['oracle_mode'] = str(R.MODES[orc]); out['oracle'] = out['mode%d' % orc]
    rr = {k: np.array(v[0]) for k, v in res.items()}; rr['oracle'] = rr['mode%d' % orc]
    tests = {}
    for a in ('q_new', 'cb_new', 'q_new_states', 'ucb_new', 'q_base'):
        for b in ('random', 'q_base', 'oracle', 'fixed'):
            if a != b:
                d = rr[a] - rr[b]; tests[a + '_vs_' + b] = dict(p=float(stats.wilcoxon(rr[a], rr[b]).pvalue), lower=int((d < 0).sum()), higher=int((d > 0).sum()))
    out['tests'] = tests
    for k in ('q_base', 'q_new', 'cb_new', 'q_new_states', 'ucb_new', 'random', 'fixed', 'oracle'):
        print(k, [round(x, 4) for x in out[k]['regret']], round(out[k]['hit'][0], 3), out[k]['stab'])
    for k, v in tests.items(): print(k, v)
    json.dump(out, open('rev_reward.json', 'w'), indent=1)
