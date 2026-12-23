"""Second-round revision experiments for the mode-learning loop (IASC review).

Parts (python rev2.py <part>):
  thm2   common-kernel check of Theorem 2 and frequency of condition (A5)            (R1.1, R2.1)
  a5     frequency of (A5), of decision changes and of state changes in the simultaneous-learning runs (R2.1)
  order  order of the trust update: as implemented vs as written in Eqs. (1) and (3)  (R2.2)
  fact   factorial: reward x reward balance x number of states x discount factor       (R2.3)
  pair   paired comparison Q-learning vs bandit under the own-accuracy reward          (R1.4)
  state  state definition: both components, agreement only, data change only, none     (R1.3, R2.2, R2.3)

The environment, evaluation, selection and learners are those of rl_sim.py / rl_rev.py; all seeds are fixed.
"""
import json, sys
import numpy as np
from scipy import stats
import rl_sim as B
import rl_rev as R

K, N, J, MODES, LAM, NM = R.K, R.N, R.J, R.MODES, R.LAM, R.NM
KTH, CTH = [0.9, 0.95], 0.05          # thresholds of the state (11): agreement levels and data-change level


def consensus(F0, P, adaptive=True, order='impl'):
    """order='impl': weights are updated from the current divergences and then used in the averaging step
    (the released code). order='eq': the averaging step uses w^(t) and the weights are then updated from d^(t),
    exactly as Eqs. (1) and (3) are written."""
    A = 1 - np.eye(K); n = A.sum(1, keepdims=True); W = A / n; F = F0.copy()
    for t in range(P['tmax'] + 1):
        D = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
        if D.max() < P['eps']:
            return F, t
        Wold = W
        if adaptive:
            Wt = W * np.exp(-P['eta'] * D) * A; Wt /= Wt.sum(1, keepdims=True)
            W = ((1 - n * P['wmin']) * Wt + P['wmin']) * A
        Wuse = W if order == 'impl' else Wold
        F = np.einsum('ik,knj->inj', (1 - P['alpha']) * np.eye(K) + P['alpha'] * Wuse, F)
    return F, P['tmax']


def state_of(kappa, change, smode):
    kl = np.digitize(kappa, KTH); cl = (change > CTH).astype(int)
    if smode == 'full':
        return kl * 2 + cl
    if smode == 'kappa':
        return kl
    if smode == 'change':
        return cl
    return np.zeros(K, int)


def decide(Fc):
    U, Pm = B.utility(Fc); return U, int(np.argmax(np.where(Pm, U, -np.inf)))


def run(seed, policy='q', P=None, env=None, frozen=None, beta_fn=None, warm=B.WARM, order='impl',
        smode='full', diag=False, dual=False):
    """As rl_rev.run, with (i) selectable order of the trust update, (ii) selectable state definition,
    (iii) diag=True: per-cycle comparison of the tolerance-eps outcome with the exact-consensus outcome
    (decision, reward, state, margin of condition (A5)), (iv) dual=True: a second Q-table for agent 0 that is
    updated along the SAME states and actions with the exact-consensus reward (common transition kernel)."""
    P = dict(R.DEF, **(P or {}))
    if P.get('states', 6) == 1:
        smode = 'one'
    v, obs = env if env is not None else R.make_env(seed)
    S = v.shape[0]
    prng = np.random.default_rng(seed + 777)
    learn = policy in ('q', 'cb', 'ucb', 'swucb', 'exp3')
    L = [R.Learner(policy, P, np.random.default_rng(seed * 10 + i)) for i in range(K)] if learn else None
    Qinf = L[0].Q.copy() if (dual and learn) else None
    s = np.zeros(K, int); dflt = MODES.index((None, 'mean'))
    Pex = dict(P, eps=1e-9, tmax=5000)
    log = []
    for tau in range(warm, S - 1):
        if learn:
            a = np.array([L[i].act(s[i]) for i in range(K)])
            if frozen:
                for i, m in frozen.items():
                    a[i] = m
        elif policy == 'random':
            a = prng.integers(NM, size=K)
        elif isinstance(policy, (int, np.integer)):
            a = np.full(K, int(policy))
        else:
            a = np.full(K, dflt)
        Y = np.stack([B.evaluate(obs[i, :tau + 1], MODES[a[i]]) for i in range(K)])
        F0 = B.norm(Y, (0, 1)); Fk, T = consensus(F0, P, True, order); Fc = Fk.mean(0)
        U, x = decide(Fc)
        Ut, Pt = B.utility(B.norm(v[tau + 1], 0)); best = int(np.argmax(np.where(Pt, Ut, -np.inf)))
        xi = Ut[x]
        kappa = 1 - np.abs(F0 - Fc[None]).mean(axis=(1, 2))
        change = np.abs(obs[:, tau] - obs[:, tau - 1]).mean(axis=(1, 2))
        s_next = state_of(kappa, change, smode)
        rw = P.get('rw', 'base')
        if rw == 'base':
            Rw = P['mu'] * xi + (1 - P['mu']) * kappa
        else:
            nxt = obs[:, tau + 1]
            rng_ = nxt.max(axis=1, keepdims=True) - nxt.min(axis=1, keepdims=True)
            pi = np.clip(1 - (np.abs(Y - nxt) / np.where(rng_ > 0, rng_, 1)).mean(axis=(1, 2)), 0, 1)
            Rw = P['mu'] * xi + (1 - P['mu']) * pi
        rec = dict(regret=float(Ut[best] - Ut[x]), hit=float(x == best), T=T, a=a.tolist())
        if diag or dual:
            Fx, Tx = consensus(F0, Pex, True, order); Finf = Fx.mean(0)
            Ui, xinf = decide(Finf)
            kinf = 1 - np.abs(F0 - Finf[None]).mean(axis=(1, 2))
            Rinf = P['mu'] * Ut[xinf] + (1 - P['mu']) * (kinf if rw == 'base' else pi)
            top = np.sort(Ui)[::-1]
            rec.update(margin=float(top[0] - top[1]), a5=float(top[0] - top[1] > 4 * P['eps'] * LAM.max()),
                       same_x=float(x == xinf), dR=float(np.abs(Rw - Rinf).max()), dR0=float(abs(Rw[0] - Rinf[0])),
                       same_s=float(np.all(s_next == state_of(kinf, change, smode))),
                       same_s0=float(s_next[0] == state_of(kinf, change, smode)[0]),
                       dF=float(np.abs(Fc - Finf).max()))
        if learn:
            for i in range(K):
                if frozen and i in frozen:
                    continue
                if dual and i == 0:
                    nb = L[0].n[s[0], a[0]] + 1
                    b = P['beta'] if beta_fn is None else beta_fn(nb)
                    g = P['gamma'] if policy == 'q' else 0.0
                    Qinf[s[0], a[0]] += b * (Rinf[0] + g * Qinf[s_next[0]].max() - Qinf[s[0], a[0]])
                L[i].update(s[i], a[i], Rw[i], s_next[i], beta_fn)
        log.append(rec)
        s = s_next
    return log, L, Qinf


def reg(logs, last=25):
    return np.array([np.mean([c['regret'] for c in lg[-last:]]) for lg in logs])


def hit(logs, last=25):
    return np.array([np.mean([c['hit'] for c in lg[-last:]]) for lg in logs])


def paired(a, b, seed=0):
    """paired difference a-b: mean, 95% t interval, 95% bootstrap percentile interval, Wilcoxon p, counts."""
    d = np.asarray(a) - np.asarray(b); n = len(d)
    se = d.std(ddof=1) / np.sqrt(n); tq = stats.t.ppf(0.975, n - 1)
    rng = np.random.default_rng(seed); bs = np.array([rng.choice(d, n).mean() for _ in range(10000)])
    p = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    return dict(mean=float(d.mean()), t_lo=float(d.mean() - tq * se), t_hi=float(d.mean() + tq * se),
                b_lo=float(np.quantile(bs, .025)), b_hi=float(np.quantile(bs, .975)), p=p,
                lower=int((d < 0).sum()), higher=int((d > 0).sum()), n=n)


DEV = [20000 + k for k in range(30)]
FRESH = [30000 + k for k in range(30)]
EXTRA = [40000 + k for k in range(100)]

if __name__ == '__main__':
    part = sys.argv[1]
    out = {}
    if part == 'thm2':
        S = 3000; bound = (1 - R.DEF['mu']) * R.DEF['eps'] / (1 - R.DEF['gamma'])
        fr = {1: MODES.index((4, 'mean')), 2: MODES.index((4, 'mean'))}
        bf = lambda n: 1.0 / n ** 0.7
        rows = []
        for sd in DEV[:10]:
            env = R.make_env(sd, stationary=True, S=S)
            lg, L, Qinf = run(sd, 'q', env=env, frozen=fr, beta_fn=bf, warm=4, dual=True)
            vis = L[0].n > 50
            f = lambda k: float(np.mean([c[k] for c in lg]))
            rows.append(dict(seed=sd, gap=float(np.abs(L[0].Q - Qinf)[vis].max()), gap_mean=float(np.abs(L[0].Q - Qinf)[vis].mean()),
                             bound=bound, a5=f('a5'), same_x=f('same_x'), same_s0=f('same_s0'),
                             dR0_max=float(max(c['dR0'] for c in lg)), dR0_mean=f('dR0'),
                             dR0_over=float(np.mean([c['dR0'] > (1 - R.DEF['mu']) * R.DEF['eps'] for c in lg])),
                             same_x_given_a5=float(np.mean([c['same_x'] for c in lg if c['a5']])) if any(c['a5'] for c in lg) else None,
                             same_x_given_not_a5=float(np.mean([c['same_x'] for c in lg if not c['a5']])),
                             dR0_max_given_a5=float(max([c['dR0'] for c in lg if c['a5']], default=0)),
                             margin_median=float(np.median([c['margin'] for c in lg])), visited=int(vis.sum()),
                             dF_max=float(max(c['dF'] for c in lg)), T=f('T')))
            print(rows[-1], flush=True)
        out = rows
    if part == 'a5':
        for name, seeds in (('dev', DEV), ('fresh', FRESH)):
            logs = [run(sd, 'q', diag=True)[0] for sd in seeds]
            al = [c for lg in logs for c in lg]
            f = lambda k: float(np.mean([c[k] for c in al]))
            out[name] = dict(cycles=len(al), a5=f('a5'), same_x=f('same_x'), same_s=f('same_s'),
                             same_x_given_a5=float(np.mean([c['same_x'] for c in al if c['a5']])),
                             same_x_given_not_a5=float(np.mean([c['same_x'] for c in al if not c['a5']])),
                             dR_max=float(max(c['dR'] for c in al)), dR_over=float(np.mean([c['dR'] > (1 - R.DEF['mu']) * R.DEF['eps'] for c in al])),
                             dR_max_given_a5=float(max(c['dR'] for c in al if c['a5'])),
                             margin_q=[float(q) for q in np.quantile([c['margin'] for c in al], [.1, .25, .5, .75, .9])],
                             regret=float(reg(logs).mean()))
            print(name, out[name], flush=True)
    if part == 'order':
        for name, seeds in (('dev', DEV), ('fresh', FRESH)):
            for pol in ('q', 'cb', 'fixed', 'random'):
                A = [run(sd, pol, order='impl')[0] for sd in seeds]; E = [run(sd, pol, order='eq')[0] for sd in seeds]
                same = float(np.mean([ca['a'] == ce['a'] and ca['regret'] == ce['regret'] for la, le in zip(A, E) for ca, ce in zip(la, le)]))
                out[f'{name}_{pol}'] = dict(impl=float(reg(A).mean()), eq=float(reg(E).mean()), hit_impl=float(hit(A).mean()), hit_eq=float(hit(E).mean()),
                                            T_impl=float(np.mean([c['T'] for lg in A for c in lg])), T_eq=float(np.mean([c['T'] for lg in E for c in lg])),
                                            same_cycles=same, test=paired(reg(A), reg(E)))
                print(name, pol, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out[f'{name}_{pol}'].items()}, flush=True)
    if part == 'fact':
        res = {}
        for rw in ('base', 'mix'):
            for mu in (0.6, 0.2):
                for st in (6, 1):
                    for pol in ('q', 'cb'):
                        key = f'{rw}|mu{mu}|s{st}|{pol}'
                        logs = [run(sd, pol, P=dict(rw=rw, mu=mu, states=st))[0] for sd in FRESH]
                        res[key] = reg(logs)
                        out[key] = dict(regret=float(res[key].mean()), sd=float(res[key].std(ddof=1)), hit=float(hit(logs).mean()))
                        print(key, round(out[key]['regret'], 4), round(out[key]['sd'], 4), round(100 * out[key]['hit'], 1), flush=True)
        rnd = reg([run(sd, 'random')[0] for sd in FRESH]); out['random'] = float(rnd.mean())
        best_fixed = min(float(reg([run(sd, m)[0] for sd in FRESH]).mean()) for m in range(NM)); out['best_fixed'] = best_fixed
        # main effects: mean over the other factors, paired over seeds
        def eff(idx, lo, hi):
            a = np.mean([v for k, v in res.items() if k.split('|')[idx] == lo], axis=0)
            b = np.mean([v for k, v in res.items() if k.split('|')[idx] == hi], axis=0)
            return paired(b, a)
        out['effect_reward(mix-base)'] = eff(0, 'base', 'mix')
        out['effect_mu(0.2-0.6)'] = eff(1, 'mu0.6', 'mu0.2')
        out['effect_states(1-6)'] = eff(2, 's6', 's1')
        out['effect_gamma(0-0.8)'] = eff(3, 'q', 'cb')
        # one factor at a time from the original configuration (base, mu 0.6, 6 states, gamma 0.8)
        base = res['base|mu0.6|s6|q']
        out['oat_reward'] = paired(res['mix|mu0.6|s6|q'], base); out['oat_mu'] = paired(res['base|mu0.2|s6|q'], base)
        out['oat_states'] = paired(res['base|mu0.6|s1|q'], base); out['oat_gamma'] = paired(res['base|mu0.6|s6|cb'], base)
        out['vs_random'] = {k: paired(v, rnd) for k, v in res.items()}
        for k in [k for k in out if k.startswith('effect') or k.startswith('oat')]:
            print(k, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in out[k].items()}, flush=True)
        out['_raw'] = {k: v.tolist() for k, v in res.items()}; out['_raw']['random'] = rnd.tolist()
    if part == 'pair':
        NEW = dict(rw='mix', mu=0.2, states=1)
        for name, seeds in (('fresh30', FRESH), ('extra100', EXTRA)):
            q = reg([run(sd, 'q', P=NEW)[0] for sd in seeds]); cb = reg([run(sd, 'cb', P=NEW)[0] for sd in seeds])
            rnd = reg([run(sd, 'random')[0] for sd in seeds])
            hq = hit([run(sd, 'q', P=NEW)[0] for sd in seeds]); hc = hit([run(sd, 'cb', P=NEW)[0] for sd in seeds])
            out[name] = dict(q=float(q.mean()), cb=float(cb.mean()), random=float(rnd.mean()), q_minus_cb=paired(q, cb),
                             cb_minus_random=paired(cb, rnd), q_minus_random=paired(q, rnd),
                             hit_q=float(hq.mean()), hit_cb=float(hc.mean()), hit_q_minus_cb=paired(hq, hc))
            print(name, json.dumps(out[name], indent=0)[:1500], flush=True)
    if part == 'state':
        for name, seeds in (('dev', DEV), ('fresh', FRESH)):
            res = {sm: reg([run(sd, 'q', smode=sm)[0] for sd in seeds]) for sm in ('full', 'kappa', 'change', 'one')}
            occ = np.zeros(6)
            for sd in seeds:
                lg, L, _ = run(sd, 'q')
                occ += sum(l.n.sum(1) for l in L)
            out[name] = {sm: dict(regret=float(v.mean()), vs_full=paired(v, res['full']) if sm != 'full' else None) for sm, v in res.items()}
            out[name]['state_occupancy'] = (occ / occ.sum()).round(4).tolist()
            print(name, {sm: round(float(v.mean()), 4) for sm, v in res.items()}, out[name]['state_occupancy'],
                  {sm: round(out[name][sm]['vs_full']['p'], 3) for sm in ('kappa', 'change', 'one')}, flush=True)
    json.dump(out, open(f'rev2_{part}.json', 'w'), indent=1)
