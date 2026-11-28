"""Revision experiments for the mode-learning loop (reviewer comments R1.2, R1.3, R1.8, R2.4, R2.5).

Same environment, consensus, selection and reward as rl_sim.py. Adds:
  * mode-selection policies: Q-learning, contextual bandit (Q with gamma=0), UCB1, sliding-window UCB,
    Exp3, fixed default, random, best fixed in hindsight (oracle), fixed mode chosen on a calibration period;
  * consensus variants: trust-adaptive, static (uniform) weights;
  * environment variants: clean, one corrupted group (multiplicative factor U[0,3] per department/criterion);
  * learning schedule: simultaneous, round-robin (one agent learns per block, others frozen);
  * parameter sensitivity: beta, gamma, rho, mu;
  * a direct check of Theorem 2 under stationary data and frozen co-agents.
"""
import json, sys, itertools
import numpy as np
from scipy import stats
import rl_sim as B

K, N, J, MODES, LAM = B.K, B.N, B.J, B.MODES, B.LAM
NM = len(MODES)
DEF = dict(alpha=0.3, eta=0.5, wmin=0.05, eps=0.01, tmax=100, beta=0.2, gamma=0.8, rho=0.1, mu=0.6,
           q0='opt', tie='random')   # optimistic init 1/(1-gamma) (=1 for the bandit), random tie-breaking
ZERO = dict(q0=0.0, tie='first')     # original specification (zero init, first-index ties)


def consensus(F0, P, adaptive=True):
    A = 1 - np.eye(K); n = A.sum(1, keepdims=True); W = A / n; F = F0.copy()
    for t in range(P['tmax'] + 1):
        D = np.abs(F[:, None] - F[None]).max(axis=(2, 3))
        if D.max() < P['eps']:
            return F, t
        if adaptive:
            Wt = W * np.exp(-P['eta'] * D) * A; Wt /= Wt.sum(1, keepdims=True)
            W = ((1 - n * P['wmin']) * Wt + P['wmin']) * A
        F = np.einsum('ik,knj->inj', (1 - P['alpha']) * np.eye(K) + P['alpha'] * W, F)
    return F, P['tmax']


def make_env(seed, corrupt=None, stationary=False, S=B.S_TOT):
    rng = np.random.default_rng(seed)
    if not stationary:
        old = B.S_TOT; B.S_TOT = S
        v, obs = B.gen(rng)
        B.S_TOT = old
    else:  # stationary data process: level + i.i.d. semester noise, group bias + noise
        lvl = rng.uniform(0.2, 0.8, (N, J))
        v = lvl[None] + rng.normal(0, 0.03, (S, N, J))
        bias = rng.normal(0, 0.05, (K, 1, 1, J))
        noise = np.array([0.08, 0.04, 0.03])[:, None, None, None]
        obs = v[None] + bias + rng.normal(0, 1, (K, S, N, J)) * noise
    if corrupt is not None:
        obs = obs.copy(); obs[corrupt] = obs[corrupt] * rng.uniform(0, 3, (1, N, J))
    return v, obs


class Learner:
    """Per-agent mode selector. kind in {'q','cb','ucb','swucb','exp3'}."""

    def __init__(self, kind, P, rng, nS=6):
        self.kind, self.P, self.rng = kind, P, rng
        q0 = P.get('q0', 0.0)
        if q0 == 'opt':
            q0 = 1.0 if kind == 'cb' else 1.0 / (1.0 - P['gamma'])
        self.Q = np.full((nS, NM), float(q0)); self.tie = P.get('tie', 'first'); self.n = np.zeros((nS, NM)); self.t = 0
        self.cnt = np.zeros(NM); self.sum = np.zeros(NM); self.hist = []
        self.logw = np.zeros(NM); self.g = 0.1; self.prob = np.ones(NM) / NM

    def act(self, s):
        self.t += 1; k = self.kind
        if k in ('q', 'cb'):
            if self.rng.random() < self.P['rho']:
                return int(self.rng.integers(NM))
            return self._amax(self.Q[s])
        if k == 'ucb':
            if (self.cnt == 0).any():
                return int(np.argmin(self.cnt))
            return int(np.argmax(self.sum / self.cnt + np.sqrt(2 * np.log(self.t) / self.cnt)))
        if k == 'swucb':
            h = self.hist[-20:]
            c = np.zeros(NM); sm = np.zeros(NM)
            for a, r in h:
                c[a] += 1; sm[a] += r
            if (c == 0).any():
                return int(self.rng.choice(np.flatnonzero(c == 0)))
            return int(np.argmax(sm / c + np.sqrt(2 * np.log(min(self.t, 20)) / c)))
        if k == 'exp3':
            w = np.exp(self.logw - self.logw.max())
            self.prob = (1 - self.g) * w / w.sum() + self.g / NM
            return int(self.rng.choice(NM, p=self.prob))

    def _amax(self, q):
        if self.tie == 'random':
            return int(self.rng.choice(np.flatnonzero(q == q.max())))
        return int(np.argmax(q))

    def update(self, s, a, r, s2, beta=None):
        k = self.kind
        if k in ('q', 'cb'):
            self.n[s, a] += 1
            b = self.P['beta'] if beta is None else beta(self.n[s, a])
            g = self.P['gamma'] if k == 'q' else 0.0
            self.Q[s, a] += b * (r + g * self.Q[s2].max() - self.Q[s, a])
        elif k in ('ucb', 'swucb'):
            self.cnt[a] += 1; self.sum[a] += r; self.hist.append((a, r))
        elif k == 'exp3':
            self.logw[a] += self.g * (r / self.prob[a]) / NM

    def greedy(self, s):
        if self.kind in ('q', 'cb'):
            return int(np.argmax(self.Q[s]))
        if self.kind == 'exp3':
            return int(np.argmax(self.logw))
        return int(np.argmax(self.sum / np.maximum(self.cnt, 1)))


def run(seed, policy='q', P=None, adaptive=True, corrupt=None, schedule='sim', fixed_mode=None,
        env=None, beta_fn=None, frozen=None, S=B.S_TOT, warm=B.WARM, exact=False, perm=None):
    """policy: learner kind, 'fixed' (default mode), 'random', or int (fixed mode index).
    schedule: 'sim' simultaneous; 'rr' round-robin blocks of 5 cycles.
    frozen: dict agent->mode for co-agents kept fixed (only agent 0 learns)."""
    P = dict(DEF, **(P or {}))
    MD = MODES if perm is None else [MODES[k] for k in perm]
    v, obs = env if env is not None else make_env(seed, corrupt)
    S = v.shape[0]
    prng = np.random.default_rng(seed + 777)
    L = [Learner(policy, P, np.random.default_rng(seed * 10 + i)) for i in range(K)] \
        if policy in ('q', 'cb', 'ucb', 'swucb', 'exp3') else None
    s = np.zeros(K, int); dflt = MD.index((None, 'mean'))
    Pe = dict(P, eps=1e-9, tmax=5000) if exact else P
    log = []
    for c, tau in enumerate(range(warm, S - 1)):
        if L is not None:
            a = np.array([L[i].act(s[i]) for i in range(K)])
            if frozen:
                for i, m in frozen.items():
                    a[i] = m
        elif policy == 'random':
            a = prng.integers(NM, size=K)
        elif isinstance(policy, (int, np.integer)):
            a = np.full(K, int(policy))
        else:
            a = np.full(K, dflt if fixed_mode is None else fixed_mode)
        Y = np.stack([B.evaluate(obs[i, :tau + 1], MD[a[i]]) for i in range(K)])
        F0 = B.norm(Y, (0, 1)); Fk, T = consensus(F0, Pe, adaptive); Fc = Fk.mean(0)
        U, Pm = B.utility(Fc); x = int(np.argmax(np.where(Pm, U, -np.inf)))
        Ut, Pt = B.utility(B.norm(v[tau + 1], 0)); best = int(np.argmax(np.where(Pt, Ut, -np.inf)))
        xi = Ut[x]
        kappa = 1 - np.abs(F0 - Fc[None]).mean(axis=(1, 2))
        change = np.abs(obs[:, tau] - obs[:, tau - 1]).mean(axis=(1, 2))
        s_next = np.digitize(kappa, [0.9, 0.95]) * 2 + (change > 0.05).astype(int)
        if P.get('states', 6) == 1:
            s_next = np.zeros(K, int)
        rw = P.get('rw', 'base')
        if rw == 'base':
            R = P['mu'] * xi + (1 - P['mu']) * kappa
        else:
            # own predictive accuracy: agent's forecast vs its own observation in the next semester,
            # error scaled by the cross-department range of that observation per criterion
            nxt = obs[:, tau + 1]
            rng_ = nxt.max(axis=1, keepdims=True) - nxt.min(axis=1, keepdims=True)
            pi = np.clip(1 - (np.abs(Y - nxt) / np.where(rng_ > 0, rng_, 1)).mean(axis=(1, 2)), 0, 1)
            if rw == 'acc':
                R = pi
            elif rw == 'mix':
                R = P['mu'] * xi + (1 - P['mu']) * pi
            else:  # 'mix3'
                R = P['mu'] * xi + (1 - P['mu']) * 0.5 * (kappa + pi)
        if L is not None:
            learners = range(K)
            if schedule == 'rr':
                learners = [(c // 5) % K]
            if frozen:
                learners = [i for i in learners if i not in frozen]
            for i in learners:
                L[i].update(s[i], a[i], R[i], s_next[i], beta_fn)
        greedy = [L[i].greedy(s_next[i]) for i in range(K)] if L is not None else a.tolist()
        log.append(dict(regret=float(Ut[best] - Ut[x]), hit=float(x == best),
                        rs=float(stats.spearmanr(U, Ut).statistic), T=T, greedy=greedy, a=a.tolist(),
                        R=R.tolist()))
        s = s_next
    return log, L


SEEDS = [20000 + sd for sd in range(30)]
LAST = 25


def reg(logs, last=LAST):
    return np.array([np.mean([c['regret'] for c in lg[-last:]]) for lg in logs])


def summ(logs, last=LAST):
    out = {}
    for k in ('regret', 'hit', 'rs', 'T'):
        vals = np.array([np.mean([c[k] for c in lg[-last:]]) for lg in logs])
        out[k] = [float(vals.mean()), float(vals.std(ddof=1))]
    return out


def stab(logs, first=15, last=15):
    ch = lambda lg: [np.mean([g1 != g0 for g0, g1 in zip(lg[t - 1]['greedy'], lg[t]['greedy'])])
                     for t in range(1, len(lg))]
    e = [np.mean(ch(lg)[:first]) for lg in logs]; l = [np.mean(ch(lg)[-last:]) for lg in logs]
    return float(np.mean(e)), float(np.mean(l))


def runs(**kw):
    return [run(sd, **kw)[0] for sd in SEEDS]


def oracle_and_calib(corrupt=None, adaptive=True, calib=25):
    """best fixed mode in hindsight (on last 25 cycles) and fixed mode chosen on the first `calib` cycles."""
    per = []
    for m in range(NM):
        per.append(runs(policy=m, corrupt=corrupt, adaptive=adaptive))
    R_last = np.array([reg(lg) for lg in per])                     # (NM, seeds)
    R_cal = np.array([[np.mean([c['regret'] for c in lg[:calib]]) for lg in p] for p in per])
    orc = int(np.argmin(R_last.mean(1)))
    cal = R_cal.argmin(0)                                          # per seed, chosen on calibration
    cal_logs = [per[cal[k]][k] for k in range(len(SEEDS))]
    return per, orc, cal, cal_logs


def wil(a, b):
    d = a - b
    p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return dict(p=float(p), lower=int((d < 0).sum()), higher=int((d > 0).sum()))


if __name__ == '__main__':
    part = sys.argv[1] if len(sys.argv) > 1 else 'all'
    out = {}
    if part in ('all', 'base'):
        # 1. policy comparison (clean) incl. bandits, calibration-selected fixed mode
        per, orc, cal, cal_logs = oracle_and_calib()
        res = {k: runs(policy=k) for k in ('q', 'cb', 'ucb', 'swucb', 'exp3', 'random')}
        res['q_zero'] = runs(policy='q', P=ZERO)
        out['q_zero_perm'] = []
        for k in range(5):
            pm = np.random.default_rng(k).permutation(NM)
            out['q_zero_perm'].append(dict(first=str(MODES[pm[0]]), regret=float(reg(runs(policy='q', P=ZERO, perm=pm)).mean()),
                                           regret_opt=float(reg(runs(policy='q', perm=pm)).mean())))
        res['fixed'] = per[MODES.index((None, 'mean'))]; res['oracle'] = per[orc]; res['calib'] = cal_logs
        out['policies'] = {k: summ(v) for k, v in res.items()}
        out['policies_test_vs_q'] = {k: wil(reg(res['q']), reg(v)) for k, v in res.items() if k != 'q'}
        out['oracle_mode'] = str(MODES[orc]); out['calib_modes'] = [str(MODES[m]) for m in cal]
        out['fixed_mode_regret'] = {str(MODES[m]): float(reg(per[m]).mean()) for m in range(NM)}
        out['stab'] = {k: stab(res[k]) for k in ('q', 'cb', 'q_zero')}
        # round-robin (co-agents stationary within each block)
        rr = runs(policy='q', schedule='rr')
        out['policies']['q_rr'] = summ(rr); out['policies_test_vs_q']['q_rr'] = wil(reg(res['q']), reg(rr))
        out['stab']['q_rr'] = stab(rr)
        print(json.dumps(out, indent=1), flush=True)
        json.dump(out, open('rev_base.json', 'w'), indent=1)
    if part in ('all', 'ablation'):
        # 2. ablation: consensus (adaptive/static) x mode selection (Q / fixed default / calib), clean & corrupted
        ab = {}
        for env in (None, 0, 1, 2):
            for adap in (True, False):
                tag = f"{'clean' if env is None else 'corrupt%d' % (env + 1)}_{'adaptive' if adap else 'static'}"
                q = runs(policy='q', corrupt=env, adaptive=adap)
                fx = runs(policy='fixed', corrupt=env, adaptive=adap)
                ab[tag] = dict(q=summ(q), fixed=summ(fx), q_vs_fixed=wil(reg(q), reg(fx)),
                               _q=reg(q).tolist(), _fx=reg(fx).tolist())
                print(tag, ab[tag]['q']['regret'], ab[tag]['fixed']['regret'], ab[tag]['q']['hit'],
                      ab[tag]['fixed']['hit'], flush=True)
        for env in ('clean', 'corrupt1', 'corrupt2', 'corrupt3'):
            a, s = ab[env + '_adaptive'], ab[env + '_static']
            ab[env + '_trust_effect'] = dict(q=wil(np.array(a['_q']), np.array(s['_q'])),
                                             fixed=wil(np.array(a['_fx']), np.array(s['_fx'])))
        json.dump(ab, open('rev_ablation.json', 'w'), indent=1)
    if part in ('all', 'sens'):
        # 3. sensitivity of Q-learning to beta, gamma, rho, mu
        se = {}
        grid = dict(beta=[0.05, 0.1, 0.2, 0.4, 0.8], gamma=[0.0, 0.4, 0.8, 0.95], rho=[0.02, 0.05, 0.1, 0.2, 0.3],
                    mu=[0.2, 0.4, 0.6, 0.8, 1.0])
        for k, vals in grid.items():
            for val in vals:
                lg = runs(policy='q', P={k: val})
                se[f'{k}={val}'] = summ(lg)
                print(k, val, se[f'{k}={val}']['regret'], se[f'{k}={val}']['hit'], flush=True)
        json.dump(se, open('rev_sens.json', 'w'), indent=1)
    if part in ('all', 'horizon'):
        # 4. longer horizon (200 semesters): does Q-learning approach the best fixed mode?
        ho = {}
        for S in (60, 120, 200, 400):
            envs = [make_env(sd, S=S) for sd in SEEDS]
            q = [run(sd, policy='q', env=e)[0] for sd, e in zip(SEEDS, envs)]
            per = [[run(sd, policy=m, env=e)[0] for sd, e in zip(SEEDS, envs)] for m in range(NM)]
            R = np.array([reg(p) for p in per]); orc = int(np.argmin(R.mean(1)))
            ho[S] = dict(q=summ(q), oracle=summ(per[orc]), oracle_mode=str(MODES[orc]),
                         default=summ(per[MODES.index((None, 'mean'))]),
                         q_vs_oracle=wil(reg(q), R[orc]), stab=stab(q))
            print(S, ho[S]['q']['regret'], ho[S]['oracle']['regret'], ho[S]['q_vs_oracle'], ho[S]['stab'], flush=True)
        json.dump(ho, open('rev_horizon.json', 'w'), indent=1)
    if part in ('all', 'thm2'):
        # 5. Theorem 2 check: stationary data, co-agents frozen, decaying step 1/n^0.7, long run.
        # Same random streams with consensus to eps=0.01 and to eps=1e-9 ("exact" F_inf).
        th = []
        S = 3000; bound = (1 - DEF['mu']) * DEF['eps'] / (1 - DEF['gamma'])
        for sd in SEEDS[:10]:
            env = make_env(sd, stationary=True, S=S)
            fr = {1: MODES.index((4, 'mean')), 2: MODES.index((4, 'mean'))}
            bf = lambda n: 1.0 / n ** 0.7
            lgA, LA = run(sd, policy='q', env=env, frozen=fr, beta_fn=bf, warm=4)
            lgB, LB = run(sd, policy='q', env=env, frozen=fr, beta_fn=bf, warm=4, exact=True)
            QA, QB = LA[0].Q, LB[0].Q
            vis = LA[0].n > 50
            # Q-change over the last 500 cycles: compare with a snapshot by re-running to S-500
            lgC, LC = run(sd, policy='q', env=(env[0][:S - 500], env[1][:, :S - 500]), frozen=fr, beta_fn=bf, warm=4)
            dq = float(np.abs(LA[0].Q - LC[0].Q)[vis].max())
            same_act = float(np.mean([a1 == a2 for a1, a2 in zip([c['a'][0] for c in lgA], [c['a'][0] for c in lgB])]))
            th.append(dict(seed=sd, gap=float(np.abs(QA - QB)[vis].max()), bound=bound, dq_last500=dq,
                           greedy_A=int(np.argmax(QA[vis.any(1)].max(0))), same_actions=same_act,
                           visited_pairs=int(vis.sum())))
            print(th[-1], flush=True)
        json.dump(th, open('rev_thm2.json', 'w'), indent=1)
