"""Fig. 7: factorial comparison of reward, reward balance, number of states and discount factor (rev2.py fact)."""
import json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 11, 'axes.linewidth': 0.9})
C1, C2, CR = '#2b6cb0', '#9fb3c8', '#8b2a2a'
f = json.load(open('rev2_fact.json'))
cfg = [(rw, mu, st) for rw in ('base', 'mix') for mu in (0.6, 0.2) for st in (6, 1)]
lab = ['%s\nμ = %g\n%d state%s' % ('Reward (7)' if rw == 'base' else 'Own accuracy', mu, st, 's' if st > 1 else '') for rw, mu, st in cfg]
x = np.arange(len(cfg)); n = 30
fig, ax = plt.subplots(figsize=(8.5, 3.9), dpi=250)
for pol, c, mk, dx, name in (('q', C2, 's', -0.13, 'Q-learning (γ = 0.8)'), ('cb', C1, 'o', 0.13, 'Bandit (γ = 0)')):
    m = np.array([f['%s|mu%g|s%d|%s' % (rw, mu, st, pol)]['regret'] for rw, mu, st in cfg])
    se = np.array([f['%s|mu%g|s%d|%s' % (rw, mu, st, pol)]['sd'] for rw, mu, st in cfg]) / np.sqrt(n)
    ax.errorbar(x + dx, m, yerr=se, fmt=mk, color=c, mec='#1a365d' if pol == 'cb' else '#5a6b7d', ms=7, lw=1.4, capsize=3, label=name)
ax.axhline(f['random'], ls='--', color=CR, lw=1.2); ax.text(7.45, f['random'] + 0.00008, 'random modes', color=CR, fontsize=10, ha='right')
ax.axhline(f['best_fixed'], ls=':', color='#444444', lw=1.2); ax.text(7.45, f['best_fixed'] + 0.00008, 'best fixed mode in hindsight', color='#444444', fontsize=10, ha='right')
ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.set_ylabel('Regret (last 25 cycles)'); ax.set_ylim(0.0015, 0.0058)
ax.set_xlim(-0.5, 7.5); ax.grid(True, axis='y', alpha=0.3); ax.legend(frameon=True, loc='upper right', ncol=2, fontsize=10)
fig.tight_layout(); fig.savefig('fig7.png'); print('ok')
