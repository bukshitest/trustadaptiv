# Trust-adaptive consensus coupled with Q-learning of evaluation modes — reproduction code

Requirements: Python 3.10+, numpy, scipy, pandas, matplotlib, openpyxl.

## Institutional data (Tables 2–3, Figs. 2–4)
The Uniwork KPI exports are not distributed (personal data). With the two exports placed in `real/`:

    cd real
    python -c "from load import load; a,_=load('kpi_2025.xlsx',2025); b,_=load('kpi_2026.xlsx',2026); a.to_pickle('kpi2025.pkl'); b.to_pickle('kpi2026.pkl')"
    python v65_real.py     # multi-agent methods and weighted-sum BI (Table 2), consensus trace (Fig. 3)
    python v65_extra.py    # corrupted agent, K = 3 (Table 3), weight sensitivity
    python v7_extra.py     # coordinate-wise median, K = 6 variant
    python v8_bicheb.py    # centralized BI with selection rule (6)
    python figs_real.py    # Figs. 2–4
    python rev_real.py     # revision: bootstrap attenuation, McNemar tests, leave-one-out, subsampling, divergences
    python rev_div.py      # revision: trust rule with mean absolute divergence (post hoc)
    python rev_norm.py     # revision: effect of shared normalization bounds
    python rev_robust.py   # revision: robust bounds + mean-divergence trust (development draws)
    python rev_robust_val.py   # revision: the same variant on fresh corruption draws and bootstrap samples

`load.py` drops teacher names and keeps only anonymous ids.

## Synthetic experiments (Figs. 5–6, Tables 5–7)

    cd synthetic
    python run_consensus.py && python plots.py   # Figs. 5–6
    python rl_sim.py                             # first version of Table 5 (zero-initialized Q, see note)
    python rl_rev.py base|ablation|sens|horizon|thm2   # revised Table 5, Table 6, sensitivity, horizon, Theorem 2 check
    python rev_hor_rand.py                       # random/UCB1/contextual bandit at longer horizons
    python rev_reward.py                         # Table 7: own-accuracy reward, fresh seeds 30000-30029

Second revision (file names follow the table numbers of the revised article):

    python rev2.py thm2|a5|order|fact|pair|state   # Theorem 2 on a common kernel, frequency of (A5), order of the trust update,
                                                   # factorial design of Table 9, paired Q-learning/bandit comparison, state definition
    python plot_rev2.py                            # Fig. 7

and, in `real/`:

    python rev2_real.py agents|order   # Table 4 (number of agents at a fixed share of corrupted records), order of the trust update

In all scripts the trust weights are updated first and the averaging step then uses the updated weights (Eq. (1) of the
revised article); `order='eq'` in `rev2.py` and `rev2_real.py` runs the opposite order for comparison. The state thresholds
are the constants `KTH` and `CTH` in `rev2.py`.

Note: `rl_sim.py` initializes Q-functions to zero and breaks ties toward the first mode, which locks each agent on the
first mode in the list. The revised experiments in `rl_rev.py` use optimistic initialization 1/(1-gamma) and random
tie-breaking (Section 3.4 of the revised article); `rl_rev.py` reproduces the old behaviour with `P=ZERO`.

All random seeds are fixed in the code.

## Citation
If you use this code, please cite the accompanying article (under review).

## License
MIT (see `LICENSE`).
