"""Effect of shared normalization bounds: corrupted agent removed, bounds with vs without it."""
import json
from rev_real import *
res = []
for ag in AG:
    c = AG.index(ag); o = [i for i in range(3) if i != c]; h1 = h2 = 0
    for rep in range(100):
        Y = agent_y(corrupt(d25, ag, np.random.default_rng(11000 + 100 * c + rep)), depts)
        U, Pm = utility(norm(Y, (0, 1))[o].mean(0)); h1 += int(np.argmax(np.where(Pm, U, -np.inf))) == best
        U, Pm = utility(norm(Y[o], (0, 1)).mean(0)); h2 += int(np.argmax(np.where(Pm, U, -np.inf))) == best
    res.append(h1); print(ag, 'shared bounds', h1, 'own bounds', h2)
json.dump(res, open('rev_norm.json', 'w'))
