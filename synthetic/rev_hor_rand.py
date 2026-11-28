import json, numpy as np, rl_rev as R
out={}
for S in (60,120,200,400):
    envs=[R.make_env(sd,S=S) for sd in R.SEEDS]
    out[S]={k: R.reg([R.run(sd,policy=k,env=e)[0] for sd,e in zip(R.SEEDS,envs)]).tolist() for k in ('random','ucb','cb')}
    print(S,{k:round(float(np.mean(v)),4) for k,v in out[S].items()},flush=True)
json.dump(out,open('rev_hor_rand.json','w'))
