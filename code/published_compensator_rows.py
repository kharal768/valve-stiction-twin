"""Assembles the published-compensator rows of the compensator tables.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet, results/twin_params.json,
    results/pressure_params.json, results/stiction_params.json, results/outflow_params.json,
    results/pi_oe.json, results/stiction_bootstrap.csv, results/three_loop_calibration_lag3.json,
    results/disturbance_model.json, results/physvalve_params.json, results/compensator_designs.json
Outputs: results/published_compensator_scenarios.csv
Paper: Table 6.
"""
from common import lcv01_scenarios
import numpy as np, pandas as pd, json
import published_compensator_tests as PT, compensation_design as C3m
from twin_three_loop import inputs3, theta3
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000])
ens_u=C3m.ensemble(I3,10,5,kappa=1.0,alpha=C3m.AL0); th0=theta3(I3,C3m.K,C3m.A)
def scen(fs,fd,n=5,seed=7):
    rng=np.random.default_rng(seed); out=[]
    for j in range(n): th=th0.copy(); th[0]=fs; th[1]=fd; out.append((th,int(rng.integers(1e9))))
    return out
rows=[]
for st,p in [('none',[]),('bdcs',[3.,5.,0.5])]:
    d=PT.evaluate(tew,ens_u,st,p); rows.append(dict(case='kappa=1',strategy=st,iae=d.iae.mean(),revL=d.revL.mean()))
    for sn,(fs,fd) in lcv01_scenarios().items():
        d=PT.evaluate(tew,scen(fs,fd),st,p); rows.append(dict(case=sn,strategy=st,iae=d.iae.mean(),revL=d.revL.mean()))
R=pd.DataFrame(rows); R.to_csv('../results/published_compensator_scenarios.csv',index=False); print(R.round(2).to_string())
