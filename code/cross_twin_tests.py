"""Fixed designs on the alternative twins and valve-health states, the Kp/Ki tuning map and frozen-set-point runs.

Inputs: results/compensator_designs.json
Outputs: results/compensator_cross_twin.csv, results/valve_health_robustness.csv, results/tuning_map.csv,
    results/frozen_setpoint_runs.csv
Paper: Table 7; Fig. 4a,b; Supplementary Table S6.
"""
from common import lcv01_scenarios
import numpy as np, pandas as pd, json
import compensation_design as C3m
from twin_three_loop import inputs3, theta3, ctrl3, sim3, x03, noise3
from calibration_objective import run3, sigrun
import compensation_two_loop as C2m  # two-loop twin evaluation (measured outflow, lag-1 controller)
D=json.load(open('../results/compensator_designs.json'))
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000])
rows=[]
# (i) open-loop-identified twin (kappa=1, identified flow lag), its own ensemble
ens_u=C3m.ensemble(I3,10,5,kappa=1.0,alpha=C3m.AL0)
# (ii) two-loop twin (structure without outflow loop, lag 1)
I2a=C2m.inputs(3); I2b=C2m.inputs(4); tw2=C2m.windows(I2a,[0,60000])+C2m.windows(I2b,[0,80000,160000]); ens2=C2m.ensemble(I2a,10,5)
for st,p in D.items():
    d=C3m.evaluate(tew,ens_u,st,p); rows.append(dict(model='3-loop, open-loop identified (kappa=1)',strategy=st,iae=d.iae.mean(),revL=d.revL.mean()))
    d=C2m.evaluate(tw2,ens2,st,p); rows.append(dict(model='2-loop, calibrated, measured outflow',strategy=st,iae=d.iae.mean(),revL=d.revL.mean()))
X=pd.DataFrame(rows); X.to_csv('../results/compensator_cross_twin.csv',index=False); print(X.pivot(index='strategy',columns='model',values=['iae','revL']).round(2).to_string())
# valve-health stress test on the calibrated three-loop twin
th0=theta3(I3,C3m.K,C3m.A)
def scen(fs,fd,n=5,seed=7):
    rng=np.random.default_rng(seed); out=[]
    for j in range(n): th=th0.copy(); th[0]=fs; th[1]=fd; out.append((th,int(rng.integers(1e9))))
    return out
rows=[]
for sn,(fs,fd) in lcv01_scenarios().items():
    for st,p in D.items():
        d=C3m.evaluate(tew,scen(fs,fd),st,p); rows.append(dict(scenario=sn,strategy=st,iae=d.iae.mean(),revL=d.revL.mean(),travelL=d.travelL.mean()))
R=pd.DataFrame(rows); R.to_csv('../results/valve_health_robustness.csv',index=False); print(R.pivot(index='strategy',columns='scenario',values=['iae','revL']).round(2).to_string())
# tuning map
rows=[]; ens=scen(*lcv01_scenarios()['as identified'],n=3)
for a in [0.5,0.75,1.0,1.5,2.0,3.0]:
    for b in [0.1,0.2,0.3,0.5,0.75,1.0]:
        d=C3m.evaluate(tew,ens,'retune',[a,b]); rows.append(dict(kp_scale=a,ki_scale=b,iae=d.iae.median(),revL=d.revL.median(),travelL=d.travelL.median()))
pd.DataFrame(rows).to_csv('../results/tuning_map.csv',index=False); print(pd.DataFrame(rows).pivot(index='ki_scale',columns='kp_scale',values='iae').round(2))
# frozen set-points: self-generated limit cycle?
rows=[]
for fi in [2,3,4]:
    I=inputs3(fi); J={k:v.copy() for k,v in I.items()}
    for k in ['SPL','SPP','SP3']: J[k]=np.full(len(I[k]),np.median(I[k]))
    for nm,v in [('all sticky',(1,1,1)),('LCV01 repaired',(0,1,1)),('all repaired',(0,0,0))]:
        for seed in range(3):
            s=sigrun(J,run3(J,C3m.K,C3m.A,3,tuple(bool(x) for x in v),seed)); s.update(file=fi,twin=nm); rows.append(s)
F=pd.DataFrame(rows); F.to_csv('../results/frozen_setpoint_runs.csv',index=False); print(F.groupby('twin').mean(numeric_only=True)[['iaeL','eL_std','periodL','acpkL','revL_h','slipsL_h']].round(3))
