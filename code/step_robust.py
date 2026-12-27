"""Step-response retune scored on the conditions of Table 7.

Inputs: results/daiguji_test.json, results/physvalve_test_runs.csv
Outputs: results/step_robust.csv
Paper: Table 7.
"""
from common import lcv01_scenarios
import numpy as np, pandas as pd, json
import compensation_design as C3m, compensation_two_loop as C2m, published_compensator_tests as PT
from twin_three_loop import inputs3, theta3
P=json.load(open('../results/daiguji_test.json')); p=[P['kp_scale'],P['ki_scale']]
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000])
ens_u=C3m.ensemble(I3,10,5,kappa=1.0,alpha=C3m.AL0)
I2a=C2m.inputs(3); I2b=C2m.inputs(4); tw2=C2m.windows(I2a,[0,60000])+C2m.windows(I2b,[0,80000,160000]); ens2=C2m.ensemble(I2a,10,5)
tee=C3m.ensemble(I3,25,2); pvs=PT.pv_ens(len(tee),5); th0=theta3(I3,C3m.K,C3m.A)
def scen(fs,fd,n=5,seed=7):
    rng=np.random.default_rng(seed); out=[]
    for j in range(n): th=th0.copy(); th[0]=fs; th[1]=fd; out.append((th,int(rng.integers(1e9))))
    return out
rows=[]
for st,pp in [('none',[]),('retune',p)]:
    for name,fn in [('kappa1',lambda: C3m.evaluate(tew,ens_u,st,pp)),('2loop',lambda: C2m.evaluate(tw2,ens2,st,pp)),
                    ('physics',lambda: PT.evaluate(tew,tee,st,pp,vtype=1,pvs=pvs)),
                    ('as identified',lambda: C3m.evaluate(tew,scen(*lcv01_scenarios()['as identified']),st,pp)),('repaired',lambda: C3m.evaluate(tew,scen(0.0,0.0),st,pp)),
                    ('degraded',lambda: C3m.evaluate(tew,scen(*lcv01_scenarios()['degraded']),st,pp))]:
        d=fn(); rows.append(dict(strategy=st,condition=name,iae=d.iae.mean(),revL=d.revL.mean()))
        if st=='retune' and name=='physics':
            b=pd.read_csv('../results/physvalve_test_runs.csv'); b=b[b.strategy=='none'].reset_index(drop=True); d=d.reset_index(drop=True)
            rows[-1]['n_both']=int(((d.iae<b.iae)&(d.revL<b.revL)).sum())
        print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('../results/step_robust.csv',index=False)
