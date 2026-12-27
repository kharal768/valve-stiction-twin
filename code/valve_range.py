"""Share of time each design keeps LCV01 within the identified 5-25% opening.

Inputs: results/pub_designs.json
Outputs: results/design_valve_range.csv
Paper: Section 5.5.
"""
from common import lcv01_scenarios
# Valve range used by each design on the 125 test runs of the calibrated twin, versus the range over which the flow law
# was validated by the attack data (static characteristic within 4% for 5-25 % opening; fails above about 25-35 %).
import numpy as np, pandas as pd, json
from compensation_design import inputs3, windows, ensemble, x03, noise3
from published_compensator_tests import spec
from published_compensators import sim3x
D=json.load(open('../results/pub_designs.json'))
I3,I4=inputs3(3),inputs3(4); tew=windows(I3,[0,60000])+windows(I4,[0,80000,160000]); tee=ensemble(I3,25,2)
rows=[]
for st,p in D.items():
    c,cm=spec(st,p); zmax=[];f25=[];zmin=[];f5=[]
    for w in tew:
        for th,sd in tee:
            r=sim3x(w['SPL'],w['SPP'],w['SP3'],x03(w),th,c,cm,noise3(w),3,sd,0,np.zeros(4),np.array(lcv01_scenarios()['as identified']),np.zeros(len(w['SPL']))); Z=r[4][1800:]
            zmax.append(Z.max()); zmin.append(Z.min()); f25.append(np.mean(Z>25)); f5.append(np.mean(Z<5))
    rows.append(dict(strategy=st,Z_p01=float(np.percentile(zmin,1)),Z_p99_of_max=float(np.percentile(zmax,99)),Z_max=float(np.max(zmax)),frac_time_above25=float(np.mean(f25)),frac_time_below5=float(np.mean(f5))))
P=[]; 
for i in [3,4]:
    Z=inputs3(i)['ZL']; P.append(dict(strategy=f'plant file {i}',Z_p01=float(np.percentile(Z,0.1)),Z_p99_of_max=float(np.percentile(Z,99.9)),Z_max=float(Z.max()),frac_time_above25=float(np.mean(Z>25)),frac_time_below5=float(np.mean(Z<5))))
S=pd.concat([pd.DataFrame(rows),pd.DataFrame(P)]); S.to_csv('../results/design_valve_range.csv',index=False); print(S.round(3).to_string())
