"""Propagates controller-gain uncertainty (40 draws) into the release predictions.

Inputs: results/kp_spread_2305.csv
Outputs: results/predictive_interval.csv
Paper: Table 9.
"""
import numpy as np, pandas as pd
from prospective import inputs_old, ctrl_of, stiction_of, theta_with, offsets_of
from twin_three_loop import x03, noise3, sim3
S=pd.read_csv('../results/kp_spread_2305.csv'); cv_kp=S.kp.std()/S.kp.mean(); cv_ki=S.ki.std()/S.ki.mean(); sd_kf=S.kf.std()
rng=np.random.default_rng(42); rows=[]
for tag in ['21.03','22.04']:
    I=inputs_old(tag); off=offsets_of(I); cR,lag=ctrl_of(tag); th=theta_with(I,stiction_of(tag),off)
    ep=I['L']-I['SPL']; plant=np.abs(ep[1800:]).mean()
    v=[]
    for d in range(40):
        c=cR.copy(); c[0]*=1+cv_kp*rng.standard_normal(); c[1]*=1+cv_ki*rng.standard_normal(); c[2]+=sd_kf*rng.standard_normal()
        L=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,c,np.zeros(4),noise3(I),lag,int(rng.integers(1e6)))[0]
        v.append(np.abs((L-I['SPL'])[1800:]).mean())
    v=np.array(v); lo,md,hi=np.percentile(v,[5,50,95])
    rows.append(dict(release=tag,plant=plant,pred_median=md,pi90_lo=lo,pi90_hi=hi,plant_inside=bool(lo<=plant<=hi),frac_draws_below_plant=float(np.mean(v<=plant))))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('../results/predictive_interval.csv',index=False)
