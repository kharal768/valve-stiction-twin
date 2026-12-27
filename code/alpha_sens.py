"""Sensitivity of the designs to the CVaR level and of the test result to the ensemble size.

Inputs: results/pub_designs.json
Outputs: results/alpha_sens.json
Paper: Supplementary Section S4.3.
"""
import numpy as np, pandas as pd, json
import compensation_design as C3m
from twin_three_loop import inputs3
base_cvar=C3m.cvar
I2=inputs3(2); trw=C3m.windows(I2,[0,100000,200000]); tre=C3m.ensemble(I2,12,1)
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000]); tee=C3m.ensemble(I3,25,2)
n0=C3m.evaluate(tew,tee,'none',[]).reset_index(drop=True)
SPACE_KI=[(1.0,1.0),(0.05,1.5)]; C3m.SPACE['retune_ki']=SPACE_KI
out={}
for q in [0.8,0.95]:
    C3m.cvar=lambda x,qq=q: base_cvar(x,qq)
    b=C3m.evaluate(trw,tre,'none',[]); REF=dict(iae=C3m.cvar(b.iae),revL=C3m.cvar(b.revL))
    for st in ['retune','retune_ki']:
        J,p=C3m.optimize(trw,tre,st,REF); d=C3m.evaluate(tew,tee,st,p).reset_index(drop=True)
        out[f'{st}_a{q}']=dict(kp=float(p[0]),ki=float(p[1]),d_iae=float(100*(d.iae.mean()/n0.iae.mean()-1)),d_rev=float(100*(d.revL.mean()/n0.revL.mean()-1)),
                               n_both=int(((d.iae<n0.iae)&(d.revL<n0.revL)).sum()))
        print(st,q,out[f'{st}_a{q}'],flush=True)
C3m.cvar=base_cvar
D=json.load(open('../results/pub_designs.json')) if True else {}
tee50=C3m.ensemble(I3,50,11); m0=C3m.evaluate(tew,tee50,'none',[]).reset_index(drop=True)
for st in ['retune','retune_ki','retune_ki57','twomove_retune']:
    if st not in D: continue
    d=C3m.evaluate(tew,tee50,st,D[st]).reset_index(drop=True)
    out[f'{st}_n50']=dict(d_iae=float(100*(d.iae.mean()/m0.iae.mean()-1)),d_rev=float(100*(d.revL.mean()/m0.revL.mean()-1)),n_both=int(((d.iae<m0.iae)&(d.revL<m0.revL)).sum()),n=int(len(d)))
    print(st,out[f'{st}_n50'],flush=True)
json.dump(out,open('../results/alpha_sens.json','w'),indent=1)
