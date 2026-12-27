"""Behavioural calibration objective of the three-loop twin: closed-loop statistics of plant and twin and their mismatch.

Inputs: none read directly.
Outputs: results/three_loop_calibration_lag*.json
Paper: Section 4.2, step (4).
"""
from common import slips_per_hour
import numpy as np, pandas as pd, json, sys
from scipy.optimize import minimize
from scipy.signal import find_peaks
from common import count_reversals
from twin_three_loop import *
def sig3(L,SP,P,SPP,ZL,ZP,Z3,DL,G=None,SP3=None):
    H=len(L)/3600; e=L-SP; ep=P-SPP
    x=(e-e.mean())[:40000]; ac=np.correlate(x,x,'full')[len(x)-1:]; ac/=ac[0]; pk,_=find_peaks(ac[60:2000],height=0.05)
    out=dict(eL_std=e.std(), iaeL=np.abs(e).mean(), eP_std=ep.std(), iaeP=np.abs(ep).mean(),
             periodL=float(pk[0]+60) if len(pk) else np.nan, acpkL=float(ac[pk[0]+60]) if len(pk) else 0.,
             revL_h=count_reversals(ZL,0.15)/H, revP_h=count_reversals(ZP,0.15)/H, rev3_h=count_reversals(Z3,0.15)/H,
             slipsL_h=slips_per_hour(ZL), slipsP_h=slips_per_hour(ZP), slips3_h=slips_per_hour(Z3), DL_std=DL.std())
    if G is not None: out['e3_std']=(G-SP3).std()
    return out
KEYS=['eL_std','periodL','revL_h','slipsL_h','DL_std','eP_std','revP_h']
def run3(I,kappa,alpha,lagL,valves=(True,True,True),seed=0,nmax=None,cmpL=NOC,ctrl=None,stiction=None,dF=0):
    th=theta3(I,kappa,alpha,valves,stiction); c=ctrl3(lagL) if ctrl is None else ctrl
    sl=slice(0,nmax) if nmax else slice(None)
    return sim3(I['SPL'][sl],I['SPP'][sl],I['SP3'][sl],x03(I),th,c,cmpL,noise3(I),lagL,seed,dF)
def sigrun(I,out,nmax=None):
    L,P,F,G,ZL,ZP,Z3,DL,DP,D3=out; n=len(L)
    return sig3(L,I['SPL'][:n],P,I['SPP'][:n],ZL,ZP,Z3,DL,G,I['SP3'][:n])
if __name__=='__main__':
    lagL=int(sys.argv[1]) if len(sys.argv)>1 else 3
    I1=inputs3(1); N=100000
    tgt=sig3(I1['L'][:N],I1['SPL'][:N],I1['P'][:N],I1['SPP'][:N],I1['ZL'][:N],I1['ZP'][:N],I1['Z3'][:N],I1['DL'][:N])
    SEEDS=range(4)   # objective averaged over measurement-noise seeds (single-seed objective is too noisy to locate kappa)
    def obj1(x,sd):
        s=sigrun(I1,run3(I1,np.exp(x[0]),1/(1+np.exp(-x[1])),lagL,nmax=N,seed=sd),N)
        v=sum(abs(np.log((s[k]+1e-6)/(tgt[k]+1e-6))) for k in KEYS if np.isfinite(s[k])); return v if np.isfinite(v) else 1e6
    def obj(x): return float(np.mean([obj1(x,sd) for sd in SEEDS]))
    # uncalibrated (kappa=1, identified flow lag)
    M,_,_,_,_=params3(); al0=M['inflow'][0]
    print('uncalibrated obj', obj([0.0,np.log(al0/(1-al0))]))
    best=None
    for k0 in [0.5,0.8,1,1.3,2,3]:
        for a0 in [0.5,0.8,0.9,0.95]:
            v=obj([np.log(k0),np.log(a0/(1-a0))])
            if best is None or v<best[0]: best=(v,k0,a0)
    r=minimize(obj,[np.log(best[1]),np.log(best[2]/(1-best[2]))],method='Nelder-Mead',options=dict(maxiter=120,xatol=1e-3,fatol=1e-3))
    kappa,alpha=float(np.exp(r.x[0])),float(1/(1+np.exp(-r.x[1]))); print('lagL',lagL,'kappa',kappa,'alpha',alpha,'obj',r.fun,flush=True)
    json.dump(dict(kappa=kappa,alpha=alpha,obj=float(r.fun),lagL=lagL,uncal_obj=float(obj([0.0,np.log(al0/(1-al0))]))),open(f'../results/three_loop_calibration_lag{lagL}.json','w'),indent=1)
