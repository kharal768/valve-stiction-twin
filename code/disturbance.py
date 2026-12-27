"""Empirical AR(1) level disturbance fitted to the tank mass-balance residual.

Inputs: results/twin_params.json, results/outflow_params.json
Outputs: results/disturbance_model.json
Paper: Section 4.2 robustness tests.
"""
import numpy as np, json
from scipy.optimize import minimize
from numba import njit
from common import load
M=json.load(open('../results/twin_params.json')); O=json.load(open('../results/outflow_params.json'))
c0,c1,c2=M['level']; ma,mb=O['ft03_a'],O['ft03_b']; TS=[10,30,60,120,300,600,1800]
def block_std(r,T): s=np.add.reduceat(r,np.arange(0,len(r)-T,T))[:-1]; return (s-s.mean()).std()
def ar1_sum_var(phi,s,T):
    v=s**2/(1-phi**2); k=np.arange(1,T); return v*(T+2*np.sum((T-k)*phi**k))
@njit(cache=True)
def ar1(n,phi,s,seed):
    np.random.seed(seed); d=np.empty(n); x=0.0
    for k in range(n): x=phi*x+s*np.random.randn(); d[k]=x
    return d
if __name__=='__main__':
    tgt=[]
    for i in [1,2]:
        df=load(i); L=df.P1_LIT01.values; r=L[1:]-L[:-1]-(c0+c1*df.P1_FT01Z.values[:-1]+c2*(ma+mb*df.P1_FT03Z.values[:-1])); r=r-r.mean()
        tgt.append([block_std(r,T) for T in TS])
    tgt=np.mean(tgt,0); sn=0.17
    f=lambda x: sum((np.log(np.sqrt(2*sn**2+ar1_sum_var(1/(1+np.exp(-x[0])),np.exp(x[1]),T)))-np.log(t))**2 for T,t in zip(TS,tgt))
    r=minimize(f,[4.0,np.log(0.02)],method='Nelder-Mead'); phi=1/(1+np.exp(-r.x[0])); s=float(np.exp(r.x[1]))
    fit=[np.sqrt(2*sn**2+ar1_sum_var(phi,s,T)) for T in TS]
    print('phi',phi,'tau_s',-1/np.log(phi),'s',s,'stationary std',s/np.sqrt(1-phi**2)); print('target',np.round(tgt,2)); print('fit   ',np.round(fit,2))
    json.dump(dict(phi=float(phi),s=s,tau_s=float(-1/np.log(phi)),target=dict(zip(map(str,TS),map(float,tgt))),fit=dict(zip(map(str,TS),map(float,fit)))),open('../results/disturbance_model.json','w'),indent=1)
