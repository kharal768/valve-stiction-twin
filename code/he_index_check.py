"""Check of the He et al. (2007) index implementation on clean simulated loops.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/detector_check.csv
Paper: Supplementary Section S5.
"""
import numpy as np, pandas as pd
from numba import njit
from he_index import SI
@njit(cache=True)
def loop(n, fs, fd, kp, ki, g, tau, noise, seed, selfreg):
    np.random.seed(seed); y=np.zeros(n); u=np.full(n,10.); x=10.; xf=10.; em=0.
    for k in range(1,n):
        e=-(y[k-1]+noise*np.random.randn())   # set-point 0
        u[k]=u[k-1]+kp*(e-em)+ki*e; em=e
        ur=u[k]-x
        if abs(ur)>fs: x=u[k]-np.sign(ur)*fd
        xf=tau*xf+(1-tau)*x
        if selfreg: y[k]=0.98*y[k-1]+0.02*g*(xf-10.33)
        else: y[k]=y[k-1]+g*(xf-10.33)
    return y,u
rows=[]
for proc in ['integrating','self-regulating']:
    sr=proc=='self-regulating'
    for fs,fd in [(0.,0.),(0.7,0.2),(0.7,0.0),(1.5,0.5)]:
        for noise in [0.0,0.05]:
            if sr: y,u=loop(43200,fs,fd,0.5,0.02,1.0,0.5,noise,1,True); sig=u   # OP for self-regulating
            else: y,u=loop(43200,fs,fd,0.2,0.002,0.02,0.5,noise,1,False); sig=y  # PV for integrating
            osc=np.std(sig[5000:])
            si=SI(sig[5000:]) if osc>1e-6 else np.nan
            rows.append(dict(process=proc,fs=fs,fd=fd,noise=noise,signal_std=osc,SI=si))
R=pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv('../results/detector_check.csv',index=False)
