"""Identification of the outflow model (Eq. 6).

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/outflow_params.json
Paper: Section 4.2; Table 5 outflow columns.
"""
import numpy as np, json
from numba import njit
from scipy.optimize import least_squares
from common import load
from controller_identification import replay
@njit(cache=True)
def sim_f3(Z3, P, L, f0, a, h0, h1, h2, h3, d):
    n=Z3.shape[0]; F=np.empty(n); F[0]=f0
    for k in range(1,n):
        j=k-1-d if k-1-d>=0 else 0
        F[k]=a*F[k-1]+(1-a)*(h0+h1*Z3[j]+h2*np.sqrt(max(P[j],1e-3))+h3*L[j])
    return F
def dat(i):
    df=load(i); return {k:df[c].values.astype(float) for k,c in dict(F=' P1_FT03Z'.strip(),Z3='P1_FCV03Z',P='P1_PIT01',L='P1_LIT01',SP='x1002_08_SETPOINT_OUT',D='P1_FCV03D').items()}
a1=dat(1); best=None
for d in [0,2,5,10]:
    r=least_squares(lambda th:(sim_f3(a1['Z3'],a1['P'],a1['L'],a1['F'][0],th[0],th[1],th[2],th[3],th[4],d)-a1['F'])[::3],[0.9,0,10,0,0],bounds=([0.,-1e4,-1e3,-1e4,-10],[0.999,1e4,1e3,1e4,10]))
    m=np.sqrt(np.mean(r.fun**2)); print('d',d,r.x.round(4),'rmse',m.round(3))
    if best is None or m<best[0]: best=(m,d,r.x)
m,d,th=best
for i in [2,3,4]:
    a=dat(i); Fs=sim_f3(a['Z3'],a['P'],a['L'],a['F'][0],*th,d); print(' test',i,'R2',round(1-np.var(Fs-a['F'])/np.var(a['F']),3))
# outflow PI by output-error replay (SP x1002_08, PV FT03Z, OP FCV03D)
bestc=None
for lag in [0,1,2,3]:
    e=a1['SP']-a1['F']
    r=least_squares(lambda c:(replay(e,np.zeros_like(e),a1['D'],c[0],c[1],0.,600,lag)-a1['D'])[::2],[0.01,0.001],x_scale='jac')
    rm=np.sqrt(np.mean(r.fun**2)); print('pi lag',lag,r.x,'rmse',rm.round(4))
    if bestc is None or rm<bestc[0]: bestc=(rm,lag,r.x)
for i in [2,3,4]:
    a=dat(i); e=a['SP']-a['F']; Ds=replay(e,np.zeros_like(e),a['D'],bestc[2][0],bestc[2][1],0.,600,bestc[1]); print(' pi test',i,'R2',round(1-np.var(Ds-a['D'])/np.var(a['D']),3))
X=np.column_stack([np.ones(len(a1['F'])),a1['F']]); m3,*_=np.linalg.lstsq(X,load(1)['P1_FT03'].values,rcond=None)
json.dump(dict(a=th[0],h0=th[1],h1=th[2],h2=th[3],h3=th[4],delay=d,kp=bestc[2][0],ki=bestc[2][1],lag=bestc[1],ft03_a=m3[0],ft03_b=m3[1]),open('../results/outflow_params.json','w'),indent=1)
