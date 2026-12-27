"""Output-error identification of the pressure model (Eq. 5).

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/pressure_params.json
Paper: Section 4.2.
"""
import numpy as np, json
from numba import njit
from scipy.optimize import least_squares
from common import load
@njit(cache=True)
def sim_p(Zp, Zl, p0, a, g0, g1, g2, d):
    n=Zp.shape[0]; P=np.empty(n); P[0]=p0
    for k in range(1,n):
        j=k-1-d if k-1-d>=0 else 0
        P[k]=a*P[k-1]+(1-a)*(g0+g1*Zp[j]+g2*Zl[j])
    return P
def data(i):
    df=load(i); return df['P1_PIT01'].values, df['P1_PCV01Z'].values, df['P1_LCV01Z'].values
P,Zp,Zl=data(1)
best=None
for d in [0,5,10,15,20]:
    res=lambda th: (sim_p(Zp,Zl,P[0],th[0],th[1],th[2],th[3],d)-P)[::3]
    r=least_squares(res,[0.97,0.,0.04,0.],bounds=([0.5,-10,-1,-1],[0.9999,10,1,1]))
    sse=np.mean(r.fun**2)
    print('d',d,r.x.round(5),'rmse',np.sqrt(sse).round(4))
    if best is None or sse<best[0]: best=(sse,d,r.x)
sse,d,th=best; out={'a':th[0],'g0':th[1],'g1':th[2],'g2':th[3],'delay':d}
for i in [1,2,3,4]:
    P,Zp,Zl=data(i); Ps=sim_p(Zp,Zl,P[0],th[0],th[1],th[2],th[3],d)
    print('file',i,'R2 sim',round(1-np.var(P-Ps)/np.var(P),3),'rmse',round(np.sqrt(np.mean((P-Ps)**2)),4))
json.dump(out,open('../results/pressure_params.json','w'),indent=1); print(out)
