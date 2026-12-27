"""Output-error replay identification of the three PI laws and the level-loop execution lag.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/pi_oe.json
Paper: Section 4.2; replay R2 in Section 5.2.
"""
import numpy as np, json
from numba import njit
from scipy.optimize import least_squares
from common import load
@njit(cache=True)
def replay(e, ff, D, kp, ki, kf, W, lag):
    n=e.shape[0]; Ds=np.empty(n)
    for k in range(n):
        if k % W == 0 or k<lag+2: Ds[k]=D[k]; continue
        Ds[k]=Ds[k-1]+kp*(e[k-lag]-e[k-lag-1])+ki*e[k-lag]+kf*(ff[k-lag]-ff[k-lag-1])
    return Ds
if __name__=='__main__':
    out={}
    for loop,(pv,sp,dd,ff) in {'level':('P1_LIT01','x1002_07_SETPOINT_OUT','P1_LCV01D','P1_FCV03D'),
                             'pressure':('P1_PIT01','x1001_15_ASSIGN_OUT','P1_PCV01D',None)}.items():
        df=load(1); e=(df[sp]-df[pv]).values.astype(float); D=df[dd].values.astype(float)
        f=df[ff].values.astype(float) if ff else np.zeros_like(e)
        best=None
        for lag in [0,1,2,3]:
            res=lambda th: replay(e,f,D,th[0],th[1],th[2] if ff else 0.,600,lag)-D
            r=least_squares(lambda th: res(th)[::2],[0.1,0.005,0.1] if ff else [1.,0.1],x_scale='jac')
            rm=np.sqrt(np.mean(r.fun**2)); print(loop,'lag',lag,r.x.round(5),'rmse',rm.round(4))
            if best is None or rm<best[0]: best=(rm,lag,r.x)
        rm,lag,th=best
        for i in [2,3,4]:
            df=load(i); e=(df[sp]-df[pv]).values.astype(float); D=df[dd].values.astype(float); f=df[ff].values.astype(float) if ff else np.zeros_like(e)
            Ds=replay(e,f,D,th[0],th[1],th[2] if ff else 0.,600,lag); print('  test file',i,'rmse',np.sqrt(np.mean((Ds-D)**2)).round(4),'R2',round(1-np.var(Ds-D)/np.var(D),3))
        out[loop]=dict(kp=float(th[0]),ki=float(th[1]),kf=float(th[2]) if ff else 0.,lag=lag)
    json.dump(out,open('../results/pi_oe.json','w'),indent=1); print(out)
