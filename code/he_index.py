"""He et al. (2007) curve-fitting stiction index on plant and twin data.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/he_curvefit.csv
Paper: Table 4.
"""
import numpy as np, pandas as pd
from scipy.signal import butter, filtfilt
from scipy.optimize import least_squares
from twin_two_loop import inputs
def half_cycles(x):
    s=np.sign(x); zc=np.where(np.diff(s)!=0)[0]; return [(zc[i],zc[i+1]) for i in range(len(zc)-1) if zc[i+1]-zc[i]>20]
def fit_seg(y):
    n=len(y); t=np.linspace(0,1,n); A=y[np.argmax(np.abs(y))]
    sin=lambda p: p[0]*np.sin(np.pi*t*p[1]+p[2])-y
    rs=least_squares(sin,[A,1.,0.]); ms=np.mean(rs.fun**2)
    def tri(p):
        a,tp=p; tp=np.clip(tp,0.05,0.95); return np.where(t<tp, a*t/tp, a*(1-t)/(1-tp))-y
    rt=least_squares(tri,[A,0.5]); mt=np.mean(rt.fun**2)
    return ms,mt
def SI(x, fc=1/60):
    b,a=butter(2,fc*2); xf=filtfilt(b,a,x-x.mean()); xf=xf-np.mean(xf)
    ms=mt=0.
    for i,j in half_cycles(xf)[:400]:
        s,t=fit_seg(xf[i:j+1]); ms+=s; mt+=t
    return ms/(ms+mt)
if __name__=='__main__':
    rows=[]
    for fi in [1,2,3,4]:
        I=inputs(fi); sl=slice(0,43200)
        rows.append(dict(source='plant',file=fi,SI_level=SI((I['L']-I['SPL'])[sl]),SI_pressure_OP=SI(I['DP'][sl])))
    for nm in ['twin_both','twin_none','twin_noL','twin_noP']:
        d=np.load(f'../results/two_loop_trace_{nm}_f3.npz'); I=inputs(3); sl=slice(0,43200)
        rows.append(dict(source=nm,file=3,SI_level=SI((d['L']-I['SPL'])[sl]),SI_pressure_OP=np.nan))
    R=pd.DataFrame(rows); R.to_csv('../results/he_curvefit.csv',index=False); print(R.round(3))
