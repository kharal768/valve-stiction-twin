"""Sensitivity of the intervention set and recovery result to the labelling thresholds.

Inputs: results/attack_classification.csv
Outputs: results/label_sensitivity.csv
Paper: Supplementary Table S13.
"""
import numpy as np, pandas as pd, itertools
from attacks import load_test
import recovery as RC
from intervention import TW
from common import load
C=pd.read_csv('../results/attack_classification.csv'); D={1:load_test(1),2:load_test(2)}; I0=load(1); I1=dict(ZL=I0.P1_LCV01Z.values,P=I0.P1_PIT01.values)
def select(C,absd,ratio):
    out=[]
    for _,r in C.iterrows():
        big=lambda v: r[f'{v}_cvdev']>absd and r[f'{v}_cvdev']>ratio*r[f'{v}_pre_cvdev'] and r[f'{v}_ZtracksD']>0.5
        if r['LCV01_spexc']>5 or big('PCV01') or big('FCV03') or big('LCV01'): out.append((int(r.file),int(r.ep),int(r.end)))
    return out
cache={}
rows=[]
for absd,ratio,thr in itertools.product([3,4,6],[2,3,5],[6,8,10]):
    E=select(C,absd,ratio); res=[]
    for f,ep,e in E:
        t0=e+RC.D0; df=D[f]
        if RC.integrity(df,t0,t0+RC.H,thr=thr)>=0.05: continue
        if (f,ep) not in cache:
            Lt,_,_=RC.run_from(df,t0,TW['calibrated'],I1); y=df.P1_LIT01.values[t0:t0+RC.H]; sp=df.x1002_07_SETPOINT_OUT.values[t0:t0+RC.H]
            cache[(f,ep)]=(y,Lt,sp)
        res.append(cache[(f,ep)])
    best=None
    for tau in [30,60,90,120,180,240,300]:
        m=np.median([np.sqrt(np.mean((y-(sp+(y[0]-sp[0])*np.exp(-np.arange(len(y))/tau)))**2)) for y,Lt,sp in res])
        if best is None or m<best[0]: best=(m,tau)
    tau=best[1]
    wp=sum(np.sqrt(np.mean((y-Lt)**2))<np.sqrt(np.mean((y-y[0])**2)) for y,Lt,sp in res)
    we=sum(np.sqrt(np.mean((y-Lt)**2))<np.sqrt(np.mean((y-(sp+(y[0]-sp[0])*np.exp(-np.arange(len(y))/tau)))**2)) for y,Lt,sp in res)
    cr=np.median([np.corrcoef(y-y[0],Lt-Lt[0])[0,1] for y,Lt,sp in res])
    rows.append(dict(abs_pct=absd,ratio=ratio,mb_mm=thr,n_selected=len(E),n_recovery=len(res),win_persist=int(wp),win_exp=int(we),median_corr=cr,tau=tau))
S=pd.DataFrame(rows); S.to_csv('../results/label_sensitivity.csv',index=False); print(S.round(2).to_string())
print('ranges: n',S.n_recovery.min(),S.n_recovery.max(),' frac win persist',(S.win_persist/S.n_recovery).min().round(2),(S.win_persist/S.n_recovery).max().round(2),
      ' frac win exp',(S.win_exp/S.n_recovery).min().round(2),(S.win_exp/S.n_recovery).max().round(2),' corr',S.median_corr.min().round(2),S.median_corr.max().round(2))
