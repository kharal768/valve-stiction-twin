"""Friction versus positioner-quantisation evidence (slip size against demand-position gap) and 6-h window re-identification with block-bootstrap uncertainty.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/positioner_check.csv, results/stiction_tracking.csv, results/stiction_bootstrap.csv
Paper: Fig. 2d,e; Section 5.1.
"""
import numpy as np, pandas as pd, json
from common import load_all
from stiction_identification import feats, MOVE
from common import he_stiction, gap_and_size, movements
dfs=load_all()
# ---- (a) friction vs quantisation: slip size against accumulated demand-position gap ----
rows=[]
for v in ['LCV01','PCV01','FCV03']:
    d=np.concatenate([df[f'P1_{v}D'].values for df in dfs]).astype(float); z=np.concatenate([df[f'P1_{v}Z'].values for df in dfs]).astype(float)
    gap,size,sgn_mv,sgn_gap,off=gap_and_size(d,z,MOVE); idx=movements(np.ascontiguousarray(z),MOVE)[0]   # whole movements, offset removed
    sgn_ok=np.mean(sgn_mv==sgn_gap)
    q=np.percentile(size,[10,50,90])
    # fraction of movements whose size is within +-0.03 of the median (quantised positioner would give a spike)
    spike=np.mean(np.abs(size-np.median(size))<0.03)
    rho=np.corrcoef(gap,size)[0,1]
    dw=np.diff(idx); dwmode=np.bincount(dw[dw<60]).argmax()
    rows.append(dict(valve=v,offset=off,n_slips=len(idx),size_p10=q[0],size_p50=q[1],size_p90=q[2],size_cv=size.std()/size.mean(),
                     frac_within_0p03_of_median=spike,corr_gap_size=rho,slope_size_on_gap=np.polyfit(gap,size,1)[0],
                     direction_consistent=sgn_ok,dwell_mode_s=int(dwmode)))
P=pd.DataFrame(rows); print(P.round(3).to_string()); P.to_csv('../results/positioner_check.csv',index=False)
# ---- (b) block bootstrap and (c) rolling tracking ----
FS=np.arange(0.1,1.61,0.05)
def fit(dd,zz):
    H=len(dd)/3600; fr=feats(zz,H); off=np.median(zz-dd); best=None
    for dl in [0,1,2]:
        xl=np.roll(dd,dl)+off; rl=np.sqrt(np.mean((zz[20:]-xl[20:])**2))
        for fs in FS:
            for fd in np.arange(0,fs+1e-9,0.05):
                x=he_stiction(dd,fs,fd,dl,0.0,zz[0]-off)+off; fsim=feats(x,H); r=np.sqrt(np.mean((zz[20:]-x[20:])**2))
                Jv=np.sum(np.abs(np.log((fsim+1e-6)/(fr+1e-6))))+2*r/rl
                if best is None or Jv<best[0]: best=(Jv,fs,fd)
    return best[1],best[2]
W=21600; rng=np.random.default_rng(0); out=[]; track=[]
for v in ['LCV01','PCV01','FCV03']:
    segs=[]
    for fi,df in enumerate(dfs,1):
        d=df[f'P1_{v}D'].values.astype(float); z=df[f'P1_{v}Z'].values.astype(float)
        for s0 in range(0,len(d)-W+1,W):
            fs,fd=fit(d[s0:s0+W],z[s0:s0+W]); track.append(dict(valve=v,file=fi,start_h=s0/3600,fs=fs,fd=fd))
    T=pd.DataFrame([t for t in track if t['valve']==v])
    # block bootstrap over the 6-h windows: resample windows with replacement, statistic = median fs, fd
    bs=[]
    for b in range(2000):
        sm=T.sample(len(T),replace=True,random_state=int(rng.integers(1e9))); bs.append((sm.fs.median(),sm.fd.median()))
    bs=np.array(bs)
    out.append(dict(valve=v,n_windows=len(T),fs_median=T.fs.median(),fs_ci_lo=np.percentile(bs[:,0],2.5),fs_ci_hi=np.percentile(bs[:,0],97.5),
                    fs_window_p5=T.fs.quantile(0.05),fs_window_p95=T.fs.quantile(0.95),fd_median=T.fd.median(),fd_ci_lo=np.percentile(bs[:,1],2.5),fd_ci_hi=np.percentile(bs[:,1],97.5),
                    fd_window_p5=T.fd.quantile(0.05),fd_window_p95=T.fd.quantile(0.95)))
    print(out[-1],flush=True)
pd.DataFrame(track).to_csv('../results/stiction_tracking.csv',index=False); pd.DataFrame(out).to_csv('../results/stiction_bootstrap.csv',index=False)
