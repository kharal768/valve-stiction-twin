"""Identifies He stick-slip parameters of LCV01, PCV01 and FCV03 from logged positions with the moment criterion of Eq. (2) and validates them on unseen files.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/stiction_validation.csv, results/stiction_stability.csv, results/stiction_params.json
Paper: Table 3; Fig. 2a-c; Section 5.1.
"""
# Indirect-inference (simulated method of moments) identification of He stiction model
import numpy as np, pandas as pd, json
from numba import njit
from common import load_all, he_stiction, count_reversals, movements
MOVE=0.15
@njit(cache=True)
def move_stats(z, mv):
    """Slip statistics on whole movements (common.movements): rate, median size, median spacing between starts."""
    st, sz = movements(z, mv); cnt = st.shape[0]
    if cnt == 0: return 0, 0.0, 0.0
    return cnt, np.median(np.abs(sz)), (np.median(np.diff(st).astype(np.float64)) if cnt > 1 else 0.0)
def move_stats_per_sample(z, mv):
    """Former rule (each 1-s change above mv counted as a slip); kept for the sensitivity row."""
    dz = np.abs(np.diff(z)); idx = np.where(dz > mv)[0] + 1
    return len(idx), (np.median(dz[idx - 1]) if len(idx) else 0.0), (np.median(np.diff(idx)) if len(idx) > 1 else 0.0)
def feats(z, H):
    c,m,dw = move_stats(z, MOVE); return np.array([c/H, m, dw])
def fit(d, z):
    H=len(d)/3600; fr=feats(z,H); off=np.median(z-d)
    best=None
    for dl in range(0,9):
        xl=np.roll(d,dl)+off; rl=np.sqrt(np.mean((z[20:]-xl[20:])**2))
        for fs in np.arange(0.1,1.61,0.05):
            for fd in np.arange(0,fs+1e-9,0.05):
                x=he_stiction(d,fs,fd,dl,0.0,z[0]-off)+off
                fsim=feats(x,H); r=np.sqrt(np.mean((z[20:]-x[20:])**2))
                J=np.sum(np.abs(np.log((fsim+1e-6)/(fr+1e-6)))) + 2*r/rl
                if best is None or J<best[0]: best=(J,fs,fd,dl,off,r,rl,fsim,fr)
    return best
def evaluate(d,z,fs,fd,dl,off):
    H=len(d)/3600; x=he_stiction(d,fs,fd,dl,0.0,z[0]-off)+off
    xl=np.roll(d,dl)+off; fr=feats(z,H); fsim=feats(x,H); fl=feats(xl,H)
    return dict(rmse_stiction=float(np.sqrt(np.mean((z[20:]-x[20:])**2))), rmse_linear=float(np.sqrt(np.mean((z[20:]-xl[20:])**2))),
        real_rate=fr[0], sim_rate=fsim[0], lin_rate=fl[0], real_move=fr[1], sim_move=fsim[1], lin_move=fl[1], real_dwell=fr[2], sim_dwell=fsim[2], lin_dwell=fl[2],
        real_rev=count_reversals(z,MOVE)/H, sim_rev=count_reversals(x,MOVE)/H, lin_rev=count_reversals(xl,MOVE)/H)
if __name__=='__main__':
  dfs=load_all(); rows=[]; params={}
  for v in ['LCV01','FCV03','PCV01']:
      d1=dfs[0][f'P1_{v}D'].values.astype(float); z1=dfs[0][f'P1_{v}Z'].values.astype(float)
      J,fs,fd,dl,off,r,rl,fsim,fr=fit(d1,z1)
      params[v]=dict(fs=round(fs,2),fd=round(fd,2),delay=int(dl),offset=float(off))
      print(v, params[v], 'J=%.3f'%J, flush=True)
      for fi,df in enumerate(dfs,1):
          d=df[f'P1_{v}D'].values.astype(float); z=df[f'P1_{v}Z'].values.astype(float)
          e=evaluate(d,z,fs,fd,dl,off); e.update(valve=v,file=fi,split='identification' if fi==1 else 'test'); rows.append(e)
  # per-file re-identification to check parameter stability over time
  stab=[]
  for v in ['LCV01','FCV03','PCV01']:
      for fi,df in enumerate(dfs,1):
          d=df[f'P1_{v}D'].values.astype(float)[:43200]; z=df[f'P1_{v}Z'].values.astype(float)[:43200]
          b=fit(d,z); stab.append(dict(valve=v,file=fi,fs=round(b[1],2),fd=round(b[2],2),delay=b[3])); print(stab[-1],flush=True)
  pd.DataFrame(rows).round(4).to_csv('../results/stiction_validation.csv',index=False)
  pd.DataFrame(stab).to_csv('../results/stiction_stability.csv',index=False)
  json.dump(params, open('../results/stiction_params.json','w'), indent=1)
  print(pd.DataFrame(rows).round(3).to_string())
