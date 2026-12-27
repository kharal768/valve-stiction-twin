"""Sensitivity of the position-referenced band to the identification window length.

Inputs: ../benchmark/reference/T1_truth.csv
Outputs: results/window_length.csv, results/window_length.json
Paper: Supplementary Table S3; Section 5.1.
"""
import numpy as np, pandas as pd, json
from common import load_all, he_stiction
from stiction_identification import feats
dfs=load_all(); FS=np.arange(0.1,1.61,0.05)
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
rows=[]
for hours in [3,12]:
    W=hours*3600
    for fi,df in enumerate(dfs,1):
        d=df['P1_LCV01D'].values.astype(float); z=df['P1_LCV01Z'].values.astype(float)
        for s0 in range(0,len(d)-W+1,W):
            fs,fd=fit(d[s0:s0+W],z[s0:s0+W]); rows.append(dict(hours=hours,file=fi,start_h=s0/3600,fs=fs,fd=fd))
    print(hours,flush=True)
R=pd.DataFrame(rows); R.to_csv('../results/window_length.csv',index=False)
T=pd.read_csv('../benchmark/reference/T1_truth.csv'); T=T[T.valve=='LCV01']; T['hours']=6
A=pd.concat([R,T[['hours','file','start_h','fs','fd']]])
S={int(h):dict(n=int(len(g)),fs_p5=float(np.percentile(g.fs,5)),fs_p95=float(np.percentile(g.fs,95)),fs_min=float(g.fs.min()),fs_max=float(g.fs.max()),fs_median=float(g.fs.median())) for h,g in A.groupby('hours')}
print(S); json.dump(S,open('../results/window_length.json','w'),indent=1)
