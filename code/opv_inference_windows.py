"""OP/PV-only indirect inference on each 6-h window under the benchmark T1 protocol.

Inputs: ../benchmark/reference/T1_truth.csv
Outputs: results/opv_inference_windows_*.csv
Paper: Table 4 (MAE); benchmark task T1.
"""
import fast_autocorr
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from opv_identifiability import feats, sim, J
from twin_two_loop import inputs
W=21600
T=pd.read_csv('../benchmark/reference/T1_truth.csv'); T=T[T.valve=='LCV01']
part=int(sys.argv[1]) if len(sys.argv)>1 else 0; npart=int(sys.argv[2]) if len(sys.argv)>2 else 1
rows=[]; cache={}
for idx,(_,t) in enumerate(T.iterrows()):
    if idx%npart!=part: continue
    f=int(t.file); s0=int(round(t.start_h*3600))
    if f not in cache: cache[f]=inputs(f)
    I={k:(v[s0:s0+W] if hasattr(v,'__len__') and len(v)>W else v) for k,v in cache[f].items()}
    fr=feats(I['L'],I['SPL'],I['DL'],I['P'],I['SPP']); best=None
    for fs in [0.0,0.2,0.4,0.55,0.7,0.85,1.0,1.2,1.5]:
        for fdr in [0.0,0.3,0.6]:
            if fs==0 and fdr>0: continue
            fd=round(fdr*fs,3)
            for k0,a0 in [(1.2,0.9),(2.5,0.96)]:
                r=minimize(lambda x: J(fr,sim(I,fs,fd,np.exp(x[0]),1/(1+np.exp(-x[1])),W)),[np.log(k0),np.log(a0/(1-a0))],
                           method='Nelder-Mead',options=dict(maxiter=20,xatol=1e-2,fatol=1e-3))
                if best is None or r.fun<best[0]: best=(float(r.fun),fs,fd)
    rows.append(dict(valve='LCV01',file=f,start_h=t.start_h,fs=best[1],fd=best[2],J=best[0])); print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(f'../results/opv_inference_windows_{part}.csv',index=False)
