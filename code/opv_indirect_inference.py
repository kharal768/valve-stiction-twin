"""OP/PV-only indirect inference over a (fs, fd) grid on plant files and synthetic files with known bands.

Inputs: results/calibration.json
Outputs: results/opv_inference_<tag>.csv (tag: 1-4 or synth:<seed>).
Paper: Table 4; Supplementary Fig. S2; Supplementary Section S5.
"""
import sys, numpy as np, pandas as pd, json
from scipy.optimize import minimize
from opv_identifiability import feats, sim, J, M, Pp, S, ctrl
from twin_two_loop import inputs
from calibrate_two_loop import run
CAL=json.load(open('../results/calibration.json'))
tag=sys.argv[1]; N=40000
if tag.startswith('synth'):
    sd=int(tag.split(':')[1]) if ':' in tag else 11
    I=inputs(1); (L,P,F,ZL,ZP,DL,DP),_=run(I,CAL['kappa'],CAL['alpha'],None,sd)
    I=dict(I); I['L']=L; I['P']=P; I['DL']=DL; I['DP']=DP
else:
    I=inputs(int(tag))
fr=feats(I['L'][:N],I['SPL'][:N],I['DL'][:N],I['P'][:N],I['SPP'][:N])
rows=[]
for fs in [0.0,0.2,0.4,0.55,0.7,0.85,1.0,1.2,1.5]:
    for fdr in [0.0,0.3,0.6]:
        if fs==0 and fdr>0: continue
        fd=round(fdr*fs,3); best=None
        for k0,a0 in [(1.2,0.9),(2.5,0.96)]:
            r=minimize(lambda x: J(fr,sim(I,fs,fd,np.exp(x[0]),1/(1+np.exp(-x[1])),N)),[np.log(k0),np.log(a0/(1-a0))],
                       method='Nelder-Mead',options=dict(maxiter=25,xatol=1e-2,fatol=1e-3))
            if best is None or r.fun<best[0]: best=(float(r.fun),float(np.exp(r.x[0])),float(1/(1+np.exp(-r.x[1]))))
        rows.append(dict(data=tag,fs=fs,fd=fd,J=best[0],kappa=best[1],alpha=best[2])); print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(f"../results/opv_inference_{tag.replace(':','_')}.csv",index=False)
