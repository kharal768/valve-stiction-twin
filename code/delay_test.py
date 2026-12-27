"""Checks whether controller lag, level-dependent outflow or a transport delay remove the calibration factor.

Inputs: results/three_loop_calibration_lag3.json
Outputs: printed summary (no files).
Paper: Section 5.2.
"""
import numpy as np, json
from twin_three_loop import inputs3, params3
from calibration_objective import run3, sigrun, sig3, KEYS
I1=inputs3(1); N=100000
tgt=sig3(I1['L'][:N],I1['SPL'][:N],I1['P'][:N],I1['SPP'][:N],I1['ZL'][:N],I1['ZP'][:N],I1['Z3'][:N],I1['DL'][:N])
def obj(k,a,dF):
    s=sigrun(I1,run3(I1,k,a,3,nmax=N,dF=dF),N); return sum(abs(np.log((s[x]+1e-6)/(tgt[x]+1e-6))) for x in KEYS if np.isfinite(s[x])), s
M=params3()[0]; al0=M['inflow'][0]
res=[]
for dF in [0,10,20,30,45,60]:
    for a in [al0,0.95,0.97,0.98]:
        v,s=obj(1.0,a,dF); res.append((v,dF,a,s['eL_std'],s['periodL'])); 
res.sort(); print('kappa=1 best:',[(round(v,3),d,round(a,3),round(e,2),p) for v,d,a,e,p in res[:5]])
c=json.load(open('../results/three_loop_calibration_lag3.json')); v,s=obj(c['kappa'],c['alpha'],0); print('calibrated kappa',round(c['kappa'],2),'obj',round(v,3), 'target eL_std',round(tgt['eL_std'],2),'period',tgt['periodL'])
