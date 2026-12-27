"""Closed-loop fidelity of the two-loop twin.

Inputs: results/pi_oe.json
Outputs: results/two_loop_fidelity_uncalibrated.csv
Paper: Section 4.2; Table 7.
"""
from common import slips_per_hour
import numpy as np, pandas as pd, json
from scipy.signal import find_peaks, welch
from common import count_reversals
from twin_two_loop import *
def sig(L,SP,P,SPP,ZL,ZP,DL):
    H=len(L)/3600; e=L-SP; ep=P-SPP
    x=(e-e.mean())[:40000]; ac=np.correlate(x,x,'full')[len(x)-1:]; ac/=ac[0]; pk,_=find_peaks(ac[60:2000],height=0.05)
    return dict(eL_std=e.std(), iaeL_h=np.abs(e).mean(), eP_std=ep.std(), iaeP_h=np.abs(ep).mean(),
                periodL=float(pk[0]+60) if len(pk) else np.nan, acpkL=float(ac[pk[0]+60]) if len(pk) else 0.,
                revL_h=count_reversals(ZL,0.15)/H, revP_h=count_reversals(ZP,0.15)/H,
                slipsL_h=slips_per_hour(ZL), slipsP_h=slips_per_hour(ZP), DL_std=DL.std())
if __name__=='__main__':
    M,Pp,S=params(); C=json.load(open('../results/pi_oe.json'))
    kpP,kiP=C['pressure']['kp'],C['pressure']['ki']; kpL,kiL,kfL=0.16837,0.00455,0.89103  # OE fit, lag 1 (controller_identification.py)
    print('pressure PI',kpP,kiP)
    rows=[]
    for fi in [1,2,3,4]:
        I=inputs(fi); nzL=np.std(np.diff(I['L'][:20000]))/np.sqrt(2); nzP=np.std(np.diff(I['P'][:20000]))/np.sqrt(2)
        rows.append(dict(file=fi,source='plant',**sig(I['L'],I['SPL'],I['P'],I['SPP'],I['ZL'],I['ZP'],I['DL'])))
        for nm,sl,sp in [('twin_both',1,1),('twin_noL',0,1),('twin_noP',1,0),('twin_none',0,0)]:
            th=theta(M,Pp,S,sl,sp); ctrl=np.array([kpL,kiL,kfL,kpP,kiP,0.,0.])
            out=sim2(I['SPL'],I['SPP'],I['F3'],I['F3D'],x0(I),th,ctrl,NOCOMP,NOCOMP,nzL,nzP,0)
            L,P,F,ZL,ZP,DL,DP=out
            rows.append(dict(file=fi,source=nm,**sig(L,I['SPL'],P,I['SPP'],ZL,ZP,DL)))
    R=pd.DataFrame(rows); print(R.groupby(['source']).mean(numeric_only=True).drop(columns='file').round(3).to_string())
    R.to_csv('../results/two_loop_fidelity_uncalibrated.csv',index=False)
