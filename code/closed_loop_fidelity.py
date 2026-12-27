"""Closed-loop fidelity of the calibrated three-loop twin on test files 3-4 and root-cause counterfactuals.

Inputs: results/three_loop_calibration_lag3.json
Outputs: results/three_loop_fidelity_stats.csv, results/three_loop_fidelity_independent.csv
Paper: Table 5; Supplementary Fig. S1; Fig. 3a.
"""
from common import movements
import numpy as np, pandas as pd, json
from scipy.signal import welch
from scipy.stats import ks_2samp, wasserstein_distance
from twin_three_loop import inputs3
from calibration_objective import run3, sigrun, sig3
C3=json.load(open('../results/three_loop_calibration_lag3.json')); K,A=C3['kappa'],C3['alpha']
from twin_three_loop import params3
AL0=params3()[0]['inflow'][0]
def indep(e_tw, e_pl, DL_tw, DL_pl, ZL_tw, ZL_pl):
    """metrics NOT used in calibration"""
    f,p1=welch(e_pl-e_pl.mean(),nperseg=4096); f,p2=welch(e_tw-e_tw.mean(),nperseg=4096)
    band=(f>1/2000)&(f<1/30); lsd=np.sqrt(np.mean((10*np.log10(p2[band]/p1[band]))**2))   # log-spectral distance (dB)
    def xc(D,e):
        D=D-D.mean(); e=e-e.mean(); c=[np.corrcoef(D[:-200],np.roll(e,-l)[:-200])[0,1] for l in range(-150,151,5)]; i=int(np.argmax(np.abs(c))); return c[i], (i*5-150)
    cp,lp=xc(DL_pl,e_pl); ct,lt=xc(DL_tw,e_tw)
    s_pl=np.abs(movements(np.ascontiguousarray(ZL_pl,dtype=float),0.15)[1]); s_tw=np.abs(movements(np.ascontiguousarray(ZL_tw,dtype=float),0.15)[1])   # whole movements
    return dict(psd_lsd_dB=lsd, xcorr_OP_PV_twin=ct, xcorr_lag_twin=lt, xcorr_OP_PV_plant=cp, xcorr_lag_plant=lp,
                slip_KS=ks_2samp(s_pl,s_tw).statistic, slip_W1=wasserstein_distance(s_pl,s_tw), slip_med_twin=np.median(s_tw), slip_med_plant=np.median(s_pl))
rows=[]; ind=[]
for fi in [2,3,4]:
    I=inputs3(fi); e_pl=I['L']-I['SPL']
    rows.append(dict(file=fi,source='plant',**sig3(I['L'],I['SPL'],I['P'],I['SPP'],I['ZL'],I['ZP'],I['Z3'],I['DL'],I['F3Z'],I['SP3'])))
    variants=[('all sticky',K,A,(1,1,1)),('LCV01 repaired',K,A,(0,1,1)),('PCV01 repaired',K,A,(1,0,1)),('FCV03 repaired',K,A,(1,1,0)),('all repaired',K,A,(0,0,0)),
              ('uncalibrated (kappa=1), all sticky',1.0,AL0,(1,1,1))]
    for nm,k,a,v in variants:
        for seed in range(3):
            out=run3(I,k,a,3,tuple(bool(x) for x in v),seed); s=sigrun(I,out); rows.append(dict(file=fi,source=nm,seed=seed,**s))
            if nm in ('all sticky','uncalibrated (kappa=1), all sticky','all repaired') :
                L,P,F,G,ZL,ZP,Z3,DL,DP,D3=out; ind.append(dict(file=fi,source=nm,seed=seed,**indep(L-I['SPL'],e_pl,DL,I['DL'],ZL,I['ZL'])))
            if fi==3 and seed==0 and nm in ('all sticky','all repaired'):
                L,P,F,G,ZL,ZP,Z3,DL,DP,D3=out; np.savez(f"../results/three_loop_trace_{nm.replace(' ','_')}_f3.npz",L=L,P=P,ZL=ZL,ZP=ZP,DL=DL,G=G)
    print('file',fi,flush=True)
R=pd.DataFrame(rows); R.to_csv('../results/three_loop_fidelity_stats.csv',index=False)
Q=pd.DataFrame(ind); Q.to_csv('../results/three_loop_fidelity_independent.csv',index=False)
pd.set_option('display.width',250)
print(R.groupby('source').mean(numeric_only=True).drop(columns=['file','seed']).round(3).to_string())
print(Q.groupby('source').mean(numeric_only=True).drop(columns=['file','seed']).round(3).to_string())
