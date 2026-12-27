"""Out-of-sample prediction of releases 21.03 and 22.04 by the frozen 23.05 twin.

Inputs: results/three_loop_calibration_lag3.json, results/releases_comparison.csv
Outputs: results/prospective_validation.csv
Paper: Table 9; Section 5.4.
"""
import numpy as np, pandas as pd, json
from releases import load_old, pi_fit
from stiction_identification import fit as smm_fit
from twin_three_loop import theta3, x03, noise3, sim3
from calibration_objective import sig3
C3=json.load(open('../results/three_loop_calibration_lag3.json')); K,A=C3['kappa'],C3['alpha']
REL=pd.read_csv('../results/releases_comparison.csv',dtype={'release':str}).set_index('release')
def inputs_old(tag):
    df=load_old(tag); g=lambda c: df[c].values.astype(float)
    return dict(SPL=g('SPL'),SPP=g('SPP'),SP3=g('SP3'),L=g('P1_LIT01'),P=g('P1_PIT01'),F1=g('P1_FT01Z'),F3Z=g('P1_FT03Z'),F3=g('P1_FT03'),
                ZL=g('P1_LCV01Z'),DL=g('P1_LCV01D'),ZP=g('P1_PCV01Z'),DP=g('P1_PCV01D'),Z3=g('P1_FCV03Z'),D3=g('P1_FCV03D'))
def ctrl_of(tag):
    r=REL.loc[tag]; return np.array([r.L_kp,r.L_ki,r.L_kf,r.P_kp,r.P_ki,r.F_kp,r.F_ki,0.]), int(r.L_lag)
def stiction_of(tag):
    r=REL.loc[tag]; return [(r.LCV01_fs,r.LCV01_fd),(r.PCV01_fs,r.PCV01_fd),(r.FCV03_fs,r.FCV03_fd)]
def theta_with(I,stic,offsets):
    th=theta3(I,K,A).copy()
    for (fs,fd),(i0) in zip(stic,[0,3,6]): th[i0]=fs; th[i0+1]=fd
    th[2],th[5],th[8]=offsets
    return th
def offsets_of(I): return [float(np.median(I['ZL']-I['DL'])),float(np.median(I['ZP']-I['DP'])),float(np.median(I['Z3']-I['D3']))]
if __name__=='__main__':
    rows=[]
    for tag in ['21.03','22.04']:
        I=inputs_old(tag); n=len(I['L']); off=offsets_of(I)
        rows.append(dict(release=tag,source='plant (measured)',**sig3(I['L'],I['SPL'],I['P'],I['SPP'],I['ZL'],I['ZP'],I['Z3'],I['DL'],I['F3Z'],I['SP3'])))
        c_rel,lag_rel=ctrl_of(tag); c_new,lag_new=ctrl_of('23.05'); s_rel=stiction_of(tag); s_new=stiction_of('23.05')
        variants=[('twin: release tuning + release valves (prediction)',c_rel,lag_rel,s_rel),
                  ('twin: 23.05 tuning + 23.05 valves (no change assumed)',c_new,lag_new,s_new),
                  ('twin: release tuning + 23.05 valves',c_rel,lag_rel,s_new),
                  ('twin: 23.05 tuning + release valves',c_new,lag_new,s_rel)]
        for nm,c,lag,s in variants:
            for seed in range(3):
                th=theta_with(I,s,off)
                L,P,F,G,ZL,ZP,Z3,DL,DP,D3=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,c,np.zeros(4),noise3(I),lag,seed)
                sl=slice(1800,None)
                rows.append(dict(release=tag,source=nm,seed=seed,**sig3(L[sl],I['SPL'][sl],P[sl],I['SPP'][sl],ZL[sl],ZP[sl],Z3[sl],DL[sl],G[sl],I['SP3'][sl])))
        print(tag,'done',flush=True)
    R=pd.DataFrame(rows); R.to_csv('../results/prospective_validation.csv',index=False)
    pd.set_option('display.width',300)
    print(R.groupby(['release','source'],sort=False).mean(numeric_only=True)[['iaeL','eL_std','periodL','revL_h','slipsL_h','iaeP','revP_h','slips3_h','e3_std']].round(3).to_string())
