"""2^6 factorial of level-loop Kp, Ki, Kf and the stick-slip of the three valves.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet, data/raw_old/hai-21.03_train1.csv.gz,
    data/raw_old/hai-22.04_train1-2.csv, results/twin_params.json, results/pressure_params.json,
    results/stiction_params.json, results/outflow_params.json, results/pi_oe.json,
    results/three_loop_calibration_lag3.json, results/releases_comparison.csv
Outputs: results/release_factorial6.csv, results/setpoint_excitation.csv
Paper: Fig. 5; Section 5.4.
"""
import numpy as np, pandas as pd, itertools
from prospective import inputs_old, ctrl_of, stiction_of, theta_with, offsets_of
from twin_three_loop import x03, noise3, sim3, inputs3
SEEDS=range(5); FAC=['Kp','Ki','Kf','LCV01','PCV01','FCV03']
def excitation(SP,dt_h):
    d=np.abs(np.diff(SP)); steps=np.sum(d>1e-6*max(1,np.abs(SP).max()))
    return dict(sp_std=float(np.std(SP)),sp_range=float(np.ptp(SP)),changes_per_h=float(steps/dt_h),total_variation_per_h=float(d.sum()/dt_h))
if __name__=='__main__':
    out=[]
    for tag in ['21.03','22.04']:
        I=inputs_old(tag); off=offsets_of(I); cR,lagR=ctrl_of(tag); cN,_=ctrl_of('23.05'); sR=stiction_of(tag); sN=stiction_of('23.05')
        for combo in itertools.product([0,1],repeat=6):
            f=dict(zip(FAC,combo)); c=cN.copy()
            for j,k in enumerate(['Kp','Ki','Kf']): c[j]=cR[j] if f[k] else cN[j]
            c[3:7]=cR[3:7]
            st=[sR[i] if f[v] else sN[i] for i,v in enumerate(['LCV01','PCV01','FCV03'])]
            th=theta_with(I,st,off)
            iae=[np.abs(sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,c,np.zeros(4),noise3(I),lagR,sd)[0][1800:]-I['SPL'][1800:]).mean() for sd in SEEDS]
            out.append(dict(release=tag,**f,iae=float(np.mean(iae)),iae_sd=float(np.std(iae))))
        print(tag,'done',flush=True)
    F=pd.DataFrame(out); F.to_csv('../results/release_factorial6.csv',index=False)
    for tag in ['21.03','22.04']:
        f=F[F.release==tag]; base=f[(f[FAC]==0).all(1)].iae.item(); full=f[(f[FAC]==1).all(1)].iae.item()
        print(f'\n{tag}: no change {base:.2f}, all changed {full:.2f}')
        for k in FAC:
            only=f[(f[k]==1)&(f[[x for x in FAC if x!=k]]==0).all(1)].iae.item()
            allbut=f[(f[k]==0)&(f[[x for x in FAC if x!=k]]==1).all(1)].iae.item()
            print(f'  {k:6s} only {only:.2f} ({100*(only/base-1):+.0f}%)  all-but {allbut:.2f}  main effect {f[f[k]==1].iae.mean()-f[f[k]==0].iae.mean():+.2f}')
        v=f[(f.Kp==0)&(f.Ki==0)&(f.Kf==0)&(f.PCV01==0)]; print('  valves only, LCV01 x FCV03:'); print(v[['LCV01','FCV03','iae']].round(2).to_string(index=False))
    rows=[]
    for tag in ['21.03','22.04']:
        I=inputs_old(tag); h=len(I['SPL'])/3600
        for loop,k in [('level','SPL'),('pressure','SPP'),('outflow','SP3')]: rows.append(dict(release=tag,loop=loop,hours=h,**excitation(I[k],h)))
    for i in [1,2]:
        I=inputs3(i); h=len(I['SPL'])/3600
        for loop,k in [('level','SPL'),('pressure','SPP'),('outflow','SP3')]: rows.append(dict(release=f'23.05 file {i}',loop=loop,hours=h,**excitation(I[k],h)))
    X=pd.DataFrame(rows); X.to_csv('../results/setpoint_excitation.csv',index=False); print(X.round(3).to_string())
