"""2^4 factorial of level-loop gains and valves between release and 23.05 settings, per 6-h window.

Inputs: none read directly.
    read by imported functions: data/raw_old/hai-21.03_train1.csv.gz, data/raw_old/hai-22.04_train1-2.csv,
    results/twin_params.json, results/pressure_params.json, results/stiction_params.json,
    results/outflow_params.json, results/pi_oe.json, results/three_loop_calibration_lag3.json,
    results/releases_comparison.csv, data/raw/train*.parquet
Outputs: results/factorial_natural_experiment.csv, results/factorial_windows.csv
Paper: Section 5.4; benchmark task T3a.
"""
import numpy as np, pandas as pd, itertools, json
from prospective import inputs_old, ctrl_of, stiction_of, theta_with, offsets_of
from twin_three_loop import x03, noise3, sim3
SEEDS=range(5); W=21600
out=[]; win=[]
for tag in ['21.03','22.04']:
    I=inputs_old(tag); off=offsets_of(I); cR,lagR=ctrl_of(tag); cN,lagN=ctrl_of('23.05'); sR=stiction_of(tag); sN=stiction_of('23.05')
    n=len(I['L']); starts=list(range(1800,n-W+1,W))
    ep=I['L']-I['SPL']; plant_w=[np.abs(ep[s:s+W]).mean() for s in starts]
    for kp,ki,kf,vv in itertools.product([0,1],[0,1],[0,1],[0,1]):   # 1 = release value, 0 = 23.05 value
        c=cN.copy(); c[0]=cR[0] if kp else cN[0]; c[1]=cR[1] if ki else cN[1]; c[2]=cR[2] if kf else cN[2]
        c[3:7]=cR[3:7]  # pressure and outflow loops at release tuning (they are part of the operating condition)
        lag=lagR; st=sR if vv else sN; th=theta_with(I,st,off)
        iae=[]; wv=np.zeros(len(starts))
        for sd in SEEDS:
            L=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,c,np.zeros(4),noise3(I),lag,sd)[0]
            e=L-I['SPL']; iae.append(np.abs(e[1800:]).mean()); wv+=np.array([np.abs(e[s:s+W]).mean() for s in starts])/len(SEEDS)
        out.append(dict(release=tag,Kp=kp,Ki=ki,Kf=kf,valves=vv,iae=np.mean(iae),iae_sd=np.std(iae)))
        for j,s in enumerate(starts): win.append(dict(release=tag,Kp=kp,Ki=ki,Kf=kf,valves=vv,win=j,twin=wv[j],plant=plant_w[j]))
    print(tag,'done',flush=True)
F=pd.DataFrame(out); F.to_csv('../results/factorial_natural_experiment.csv',index=False)
Wd=pd.DataFrame(win); Wd.to_csv('../results/factorial_windows.csv',index=False)
pd.set_option('display.width',200)
for tag in ['21.03','22.04']:
    f=F[F.release==tag]; print(tag); print(f.round(3).to_string(index=False))
    for fac in ['Kp','Ki','Kf','valves']:
        print('  main effect of switching',fac,'to release value: %.3f mm'%(f[f[fac]==1].iae.mean()-f[f[fac]==0].iae.mean()))
    # single-factor effects from the no-change corner (all 23.05) and towards full prediction
    base=f[(f.Kp==0)&(f.Ki==0)&(f.Kf==0)&(f.valves==0)].iae.item(); full=f[(f.Kp==1)&(f.Ki==1)&(f.Kf==1)&(f.valves==1)].iae.item()
    for fac in ['Kp','Ki','Kf','valves']:
        q={k:0 for k in ['Kp','Ki','Kf','valves']}; q[fac]=1
        v=f[(f.Kp==q['Kp'])&(f.Ki==q['Ki'])&(f.Kf==q['Kf'])&(f.valves==q['valves'])].iae.item(); print('  only',fac,'changed: %.3f (no change %.3f, full %.3f)'%(v,base,full))
# block bootstrap over 6-h windows: explained fraction and prediction error
rng=np.random.default_rng(0)
for tag in ['21.03','22.04']:
    w=Wd[Wd.release==tag]; P=w[(w.Kp==1)&(w.Ki==1)&(w.Kf==1)&(w.valves==1)].sort_values('win'); N=w[(w.Kp==0)&(w.Ki==0)&(w.Kf==0)&(w.valves==0)].sort_values('win')
    pl=P.plant.values; pr=P.twin.values; nc=N.twin.values; nw=len(pl); fr=[]; er=[]
    for b in range(5000):
        i=rng.integers(0,nw,nw); fr.append((nc[i].mean()-pr[i].mean())/(nc[i].mean()-pl[i].mean())); er.append(pr[i].mean()/pl[i].mean()-1)
    print(tag,'windows',nw,'plant',pl.mean().round(2),'pred',pr.mean().round(2),'nochange',nc.mean().round(2),
          'explained fraction %.2f [%.2f, %.2f]'%((nc.mean()-pr.mean())/(nc.mean()-pl.mean()),*np.percentile(fr,[2.5,97.5])),
          'pred error %+.0f%% [%+.0f, %+.0f]'%(100*(pr.mean()/pl.mean()-1),*(100*np.percentile(er,[2.5,97.5]))))
