"""Root-cause counterfactuals across twins, slip thresholds, kappa ensemble, reversal weight, one-step identification and set-point tag mapping.

Inputs: results/calibration.json, results/compensator_designs.json
Outputs: results/rootcause_crossmodel.csv, results/sensitivity_threshold_weight.csv,
    results/compensator_kappa_ensemble.csv, results/compensator_cvar_weight.csv,
    results/onestep_identification.csv, results/tag_mapping_correlations.csv
Paper: Fig. 3a; Section 5.3; Supplementary Table S2.
"""
import sys, numpy as np, pandas as pd, json
part=sys.argv[1]
if part=='rootcause':
    # counterfactuals on the kappa=1 three-loop twin and on the two-loop twin
    from twin_three_loop import inputs3, params3
    from calibration_objective import run3, sigrun
    import calibrate_two_loop as C2
    from twin_two_loop import inputs
    from two_loop_fidelity import sig
    AL0=params3()[0]['inflow'][0]; c2=json.load(open('../results/calibration.json')); rows=[]
    for fi in [2,3,4]:
        I=inputs3(fi)
        for nm,v in [('all sticky',(1,1,1)),('LCV01 repaired',(0,1,1)),('PCV01 repaired',(1,0,1)),('FCV03 repaired',(1,1,0)),('all repaired',(0,0,0))]:
            for sd in range(3):
                s=sigrun(I,run3(I,1.0,AL0,3,tuple(bool(x) for x in v),sd)); rows.append(dict(twin='3-loop kappa=1',variant=nm,file=fi,iaeL=s['iaeL']))
        J={k:v.copy() for k,v in I.items()}
        for k in ['SPL','SPP','SP3']: J[k]=np.full(len(I[k]),np.median(I[k]))
        for nm,v in [('frozen SP, all sticky',(1,1,1)),('frozen SP, LCV01 repaired',(0,1,1))]:
            s=sigrun(J,run3(J,1.0,AL0,3,tuple(bool(x) for x in v),0)); rows.append(dict(twin='3-loop kappa=1',variant=nm,file=fi,iaeL=s['iaeL'],acpk=s['acpkL']))
        I2=inputs(fi)
        for nm,sl,sp in [('all sticky',1,1),('LCV01 repaired',0,1),('PCV01 repaired',1,0),('all repaired',0,0)]:
            for sd in range(3):
                (L,P,F,ZL,ZP,DL,DP),_=C2.run(I2,c2['kappa'],c2['alpha'],None,sd,bool(sl),bool(sp)); rows.append(dict(twin='2-loop calibrated',variant=nm,file=fi,iaeL=np.abs(L-I2['SPL']).mean()))
    R=pd.DataFrame(rows); R.to_csv('../results/rootcause_crossmodel.csv',index=False); print(R.groupby(['twin','variant'],sort=False).mean(numeric_only=True).round(3))
if part=='threshold':
    # slip threshold and SMM weight sensitivity for LCV01 and PCV01 (identify on file 1, evaluate files 2-4)
    import stiction_identification as SM
    from common import load_all, he_stiction, count_reversals
    dfs=load_all(); rows=[]
    for v in ['LCV01','PCV01','FCV03']:
        d1=dfs[0][f'P1_{v}D'].values.astype(float); z1=dfs[0][f'P1_{v}Z'].values.astype(float)
        for thr in [0.10,0.15,0.20,0.30]:
            for wgt in [0.0,1.0,2.0,4.0]:
                if thr!=0.15 and wgt!=2.0: continue
                SM.MOVE=thr
                H=len(d1)/3600; fr=SM.feats(z1,H); off=np.median(z1-d1); best=None
                for dl in range(0,9):
                    xl=np.roll(d1,dl)+off; rl=np.sqrt(np.mean((z1[20:]-xl[20:])**2))
                    for fs in np.arange(0.1,1.61,0.05):
                        for fd in np.arange(0,fs+1e-9,0.05):
                            x=he_stiction(d1,fs,fd,dl,0.0,z1[0]-off)+off; fsim=SM.feats(x,H); r=np.sqrt(np.mean((z1[20:]-x[20:])**2))
                            J=np.sum(np.abs(np.log((fsim+1e-6)/(fr+1e-6))))+wgt*r/rl
                            if best is None or J<best[0]: best=(J,fs,fd,dl)
                _,fs,fd,dl=best; ev=[]
                for df in dfs[1:]:
                    d=df[f'P1_{v}D'].values.astype(float); z=df[f'P1_{v}Z'].values.astype(float); Hh=len(d)/3600
                    x=he_stiction(d,fs,fd,dl,0.0,z[0]-off)+off; ev.append((SM.feats(z,Hh),SM.feats(x,Hh)))
                re=np.mean([e[0] for e in ev],axis=0); se=np.mean([e[1] for e in ev],axis=0)
                rows.append(dict(valve=v,threshold=thr,weight=wgt,fs=round(fs,2),fd=round(fd,2),delay=dl,rate_err_pct=100*(se[0]/re[0]-1),size_err_pct=100*(se[1]/re[1]-1),plant_rate=re[0],plant_size=re[1]))
                print(rows[-1],flush=True)
    SM.MOVE=0.15
    pd.DataFrame(rows).to_csv('../results/sensitivity_threshold_weight.csv',index=False)
if part=='kappa_ens':
    # evaluate the fixed designs on a test ensemble that also samples kappa in [1.0, 2.4]
    import compensation_design as C3m
    from twin_three_loop import inputs3, theta3, params3
    D=json.load(open('../results/compensator_designs.json')); AL0=params3()[0]['inflow'][0]
    I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000])
    rng=np.random.default_rng(9); ens=[]
    for j in range(20):
        k=rng.uniform(1.0,2.4); a=AL0+(C3m.A-AL0)*(k-1.0)/(C3m.K-1.0)   # flow lag interpolated with kappa
        a=float(np.clip(a,0.5,0.99)); th=theta3(I3,k,a).copy()
        th[0]=rng.uniform(0.55,0.85); th[1]=rng.uniform(0.10,min(0.30,th[0])); th[3]=rng.uniform(0.55,0.80); th[4]=rng.uniform(0.05,min(0.25,th[3]))
        th[6]=rng.uniform(0.40,0.60); th[7]=rng.uniform(0.0,min(0.25,th[6])); ens.append((th,int(rng.integers(1e9))))
    rows=[]; base=None
    for st,p in D.items():
        d=C3m.evaluate(tew,ens,st,p)
        if st=='none': base=d
        rows.append(dict(strategy=st,iae=d.iae.mean(),revL=d.revL.mean(),n_iae_better=int((d.iae.values<base.iae.values).sum()),n_both=int(((d.iae.values<base.iae.values)&(d.revL.values<base.revL.values)).sum()),n=len(d)))
    R=pd.DataFrame(rows); R.to_csv('../results/compensator_kappa_ensemble.csv',index=False); print(R.round(3).to_string())
if part=='cvar_weight':
    # redesign retune and two-move+retune for reversal weights 0.25 and 1.0; evaluate on the test set
    import compensation_design as C3m
    from twin_three_loop import inputs3
    I2,I3,I4=inputs3(2),inputs3(3),inputs3(4)
    trw=C3m.windows(I2,[0,100000,200000]); tre=C3m.ensemble(I2,12,1); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000]); tee=C3m.ensemble(I3,25,2)
    b=C3m.evaluate(trw,tre,'none',[]); REF=dict(iae=C3m.cvar(b.iae),revL=C3m.cvar(b.revL)); bt=C3m.evaluate(tew,tee,'none',[])
    rows=[]
    for wgt in [0.25,1.0]:
        for st in ['retune','twomove_retune']:
            def opt(st=st,wgt=wgt):
                rng=np.random.default_rng(0); sp=C3m.SPACE[st]; best=None
                obj=lambda d: C3m.cvar(d.iae)/REF['iae']+wgt*C3m.cvar(d.revL)/REF['revL']
                for i in range(60):
                    p=[rng.uniform(a,b_) for a,b_ in sp]
                    if st=='twomove_retune': p[1]=float(round(p[1]))
                    J=obj(C3m.evaluate(trw,tre,st,p))
                    if best is None or J<best[0]: best=(J,p)
                return best[1]
            p=opt(); d=C3m.evaluate(tew,tee,st,p)
            rows.append(dict(weight=wgt,strategy=st,params=np.round(p,3).tolist(),iae=d.iae.mean(),iae_red_pct=100*(1-d.iae.mean()/bt.iae.mean()),revL=d.revL.mean(),rev_change_pct=100*(d.revL.mean()/bt.revL.mean()-1),
                             n_both=int(((d.iae.values<bt.iae.values)&(d.revL.values<bt.revL.values)).sum())))
            print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv('../results/compensator_cvar_weight.csv',index=False)
if part=='onestep':
    # one-step (regression) identification inserted into the three-loop structure
    from twin_three_loop import inputs3, theta3, ctrl3, x03, noise3, sim3, params3
    from calibration_objective import sigrun
    from twin_two_loop import pi_pressure
    M,Pp,S,O,C=params3(); rows=[]
    for fi in [2,3,4]:
        I=inputs3(fi)
        th=theta3(I,1.0,None).copy(); al,b0,b1,b2=M['inflow_unconstrained']; th[9:13]=[al,b0,b1,b2]; th[13:16]=M['level_regression']
        c=ctrl3(3).copy(); kpL,kiL,kfL=M['pi_regression']; kpP,kiP=pi_pressure(1); c[0],c[1],c[2],c[3],c[4]=kpL,kiL,kfL,kpP,kiP
        out=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,c,np.zeros(4),noise3(I),1,0)
        s=sigrun(I,out); rows.append(dict(file=fi,eL_std=s['eL_std'],iaeL=s['iaeL'],plant_eL_std=(I['L']-I['SPL']).std()))
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv('../results/onestep_identification.csv',index=False)
if part=='tags':
    # tag-mapping evidence: correlation of every renamed set-point tag with every candidate PV
    from common import load_all
    df=pd.concat(load_all()); sp=[c for c in df.columns if c.startswith('x10')]
    pv=['P1_LIT01','P1_PIT01','P1_PIT02','P1_FT01Z','P1_FT02','P1_FT03','P1_FT03Z','P1_TIT01','P1_TIT02','P1_TIT03']
    M=pd.DataFrame({p:[np.corrcoef(df[s],df[p])[0,1] for s in sp] for p in pv},index=sp)
    M.round(3).to_csv('../results/tag_mapping_correlations.csv'); print(M.round(2).to_string())
