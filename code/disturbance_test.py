"""Twin fidelity, fixed designs, redesigns and stability under the empirical level disturbance.

Inputs: results/disturbance_model.json, results/pub_designs.json, results/pub_summary.csv
Outputs: results/disturbance_fidelity.csv, results/disturbance_test_runs.csv,
    results/disturbance_summary.csv, results/disturbance_designs.json,
    results/disturbance_redesign_summary.csv, results/cvar_stability.csv, results/retune_design_spread.csv
Paper: Sections 5.2-5.3; Supplementary Section S4.
"""
import numpy as np, pandas as pd, json, sys
from scipy.stats import kendalltau
import published_compensator_tests as PT
from compensation_design import inputs3, windows, ensemble, cvar, K, A
from twin_three_loop import theta3, ctrl3, x03, noise3
from calibration_objective import sig3
from disturbance import ar1
from published_compensators import sim3x
R='../results'; DM=json.load(open(f'{R}/disturbance_model.json'))
SPACE={'retune':[(0.3,4.0),(0.05,1.5)],'retune_ki':[(1.0,1.0),(0.05,1.5)],'deadband':[(0.,8.)],'knocker':[(0.05,2.0),(2,40),(1,5)],
       'twomove':[(0.,1.5),(5,120),(0.3,3.)],'twomove_retune':[(0.,1.5),(5,120),(0.3,3.),(0.3,4.0),(0.05,1.5)]}
INT={'knocker':[1,2],'twomove':[1],'twomove_retune':[1]}
if __name__=='__main__':
    part=sys.argv[1]
    I2,I3,I4=inputs3(2),inputs3(3),inputs3(4)
    trw=windows(I2,[0,100000,200000]); tre=ensemble(I2,12,1)
    tew=windows(I3,[0,60000])+windows(I4,[0,80000,160000]); tee=ensemble(I3,25,2)
    D=json.load(open(f'{R}/pub_designs.json'))
    if part=='fidelity':
        rows=[]
        for fi,I in [(2,I2),(3,I3),(4,I4)]:
            n=len(I['L']); th=theta3(I,K,A)
            for lab,on in [('twin, no disturbance',False),('twin, AR(1) disturbance',True)]:
                for sd in range(3):
                    d=ar1(n,DM['phi'],DM['s'],sd+777) if on else np.zeros(n)
                    L,P,F,G,ZL,ZP,Z3,DL,DP,D3,U,na,nc=sim3x(I['SPL'],I['SPP'],I['SP3'],x03(I),th,ctrl3(3),np.zeros(4),noise3(I),3,sd,0,np.zeros(4),PT.FH,d)
                    rows.append(dict(file=fi,model=lab,**sig3(L[1800:],I['SPL'][1800:n],P[1800:],I['SPP'][1800:n],ZL[1800:],ZP[1800:],Z3[1800:],DL[1800:],G[1800:],I['SP3'][1800:n])))
            rows.append(dict(file=fi,model='plant',**sig3(I['L'][1800:],I['SPL'][1800:],I['P'][1800:],I['SPP'][1800:],I['ZL'][1800:],I['ZP'][1800:],I['Z3'][1800:],I['DL'][1800:],I['F3Z'][1800:],I['SP3'][1800:])))
        F=pd.DataFrame(rows); F.to_csv(f'{R}/disturbance_fidelity.csv',index=False)
        print(F.groupby('model')[['iaeL','eL_std','periodL','acpkL','revL_h','slipsL_h','iaeP','e3_std']].mean().round(3).T.to_string())
    if part=='fixed':
        PT.DIST['on']=True
        T={st:PT.evaluate(tew,tee,st,p) for st,p in D.items()}
        pd.concat([d.assign(strategy=s) for s,d in T.items()]).to_csv(f'{R}/disturbance_test_runs.csv',index=False)
        S=PT.summ(T,T['none']); S.to_csv(f'{R}/disturbance_summary.csv',index=False); print(S[['strategy','iae','revL','n_both','d_iae_pct','d_rev_pct']].round(2).to_string())
        H=pd.read_csv(f'{R}/pub_summary.csv').set_index('strategy'); Sp=S.set_index('strategy'); idx=[i for i in Sp.index if i in H.index]
        print('Kendall tau IAE vs no-disturbance:',kendalltau(H.loc[idx,'iae'],Sp.loc[idx,'iae']))
    if part=='redesign':
        PT.DIST['on']=True
        b=PT.evaluate(trw,tre,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
        D2={'none':[]}
        for st,sp in SPACE.items():
            J,p=PT.optimize(trw,tre,st,sp,INT.get(st,[]),REF); D2[st]=[float(x) for x in p]; print(st,round(J,3),np.round(p,3),flush=True)
        json.dump(D2,open(f'{R}/disturbance_designs.json','w'),indent=1)
        T={st:PT.evaluate(tew,tee,st,p) for st,p in D2.items()}
        S=PT.summ(T,T['none']); S.to_csv(f'{R}/disturbance_redesign_summary.csv',index=False); print(S[['strategy','iae','revL','n_both','d_iae_pct','d_rev_pct']].round(2).to_string())
    if part=='stability':
        rows=[]
        obj=lambda d,REF: cvar(d.iae)/REF['iae']+0.5*cvar(d.revL)/REF['revL']
        for es in range(10):
            ens=ensemble(I2,12,100+es); b=PT.evaluate(trw,ens,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
            for st in ['retune','retune_ki','twomove_retune','knocker','twomove','df_retune']:
                rows.append(dict(ensemble_seed=100+es,strategy=st,J=obj(PT.evaluate(trw,ens,st,D[st]),REF)))
        J=pd.DataFrame(rows); J.to_csv(f'{R}/cvar_stability.csv',index=False)
        print(J.groupby('strategy').J.agg(['mean','std','min','max']).round(3))
        # ranking stability across ensembles
        rk=J.pivot(index='ensemble_seed',columns='strategy',values='J').rank(axis=1); print('rank mean/min/max'); print(rk.agg(['mean','min','max']).round(1))
        rr=[]
        for os_ in range(3):
            for es in [1,201,202]:
                ens=ensemble(I2,12,es); b=PT.evaluate(trw,ens,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
                Jv,p=PT.optimize(trw,ens,'retune',SPACE['retune'],[],REF,seed=os_); rr.append(dict(opt_seed=os_,ens_seed=es,J=Jv,kp=p[0],ki=p[1]))
                print(rr[-1],flush=True)
        pd.DataFrame(rr).to_csv(f'{R}/retune_design_spread.csv',index=False); print(pd.DataFrame(rr).round(3))
