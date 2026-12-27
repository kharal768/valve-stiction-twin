"""Tests of the published two-move compensator on the calibrated twin and with the physics-based valve.

Inputs: results/disturbance_model.json, results/physvalve_params.json, results/compensator_designs.json
Outputs: results/pub_designs.json, results/pub_test_runs.csv, results/pub_summary.csv,
    results/physvalve_closedloop.csv, results/physvalve_test_runs.csv, results/physvalve_summary.csv,
    results/physvalve_rootcause.csv
Paper: Table 6; Supplementary Table S17.
"""
import numpy as np, pandas as pd, json, sys
from scipy.stats import kendalltau
from common import count_reversals
from compensation_design import inputs3, theta3, ctrl3, x03, noise3, windows, ensemble, strat, cvar, K, A, W
from published_compensators import sim3x
from calibration_objective import sig3
from disturbance import ar1
DM=json.load(open('../results/disturbance_model.json'))
R='../results'; PV=json.load(open(f'{R}/physvalve_params.json')); PV0=np.array([PV['fs'],PV['fc'],PV['zeta'],PV['taup']])
from common import bands as _b; FH=np.array([_b()['LCV01']['fs'],_b()['LCV01']['fd']])                       # identified He parameters used by the compensators (Table 3)
def pv_ens(n,seed):
    rng=np.random.default_rng(seed); out=[]
    for j in range(n):
        fs=PV0[0]*rng.uniform(0.8,1.2); fc=min(PV0[1]*rng.uniform(0.7,1.3),0.95*fs); out.append(np.array([fs,fc,PV0[2],PV0[3]]))
    return out
DIST={'on':False}
def run(w,th,c,cm,sd,vtype=0,pv=None):
    pv=np.zeros(4) if pv is None else pv
    n=len(w['SPL']); d=ar1(n,DM['phi'],DM['s'],sd+777) if DIST['on'] else np.zeros(n)
    return sim3x(w['SPL'],w['SPP'],w['SP3'],x03(w),th,c,cm,noise3(w),3,sd,vtype,pv,FH,d)
def spec(st,p):
    """returns (ctrl, cmp) for every strategy name"""
    base=ctrl3(3)
    if st in ('bdcs','bdcs_tuned'): return base,np.array([4.,*p])
    if st=='sr_oracle': return base,np.array([5.,*p])
    return strat(st,p,base)
def evaluate(wins,ens,st,p,vtype=0,pvs=None,valves_ok=False):
    c,cm=spec(st,p); rows=[]
    for wi,w in enumerate(wins):
        for mi,(th,sd) in enumerate(ens):
            th=th.copy()
            if valves_ok: th[0]=th[1]=0.0
            pv=None if pvs is None else (pvs[mi]*np.array([0,0,1,1]) if valves_ok else pvs[mi])
            L,P,F,G,ZL,ZP,Z3,DL,DP,D3,U,na,nc=run(w,th,c,cm,sd,vtype,pv)
            sl=slice(1800,None); H=(W-1800)/3600; e=L[sl]-w['SPL'][sl]
            rows.append(dict(win=wi,member=mi,iae=np.abs(e).mean(),revL=count_reversals(ZL[sl],0.15)/H,travelL=np.abs(np.diff(ZL[sl])).sum()/H,
                             act_per_h=na/(W/3600),frac_comp=nc/W,iaeP=np.abs(P[sl]-w['SPP'][sl]).mean(),iae3=np.abs(G[sl]-w['SP3'][sl]).mean()))
    return pd.DataFrame(rows)
def optimize(wins,ens,st,space,ints,REF,seed=0,n_rand=100,n_ref=40):
    rng=np.random.default_rng(seed); best=None
    obj=lambda d: cvar(d.iae)/REF['iae']+0.5*cvar(d.revL)/REF['revL']
    def rnd(p):
        for j in ints: p[j]=float(round(p[j]))
        return p
    for i in range(n_rand):
        p=rnd([rng.uniform(a,b) for a,b in space]); J=obj(evaluate(wins,ens,st,p))
        if best is None or J<best[0]: best=(J,p)
    for it in range(n_ref):
        p=list(best[1]); j=rng.integers(len(p)); a,b=space[j]; p[j]=float(np.clip(p[j]+rng.normal(0,0.15*(b-a)),a,b)); p=rnd(p)
        J=obj(evaluate(wins,ens,st,p))
        if J<best[0]: best=(J,p)
    return best
def summ(T,base):
    rows=[]
    for st,t in T.items():
        r=dict(strategy=st,iae=t.iae.mean(),iae_lo=t.groupby('win').iae.mean().min(),iae_hi=t.groupby('win').iae.mean().max(),
               revL=t.revL.mean(),travelL=t.travelL.mean(),act_per_h=t.act_per_h.mean(),frac_comp=t.frac_comp.mean(),iaeP=t.iaeP.mean(),iae3=t.iae3.mean())
        r['n_both']=int(np.sum((t.iae.values<base.iae.values)&(t.revL.values<base.revL.values)))
        r['n_iae']=int(np.sum(t.iae.values<base.iae.values)); r['n']=len(t)
        r['d_iae_pct']=100*(t.iae.mean()/base.iae.mean()-1); r['d_rev_pct']=100*(t.revL.mean()/base.revL.mean()-1)
        rows.append(r)
    return pd.DataFrame(rows)
if __name__=='__main__':
    part=sys.argv[1]
    I2,I3,I4=inputs3(2),inputs3(3),inputs3(4)
    trw=windows(I2,[0,100000,200000]); tre=ensemble(I2,12,1)
    tew=windows(I3,[0,60000])+windows(I4,[0,80000,160000]); tee=ensemble(I3,25,2)
    D=json.load(open(f'{R}/compensator_designs.json'))
    PUB=[3.,5.,0.5]
    if part=='A':
        b=evaluate(trw,tre,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
        J,p=optimize(trw,tre,'bdcs_tuned',[(2.0,6.0),(1,10),(0.25,4.0)],[1],REF); print('bdcs tuned (a>2 as required by the method)',J,p,flush=True)
        D2={**D,'bdcs':PUB,'bdcs_tuned':[float(x) for x in p],'sr_oracle':PUB}
        json.dump(D2,open(f'{R}/pub_designs.json','w'),indent=1)
        T={st:evaluate(tew,tee,st,pp) for st,pp in D2.items()}
        pd.concat([d.assign(strategy=s) for s,d in T.items()]).to_csv(f'{R}/pub_test_runs.csv',index=False)
        S=summ(T,T['none']); S.to_csv(f'{R}/pub_summary.csv',index=False); pd.set_option('display.width',250); print(S.round(3).to_string())
        # held compensation episodes: why the two-move cannot hold an integrating level
        w=tew[0]; th,sd=tee[0]; c,cm=spec('bdcs',PUB)
        out=run(w,th,c,cm,sd); print('activations',out[11],'samples in comp',out[12],'mean hold s',out[12]/max(out[11],1))
    if part=='B':
        D2=json.load(open(f'{R}/pub_designs.json')); pvs=pv_ens(len(tee),5)
        # (i) closed-loop fidelity with the physical valve, unseen files 2-4, calibrated kappa (not re-calibrated)
        rows=[]
        for fi,I in [(2,I2),(3,I3),(4,I4)]:
            n=len(I['L']); th=theta3(I,K,A)
            for vt,lab in [(0,'He'),(1,'physical')]:
                for sd in range(3):
                    L,P,F,G,ZL,ZP,Z3,DL,DP,D3,U,na,nc=sim3x(I['SPL'],I['SPP'],I['SP3'],x03(I),th,ctrl3(3),np.zeros(4),noise3(I),3,sd,vt,PV0,FH,np.zeros(len(I['SPL'])))
                    s=sig3(L[1800:],I['SPL'][1800:n],P[1800:],I['SPP'][1800:n],ZL[1800:],ZP[1800:],Z3[1800:],DL[1800:],G[1800:],I['SP3'][1800:n])
                    rows.append(dict(file=fi,model=lab,seed=sd,**s))
            s=sig3(I['L'][1800:],I['SPL'][1800:],I['P'][1800:],I['SPP'][1800:],I['ZL'][1800:],I['ZP'][1800:],I['Z3'][1800:],I['DL'][1800:],I['F3Z'][1800:],I['SP3'][1800:])
            rows.append(dict(file=fi,model='plant',seed=-1,**s))
        F=pd.DataFrame(rows); F.to_csv(f'{R}/physvalve_closedloop.csv',index=False)
        print(F.groupby('model').mean(numeric_only=True).round(3).T.to_string(),flush=True)
        # (ii) designs fixed (He twin) re-tested with the physical LCV01
        T={st:evaluate(tew,tee,st,pp,vtype=1,pvs=pvs) for st,pp in D2.items()}
        pd.concat([d.assign(strategy=s) for s,d in T.items()]).to_csv(f'{R}/physvalve_test_runs.csv',index=False)
        S=summ(T,T['none']); S.to_csv(f'{R}/physvalve_summary.csv',index=False); pd.set_option('display.width',250); print(S.round(3).to_string())
        He=pd.read_csv(f'{R}/pub_summary.csv').set_index('strategy'); Sp=S.set_index('strategy')
        for col in ['iae','revL']:
            tau=kendalltau(He.loc[Sp.index,col],Sp[col]); print('Kendall tau',col,round(tau.statistic,3),round(tau.pvalue,4))
        # (iii) root cause with the physical valve: repair LCV01 / all valves
        rc=[]
        for lab,kw in [('installed',{}),('LCV01 repaired',dict(lcv=True)),('all repaired',dict(all=True))]:
            for wi,w in enumerate(tew):
                for mi,(th,sd) in enumerate(tee[:10]):
                    th=th.copy(); pv=pvs[mi].copy()
                    if kw: pv[0]=pv[1]=0.0
                    if kw.get('all'): th[3]=th[4]=th[6]=th[7]=0.0
                    L=run(w,th,ctrl3(3),np.zeros(4),sd,1,pv)[0]; e=L[1800:]-w['SPL'][1800:]
                    rc.append(dict(case=lab,win=wi,member=mi,iae=np.abs(e).mean()))
        RC=pd.DataFrame(rc); RC.to_csv(f'{R}/physvalve_rootcause.csv',index=False); m=RC.groupby('case').iae.mean(); print(m, 100*(m/m['installed']-1))
