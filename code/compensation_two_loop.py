"""Compensator simulation and design utilities shared with the two-loop twin.

Inputs: results/pi_oe.json, results/calibration.json
Outputs: results/two_loop_compensator_designs.json, results/two_loop_compensator_test_runs.csv,
    results/two_loop_compensator_test_summary.csv
Paper: Section 4.4.
"""
import numpy as np, pandas as pd, json, itertools
from twin_two_loop import *
from common import count_reversals
from scipy.optimize import minimize
M,Pp,S=params(); C=json.load(open('../results/pi_oe.json')); CAL=json.load(open('../results/calibration.json'))
KP,KI,KF=M['pi']; KPP,KIP=C['pressure']['kp'],C['pressure']['ki']
W=21600   # 6-h evaluation windows
def base_theta(I):
    th=theta(M,Pp,S,True,True).copy(); al,b0,b1,b2=M['inflow']; kappa,alpha=CAL['kappa'],CAL['alpha']
    Zm=I['ZL'].mean(); Pm=I['P'].mean(); Fstat=(b0+(b1+b2*np.sqrt(Pm))*Zm)/(1-al); g=(b1+b2*np.sqrt(Pm))/(1-al)
    th[6:10]=[alpha,(Fstat-kappa*g*Zm)*(1-alpha),kappa*b1*(1-alpha)/(1-al),kappa*b2*(1-alpha)/(1-al)]
    return th
def ensemble(I, n, seed):
    rng=np.random.default_rng(seed); th0=base_theta(I); out=[]
    for j in range(n):
        th=th0.copy()
        th[0]=rng.uniform(0.55,0.85); th[1]=rng.uniform(0.10,min(0.30,th[0]))      # LCV01 fs, fd
        th[3]=rng.uniform(0.55,0.80); th[4]=rng.uniform(0.05,min(0.25,th[3]))      # PCV01 fs, fd
        k=rng.uniform(0.8,1.2); th[8]*=k; th[9]*=k                                  # valve-to-flow gain
        out.append((th,int(rng.integers(1e9))))
    return out
def windows(I, starts):
    return [{k:v[s:s+W] for k,v in I.items()} for s in starts]
def evaluate(wins, ens, strat, p):
    """strategy -> controller vector and compensators. returns per-run metrics"""
    ctrl=np.array([KP,KI,KF,KPP,KIP,0.,0.]); cL=NOCOMP.copy()
    if strat in ('retune','retune_ki','df_retune','retune_ki57','retune_k1','retune_ki_k1'): ctrl[0]*=p[0]; ctrl[1]*=p[1]
    elif strat=='deadband': ctrl[5]=p[0]
    elif strat=='knocker': cL=np.array([1.,p[0],p[1],p[2]])
    elif strat=='twomove': cL=np.array([3.,p[0],p[1],p[2]])
    elif strat in ('twomove_retune','twomove_retune_k1'): cL=np.array([3.,p[0],p[1],p[2]]); ctrl[0]*=p[3]; ctrl[1]*=p[4]
    res=[]
    for wi,w in enumerate(wins):
        nzL=np.std(np.diff(w['L'][:5000]))/np.sqrt(2); nzP=np.std(np.diff(w['P'][:5000]))/np.sqrt(2)
        xi=np.array([w['SPL'][0],w['F1'][0],w['SPP'][0],w['ZL'][0],w['DL'][0],w['ZP'][0],w['DP'][0]])
        for th,sd in ens:
            L,P,F,ZL,ZP,DL,DP=sim2(w['SPL'],w['SPP'],w['F3'],w['F3D'],xi,th,ctrl,cL,NOCOMP,nzL,nzP,sd)
            sl=slice(1800,None); H=(W-1800)/3600
            e=L[sl]-w['SPL'][sl]; ep=P[sl]-w['SPP'][sl]
            res.append(dict(win=wi,iae=np.abs(e).mean(),estd=e.std(),iaeP=np.abs(ep).mean(),
                            revL=count_reversals(ZL[sl],0.15)/H, travelL=np.abs(np.diff(ZL[sl])).sum()/H,
                            revP=count_reversals(ZP[sl],0.15)/H, maxe=np.abs(e).max()))
    return pd.DataFrame(res)
def cvar(x,q=0.9):
    x=np.sort(np.asarray(x)); return x[int(np.floor(q*len(x))):].mean()
REF=None
def objective(df):
    # robust objective: CVaR90 of IAE (normalised) + 0.5 * CVaR90 of valve reversals (normalised), refs from baseline
    return cvar(df.iae)/REF['iae'] + 0.5*cvar(df.revL)/REF['revL']
SPACE={'retune':[(0.3,4.0),(0.05,1.5)], 'deadband':[(0.,8.)], 'knocker':[(0.1,1.5),(2,20),(1,3)],
       'twomove':[(0.,1.5),(5,120),(0.3,3.)], 'twomove_retune':[(0.,1.5),(5,120),(0.3,3.),(0.3,4.0),(0.05,1.5)]}
def optimize(wins, ens, strat, seed=0, n_rand=100):
    rng=np.random.default_rng(seed); best=None; hist=[]
    sp=SPACE[strat]
    for i in range(n_rand):
        p=[rng.uniform(a,b) for a,b in sp]
        if strat=='knocker': p[1]=round(p[1]); p[2]=round(p[2]); 
        if strat.startswith('twomove'): p[1]=round(p[1])
        J=objective(evaluate(wins,ens,strat,p)); hist.append((J,p))
        if best is None or J<best[0]: best=(J,p)
    # local refinement (coordinate perturbation)
    for it in range(40):
        p=list(best[1]); j=rng.integers(len(p)); a,b=sp[j]
        p[j]=float(np.clip(p[j]+rng.normal(0,0.15*(b-a)),a,b))
        if (strat=='knocker' and j>0) or (strat.startswith('twomove') and j==1): p[j]=round(p[j])
        J=objective(evaluate(wins,ens,strat,p))
        if J<best[0]: best=(J,p)
    return best
if __name__=='__main__':
    I2=inputs(2); I3=inputs(3); I4=inputs(4)
    train_w=windows(I2,[0,100000,200000]); train_e=ensemble(I2,12,1)
    test_w=windows(I3,[0,60000])+windows(I4,[0,80000,160000]); test_e=ensemble(I3,25,2)
    b=evaluate(train_w,train_e,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
    designs={'none':[]}
    for st in ['retune','deadband','knocker','twomove','twomove_retune']:
        J,p=optimize(train_w,train_e,st); designs[st]=p; print(st,'train J',round(J,3),'params',np.round(p,3),flush=True)
    json.dump({k:[float(x) for x in v] for k,v in designs.items()},open('../results/two_loop_compensator_designs.json','w'),indent=1)
    rows=[]
    for st,p in designs.items():
        d=evaluate(test_w,test_e,st,p); d['strategy']=st; rows.append(d)
    T=pd.concat(rows); T.to_csv('../results/two_loop_compensator_test_runs.csv',index=False)
    summ=T.groupby('strategy').agg(iae_mean=('iae','mean'),iae_cvar=('iae',cvar),estd=('estd','mean'),revL=('revL','mean'),revL_cvar=('revL',cvar),travelL=('travelL','mean'),iaeP=('iaeP','mean'),revP=('revP','mean'),maxe=('maxe','mean'))
    base=T[T.strategy=='none'].reset_index(drop=True)
    for st in designs:
        t=T[T.strategy==st].reset_index(drop=True)
        summ.loc[st,'p_better_both']=np.mean((t.iae<base.iae)&(t.revL<base.revL))
        summ.loc[st,'p_iae_better']=np.mean(t.iae<base.iae)
    summ.to_csv('../results/two_loop_compensator_test_summary.csv'); print(summ.round(3).to_string())
