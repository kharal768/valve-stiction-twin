"""Risk-averse twin-in-the-loop design of LCV01 compensators (Eq. 8) and their test on 125 runs.

Inputs: results/three_loop_calibration_lag3.json
Outputs: results/compensator_designs.json, results/compensator_test_runs.csv,
    results/compensator_test_summary.csv
Paper: Table 6; Fig. 3b.
"""
from common import bands as _bands
BANDS=_bands()
import numpy as np, pandas as pd, json
from scipy.stats import wilcoxon
from common import count_reversals
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, noise3, params3
C3=json.load(open('../results/three_loop_calibration_lag3.json')); K,A=C3['kappa'],C3['alpha']; AL0=params3()[0]['inflow'][0]
W=21600; LAG=3
def windows(I,starts): return [{k:v[s:s+W] for k,v in I.items()} for s in starts]
def ensemble(I,n,seed,kappa=K,alpha=A):
    rng=np.random.default_rng(seed); th0=theta3(I,kappa,alpha); out=[]
    for j in range(n):
        th=th0.copy()
        for i,v in [(0,'LCV01'),(3,'PCV01'),(6,'FCV03')]:   # identified bands widened beyond their 6-h window range (common.bands)
            b=BANDS[v]; th[i]=rng.uniform(b['fs_lo'],b['fs_hi']); th[i+1]=rng.uniform(b['fd_lo'],min(b['fd_hi'],th[i]))
        k=rng.uniform(0.8,1.2); th[11]*=k; th[12]*=k
        out.append((th,int(rng.integers(1e9))))
    return out
def strat(st,p,base):
    c=base.copy(); cL=np.zeros(4)
    if st in ('retune','retune_ki','df_retune','retune_ki57','retune_k1','retune_ki_k1'): c[0]*=p[0]; c[1]*=p[1]
    elif st=='deadband': c[7]=p[0]
    elif st=='knocker': cL=np.array([1.,p[0],p[1],p[2]])
    elif st=='twomove': cL=np.array([3.,p[0],p[1],p[2]])
    elif st in ('twomove_retune','twomove_retune_k1'): cL=np.array([3.,p[0],p[1],p[2]]); c[0]*=p[3]; c[1]*=p[4]
    return c,cL
def evaluate(wins,ens,st,p,lag=LAG,base=None):
    base=ctrl3(lag) if base is None else base; c,cL=strat(st,p,base); res=[]
    for wi,w in enumerate(wins):
        nz=noise3(w); x0=x03(w)
        for mi,(th,sd) in enumerate(ens):
            L,P,F,G,ZL,ZP,Z3,DL,DP,D3=sim3(w['SPL'],w['SPP'],w['SP3'],x0,th,c,cL,nz,lag,sd)
            sl=slice(1800,None); H=(W-1800)/3600; e=L[sl]-w['SPL'][sl]
            res.append(dict(win=wi,member=mi,iae=np.abs(e).mean(),revL=count_reversals(ZL[sl],0.15)/H,travelL=np.abs(np.diff(ZL[sl])).sum()/H,
                            iaeP=np.abs(P[sl]-w['SPP'][sl]).mean(),iae3=np.abs(G[sl]-w['SP3'][sl]).mean(),maxe=np.abs(e).max()))
    return pd.DataFrame(res)
def cvar(x,q=0.9): x=np.sort(np.asarray(x)); return x[int(np.floor(q*len(x))):].mean()
SPACE={'retune':[(0.3,4.0),(0.05,1.5)],'deadband':[(0.,8.)],'knocker':[(0.05,2.0),(2,40),(1,5)],
       'twomove':[(0.,1.5),(5,120),(0.3,3.)],'twomove_retune':[(0.,1.5),(5,120),(0.3,3.),(0.3,4.0),(0.05,1.5)]}
INT={'knocker':[1,2],'twomove':[1],'twomove_retune':[1]}
def optimize(wins,ens,st,REF,seed=0,n_rand=100,n_ref=40):
    rng=np.random.default_rng(seed); sp=SPACE[st]; best=None
    obj=lambda d: cvar(d.iae)/REF['iae']+0.5*cvar(d.revL)/REF['revL']
    def rnd(p):
        for j in INT.get(st,[]): p[j]=float(round(p[j]))
        return p
    for i in range(n_rand):
        p=rnd([rng.uniform(a,b) for a,b in sp]); J=obj(evaluate(wins,ens,st,p))
        if best is None or J<best[0]: best=(J,p)
    for it in range(n_ref):
        p=list(best[1]); j=rng.integers(len(p)); a,b=sp[j]; p[j]=float(np.clip(p[j]+rng.normal(0,0.15*(b-a)),a,b)); p=rnd(p)
        J=obj(evaluate(wins,ens,st,p))
        if J<best[0]: best=(J,p)
    return best
def cluster_ci(t,b,stat,nb=2000,seed=0):
    """bootstrap over windows and members (two-way cluster resampling) of a paired statistic"""
    rng=np.random.default_rng(seed); wins=t.win.unique(); mem=t.member.unique(); vals=[]
    T=t.set_index(['win','member']); B=b.set_index(['win','member'])
    for _ in range(nb):
        ws=rng.choice(wins,len(wins)); ms=rng.choice(mem,len(mem))
        idx=[(w,m) for w in ws for m in ms]; vals.append(stat(T.loc[idx],B.loc[idx]))
    return np.percentile(vals,[2.5,97.5])
if __name__=='__main__':
    I2,I3,I4=inputs3(2),inputs3(3),inputs3(4)
    trw=windows(I2,[0,100000,200000]); tre=ensemble(I2,12,1)
    tew=windows(I3,[0,60000])+windows(I4,[0,80000,160000]); tee=ensemble(I3,25,2)
    b=evaluate(trw,tre,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
    D={'none':[]}
    for st in ['retune','deadband','knocker','twomove','twomove_retune']:
        J,p=optimize(trw,tre,st,REF); D[st]=[float(x) for x in p]; print(st,'J',round(J,3),np.round(p,3),flush=True)
    json.dump(D,open('../results/compensator_designs.json','w'),indent=1)
    T={st:evaluate(tew,tee,st,p) for st,p in D.items()}
    pd.concat([d.assign(strategy=s) for s,d in T.items()]).to_csv('../results/compensator_test_runs.csv',index=False)
    base=T['none']; rows=[]
    for st,t in T.items():
        r=dict(strategy=st,iae=t.iae.mean(),iae_cvar=cvar(t.iae),revL=t.revL.mean(),revL_cvar=cvar(t.revL),travelL=t.travelL.mean(),iaeP=t.iaeP.mean(),iae3=t.iae3.mean())
        if st!='none':
            r['iae_red_pct']=100*(1-t.iae.mean()/base.iae.mean())
            r['iae_red_ci']=tuple(np.round(100*(1-cluster_ci(t,base,lambda a,b_: a.iae.mean()/b_.iae.mean())[::-1]),1))
            r['p_both']=np.mean((t.iae.values<base.iae.values)&(t.revL.values<base.revL.values))
            r['p_both_ci']=tuple(np.round(cluster_ci(t,base,lambda a,b_: np.mean((a.iae.values<b_.iae.values)&(a.revL.values<b_.revL.values))),2))
            r['p_iae_better']=np.mean(t.iae.values<base.iae.values)
            r['wilcoxon_iae_p']=wilcoxon(t.iae.values,base.iae.values).pvalue
            r['wilcoxon_rev_p']=wilcoxon(t.revL.values,base.revL.values).pvalue
            r['rev_change_pct']=100*(t.revL.mean()/base.revL.mean()-1)
        rows.append(r)
    S=pd.DataFrame(rows); S.to_csv('../results/compensator_test_summary.csv',index=False); pd.set_option('display.width',300); print(S.round(4).to_string())
