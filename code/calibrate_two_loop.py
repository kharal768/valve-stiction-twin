"""Calibration of the two-loop twin (measured outflow).

Inputs: results/pi_oe.json
Outputs: results/calibration.json, results/two_loop_fidelity_calibrated.csv
Paper: two-loop twin of Table 7.
"""
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from twin_two_loop import *
from two_loop_fidelity import sig
M,Pp,S=params(); C=json.load(open('../results/pi_oe.json'))
ctrl=np.array([*M['pi'],C['pressure']['kp'],C['pressure']['ki'],0.,0.])
KEYS=['eL_std','periodL','revL_h','slipsL_h','DL_std','eP_std','revP_h']
def run(I, kappa, alpha, nmax=None, seed=0, stL=True, stP=True, comp=(NOCOMP,NOCOMP), ctrl_=None):
    th=theta(M,Pp,S,stL,stP).copy()
    al,b0,b1,b2=M['inflow']
    # rescale valve-to-flow gain around operating point, keep static flow at mean operating point, change lag
    Zm=I['ZL'].mean(); Pm=I['P'].mean(); Fstat=(b0+(b1+b2*np.sqrt(Pm))*Zm)/(1-al)
    g=(b1+b2*np.sqrt(Pm))/(1-al)
    nb1=kappa*b1*(1-alpha)/(1-al); nb2=kappa*b2*(1-alpha)/(1-al)
    nb0=(Fstat-kappa*g*Zm)*(1-alpha)
    th[6:10]=[alpha,nb0,nb1,nb2]
    sl=slice(0,nmax) if nmax else slice(None)
    nzL=np.std(np.diff(I['L'][:20000]))/np.sqrt(2); nzP=np.std(np.diff(I['P'][:20000]))/np.sqrt(2)
    out=sim2(I['SPL'][sl],I['SPP'][sl],I['F3'][sl],I['F3D'][sl],x0(I),th,ctrl if ctrl_ is None else ctrl_,comp[0],comp[1],nzL,nzP,seed)
    return out, th
def obj(x, I, target, nmax):
    kappa, alpha = np.exp(x[0]), 1/(1+np.exp(-x[1]))
    (L,P,F,ZL,ZP,DL,DP),_=run(I,kappa,alpha,nmax)
    s=sig(L,I['SPL'][:nmax],P,I['SPP'][:nmax],ZL,ZP,DL)
    v=sum(abs(np.log((s[k]+1e-6)/(target[k]+1e-6))) for k in KEYS if np.isfinite(s[k]))
    return v if np.isfinite(v) else 1e6
if __name__=='__main__':
    I1=inputs(1); N=100000
    tgt=sig(I1['L'][:N],I1['SPL'][:N],I1['P'][:N],I1['SPP'][:N],I1['ZL'][:N],I1['ZP'][:N],I1['DL'][:N])
    best=None
    for k0 in [0.5,1,2,3,5]:
        for a0 in [0.05,0.5,0.8,0.95]:
            v=obj([np.log(k0),np.log(a0/(1-a0))],I1,tgt,N)
            if best is None or v<best[0]: best=(v,k0,a0)
    print('grid best',best)
    r=minimize(obj,[np.log(best[1]),np.log(best[2]/(1-best[2]))],args=(I1,tgt,N),method='Nelder-Mead',options=dict(maxiter=150,xatol=1e-3,fatol=1e-3))
    kappa,alpha=float(np.exp(r.x[0])),float(1/(1+np.exp(-r.x[1]))); print('calibrated kappa',kappa,'alpha',alpha,'obj',r.fun)
    json.dump(dict(kappa=kappa,alpha=alpha,obj=float(r.fun)),open('../results/calibration.json','w'),indent=1)
    rows=[]
    for fi in [1,2,3,4]:
        I=inputs(fi)
        rows.append(dict(file=fi,source='plant',**sig(I['L'],I['SPL'],I['P'],I['SPP'],I['ZL'],I['ZP'],I['DL'])))
        for nm,sl,sp in [('twin_both',1,1),('twin_noL',0,1),('twin_noP',1,0),('twin_none',0,0)]:
            for seed in range(3):
                (L,P,F,ZL,ZP,DL,DP),_=run(I,kappa,alpha,None,seed,bool(sl),bool(sp))
                rows.append(dict(file=fi,source=nm,seed=seed,**sig(L,I['SPL'],P,I['SPP'],ZL,ZP,DL)))
                if fi==3 and seed==0: np.savez(f'../results/two_loop_trace_{nm}_f3.npz',L=L,P=P,ZL=ZL,ZP=ZP,DL=DL)
    R=pd.DataFrame(rows); R.to_csv('../results/two_loop_fidelity_calibrated.csv',index=False)
    print(R[R.file>1].groupby('source').mean(numeric_only=True).drop(columns=['file','seed']).round(3).to_string())
    print(R[R.file==1].groupby('source').mean(numeric_only=True).drop(columns=['file','seed']).round(3).to_string())
