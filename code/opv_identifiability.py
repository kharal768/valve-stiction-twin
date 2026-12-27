"""OP/PV-only identifiability: joint indirect inference of (fs, fd, kappa, a') on plant files.

Inputs: results/pi_oe.json
Outputs: results/opv_identifiability_file*.csv
Paper: Table 4; Section 5.1.
"""
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from twin_two_loop import *
from common import count_reversals
from scipy.signal import find_peaks
M,Pp,S=params(); C=json.load(open('../results/pi_oe.json'))
ctrl=np.array([*M['pi'],C['pressure']['kp'],C['pressure']['ki'],0.,0.])
def feats(L,SP,DL,P,SPP):
    e=L-SP; x=(e-e.mean())[:40000]; ac=np.correlate(x,x,'full')[len(x)-1:]; ac/=ac[0]; pk,_=find_peaks(ac[60:2000],height=0.05)
    dD=np.diff(DL); H=len(L)/3600
    return np.array([e.std(), float(pk[0]+60) if len(pk) else 2000., DL.std(), np.abs(dD).mean(), np.percentile(np.abs(dD),95),
                     count_reversals(DL,0.15)/H, (P-SPP).std(), np.abs(e).mean()])
def sim(I,fs,fd,kappa,alpha,N,seed=0):
    th=theta(M,Pp,S,True,True).copy(); th[0]=fs; th[1]=fd
    al,b0,b1,b2=M['inflow']; Zm=I['DL'].mean(); Pm=I['P'].mean()   # operating point from OP (no valve position)
    Fstat=(b0+(b1+b2*np.sqrt(Pm))*Zm)/(1-al); g=(b1+b2*np.sqrt(Pm))/(1-al)
    th[6:10]=[alpha,(Fstat-kappa*g*Zm)*(1-alpha),kappa*b1*(1-alpha)/(1-al),kappa*b2*(1-alpha)/(1-al)]
    nzL=np.std(np.diff(I['L'][:20000]))/np.sqrt(2); nzP=np.std(np.diff(I['P'][:20000]))/np.sqrt(2)
    xi=np.array([I['L'][0],I['F1'][0],I['P'][0],I['DL'][0],I['DL'][0],I['DP'][0],I['DP'][0]])
    L,P,F,ZL,ZP,DL,DP=sim2(I['SPL'][:N],I['SPP'][:N],I['F3'][:N],I['F3D'][:N],xi,th,ctrl,NOCOMP,NOCOMP,nzL,nzP,seed)
    return feats(L,I['SPL'][:N],DL,P,I['SPP'][:N])
def J(fr,fsim): return float(np.sum(np.abs(np.log((fsim+1e-6)/(fr+1e-6)))))
if __name__=='__main__':
    import sys
    fi=int(sys.argv[1]) if len(sys.argv)>1 else 1
    I=inputs(fi); N=60000; fr=feats(I['L'][:N],I['SPL'][:N],I['DL'][:N],I['P'][:N],I['SPP'][:N])
    rows=[]
    for fs in [0.0,0.3,0.5,0.6,0.7,0.8,1.0,1.3]:
        for fdr in [0.0,0.3,0.6]:
            fd=fdr*fs
            if fs==0 and fdr>0: continue
            best=None
            for k0,a0 in [(2.,0.94)]:
                r=minimize(lambda x: J(fr,sim(I,fs,fd,np.exp(x[0]),1/(1+np.exp(-x[1])),N)),[np.log(k0),np.log(a0/(1-a0))],method='Nelder-Mead',options=dict(maxiter=30,xatol=1e-2,fatol=1e-3))
                if best is None or r.fun<best[0]: best=(r.fun,np.exp(r.x[0]),1/(1+np.exp(-r.x[1])))
            rows.append(dict(file=fi,fs=fs,fd=fd,J=best[0],kappa=best[1],alpha=best[2])); print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(f'../results/opv_identifiability_file{fi}.csv',index=False)
