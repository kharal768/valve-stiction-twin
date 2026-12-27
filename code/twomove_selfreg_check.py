"""Implementation check of the stiction-aware two-move PI on the self-regulating benchmarks of its source paper.

Inputs: none read directly.
Outputs: results/twomove_benchmark_check.csv
Paper: Supplementary Table S9.
"""
import numpy as np, pandas as pd
from numba import njit
from scipy.signal import cont2discrete, tf2ss
from twin_two_loop import stick
TS=0.5
@njit(cache=True)
def loop(n,Ad,Bd,Cd,dly,kp,ki,fs,fd,kind,a_,NP,ce,fsh,fdh,noise,seed,sp):
    np.random.seed(seed); nx=Ad.shape[0]; xs=np.zeros(nx); y=np.zeros(n); x=np.zeros(n); D=np.zeros(n); E=np.zeros(n); U=np.zeros(n)
    xv=0.0; mode=0; sgn=0.0; ncross=0; opmin=1e9; opmax=-1e9; pk=0.0; pks=0.0; npk=0; step=-1; xss=0.0; elim=0.0; uh=0.0; dirn=1.0
    hyst=2*noise; nact=0; ncomp=0; tfirst=-1
    for k in range(1,n):
        E[k-1]=sp-(y[k-1]+noise*np.random.randn())
        D[k]=D[k-1]+kp*(E[k-1]-(E[k-2] if k>=2 else 0.0))+ki*E[k-1]
        uk=D[k]
        if kind==4:
            e=E[k-1]
            if mode==0:
                opmin=min(opmin,D[k]); opmax=max(opmax,D[k]); pk=max(pk,abs(e)); s=sgn
                if e>hyst: s=1.0
                elif e<-hyst: s=-1.0
                if sgn!=0.0 and s!=sgn:
                    ncross+=1; pks+=pk; npk+=1; pk=0.0
                    if ncross>=2*NP:
                        xss=0.5*(opmin+opmax); elim=ce*pks/npk; dirn=1.0 if D[k-1]>=xss else -1.0; mode=1; step=0; nact+=1
                        if tfirst<0: tfirst=k
                sgn=s
            if mode==1:
                if step==0: uk=D[k-1]+dirn*a_*fsh; step=1
                elif step==1: uk=xss-dirn*fdh; uh=uk; step=2
                else: uk=uh
                D[k]=uk; ncomp+=1
                if step==2 and abs(e)>elim:
                    mode=0; ncross=0; opmin=1e9; opmax=-1e9; pk=0.0; pks=0.0; npk=0; sgn=0.0
        U[k]=uk; xv=stick(uk,xv,fs,fd); x[k]=xv
        j=k-dly if k-dly>=0 else 0
        xs=Ad@xs+Bd[:,0]*x[j]
        y[k]=(Cd@xs)[0]
    return y,x,nact,ncomp,tfirst
def disc(num,den):
    A,B,C,D=tf2ss(num,den); Ad,Bd,Cd,Dd,_=cont2discrete((A,B,C,D),TS,method='zoh'); return np.ascontiguousarray(Ad),np.ascontiguousarray(Bd),np.ascontiguousarray(Cd)
def rev(x,tol):
    d=np.diff(x); d=d[np.abs(d)>tol]; return int(np.sum(np.sign(d[1:])!=np.sign(d[:-1])))
CASES={'B1 self-regulating FOPTD':(disc([3.8163],[156.46,1]),5,0.251,1/50,8.4,3.5243,1.0),
       'B2 self-regulating 3rd order':(disc([1],np.polymul(np.polymul([1,1],[5,1]),[10,1])),0,4.0,4.0/25,5.0,2.0,1.0),
       'Integrating, B2 lags':(disc([0.05],np.polymul(np.polymul([1,1],[5,1]),[10,1,0])),0,1.0,1.0/200,5.0,2.0,1.0)}
if __name__=='__main__':
    rows=[]; n=int(20000/TS)
    for lab,((Ad,Bd,Cd),dly,kc,kint,fs,fd,sp) in CASES.items():
        for kind,name in [(0,'PI'),(4,'stiction-aware two-move (our implementation)')]:
            for sd in range(10):
                y,x,na,nc,t1=loop(n,Ad,Bd,Cd,dly,kc,kint*TS,fs,fd,kind,3.0,5,0.5,fs,fd,0.01,sd,sp)
                k0=n//2; e=sp-y[k0:]
                rows.append(dict(case=lab,controller=name,seed=sd,iae_2nd_half=np.abs(e).mean(),ess_2nd_half=e.mean(),rev_per_h=rev(x[k0:],0.1*fs)/((n-k0)*TS/3600),
                                 activations=na,frac_comp=nc/n,first_activation_s=t1*TS))
    R=pd.DataFrame(rows); R.to_csv('../results/twomove_benchmark_check.csv',index=False)
    pd.set_option('display.width',220); print(R.groupby(['case','controller']).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
