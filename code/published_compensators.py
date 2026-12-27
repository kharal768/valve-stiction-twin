"""Published compensators implemented as specified (two-move stiction-aware PI) and a physics-valve test bench.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: none (imported by other scripts).
Paper: published-scheme rows of Table 6.
"""
import numpy as np, pandas as pd, json, sys
from numba import njit
from twin_two_loop import stick
from physics_valve import pv_step
@njit(cache=True)
def knock(k,Dk,Dprev,c1,c2,c3):
    if (k % int(c2)) < int(c3):
        s=np.sign(Dk-Dprev) if Dk!=Dprev else 1.0
        return Dk+c1*s
    return Dk
@njit(cache=True)
def sim3x(SPL,SPP,SP3,x0,th,ctrl,cmp,noise,lagL,seed,vtype,pv,fhat,dist):
    """pv=[fs,fc,zeta,taup] physical LCV01 (vtype 1); fhat=[fS_hat,fD_hat] used by kinds 4/5;
       cmp=[kind,c1,c2,c3]: kind1 (amp,period,width); kind3 (kick/fs,hold,trigger); kind4/5 (a,N_P,c_e);
       dist: additive level disturbance per sample (zeros = none)"""
    np.random.seed(seed)
    (fsL,fdL,offL,fsP,fdP,offP,fs3,fd3,off3,al,b0,b1,b2,c0,c1,c2,pa,pg0,pg1,pg2,oa,oh0,oh1,oh2,oh3,ma,mb)=th
    kpL,kiL,kfL,kpP,kiP,kp3,ki3,dbL=ctrl
    kind=int(cmp[0]); n=SPL.shape[0]
    L=np.empty(n);P=np.empty(n);F=np.empty(n);G=np.empty(n);ZL=np.empty(n);ZP=np.empty(n);Z3=np.empty(n);DL=np.empty(n);DP=np.empty(n);D3=np.empty(n);U=np.empty(n)
    L[0],F[0],P[0],G[0],ZL[0],DL[0],ZP[0],DP[0],Z3[0],D3[0]=x0; U[0]=DL[0]
    zl=ZL[0]-offL; zp=ZP[0]-offP; z3=Z3[0]-off3
    pst=np.array([zl,zl,0.0])
    EL=np.zeros(n); EP=np.zeros(n); E3=np.zeros(n)
    st=np.array([0.0,DL[0],DL[0]])                     # own two-move state
    # stiction-aware PI supervisory state
    mode=0; sgn=0.0; ncross=0; opmin=1e9; opmax=-1e9; pk=0.0; pks=0.0; npk=0; step=-1; xss=0.0; elim=0.0; uhold=0.0; dirn=1.0
    hyst=2.0*noise[0]; nact=0; ncomp=0
    for k in range(1,n):
        EL[k-1]=SPL[k-1]-(L[k-1]+noise[0]*np.random.randn())
        if dbL>0:
            e=EL[k-1]; EL[k-1]=0.0 if abs(e)<dbL else e-np.sign(e)*dbL
        EP[k-1]=SPP[k-1]-(P[k-1]+noise[1]*np.random.randn())
        E3[k-1]=SP3[k-1]-(G[k-1]+noise[2]*np.random.randn())
        j=k-lagL if k-lagL>=1 else 1
        dff=D3[j]-D3[j-1] if j<k else 0.0
        DL[k]=min(max(DL[k-1]+kpL*(EL[j]-EL[j-1])+kiL*EL[j]+kfL*dff,0.),100.)
        DP[k]=min(max(DP[k-1]+kpP*(EP[k-1]-(EP[k-2] if k>=2 else EP[0]))+kiP*EP[k-1],0.),100.)
        D3[k]=min(max(D3[k-1]+kp3*(E3[k-1]-(E3[k-2] if k>=2 else E3[0]))+ki3*E3[k-1],0.),100.)
        if kind==1: uL=knock(k,DL[k],DL[k-1],cmp[1],cmp[2],cmp[3])
        elif kind==3:
            if st[0]>0: st[0]-=1; uL=st[1]
            else:
                delta=DL[k]-st[2]
                if abs(delta)>=cmp[3]: st[2]=DL[k]; st[1]=DL[k]+np.sign(delta)*cmp[1]*fsL; st[0]=cmp[2]
                uL=st[1]
        elif kind==4 or kind==5:
            e=EL[k-1]
            if mode==0:
                uL=DL[k]
                opmin=min(opmin,DL[k]); opmax=max(opmax,DL[k]); pk=max(pk,abs(e))
                s=sgn
                if e>hyst: s=1.0
                elif e<-hyst: s=-1.0
                if sgn!=0.0 and s!=sgn:
                    ncross+=1; pks+=pk; npk+=1; pk=0.0
                    if ncross>=2*int(cmp[2]):                       # N_P full periods observed -> activate
                        if kind==4: xss=0.5*(opmin+opmax)
                        else:
                            f3=ma+mb*G[k-1]; Fst=-(c0+c2*f3)/c1; sp=np.sqrt(max(P[k-1],1e-3))
                            xss=(Fst*(1-al)-b0)/(b1+b2*sp)-offL
                        elim=cmp[3]*pks/npk
                        dirn=1.0 if DL[k-1]>=xss else -1.0
                        mode=1; step=0; nact+=1
                sgn=s
            if mode==1:
                if step==0: uL=DL[k-1]+dirn*cmp[1]*fhat[0]; step=1
                elif step==1: uL=xss-dirn*fhat[1]; uhold=uL; step=2
                else: uL=uhold
                uL=min(max(uL,0.),100.)
                DL[k]=uL                                            # PI output tracks the compensator (bumpless)
                ncomp+=1
                if step==2 and abs(e)>elim:                       # back to PI, restart period counting
                    mode=0; ncross=0; opmin=1e9; opmax=-1e9; pk=0.0; pks=0.0; npk=0; sgn=0.0
        else: uL=DL[k]
        U[k]=uL
        if vtype==0: zl=stick(uL,zl,fsL,fdL)
        else: zl=pv_step(uL,pst,pv[0],pv[1],pv[2],pv[3])
        zp=stick(DP[k],zp,fsP,fdP); z3=stick(D3[k],z3,fs3,fd3)
        ZL[k]=zl+offL; ZP[k]=zp+offP; Z3[k]=z3+off3
        P[k]=min(max(pa*P[k-1]+(1-pa)*(pg0+pg1*ZP[k-1]+pg2*ZL[k-1]),0.4),2.2)
        F[k]=max(al*F[k-1]+b0+b1*ZL[k-1]+b2*ZL[k-1]*np.sqrt(max(P[k-1],1e-3)),0.0)
        G[k]=oa*G[k-1]+(1-oa)*(oh0+oh1*Z3[k-1]+oh2*np.sqrt(max(P[k-1],1e-3))+oh3*L[k-1])
        f3=ma+mb*G[k-1]
        L[k]=L[k-1]+c0+c1*F[k-1]+c2*f3+dist[k]
    return L,P,F,G,ZL,ZP,Z3,DL,DP,D3,U,nact,ncomp
