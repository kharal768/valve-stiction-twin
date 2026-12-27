"""Coupled two-loop closed-loop twin of HAI boiler P1 (level and pressure loops, measured outflow).

Inputs: results/twin_params.json, results/pressure_params.json, results/stiction_params.json
Outputs: none (imported by other scripts).
Paper: two-loop twin (Table 7).
"""
import numpy as np, json
from paths import RESULTS
from numba import njit
from common import load
R=RESULTS
def params():
    M=json.load(open(f'{R}/twin_params.json')); Pp=json.load(open(f'{R}/pressure_params.json')); S=json.load(open(f'{R}/stiction_params.json'))
    return M,Pp,S
def pi_pressure(i=1):
    df=load(i); P=df['P1_PIT01'].values; Dp=df['P1_PCV01D'].values; SP=df['x1001_15_ASSIGN_OUT'].values
    e=SP-P; y=Dp[2:]-Dp[1:-1]; X=np.column_stack([e[1:-1]-e[:-2], e[1:-1]])
    th,*_=np.linalg.lstsq(X,y,rcond=None); return th
def inputs(i):
    df=load(i)
    return dict(SPL=df['x1002_07_SETPOINT_OUT'].values.astype(float), SPP=df['x1001_15_ASSIGN_OUT'].values.astype(float),
                F3=df['P1_FT03'].values.astype(float), F3D=df['P1_FCV03D'].values.astype(float),
                L=df['P1_LIT01'].values.astype(float), P=df['P1_PIT01'].values.astype(float), F1=df['P1_FT01Z'].values.astype(float),
                ZL=df['P1_LCV01Z'].values.astype(float), DL=df['P1_LCV01D'].values.astype(float),
                ZP=df['P1_PCV01Z'].values.astype(float), DP=df['P1_PCV01D'].values.astype(float))

@njit(cache=True)
def stick(u, zp, fs, fd):
    ur=u-zp
    if abs(ur)>fs: return u-np.sign(ur)*fd
    return zp

@njit(cache=True)
def comp(kind, k, Dk, Dprev, fs, st, c1, c2, c3):
    """valve compensator. st = state array [hold, lastcmd, tgt].
    kind 0 none; 1 knocker (c1 amp, c2 period, c3 width); 3 friction-aware two-move (c1 kick/fs, c2 hold, c3 trigger)."""
    if kind==1:
        if (k % int(c2)) < int(c3):
            s = np.sign(Dk-Dprev) if Dk!=Dprev else 1.0
            return Dk + c1*s
        return Dk
    if kind==3:
        if st[0] > 0:
            st[0] -= 1; return st[1]
        delta = Dk - st[2]
        if abs(delta) >= c3:
            st[2] = Dk; st[1] = Dk + np.sign(delta)*c1*fs; st[0] = c2; return st[1]
        return st[1]
    return Dk

@njit(cache=True)
def sim2(SPL, SPP, F3, F3D, x0, th, ctrl, cmpL, cmpP, noiseL, noiseP, seed):
    """th: [fsL,fdL,offL, fsP,fdP,offP, al,b0,b1,b2, c0,c1,c2, pa,pg0,pg1,pg2]
       ctrl: [kpL,kiL,kfL,kpP,kiP, dbL, dbP]  (db = error deadband, 0 = off)
       cmpL/cmpP: [kind,c1,c2,c3]; x0: [L,F1,P,ZL,DL,ZP,DP]"""
    np.random.seed(seed)
    fsL,fdL,offL,fsP,fdP,offP,al,b0,b1,b2,c0,c1,c2,pa,pg0,pg1,pg2 = th
    kpL,kiL,kfL,kpP,kiP,dbL,dbP = ctrl
    n=SPL.shape[0]
    L=np.empty(n); P=np.empty(n); F=np.empty(n); ZL=np.empty(n); ZP=np.empty(n); DL=np.empty(n); DP=np.empty(n)
    L[0],F[0],P[0],ZL[0],DL[0],ZP[0],DP[0]=x0
    zl=ZL[0]-offL; zpv=ZP[0]-offP
    eLm=SPL[0]-L[0]; ePm=SPP[0]-P[0]
    stL=np.array([0.0,DL[0],DL[0]]); stP=np.array([0.0,DP[0],DP[0]])
    for k in range(1,n):
        yL=L[k-1]+noiseL*np.random.randn(); yP=P[k-1]+noiseP*np.random.randn()
        eL=SPL[k-1]-yL; eP=SPP[k-1]-yP
        if dbL>0: eL = 0.0 if abs(eL)<dbL else eL-np.sign(eL)*dbL
        if dbP>0: eP = 0.0 if abs(eP)<dbP else eP-np.sign(eP)*dbP
        dF3D = F3D[k-1]-(F3D[k-2] if k>=2 else F3D[0])
        DL[k]=min(max(DL[k-1]+kpL*(eL-eLm)+kiL*eL+kfL*dF3D,0.),100.); eLm=eL
        DP[k]=min(max(DP[k-1]+kpP*(eP-ePm)+kiP*eP,0.),100.); ePm=eP
        uL=comp(int(cmpL[0]),k,DL[k],DL[k-1],fsL,stL,cmpL[1],cmpL[2],cmpL[3])
        uP=comp(int(cmpP[0]),k,DP[k],DP[k-1],fsP,stP,cmpP[1],cmpP[2],cmpP[3])
        zl=stick(uL,zl,fsL,fdL); zpv=stick(uP,zpv,fsP,fdP)
        ZL[k]=zl+offL; ZP[k]=zpv+offP
        P[k]=min(max(pa*P[k-1]+(1-pa)*(pg0+pg1*ZP[k-1]+pg2*ZL[k-1]),0.4),2.2)   # operating-envelope bounds (observed 0.47-2.05 bar)
        F[k]=max(al*F[k-1]+b0+b1*ZL[k-1]+b2*ZL[k-1]*np.sqrt(max(P[k-1],1e-3)),0.0)
        L[k]=L[k-1]+c0+c1*F[k-1]+c2*F3[k-1]
    return L,P,F,ZL,ZP,DL,DP

def theta(M,Pp,S, stictionL=True, stictionP=True):
    sL=S['LCV01']; sP=S['PCV01']
    return np.array([sL['fs'] if stictionL else 0., sL['fd'] if stictionL else 0., sL['offset'],
                     sP['fs'] if stictionP else 0., sP['fd'] if stictionP else 0., sP['offset'],
                     *M['inflow'], *M['level'], Pp['a'],Pp['g0'],Pp['g1'],Pp['g2']])
def x0(I):
    return np.array([I['L'][0],I['F1'][0],I['P'][0],I['ZL'][0],I['DL'][0],I['ZP'][0],I['DP'][0]])
NOCOMP=np.array([0.,0.,0.,0.])
