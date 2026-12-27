"""Three-loop closed-loop twin of HAI boiler P1: level, pressure and outflow loops with He stick-slip valves.

Inputs: results/twin_params.json, results/pressure_params.json, results/stiction_params.json,
    results/outflow_params.json, results/pi_oe.json
Outputs: none (imported by other scripts).
Paper: Section 4.2; all twin results.
"""
import numpy as np, json
from paths import RESULTS
from numba import njit
from common import load
from twin_two_loop import stick, comp
R=RESULTS
def inputs3(i):
    df=load(i); g=lambda c: df[c].values.astype(float)
    return dict(SPL=g('x1002_07_SETPOINT_OUT'),SPP=g('x1001_15_ASSIGN_OUT'),SP3=g('x1002_08_SETPOINT_OUT'),
                L=g('P1_LIT01'),P=g('P1_PIT01'),F1=g('P1_FT01Z'),F3Z=g('P1_FT03Z'),F3=g('P1_FT03'),
                ZL=g('P1_LCV01Z'),DL=g('P1_LCV01D'),ZP=g('P1_PCV01Z'),DP=g('P1_PCV01D'),Z3=g('P1_FCV03Z'),D3=g('P1_FCV03D'))
@njit(cache=True)
def sim3(SPL,SPP,SP3,x0,th,ctrl,cmpL,noise,lagL,seed,dF=0):
    """th: [fsL,fdL,offL, fsP,fdP,offP, fs3,fd3,off3, al,b0,b1,b2, c0,c1,c2, pa,pg0,pg1,pg2, oa,oh0,oh1,oh2,oh3, ma,mb]
       ctrl: [kpL,kiL,kfL, kpP,kiP, kp3,ki3, dbL]; noise: [nL,nP,n3]; x0: [L,F1,P,F3Z,ZL,DL,ZP,DP,Z3,D3]"""
    np.random.seed(seed)
    (fsL,fdL,offL,fsP,fdP,offP,fs3,fd3,off3,al,b0,b1,b2,c0,c1,c2,pa,pg0,pg1,pg2,oa,oh0,oh1,oh2,oh3,ma,mb)=th
    kpL,kiL,kfL,kpP,kiP,kp3,ki3,dbL=ctrl
    n=SPL.shape[0]
    L=np.empty(n);P=np.empty(n);F=np.empty(n);G=np.empty(n);ZL=np.empty(n);ZP=np.empty(n);Z3=np.empty(n);DL=np.empty(n);DP=np.empty(n);D3=np.empty(n)
    L[0],F[0],P[0],G[0],ZL[0],DL[0],ZP[0],DP[0],Z3[0],D3[0]=x0
    zl=ZL[0]-offL; zp=ZP[0]-offP; z3=Z3[0]-off3
    EL=np.zeros(n); EP=np.zeros(n); E3=np.zeros(n)
    stL=np.array([0.0,DL[0],DL[0]])
    for k in range(1,n):
        EL[k-1]=SPL[k-1]-(L[k-1]+noise[0]*np.random.randn())
        if dbL>0:
            e=EL[k-1]; EL[k-1]=0.0 if abs(e)<dbL else e-np.sign(e)*dbL
        EP[k-1]=SPP[k-1]-(P[k-1]+noise[1]*np.random.randn())
        E3[k-1]=SP3[k-1]-(G[k-1]+noise[2]*np.random.randn())
        j=k-lagL if k-lagL>=1 else 1
        jf=k-lagL if k-lagL>=1 else 1
        dff=D3[jf]-D3[jf-1] if jf<k else 0.0   # no feed-forward history at k=1
        DL[k]=min(max(DL[k-1]+kpL*(EL[j]-EL[j-1])+kiL*EL[j]+kfL*dff,0.),100.)
        DP[k]=min(max(DP[k-1]+kpP*(EP[k-1]-(EP[k-2] if k>=2 else EP[0]))+kiP*EP[k-1],0.),100.)
        D3[k]=min(max(D3[k-1]+kp3*(E3[k-1]-(E3[k-2] if k>=2 else E3[0]))+ki3*E3[k-1],0.),100.)
        uL=comp(int(cmpL[0]),k,DL[k],DL[k-1],fsL,stL,cmpL[1],cmpL[2],cmpL[3])
        zl=stick(uL,zl,fsL,fdL); zp=stick(DP[k],zp,fsP,fdP); z3=stick(D3[k],z3,fs3,fd3)
        ZL[k]=zl+offL; ZP[k]=zp+offP; Z3[k]=z3+off3
        P[k]=min(max(pa*P[k-1]+(1-pa)*(pg0+pg1*ZP[k-1]+pg2*ZL[k-1]),0.4),2.2)
        jz=k-1-dF if k-1-dF>=0 else 0
        F[k]=max(al*F[k-1]+b0+b1*ZL[jz]+b2*ZL[jz]*np.sqrt(max(P[k-1],1e-3)),0.0)
        G[k]=oa*G[k-1]+(1-oa)*(oh0+oh1*Z3[k-1]+oh2*np.sqrt(max(P[k-1],1e-3))+oh3*L[k-1])
        f3=ma+mb*G[k-1]
        L[k]=L[k-1]+c0+c1*F[k-1]+c2*f3
    return L,P,F,G,ZL,ZP,Z3,DL,DP,D3
def params3():
    M=json.load(open(f'{R}/twin_params.json')); Pp=json.load(open(f'{R}/pressure_params.json')); S=json.load(open(f'{R}/stiction_params.json'))
    O=json.load(open(f'{R}/outflow_params.json')); C=json.load(open(f'{R}/pi_oe.json')); return M,Pp,S,O,C
def theta3(I, kappa=1.0, alpha=None, valves=(True,True,True), stiction=None):
    M,Pp,S,O,C=params3(); sL,sP,s3=S['LCV01'],S['PCV01'],S['FCV03']
    if stiction is not None: sL={**sL,**stiction}
    al,b0,b1,b2=M['inflow']; a2=al if alpha is None else alpha
    Zm=I['ZL'].mean(); Pm=I['P'].mean(); Fs=(b0+(b1+b2*np.sqrt(Pm))*Zm)/(1-al); g=(b1+b2*np.sqrt(Pm))/(1-al)
    nb0=(Fs-kappa*g*Zm)*(1-a2); nb1=kappa*b1*(1-a2)/(1-al); nb2=kappa*b2*(1-a2)/(1-al)
    vL,vP,v3=valves
    return np.array([sL['fs']*vL,sL['fd']*vL,sL['offset'], sP['fs']*vP,sP['fd']*vP,sP['offset'], s3['fs']*v3,s3['fd']*v3,s3['offset'],
                     a2,nb0,nb1,nb2,*M['level'],Pp['a'],Pp['g0'],Pp['g1'],Pp['g2'],O['a'],O['h0'],O['h1'],O['h2'],O['h3'],O['ft03_a'],O['ft03_b']])
def ctrl3(lagL=3):
    M,Pp,S,O,C=params3(); lv=C['level']
    if lagL==1: kpL,kiL,kfL=M['pi']
    else: kpL,kiL,kfL=lv['kp'],lv['ki'],lv['kf']
    return np.array([kpL,kiL,kfL,C['pressure']['kp'],C['pressure']['ki'],O['kp'],O['ki'],0.])
def x03(I): return np.array([I['L'][0],I['F1'][0],I['P'][0],I['F3Z'][0],I['ZL'][0],I['DL'][0],I['ZP'][0],I['DP'][0],I['Z3'][0],I['D3'][0]])
def noise3(I): return np.array([np.std(np.diff(I[k][:20000]))/np.sqrt(2) for k in ['L','P','F3Z']])
NOC=np.zeros(4)
