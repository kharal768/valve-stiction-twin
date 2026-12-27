"""Ellipse-fitting apparent stiction (Choudhury et al., 2006) on plant and twin windows.

Inputs: results/three_loop_calibration_lag3.json, ../benchmark/reference/T1_truth.csv
Outputs: results/ellipse_baseline.csv
Paper: Table 4.
"""
from common import lcv01_scenarios
# Classical OP/PV stiction quantification baseline: ellipse fitting (Choudhury, Shah & Thornhill, 2006).
# Signals are band-pass filtered around the dominant oscillation, a direct least-squares ellipse
# (Fitzgibbon et al.) is fitted to the PV-OP plot, and the apparent stiction is the width of the ellipse
# along the OP axis through its centre (in % of OP; invariant to PV units).
# Applied to LCV01 with two PVs: inflow FT01 (the flow through the valve, the favourable case) and
# level LIT01 (the controlled variable). Evaluated on (a) twin data with known LCV01 stick-slip,
# including an ideal valve, and (b) the 40 plant windows against position-referenced f_s (T1).
import numpy as np, pandas as pd, json
from scipy.signal import butter, filtfilt, welch
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, noise3, NOC
W=21600

def dominant(x):
    f,p=welch(x-x.mean(),fs=1.0,nperseg=8192); m=(f>1/1500)&(f<1/60)
    return f[m][np.argmax(p[m])]

def bp(x,f0,lo=0.5,hi=2.0):
    b,a=butter(2,[lo*f0*2,min(hi*f0*2,0.99)],btype='band'); return filtfilt(b,a,x-x.mean())

def fit_ellipse(x,y):
    D=np.vstack([x*x,x*y,y*y,x,y,np.ones_like(x)]).T; S=D.T@D
    C=np.zeros((6,6)); C[0,2]=C[2,0]=2; C[1,1]=-1
    S1,S2,S3=S[:3,:3],S[:3,3:],S[3:,3:]
    T=-np.linalg.solve(S3,S2.T); M=S1+S2@T; M=np.array([M[2]/2,-M[1],M[0]/2])
    w,v=np.linalg.eig(M); v=np.real(v); cond=4*v[0]*v[2]-v[1]**2
    a1=v[:,np.argmax(cond>0)]; return np.concatenate([a1,T@a1])

def apparent(op,pv,lo=0.5,hi=2.0):
    f0=dominant(op); x=bp(op,f0,lo,hi); y=bp(pv,f0,lo,hi)
    y=y/np.std(y)*np.std(x)  # scaling only for conditioning; width along OP is unchanged
    A,B,C,D,E,F=fit_ellipse(x,y)
    den=4*A*C-B*B
    if den<=0: return np.nan,f0
    x0=(B*E-2*C*D)/den; y0=(B*D-2*A*E)/den
    b=B*y0+D; c=C*y0*y0+E*y0+F; disc=b*b-4*A*c
    return (np.sqrt(disc)/abs(A) if disc>0 else np.nan), f0

if __name__=='__main__':
    rows=[]
    # (a) twin data with known LCV01 stick-slip (calibrated twin, file 3 set-points, three seeds)
    C3=json.load(open('../results/three_loop_calibration_lag3.json')); I=inputs3(3)
    _b=lcv01_scenarios()['as identified']
    for fs,fd in [(0.0,0.0),(0.5*_b[0],0.5*_b[1]),_b,(2*_b[0],2*_b[1])]:
        th=theta3(I,C3['kappa'],C3['alpha'],stiction=dict(fs=fs,fd=fd)); ct=ctrl3(3); nz=noise3(I)
        for seed in [0,1,2]:
            L,P,F,G,ZL,ZP,Z3,DL,DP,D3=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,ct,NOC,nz,3,seed)
            for w0 in range(1800,len(L)-W+1,W):
                s=slice(w0,w0+W)
                rows.append(dict(source='twin',true_fs=fs,seed=seed,start=w0,
                                 app_flow=apparent(DL[s],F[s])[0],app_level=apparent(DL[s],L[s])[0]))
    # (b) plant windows against position-referenced f_s
    T=pd.read_csv('../benchmark/reference/T1_truth.csv'); T=T[T.valve=='LCV01']; cache={}
    for _,t in T.iterrows():
        f=int(t.file); s0=int(round(t.start_h*3600))
        if f not in cache: cache[f]=inputs3(f)
        J=cache[f]; s=slice(s0,s0+W)
        a1,f0=apparent(J['DL'][s],J['F1'][s]); a2,_=apparent(J['DL'][s],J['L'][s])
        rows.append(dict(source='plant',true_fs=t.fs,file=f,start=s0,app_flow=a1,app_level=a2,period=1/f0))
    R=pd.DataFrame(rows); R.to_csv('../results/ellipse_baseline.csv',index=False)
    tw=R[R.source=='twin'].groupby('true_fs')[['app_flow','app_level']].agg(['mean','min','max']).round(2)
    pl=R[R.source=='plant']
    print(tw); print('plant: true fs',pl.true_fs.min(),pl.true_fs.max())
    print(pl[['app_flow','app_level']].describe().round(2))
    print('MAE flow',(pl.app_flow-pl.true_fs).abs().mean().round(2),'MAE level',(pl.app_level-pl.true_fs).abs().mean().round(2))
    print('corr flow',np.corrcoef(pl.app_flow,pl.true_fs)[0,1].round(2),'corr level',np.corrcoef(pl.app_level,pl.true_fs)[0,1].round(2))
