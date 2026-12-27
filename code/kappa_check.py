"""Open-loop checks of the calibration factor: cross-spectral gain and tank mass balance.

Inputs: results/twin_params.json, results/calibration.json
Outputs: printed summary (no files).
Paper: Section 5.2.
"""
import numpy as np, json
from scipy.signal import csd, welch
from common import load
M=json.load(open('../results/twin_params.json')); C=json.load(open('../results/calibration.json'))
df=load(1); L=df['P1_LIT01'].values; Z=df['P1_LCV01Z'].values; F1=df['P1_FT01Z'].values; F3=df['P1_FT03'].values; P=df['P1_PIT01'].values
F3Z=df['P1_FT03Z'].values; SP3=df['x1002_08_SETPOINT_OUT'].values; Z3=df['P1_FCV03Z'].values; D3=df['P1_FCV03D'].values
w=10; dL=(L[w:]-L[:-w])/w; n=len(dL)
al,b0,b1,b2=M['inflow']; c0,c1,c2=M['level']
g_static=(b2*np.sqrt(P.mean()))/(1-al)          # FT01 per % valve (open-loop ID)
print('open-loop chain gain Z->dL/dt  = c1*g =',c1*g_static)
# direct regression of level rate on valve position (bypasses FT01)
for d in [0,5,10,20,30]:
    X=np.column_stack([np.ones(n-40),Z[40-d:40-d+n-40],F3[40:n]]); th,*_=np.linalg.lstsq(X,dL[40:n],rcond=None); print(' direct Z->dL/dt gain, lag',d,':',th[1].round(5))
# frequency-domain gain at the oscillation frequency (cross-spectral estimate)
f,Pzy=csd(Z[:-w],dL,nperseg=8192); f,Pzz=welch(Z[:-w],nperseg=8192); H=np.abs(Pzy/Pzz)
for T in [600,300,150]:
    i=np.argmin(np.abs(f-1/T)); print(' |H(Z->dL/dt)| at period',T,'s:',H[i].round(5))
f,Pzf=csd(Z,F1,nperseg=8192); Hf=np.abs(Pzf/Pzz[:len(Pzf)] if len(Pzz)==len(Pzf) else Pzf/welch(Z,nperseg=8192)[1])
f2,Pzz2=welch(Z,nperseg=8192); Hf=np.abs(Pzf/Pzz2)
for T in [600,300,150]:
    i=np.argmin(np.abs(f2-1/T)); print(' |H(Z->FT01)| at period',T,'s:',Hf[i].round(3),' vs static ID',round(g_static,3))
# FT01 lag relative to level rate
c=[np.corrcoef(F1[:n-60],dL[l:n-60+l])[0,1] for l in range(0,60,5)]; print(' corr(FT01[k], dL/dt[k+l]) l=0..55:',np.round(c,3))
print('outflow loop: corr(FT03,FT03Z)',np.corrcoef(F3,F3Z)[0,1].round(3),' corr(SP3,FT03Z)',np.corrcoef(SP3,F3Z)[0,1].round(3), ' mean SP3,FT03Z',SP3.mean().round(1),F3Z.mean().round(1))
X=np.column_stack([np.ones(len(F3)),F3Z]); th,*_=np.linalg.lstsq(X,F3,rcond=None); print(' FT03 = a + b FT03Z:',th.round(4),'R2',1-np.var(F3-X@th)/np.var(F3))
