"""Harmonic-balance (describing-function) prediction of the level limit cycle compared with the twin.

Inputs: results/three_loop_calibration_lag3.json, results/compensator_designs.json
Outputs: results/describing_function.csv, results/he_df.csv
Paper: Fig. 4c.
"""
import numpy as np, pandas as pd, json
from common import he_stiction
from twin_three_loop import inputs3, params3, ctrl3
from calibration_objective import run3, sigrun
M,Pp,S,O,Cc=params3(); C3=json.load(open('../results/three_loop_calibration_lag3.json')); K,ALF=C3['kappa'],C3['alpha']
fs,fd=S['LCV01']['fs'],S['LCV01']['fd']
# --- numerical describing function of He model ---
Agrid=np.concatenate([np.linspace(0.36,1.5,60),np.linspace(1.52,12,120)])
def N_of_A(A,per=4000,cyc=4):
    k=np.arange(per*cyc); u=A*np.sin(2*np.pi*k/per); x=he_stiction(u,fs,fd,0,0.0,0.0)
    th=2*np.pi*k[-per:]/per; xs=x[-per:]
    b=2*np.mean(xs*np.sin(th)); a=2*np.mean(xs*np.cos(th)); return (b+1j*a)/A
NA=np.array([N_of_A(A) for A in Agrid])
# --- linear part from valve position x to controller output u (negative feedback), z = e^{jw} ---
I1=inputs3(1); al,b0,b1,b2=M['inflow']; Pm=I1['P'].mean()
g=K*(b1+b2*np.sqrt(Pm))/(1-al)     # calibrated static valve-to-flow gain (l/h per %)
c1=M['level'][1]
def G(w,kp,ki,lag):
    z=np.exp(1j*w)
    P=c1*z**-1/(1-z**-1) * g*(1-ALF)*z**-1/(1-ALF*z**-1)        # x -> level
    C=(kp*(1-z**-1)+ki)*z**-lag/(1-z**-1)                        # velocity-form PI with execution lag
    return C*P, P
def harmonic_balance(kp,ki,lag=3):
    W=np.linspace(2*np.pi/3000,2*np.pi/40,4000); best=(np.inf,None,None)
    Gw=np.array([G(w,kp,ki,lag)[0] for w in W])
    # for each A, find w that minimises |G N + 1|
    for A,Nv in zip(Agrid,NA):
        if abs(Nv)<1e-9: continue
        r=np.abs(Gw*Nv+1); i=np.argmin(r)
        if r[i]<best[0]: best=(r[i],A,W[i])
    res,A,w=best; P=G(w,kp,ki,lag)[1]; Nv=NA[np.argmin(np.abs(Agrid-A))]
    return dict(residual=res, op_amplitude=A, period_s=2*np.pi/w, level_amplitude=abs(P*Nv*A))
base=ctrl3(3); rows=[]
I=inputs3(3); J={k:v.copy() for k,v in I.items()}
for k in ['SPL','SPP','SP3']: J[k]=np.full(len(I[k]),np.median(I[k]))
_rd=json.load(open("../results/compensator_designs.json"))["retune"]
for a,b in [(1.0,1.0),(1.0,0.75),(1.0,0.5),(1.0,0.3),(1.0,0.2),(1.5,1.0),(2.0,1.0),(round(_rd[0],3),round(_rd[1],3))]:
    kp,ki=base[0]*a,base[1]*b; hb=harmonic_balance(kp,ki)
    c=base.copy(); c[0]=kp; c[1]=ki
    sims=[]
    for seed in range(3):
        out=run3(J,K,ALF,3,(True,False,False),seed,ctrl=c)   # only LCV01 sticky (single-loop DF assumption)
        L=out[0][3600:]; e=L-J['SPL'][3600:]; s=sigrun(J,out)
        sims.append((np.sqrt(2)*e.std(), s['periodL']))
    sa,sp=np.mean(sims,axis=0)
    rows.append(dict(kp_scale=a,ki_scale=b,hb_period_s=hb['period_s'],hb_level_amp_mm=hb['level_amplitude'],hb_residual=hb['residual'],twin_period_s=sp,twin_level_amp_mm=sa))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv('../results/describing_function.csv',index=False)
pd.DataFrame(dict(A=Agrid,Nre=NA.real,Nim=NA.imag)).to_csv('../results/he_df.csv',index=False)
