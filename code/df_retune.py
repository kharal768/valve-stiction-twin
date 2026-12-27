"""Twin-free describing-function (DF) retuning after Ale Mohammad and Huang (2012).

Inputs: none read directly.
    read by imported functions: results/twin_params.json, results/pressure_params.json,
    results/stiction_params.json, results/outflow_params.json, results/pi_oe.json, data/raw/train*.parquet
Outputs: results/df_retune_grid.csv, results/df_retune.json
Paper: DF retune row of Tables 6-7.
"""
import numpy as np, pandas as pd, json, sys
from common import he_stiction
from twin_three_loop import inputs3, params3, ctrl3
M,Pp,S,O,Cc=params3(); fs,fd=S['LCV01']['fs'],S['LCV01']['fd']
Agrid=np.concatenate([np.linspace(0.36,1.5,60),np.linspace(1.52,12,120)])
def N_of_A(A,per=4000,cyc=4):
    k=np.arange(per*cyc); u=A*np.sin(2*np.pi*k/per); x=he_stiction(u,fs,fd,0,0.0,0.0)
    th=2*np.pi*k[-per:]/per; xs=x[-per:]; b=2*np.mean(xs*np.sin(th)); a=2*np.mean(xs*np.cos(th)); return (b+1j*a)/A
NA=np.array([N_of_A(A) for A in Agrid])
I1=inputs3(1); al,b0,b1,b2=M['inflow']; Pm=I1['P'].mean(); g=(b1+b2*np.sqrt(Pm))/(1-al); c1=M['level'][1]
W=np.linspace(2*np.pi/3000,2*np.pi/40,3000); z=np.exp(1j*W)
Pw=c1*z**-1/(1-z**-1)*g*(1-al)*z**-1/(1-al*z**-1)
def hb(kp,ki,lag=3):
    Gw=(kp*(1-z**-1)+ki)*z**-lag/(1-z**-1)*Pw
    R=np.abs(Gw[None,:]*NA[:,None]+1); i,j=np.unravel_index(np.argmin(R),R.shape)
    return dict(res=R[i,j],A=Agrid[i],T=2*np.pi/W[j],amp=abs(Pw[j]*NA[i]*Agrid[i]))
if __name__=='__main__':
    base=ctrl3(3); h0=hb(base[0],base[1]); J0=(2*h0['amp']/np.pi, 2*3600/h0['T'])
    rows=[]
    for a in np.round(np.arange(0.5,3.01,0.25),2):
        for b in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.75,1.0,1.25,1.5]:
            h=hb(base[0]*a,base[1]*b); iae=2*h['amp']/np.pi; rev=2*3600/h['T']
            rows.append(dict(kp_scale=a,ki_scale=b,res=h['res'],amp=h['amp'],T=h['T'],J=iae/J0[0]+0.5*rev/J0[1]))
    G=pd.DataFrame(rows); G.to_csv('../results/df_retune_grid.csv',index=False)
    ok=G[G.res<0.05]; best=ok.loc[ok.J.idxmin()]; print('installed HB',h0); print('DF-retune choice',best.to_dict())
    json.dump(dict(kp_scale=float(best.kp_scale),ki_scale=float(best.ki_scale),hb=best.to_dict()),open('../results/df_retune.json','w'),indent=1)
