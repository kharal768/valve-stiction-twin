"""Alternative calibration knobs (controller or friction parameters instead of kappa) and their effect on the designs.

Inputs: results/three_loop_calibration_lag3.json, results/compensator_designs.json
Outputs: results/alt_calibration.json, results/alt_calibration_designs.csv
Paper: Supplementary Table S15; Section 5.3.
"""
import fast_autocorr
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
from scipy.stats import kendalltau
from calibration_objective import sig3, sigrun, KEYS
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, noise3, params3
from controller_identification import replay
from common import load
import compensation_design as C3m
M,Pp,S,O,C=params3(); AL0=M['inflow'][0]; SL=S['LCV01']; N=100000; SEEDS=range(4)
I1=inputs3(1)
TGT=sig3(I1['L'][:N],I1['SPL'][:N],I1['P'][:N],I1['SPP'][:N],I1['ZL'][:N],I1['ZP'][:N],I1['Z3'][:N],I1['DL'][:N])
def twin(knob,s,alpha,kappa=1.0,I=I1):
    th=theta3(I,kappa,alpha).copy(); c=ctrl3(3).copy()
    if knob=='ki': c[1]*=s
    elif knob=='kp': c[0]*=s
    elif knob=='kpki': c[0]*=s; c[1]*=s
    elif knob=='fs': th[0]=SL['fs']*s; th[1]=SL['fd']*s
    return th,c
def obj(knob,x):
    s,a=float(np.exp(x[0])),float(1/(1+np.exp(-x[1]))); th,c=twin(knob,s,a,1.0 if knob!='kappa' else s); v=[]
    for sd in SEEDS:
        out=sim3(I1['SPL'][:N],I1['SPP'][:N],I1['SP3'][:N],x03(I1),th,c,np.zeros(4),noise3(I1),3,sd)
        z=sigrun(I1,out,N); q=sum(abs(np.log((z[k]+1e-6)/(TGT[k]+1e-6))) for k in KEYS if np.isfinite(z[k])); v.append(q if np.isfinite(q) else 1e6)
    return float(np.mean(v))
def calibrate(knob):
    best=None
    for s0 in [0.3,0.5,0.8,1.0,1.3,2.0,3.0]:
        for a0 in [0.5,0.8,0.9,0.95]:
            v=obj(knob,[np.log(s0),np.log(a0/(1-a0))])
            if best is None or v<best[0]: best=(v,s0,a0)
    r=minimize(lambda x: obj(knob,x),[np.log(best[1]),np.log(best[2]/(1-best[2]))],method='Nelder-Mead',options=dict(maxiter=80,xatol=1e-3,fatol=1e-3))
    return float(np.exp(r.x[0])),float(1/(1+np.exp(-r.x[1]))),float(r.fun)
def replay_r2(knob,s):
    lv=C['level']; kp,ki,kf=lv['kp'],lv['ki'],lv['kf']
    if knob=='ki': ki*=s
    elif knob=='kp': kp*=s
    elif knob=='kpki': kp*=s; ki*=s
    out=[]
    for i in [2,3,4]:
        df=load(i); e=(df['x1002_07_SETPOINT_OUT']-df['P1_LIT01']).values.astype(float); D=df['P1_LCV01D'].values.astype(float); f=df['P1_FCV03D'].values.astype(float)
        Ds=replay(e,f,D,kp,ki,kf,600,lv['lag']); out.append(1-np.var(Ds-D)/np.var(D))
    return float(np.mean(out))
if __name__=='__main__':
    cal=dict(kappa=dict(s=C3m.K,alpha=C3m.A,obj=json.load(open('../results/three_loop_calibration_lag3.json'))['obj']))
    cal['uncalibrated']=dict(s=1.0,alpha=AL0,obj=obj('ki',[0.0,np.log(AL0/(1-AL0))]))
    for knob in ['ki','kp','kpki','fs']:
        s,a,f=calibrate(knob); cal[knob]=dict(s=s,alpha=a,obj=f); print(knob,cal[knob],flush=True)
    for knob in ['ki','kp','kpki']: cal[knob]['replay_R2']=replay_r2(knob,cal[knob]['s'])
    cal['replay_R2_identified']=replay_r2('none',1.0)
    json.dump(cal,open('../results/alt_calibration.json','w'),indent=1)
    # ranking test: fixed designs (from the kappa-calibrated twin) on each calibrated twin, same test windows/ensemble protocol
    D=json.load(open('../results/compensator_designs.json'))
    I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000])
    rows=[]
    for knob in ['kappa','ki','kp','kpki','fs']:
        s,a=cal[knob]['s'],cal[knob]['alpha']; th0,c0=twin(knob,s,a,s if knob=='kappa' else 1.0,I3)
        rng=np.random.default_rng(9); ens=[]
        sc=s if knob=='fs' else 1.0
        for j in range(10):
            th=th0.copy(); th[0]=sc*rng.uniform(0.55,0.85); th[1]=sc*rng.uniform(0.10,min(0.30,th[0]/sc))
            th[3]=rng.uniform(0.55,0.80); th[4]=rng.uniform(0.05,min(0.25,th[3])); th[6]=rng.uniform(0.40,0.60); th[7]=rng.uniform(0.0,min(0.25,th[6]))
            ens.append((th,int(rng.integers(1e9))))
        base=None
        for st,p in D.items():
            d=C3m.evaluate(tew,ens,st,p,base=c0)
            if st=='none': base=d
            rows.append(dict(twin=knob,strategy=st,iae=d.iae.mean(),revL=d.revL.mean(),d_iae_pct=100*(d.iae.mean()/base.iae.mean()-1),d_rev_pct=100*(d.revL.mean()/base.revL.mean()-1),
                             n_both=int(((d.iae.values<base.iae.values)&(d.revL.values<base.revL.values)).sum()),n=len(d)))
        print(pd.DataFrame([r for r in rows if r['twin']==knob]).round(3).to_string(),flush=True)
    R=pd.DataFrame(rows); R.to_csv('../results/alt_calibration_designs.csv',index=False)
    ref=R[R.twin=='kappa'].set_index('strategy').iae; tau={}
    for knob in ['ki','kp','kpki','fs']:
        x=R[R.twin==knob].set_index('strategy').iae.loc[ref.index]; tau[knob]=float(kendalltau(ref.values,x.values)[0])
    cal['kendall_tau_iae_vs_kappa_twin']=tau; json.dump(cal,open('../results/alt_calibration.json','w'),indent=1); print(tau)
