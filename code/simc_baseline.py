"""SIMC tuning for the integrating level loop, default and tuned closed-loop time constant.

Inputs: results/compensator_test_runs.csv
Outputs: results/simc_grid.csv, results/simc_test_runs.csv, results/simc_test.json
Paper: SIMC rows of Tables 6-7.
"""
from common import lcv01_scenarios
# Standard-tuning baseline: SIMC PI rules for an integrating process (Skogestad, J. Process Control 13 (2003) 291-309),
# computed from the identified (kappa = 1) model without stick-slip: integrating gain k' = c1 * g (g: steady valve-to-flow
# gain at the mean pressure of file 1), effective delay theta = controller lag + half the flow lag (half rule).
# Kc = 1/(k'(tau_c + theta)), tau_I = 4(tau_c + theta). tau_c = theta is the SIMC default ('tight'); tau_c is also chosen
# on the design file (file 2) with the design objective over a grid (tau_c/theta = 1 ... 30), i.e. with the same
# design data as every other design. Both are scored on the 125 test runs and on the alternative twins and valve-health conditions.
import numpy as np, pandas as pd, json
import compensation_design as C3m, compensation_two_loop as C2m, published_compensator_tests as PT
from twin_three_loop import params3, ctrl3, inputs3, theta3
M,Pp,S,O,Cc=params3(); a,b0,b1,b2=M['inflow']; c1=M['level'][1]
P=inputs3(1)['P'].mean(); g=(b1+b2*np.sqrt(P))/(1-a); kpr=c1*g; tau=-1/np.log(a); theta=3+tau/2
c=ctrl3(3); Kp0,Ki0=c[0],c[1]
def scales(f):
    tc=f*theta; Kc=1/(kpr*(tc+theta)); tI=4*(tc+theta); return [Kc/Kp0,(Kc/tI)/Ki0]
I2=inputs3(2); trw=C3m.windows(I2,[0,100000,200000]); tre=C3m.ensemble(I2,12,1)
b=C3m.evaluate(trw,tre,'none',[]); REF=dict(iae=C3m.cvar(b.iae),revL=C3m.cvar(b.revL))
grid=[]
for f in [1,2,3,5,8,12,16,20,30]:
    p=scales(f); d=C3m.evaluate(trw,tre,'retune',p); J=C3m.cvar(d.iae)/REF['iae']+0.5*C3m.cvar(d.revL)/REF['revL']
    grid.append(dict(tc_over_theta=f,kp=p[0],ki=p[1],J=J)); print(grid[-1],flush=True)
G=pd.DataFrame(grid); G.to_csv('../results/simc_grid.csv',index=False); fb=float(G.loc[G.J.idxmin(),'tc_over_theta'])
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000]); tee=C3m.ensemble(I3,25,2)
n0=pd.read_csv('../results/compensator_test_runs.csv'); n0=n0[n0.strategy=='none'].reset_index(drop=True)
ens_u=C3m.ensemble(I3,10,5,kappa=1.0,alpha=C3m.AL0)
I2a=C2m.inputs(3); I2b=C2m.inputs(4); tw2=C2m.windows(I2a,[0,60000])+C2m.windows(I2b,[0,80000,160000]); ens2=C2m.ensemble(I2a,10,5)
pvs=PT.pv_ens(len(tee),5); th0=theta3(I3,C3m.K,C3m.A)
def scen(fs,fd,n=5,seed=7):
    rng=np.random.default_rng(seed); out=[]
    for j in range(n): th=th0.copy(); th[0]=fs; th[1]=fd; out.append((th,int(rng.integers(1e9))))
    return out
out={}; runs=[]
for name,f in [('simc_tight',1.0),('simc_tuned',fb)]:
    p=scales(f); d=C3m.evaluate(tew,tee,'retune',p).reset_index(drop=True); d['strategy']=name; runs.append(d)
    wins=[bool((d[d.win==k].iae.mean()<n0[n0.win==k].iae.mean()) and (d[d.win==k].revL.mean()<n0[n0.win==k].revL.mean())) for k in range(5)]
    r=dict(tc_over_theta=f,kp_scale=p[0],ki_scale=p[1],iae=float(d.iae.mean()),d_iae=float(100*(d.iae.mean()/n0.iae.mean()-1)),
           win_range=[float(100*(d[d.win==k].iae.mean()/n0[n0.win==k].iae.mean()-1)) for k in range(5)],
           revL=float(d.revL.mean()),d_rev=float(100*(d.revL.mean()/n0.revL.mean()-1)),travel=float(d.travelL.mean()),iaeP=float(d.iaeP.mean()),
           n_both=int(((d.iae<n0.iae)&(d.revL<n0.revL)).sum()),windows_both=int(sum(wins)))
    for cn,fn in [('kappa1',lambda: C3m.evaluate(tew,ens_u,'retune',p)),('2loop',lambda: C2m.evaluate(tw2,ens2,'retune',p)),
                  ('physics',lambda: PT.evaluate(tew,tee,'retune',p,vtype=1,pvs=pvs)),('as identified',lambda: C3m.evaluate(tew,scen(*lcv01_scenarios()['as identified']),'retune',p)),
                  ('repaired',lambda: C3m.evaluate(tew,scen(0.0,0.0),'retune',p)),('degraded',lambda: C3m.evaluate(tew,scen(*lcv01_scenarios()['degraded']),'retune',p))]:
        e=fn(); r[cn]=[float(e.iae.mean()),float(e.revL.mean())]
    out[name]=r; print(name,r,flush=True)
pd.concat(runs).to_csv('../results/simc_test_runs.csv',index=False)
json.dump(dict(theta=theta,k_int=kpr,tau_flow=tau,**out),open('../results/simc_test.json','w'),indent=1)
