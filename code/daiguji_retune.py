"""Step-response retuning baseline after Daiguji and Yamashita (2024).

Inputs: results/compensator_test_runs.csv
Outputs: results/daiguji_grid.csv, results/daiguji_test.json
Paper: step-response retune row of Table 6.
"""
import numpy as np, pandas as pd, json
import compensation_design as C3m
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, NOC
I2=inputs3(2); s0=3600; n=1200+3600
w={k:(np.full(n,v[s0]) if k in ('SPL','SPP','SP3') else v[s0:s0+n]) for k,v in I2.items()}
w['SPL']=w['SPL'].copy(); w['SPL'][1200:]+=5.0
th=theta3(I2,1.0,C3m.AL0); base=ctrl3(3); x0=x03(w); nz=np.zeros(3)
def J(kp,ki):
    c=base.copy(); c[0]*=kp; c[1]*=ki
    L=sim3(w['SPL'],w['SPP'],w['SP3'],x0,th,c,NOC,nz,3,0)[0]
    e=w['SPL'][1200:]-L[1200:]; reach=np.argmax(e<=0) if (e<=0).any() else len(e)
    und=max(0.0,e[reach:].max()) if reach<len(e) else e.max()
    return np.abs(e).mean()+und, np.abs(e).mean(), und
G=[(kp,ki)+J(kp,ki) for kp in np.geomspace(0.3,4.0,20) for ki in np.geomspace(0.05,1.5,20)]
G=pd.DataFrame(G,columns=['kp','ki','J','iae_step','undershoot']); G.to_csv('../results/daiguji_grid.csv',index=False)
b=G.loc[G.J.idxmin()]; inst=J(1.0,1.0)
print('installed step J/iae/und',np.round(inst,3)); print('chosen',b.round(3).to_dict())
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000]); tee=C3m.ensemble(I3,25,2)
d=C3m.evaluate(tew,tee,'retune',[b.kp,b.ki]); base_runs=pd.read_csv('../results/compensator_test_runs.csv'); n0=base_runs[base_runs.strategy=='none'].reset_index(drop=True)
d=d.reset_index(drop=True); both=int(((d.iae<n0.iae)&(d.revL<n0.revL)).sum())
out=dict(kp_scale=float(b.kp),ki_scale=float(b.ki),iae=float(d.iae.mean()),d_iae_pct=float(100*(d.iae.mean()/n0.iae.mean()-1)),
         revL=float(d.revL.mean()),d_rev_pct=float(100*(d.revL.mean()/n0.revL.mean()-1)),travel=float(d.travelL.mean()),iaeP=float(d.iaeP.mean()),n_both=both,
         win_range=[float(100*(d[d.win==k].iae.mean()/n0[n0.win==k].iae.mean()-1)) for k in range(5)])
json.dump(out,open('../results/daiguji_test.json','w'),indent=1); print(out)
