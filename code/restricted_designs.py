"""Ki-only design restricted to Ki >= 0.57 of the installed value, and designs optimised on the kappa = 1 twin.

Inputs: none read directly.
    read by imported functions: results/twin_params.json, results/pressure_params.json,
    results/stiction_params.json, results/outflow_params.json, results/pi_oe.json,
    results/stiction_bootstrap.csv, results/three_loop_calibration_lag3.json, data/raw/train*.parquet,
    results/disturbance_model.json, results/physvalve_params.json
Outputs: results/compensator_designs.json
Paper: restricted Ki-only design (Tables 6-7).
"""
import json, numpy as np
from compensation_design import inputs3, windows, ensemble, cvar, AL0
import published_compensator_tests as PT, compensation_design
I2=inputs3(2); trw=windows(I2,[0,100000,200000])
D=json.load(open('../results/compensator_designs.json'))
def design(ens,st,space,ints,evst):
    PT.evaluate=lambda w,e,s,p: compensation_design.evaluate(w,e,evst,p)
    b=compensation_design.evaluate(trw,ens,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
    J,p=PT.optimize(trw,ens,st,space,ints,REF); print(st,round(J,3),np.round(p,3),flush=True); return [float(x) for x in p]
tre=ensemble(I2,12,1); tre1=ensemble(I2,12,1,kappa=1.0,alpha=AL0)
D['retune_ki57']=design(tre,'retune_ki57',[(1.0,1.0),(0.57,1.5)],[],'retune')
D['retune_k1']=design(tre1,'retune_k1',[(0.3,4.0),(0.05,1.5)],[],'retune')
D['retune_ki_k1']=design(tre1,'retune_ki_k1',[(1.0,1.0),(0.05,1.5)],[],'retune')
D['twomove_retune_k1']=design(tre1,'twomove_retune_k1',[(0.,1.5),(5,120),(0.3,3.),(0.3,4.0),(0.05,1.5)],[1],'twomove_retune')
json.dump(D,open('../results/compensator_designs.json','w'),indent=1); print(D)
