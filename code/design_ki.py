"""Ki-only design (Kp fixed) with the same objective and budget as the other designs.

Inputs: results/df_retune.json
Outputs: results/compensator_designs.json
Paper: Ki-only retune of Tables 6-7.
"""
import json
from compensation_design import inputs3, windows, ensemble, evaluate, cvar
from published_compensator_tests import optimize
I2=inputs3(2); trw=windows(I2,[0,100000,200000]); tre=ensemble(I2,12,1)
b=evaluate(trw,tre,'none',[]); REF=dict(iae=cvar(b.iae),revL=cvar(b.revL))
import published_compensator_tests, compensation_design
published_compensator_tests.evaluate=lambda w,e,st,p: compensation_design.evaluate(w,e,'retune',p)   # retune-type evaluation inside the optimiser
J,p=optimize(trw,tre,'retune_ki',[(1.0,1.0),(0.05,1.5)],[],REF); print('Ki-only',J,p)
D=json.load(open('../results/compensator_designs.json')); DF=json.load(open('../results/df_retune.json'))
D['retune_ki']=[1.0,float(p[1])]; D['df_retune']=[DF['kp_scale'],DF['ki_scale']]
json.dump(D,open('../results/compensator_designs.json','w'),indent=1); print(D)
