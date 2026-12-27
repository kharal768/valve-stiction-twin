"""Window-level counts of designs that improve both criteria in the five test windows.

Inputs: results/pub_test_runs.csv, results/daiguji_test.json, results/simc_test_runs.csv
Outputs: results/step_test_runs.csv, results/window_counts.json
Paper: Win. column of Table 6.
"""
import pandas as pd, json
import compensation_design as C3m
from twin_three_loop import inputs3
P=pd.read_csv('../results/pub_test_runs.csv')
I3,I4=inputs3(3),inputs3(4); tew=C3m.windows(I3,[0,60000])+C3m.windows(I4,[0,80000,160000]); tee=C3m.ensemble(I3,25,2)
D=json.load(open('../results/daiguji_test.json'))
s=C3m.evaluate(tew,tee,'retune',[D['kp_scale'],D['ki_scale']]).reset_index(drop=True); s['strategy']='step_response'
s.to_csv('../results/step_test_runs.csv',index=False)
S=pd.read_csv('../results/simc_test_runs.csv')
A=pd.concat([P,s,S],ignore_index=True)
m=A.groupby(['strategy','win'])[['iae','revL']].mean().reset_index(); n=m[m.strategy=='none'].set_index('win')
out={}
for st,g in m.groupby('strategy'):
    if st=='none': continue
    g=g.set_index('win'); out[st]=int(((g.iae<n.iae)&(g.revL<n.revL)).sum())
print(out); json.dump(out,open('../results/window_counts.json','w'),indent=1)
