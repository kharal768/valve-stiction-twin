"""Window-to-window spread of the identified level-controller gains.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet, data/raw_old/hai-21.03_train1.csv.gz,
    data/raw_old/hai-22.04_train1-2.csv
Outputs: results/kp_spread_2305.csv
Paper: predictive intervals of Table 9.
"""
import numpy as np, pandas as pd
from common import load
from releases import pi_fit
rows=[]
for i in [1,2,3,4]:
    df=load(i); e=(df['x1002_07_SETPOINT_OUT']-df['P1_LIT01']).values.astype(float)
    for s0 in range(0,len(e)-43200+1,43200):
        sl=slice(s0,s0+43200); p=pi_fit(e[sl],df['P1_FCV03D'].values.astype(float)[sl],df['P1_LCV01D'].values.astype(float)[sl],True)
        rows.append(dict(file=i,start_h=s0/3600,**p))
R=pd.DataFrame(rows); R.to_csv('../results/kp_spread_2305.csv',index=False)
print(R.round(5).to_string()); print('Kp mean %.4f sd %.4f (cv %.1f%%); Ki mean %.5f sd %.5f (cv %.1f%%); Kf mean %.3f sd %.3f'%(R.kp.mean(),R.kp.std(),100*R.kp.std()/R.kp.mean(),R.ki.mean(),R.ki.std(),100*R.ki.std()/R.ki.mean(),R.kf.mean(),R.kf.std()))
