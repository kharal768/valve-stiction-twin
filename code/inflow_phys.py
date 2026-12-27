"""Identifies the orifice-type inflow law of Eq. (3) from logged positions and pressure.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet, results/stiction_params.json
Outputs: results/twin_params.json
Paper: Eq. (3); Section 4.2.
"""
import numpy as np, json
from scipy.optimize import least_squares
from common import load
from twin import sim_inflow
M=json.load(open('../results/twin_params.json'))
df=load(1); Z=df['P1_LCV01Z'].values; P=df['P1_PIT01'].values; F=df['P1_FT01Z'].values
n=40000
res=lambda th: (sim_inflow(Z[:n],P[:n],F[0],th[0],th[1],0.0,th[2])-F[:n])[::5]
r=least_squares(res,[0.05,10.,3.],bounds=([0,-100,0],[0.99,100,100]))
al,b0,b2=r.x; print('orifice-form inflow alpha,b0,b2',r.x)
for i in [1,2,3,4]:
    d=load(i); Fs=sim_inflow(d['P1_LCV01Z'].values,d['P1_PIT01'].values,d['P1_FT01Z'].values[0],al,b0,0.,b2)
    Fo=sim_inflow(d['P1_LCV01Z'].values,d['P1_PIT01'].values,d['P1_FT01Z'].values[0],*M['inflow'])
    y=d['P1_FT01Z'].values; print('file',i,'R2 orifice',round(1-np.var(Fs-y)/np.var(y),3),' R2 unconstrained',round(1-np.var(Fo-y)/np.var(y),3))
M['inflow_unconstrained']=M['inflow']; M['inflow']=[float(al),float(b0),0.0,float(b2)]
json.dump(M,open('../results/twin_params.json','w'),indent=1)
