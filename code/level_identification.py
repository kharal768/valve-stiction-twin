"""Output-error identification of the tank mass balance (Eq. 4).

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet, results/stiction_params.json
Outputs: results/twin_params.json
Paper: Section 4.2.
"""
import numpy as np, json
from numba import njit
from scipy.optimize import least_squares
from common import load
from twin import sim_inflow
@njit(cache=True)
def lv(F1,F3,L,c0,c1,c2,W):
    n=L.shape[0]; Ls=np.empty(n)
    for k in range(n):
        if k%W==0: Ls[k]=L[k]
        else: Ls[k]=Ls[k-1]+c0+c1*F1[k-1]+c2*F3[k-1]
    return Ls
M=json.load(open('../results/twin_params.json'))
df=load(1); L=df['P1_LIT01'].values; F1=df['P1_FT01Z'].values; F3=df['P1_FT03'].values
r=least_squares(lambda c: (lv(F1,F3,L,c[0],c[1],c[2],600)-L)[::2], M['level'], x_scale='jac'); c=r.x
print('OE level params',c,' (regression was',M['level'],')')
for i in [2,3,4]:
    d=load(i); Ls=lv(d['P1_FT01Z'].values,d['P1_FT03'].values,d['P1_LIT01'].values,*c,600); Lr=lv(d['P1_FT01Z'].values,d['P1_FT03'].values,d['P1_LIT01'].values,*M['level'],600)
    y=d['P1_LIT01'].values; print('file',i,'600s free-run rmse OE',np.sqrt(np.mean((Ls-y)**2)).round(3),' regression',np.sqrt(np.mean((Lr-y)**2)).round(3))
M['level_regression']=M['level']; M['level']=c.tolist(); M['pi_regression']=M['pi']; M['pi']=[0.16837,0.00455,0.89103]
json.dump(M,open('../results/twin_params.json','w'),indent=1)
