"""Identifies controllers and valve parameters of HAI releases 21.03 and 22.04.

Inputs: data/raw_old/hai-21.03_train1.csv.gz, data/raw_old/hai-22.04_train1.csv,
    data/raw_old/hai-22.04_train2.csv
Outputs: results/releases_comparison.csv
Paper: Table 8.
"""
from common import slips_per_hour
from paths import DATA
import numpy as np, pandas as pd, json, sys
from scipy.optimize import least_squares
from controller_identification import replay
from stiction_identification import fit as smm_fit, feats, MOVE
from common import count_reversals, load
OLD=DATA+'/raw_old'
def load_old(tag):
    if tag=='21.03': df=pd.read_csv(f'{OLD}/hai-21.03_train1.csv.gz')
    else: df=pd.concat([pd.read_csv(f'{OLD}/hai-22.04_train{i}.csv') for i in (1,2)],ignore_index=True)
    return df.rename(columns={'P1_B3004':'SPL','P1_B2016':'SPP','P1_B3005':'SP3'})
def load_new():
    df=pd.concat([load(i) for i in (1,2,3,4)],ignore_index=True)
    return df.rename(columns={'x1002_07_SETPOINT_OUT':'SPL','x1001_15_ASSIGN_OUT':'SPP','x1002_08_SETPOINT_OUT':'SP3'})
def pi_fit(e,ff,D,with_ff):
    best=None
    for lag in [0,1,2,3,4]:
        r=least_squares(lambda c:(replay(e,ff,D,c[0],c[1],c[2] if with_ff else 0.,600,lag)-D)[::2],[0.1,0.005,0.5] if with_ff else [1.,0.1],x_scale='jac')
        rm=np.sqrt(np.mean(r.fun**2))
        if best is None or rm<best[0]: best=(rm,lag,r.x)
    rm,lag,c=best; Ds=replay(e,ff,D,c[0],c[1],c[2] if with_ff else 0.,600,lag)
    return dict(kp=c[0],ki=c[1],kf=c[2] if with_ff else 0.,lag=lag,R2=1-np.var(Ds-D)/np.var(D))
if __name__=='__main__':
    rows=[]
    for tag in ['21.03','22.04','23.05']:
        df=load_new() if tag=='23.05' else load_old(tag)
        n=min(len(df),300000); df=df.iloc[:n]
        g=lambda c: df[c].values.astype(float)
        r=dict(release=tag,hours=n/3600)
        for loop,(sp,pv,dd,ff) in {'L':('SPL','P1_LIT01','P1_LCV01D','P1_FCV03D'),'P':('SPP','P1_PIT01','P1_PCV01D',None),'F':('SP3','P1_FT03Z','P1_FCV03D',None)}.items():
            e=g(sp)-g(pv); f=g(ff) if ff else np.zeros(n)
            p=pi_fit(e[:100000],f[:100000],g(dd)[:100000],ff is not None)
            r.update({f'{loop}_{k}':v for k,v in p.items()})
            r[f'{loop}_sp_mean']=g(sp).mean(); r[f'{loop}_sp_std']=g(sp).std(); r[f'{loop}_iae']=np.abs(e).mean(); r[f'{loop}_estd']=e.std()
        for v in ['LCV01','PCV01','FCV03']:
            d=g(f'P1_{v}D')[:43200]; z=g(f'P1_{v}Z')[:43200]
            b_=smm_fit(d,z); fs,fd=b_[1],b_[2]; r[f'{v}_fs']=fs; r[f'{v}_fd']=fd
            H=len(g(f'P1_{v}Z'))/3600; r[f'{v}_slips_h']=slips_per_hour(g(f'P1_{v}Z')); r[f'{v}_rev_h']=count_reversals(g(f'P1_{v}Z'),MOVE)/H
        e=g('SPL')-g('P1_LIT01'); x=(e-e.mean())[:40000]; ac=np.correlate(x,x,'full')[len(x)-1:]; ac/=ac[0]
        from scipy.signal import find_peaks
        pk,_=find_peaks(ac[60:2000],height=0.05); r['L_period']=float(pk[0]+60) if len(pk) else np.nan
        rows.append(r); print({k:(round(v,5) if isinstance(v,float) else v) for k,v in r.items()},flush=True)
    pd.DataFrame(rows).to_csv('../results/releases_comparison.csv',index=False)
