"""Labels attack episodes in the HAI 23.05 test files (overrides, set-point excursion, falsified windows).

Inputs: data/test/hai-test*.csv, data/test/label-test*.csv, results/pi_oe.json, results/outflow_params.json
Outputs: results/attack_classification.csv, data/raw/test*.parquet (cache of the attack-file columns used)
Paper: Section 5.5.
"""
import numpy as np, pandas as pd, json, sys, os
from paths import DATA
R='../results'; T=DATA+'/test'; RAW=DATA+'/raw'
TAGS=['x1002_07_SETPOINT_OUT','x1001_15_ASSIGN_OUT','x1002_08_SETPOINT_OUT','P1_LIT01','P1_PIT01','P1_FT01Z','P1_FT03Z','P1_FT03',
      'P1_LCV01Z','P1_LCV01D','P1_PCV01Z','P1_PCV01D','P1_FCV03Z','P1_FCV03D']
def load_test(i):
    p=f'{RAW}/test{i}.parquet'
    if not os.path.exists(p):
        d=pd.read_csv(f'{T}/hai-test{i}.csv',usecols=['timestamp']+TAGS); l=pd.read_csv(f'{T}/label-test{i}.csv')
        assert len(d)==len(l)
        t0=pd.to_datetime(d.timestamp.iloc[[0,-1]]).dt.floor('min').values; t1=pd.to_datetime(l.timestamp.iloc[[0,-1]],format='mixed').dt.floor('min').values
        assert (t0==t1).all(), 'label/time mismatch'          # label-test2 stores minute-rounded stamps; rows align by position
        d['label']=l.label.values; d.to_parquet(p)
    return pd.read_parquet(p)
def episodes(lab):
    x=np.r_[0,lab,0]; s=np.where(np.diff(x)==1)[0]; e=np.where(np.diff(x)==-1)[0]; return list(zip(s,e))
def pi_track(e,ff,D,kp,ki,kf,lag,s0,n):
    """velocity PI started from the recorded demand at s0, run on recorded error for n samples"""
    out=np.empty(n); out[0]=D[s0]
    for j in range(1,n):
        k=s0+j; out[j]=min(max(out[j-1]+kp*(e[k-lag]-e[k-lag-1])+ki*e[k-lag]+kf*(ff[k-lag]-ff[k-lag-1]),0),100)
    return out
def classify(df):
    C=json.load(open(f'{R}/pi_oe.json')); O=json.load(open(f'{R}/outflow_params.json'))
    g=lambda c: df[c].values.astype(float)
    loops={'LCV01':('P1_LIT01','x1002_07_SETPOINT_OUT','P1_LCV01D','P1_LCV01Z',C['level']['kp'],C['level']['ki'],C['level']['kf'],3,'P1_FCV03D'),
           'PCV01':('P1_PIT01','x1001_15_ASSIGN_OUT','P1_PCV01D','P1_PCV01Z',C['pressure']['kp'],C['pressure']['ki'],0.,1,None),
           'FCV03':('P1_FT03Z','x1002_08_SETPOINT_OUT','P1_FCV03D','P1_FCV03Z',O['kp'],O['ki'],0.,1,None)}
    rows=[]
    for k,(s,e) in enumerate(episodes(df.label.values)):
        r=dict(ep=k+1,start=int(s),end=int(e),dur=int(e-s))
        for v,(pv,sp,dd,zz,kp,ki,kf,lag,ff) in loops.items():
            E=g(sp)-g(pv); D=g(dd); F=g(ff) if ff else np.zeros_like(E); Z=g(zz)
            n=e-s+120; tr=pi_track(E,F,D,kp,ki,kf,lag,s-1,n); seg=slice(s-1,s-1+n)
            r[f'{v}_cvdev']=float(np.max(np.abs(D[seg]-tr)))                        # departure from PI law (%)
            r[f'{v}_pre_cvdev']=float(np.max(np.abs(D[s-600:s-600+n]-pi_track(E,F,D,kp,ki,kf,lag,s-600,n))))  # same, before attack
            r[f'{v}_ZtracksD']=float(np.corrcoef(D[seg],Z[seg])[0,1]) if D[seg].std()>0 else np.nan
            p=g(pv)[s:e]; r[f'{pv}_frozen']=float(np.mean(np.abs(np.diff(p))<1e-9))
            spv=g(sp); r[f'{v}_spexc']=float(np.max(np.abs(spv[s:e]-spv[s-1])))
        rows.append(r)
    return pd.DataFrame(rows)
if __name__=='__main__':
    out=[]
    for i in [1,2]:
        df=load_test(i); c=classify(df); c.insert(0,'file',i); out.append(c)
    C=pd.concat(out); C.to_csv(f'{R}/attack_classification.csv',index=False)
    pd.set_option('display.width',260); pd.set_option('display.max_columns',40); print(C.round(2).to_string())
