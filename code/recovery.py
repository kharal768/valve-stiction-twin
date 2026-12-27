"""600-s closed-loop recovery after interventions: twins against persistence and an exponential return.

Inputs: results/twin_params.json, results/outflow_params.json, results/attack_classification.csv,
    results/compensator_test_runs.csv
Outputs: results/valve_characteristic.csv, results/recovery_metrics.csv
Paper: Section 5.5; benchmark task T3b.
"""
import numpy as np, pandas as pd, json
from attacks import load_test
from intervention import sim3o, select, TW, PV0
from twin_three_loop import theta3, ctrl3
from common import load
R='../results'; H=600; D0=10; NSEED=8
M=json.load(open(f'{R}/twin_params.json')); O=json.load(open(f'{R}/outflow_params.json'))
al,b0,b1,b2=M['inflow']; c0,c1,c2=M['level']; ma,mb=O['ft03_a'],O['ft03_b']
def integrity(df,a,b,w=30,thr=8.0):
    L=df.P1_LIT01.values[a:b]; pred=c0+c1*df.P1_FT01Z.values[a:b]+c2*(ma+mb*df.P1_FT03Z.values[a:b])
    r=(L[w:]-L[:-w])-np.convolve(pred,np.ones(w),'valid')[:-1]; return float(np.mean(np.abs(r)>thr))
def run_from(df,t0,tw,I1):
    a,b=t0,t0+H; g=lambda c: df[c].values[a:b].astype(float)
    th=theta3(I1,tw['kappa'],tw['alpha']); c=ctrl3(3)
    x0=np.array([g('P1_LIT01')[0],g('P1_FT01Z')[0],g('P1_PIT01')[0],g('P1_FT03Z')[0],g('P1_LCV01Z')[0],g('P1_LCV01D')[0],g('P1_PCV01Z')[0],g('P1_PCV01D')[0],g('P1_FCV03Z')[0],g('P1_FCV03D')[0]])
    nz=np.array([0.17,0.0035,0.56]); nan=np.full(H,np.nan)
    runs=[sim3o(g('x1002_07_SETPOINT_OUT'),g('x1001_15_ASSIGN_OUT'),g('x1002_08_SETPOINT_OUT'),x0,th,c,nz,3,sd,nan,nan,nan,tw['vtype'],PV0) for sd in range(NSEED)]
    return np.mean([r[0] for r in runs],0),np.mean([r[1] for r in runs],0),np.max([r[3].max() for r in runs])
def score(y,yt):
    rm=lambda z: float(np.sqrt(np.mean((y-z)**2)))
    return dict(rmse_twin=rm(yt),rmse_persist=rm(np.full_like(y,y[0])),corr=float(np.corrcoef(y-y[0],yt-yt[0])[0,1]) if np.std(yt)>0 else np.nan)
if __name__=='__main__':
    D={1:load_test(1),2:load_test(2)}; I0=load(1); I1=dict(ZL=I0.P1_LCV01Z.values,P=I0.P1_PIT01.values)
    # (a) static characteristic
    d=pd.concat([D[1],D[2]]); Z=d.P1_LCV01Z.values; F=d.P1_FT01Z.values; P=np.clip(d.P1_PIT01.values,1e-3,None)
    th1=theta3(I1,1.0,None); thc=theta3(I1,TW['calibrated']['kappa'],TW['calibrated']['alpha'])
    st=lambda th,z,p: (th[10]+th[11]*z+th[12]*z*np.sqrt(p))/(1-th[9])
    rows=[]
    for lo,hi in [(5,10),(10,15),(15,20),(20,25),(25,35),(35,50),(50,70),(70,101)]:
        m=(Z>=lo)&(Z<hi)
        rows.append(dict(Z_bin=f'{lo}-{min(hi,100)}',n=int(m.sum()),F_measured=float(np.median(F[m])),F_kappa1=float(np.median(st(th1,Z[m],P[m]))),F_calibrated=float(np.median(st(thc,Z[m],P[m]))),
                         frac_normal_ops=float(np.mean((I0.P1_LCV01Z.values>=lo)&(I0.P1_LCV01Z.values<hi)))))
    S=pd.DataFrame(rows); S.to_csv(f'{R}/valve_characteristic.csv',index=False); print(S.round(2).to_string(),flush=True)
    # (b) recovery after interventions
    C=pd.read_csv(f'{R}/attack_classification.csv'); E=select(C); out=[]
    for f,ep,s,e,kind in E:
        f,ep,e=int(f),int(ep),int(e); df=D[f]; t0=e+D0
        integ=integrity(df,t0,t0+H)
        for twn,tw in TW.items():
            Lt,Pt,zmax=run_from(df,t0,tw,I1)
            yL=df.P1_LIT01.values[t0:t0+H]; yP=df.P1_PIT01.values[t0:t0+H]
            zplant=df.P1_LCV01Z.values[t0:t0+H].max()
            out.append(dict(file=f,ep=ep,kind=kind,twin=twn,integrity_flag=integ,L0_dev=float(yL[0]-df.x1002_07_SETPOINT_OUT.values[t0]),
                            Zmax_plant=float(zplant),Zmax_twin=float(zmax),**{f'L_{k}':v for k,v in score(yL,Lt).items()},**{f'P_{k}':v for k,v in score(yP,Pt).items()}))
    # normal-operation reference: random starts away from attacks
    rng=np.random.default_rng(0); lab={k:v.label.values for k,v in D.items()}
    for j in range(200):
        f=int(rng.integers(1,3)); n=len(lab[f]); t0=int(rng.integers(2000,n-H-10))
        if lab[f][t0-1200:t0+H].any(): continue
        df=D[f]
        for twn,tw in TW.items():
            Lt,Pt,zmax=run_from(df,t0,tw,I1); yL=df.P1_LIT01.values[t0:t0+H]; yP=df.P1_PIT01.values[t0:t0+H]
            out.append(dict(file=f,ep=-1,kind='normal operation',twin=twn,integrity_flag=integrity(df,t0,t0+H),L0_dev=float(yL[0]-df.x1002_07_SETPOINT_OUT.values[t0]),
                            Zmax_plant=float(df.P1_LCV01Z.values[t0:t0+H].max()),Zmax_twin=float(zmax),**{f'L_{k}':v for k,v in score(yL,Lt).items()},**{f'P_{k}':v for k,v in score(yP,Pt).items()}))
    Q=pd.DataFrame(out); Q['L_skill']=1-Q.L_rmse_twin/Q.L_rmse_persist; Q['P_skill']=1-Q.P_rmse_twin/Q.P_rmse_persist
    Q.to_csv(f'{R}/recovery_metrics.csv',index=False)
    pd.set_option('display.width',250)
    q=Q[Q.twin=='calibrated']; print(q[q.kind!='normal operation'][['file','ep','kind','integrity_flag','L0_dev','Zmax_plant','L_rmse_twin','L_rmse_persist','L_corr','P_skill']].round(2).to_string())
    Q['group']=np.where(Q.kind=='normal operation','normal operation',np.where(Q.Zmax_plant<=30,'intervention, valve <=30%','intervention, valve >30%'))
    ok=Q[Q.integrity_flag<0.05]
    print(ok.groupby(['twin','group']).agg(n=('L_skill','size'),L_skill_med=('L_skill','median'),L_corr_med=('L_corr','median'),L_win=('L_skill',lambda x: np.mean(x>0)),P_skill_med=('P_skill','median')).round(2))
    # (c) valve range of the designs
    T=pd.read_csv(f'{R}/compensator_test_runs.csv') if 'zmax' in open(f'{R}/compensator_test_runs.csv').readline() else None
def exp_baseline(Q,D):
    """oracle-tuned baseline: y(t)=SP(t)+(y0-SP0)exp(-t/tau), tau chosen to minimise the median RMSE over the episodes"""
    eps=Q[(Q.twin=='calibrated')&(Q.kind!='normal operation')&(Q.integrity_flag<0.05)][['file','ep']].values
    C=pd.read_csv(f'{R}/attack_classification.csv').set_index(['file','ep'])
    best=None
    for tau in [30,60,90,120,180,240,300,450,600,900]:
        rm=[]
        for f,ep in eps:
            df=D[int(f)]; t0=int(C.loc[(f,ep),'end'])+D0; y=df.P1_LIT01.values[t0:t0+H]; sp=df.x1002_07_SETPOINT_OUT.values[t0:t0+H]
            yb=sp+(y[0]-sp[0])*np.exp(-np.arange(H)/tau); rm.append(np.sqrt(np.mean((y-yb)**2)))
        if best is None or np.median(rm)<best[0]: best=(np.median(rm),tau,rm)
    return best,eps
if __name__=='__main__':
    (med,tau,rm),eps=exp_baseline(Q,D); key={(int(f),int(e)):r for (f,e),r in zip(eps,rm)}
    Q['L_rmse_exp']=[key.get((int(f),int(e)),np.nan) for f,e in zip(Q.file,Q.ep)]; Q['L_skill_exp']=1-Q.L_rmse_twin/Q.L_rmse_exp
    Q.to_csv(f'{R}/recovery_metrics.csv',index=False); print('best exp tau',tau)
    ok=Q[(Q.integrity_flag<0.05)&(Q.kind!='normal operation')]
    print(ok.groupby('twin').agg(n=('L_skill','size'),rmse_twin=('L_rmse_twin','median'),rmse_persist=('L_rmse_persist','median'),rmse_exp=('L_rmse_exp','median'),
          skill_persist=('L_skill','median'),win_persist=('L_skill',lambda x:int(np.sum(x>0))),skill_exp=('L_skill_exp','median'),win_exp=('L_skill_exp',lambda x:int(np.sum(x>0))),
          corr=('L_corr','median'),P_skill=('P_skill','median'),P_win=('P_skill',lambda x:int(np.sum(x>0)))).round(2).to_string())
    nm=Q[Q.kind=='normal operation']; print('normal operation:'); print(nm.groupby('twin').agg(n=('L_skill','size'),skill=('L_skill','median'),win=('L_skill',lambda x:np.mean(x>0)),corr=('L_corr','median')).round(2))
