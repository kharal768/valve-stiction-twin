"""Replays the attack-induced interventions: measured inflow against the identified and calibrated flow laws.

Inputs: results/physvalve_params.json, results/attack_classification.csv
Outputs: results/intervention_metrics.csv, results/intervention_traces.json
Paper: Section 5.5; Supplementary Table S14.
"""
import numpy as np, pandas as pd, json, sys
from numba import njit
from twin_two_loop import stick
from physics_valve import pv_step
from twin_three_loop import theta3, ctrl3
from attacks import load_test, episodes
from compensation_design import K, A
R='../results'; PRE=300; POST=900; NSEED=8
PV=json.load(open(f'{R}/physvalve_params.json')); PV0=np.array([PV['fs'],PV['fc'],PV['zeta'],PV['taup']])
@njit(cache=True)
def sim3o(SPL,SPP,SP3,x0,th,ctrl,noise,lagL,seed,OL,OP,O3,vtype,pv):
    """three-loop twin with valve-command overrides OL/OP/O3 (NaN = controller output is applied)"""
    np.random.seed(seed)
    (fsL,fdL,offL,fsP,fdP,offP,fs3,fd3,off3,al,b0,b1,b2,c0,c1,c2,pa,pg0,pg1,pg2,oa,oh0,oh1,oh2,oh3,ma,mb)=th
    kpL,kiL,kfL,kpP,kiP,kp3,ki3,dbL=ctrl
    n=SPL.shape[0]
    L=np.zeros(n);P=np.zeros(n);F=np.zeros(n);G=np.zeros(n);ZL=np.zeros(n);ZP=np.zeros(n);Z3=np.zeros(n);DL=np.zeros(n);DP=np.zeros(n);D3=np.zeros(n)
    L[0],F[0],P[0],G[0],ZL[0],DL[0],ZP[0],DP[0],Z3[0],D3[0]=x0
    zl=ZL[0]-offL; zp=ZP[0]-offP; z3=Z3[0]-off3; pst=np.array([zl,zl,0.0])
    EL=np.zeros(n); EP=np.zeros(n); E3=np.zeros(n)
    for k in range(1,n):
        EL[k-1]=SPL[k-1]-(L[k-1]+noise[0]*np.random.randn())
        EP[k-1]=SPP[k-1]-(P[k-1]+noise[1]*np.random.randn())
        E3[k-1]=SP3[k-1]-(G[k-1]+noise[2]*np.random.randn())
        j=k-lagL if k-lagL>=1 else 1
        dff=D3[j]-D3[j-1] if j<k else 0.0
        DL[k]=min(max(DL[k-1]+kpL*(EL[j]-EL[j-1])+kiL*EL[j]+kfL*dff,0.),100.)
        DP[k]=min(max(DP[k-1]+kpP*(EP[k-1]-(EP[k-2] if k>=2 else EP[0]))+kiP*EP[k-1],0.),100.)
        D3[k]=min(max(D3[k-1]+kp3*(E3[k-1]-(E3[k-2] if k>=2 else E3[0]))+ki3*E3[k-1],0.),100.)
        uL=DL[k] if np.isnan(OL[k]) else OL[k]
        uP=DP[k] if np.isnan(OP[k]) else OP[k]
        u3=D3[k] if np.isnan(O3[k]) else O3[k]
        if vtype==0: zl=stick(uL,zl,fsL,fdL)
        else: zl=pv_step(uL,pst,pv[0],pv[1],pv[2],pv[3])
        zp=stick(uP,zp,fsP,fdP); z3=stick(u3,z3,fs3,fd3)
        ZL[k]=zl+offL; ZP[k]=zp+offP; Z3[k]=z3+off3
        P[k]=min(max(pa*P[k-1]+(1-pa)*(pg0+pg1*ZP[k-1]+pg2*ZL[k-1]),0.4),2.2)
        F[k]=max(al*F[k-1]+b0+b1*ZL[k-1]+b2*ZL[k-1]*np.sqrt(max(P[k-1],1e-3)),0.0)
        G[k]=oa*G[k-1]+(1-oa)*(oh0+oh1*Z3[k-1]+oh2*np.sqrt(max(P[k-1],1e-3))+oh3*L[k-1])
        L[k]=L[k-1]+c0+c1*F[k-1]+c2*(ma+mb*G[k-1])
    return L,P,G,ZL,ZP,Z3
def select(C):
    """intervention episodes from attack_classification.csv (fixed thresholds)"""
    rows=[]
    for _,r in C.iterrows():
        big=lambda v: r[f'{v}_cvdev']>4 and r[f'{v}_cvdev']>3*r[f'{v}_pre_cvdev'] and r[f'{v}_ZtracksD']>0.5
        if r['LCV01_spexc']>5: rows.append((r.file,r.ep,r.start,r.end,'level SP'))
        elif big('PCV01'): rows.append((r.file,r.ep,r.start,r.end,'PCV01 command'))
        elif big('FCV03'): rows.append((r.file,r.ep,r.start,r.end,'FCV03 command'))
        elif big('LCV01'): rows.append((r.file,r.ep,r.start,r.end,'LCV01 command'))
    return rows
TW={'calibrated':dict(kappa=K,alpha=A,vtype=0),'kappa=1':dict(kappa=1.0,alpha=None,vtype=0),'physics valve':dict(kappa=K,alpha=A,vtype=1)}
def replay(df,s,e,kind,tw):
    a,b=s-PRE,e+POST; g=lambda c: df[c].values[a:b].astype(float); n=b-a
    I=dict(ZL=df['P1_LCV01Z'].values.astype(float)[:100000],P=df['P1_PIT01'].values.astype(float)[:100000])  # operating point for kappa rescaling
    th=theta3(I,tw['kappa'],tw['alpha']); c=ctrl3(3)
    x0=np.array([g('P1_LIT01')[0],g('P1_FT01Z')[0],g('P1_PIT01')[0],g('P1_FT03Z')[0],g('P1_LCV01Z')[0],g('P1_LCV01D')[0],g('P1_PCV01Z')[0],g('P1_PCV01D')[0],g('P1_FCV03Z')[0],g('P1_FCV03D')[0]])
    nz=np.array([np.std(np.diff(g(t)[:PRE]))/np.sqrt(2) for t in ['P1_LIT01','P1_PIT01','P1_FT03Z']])
    nan=np.full(n,np.nan); OL,OP,O3=nan.copy(),nan.copy(),nan.copy()
    win=slice(PRE,PRE+(e-s))
    if kind=='LCV01 command': OL[win]=g('P1_LCV01D')[win]
    if kind=='PCV01 command': OP[win]=g('P1_PCV01D')[win]
    if kind=='FCV03 command': O3[win]=g('P1_FCV03D')[win]
    SPL,SPP,SP3=g('x1002_07_SETPOINT_OUT'),g('x1001_15_ASSIGN_OUT'),g('x1002_08_SETPOINT_OUT')
    out={}
    for lab,(ol,op,o3,spl) in {'with':(OL,OP,O3,SPL),'without':(nan,nan,nan,SPL if kind!='level SP' else np.r_[SPL[:PRE],np.full(n-PRE,SPL[PRE-1])])}.items():
        runs=[sim3o(spl,SPP,SP3,x0,th,c,nz,3,sd,ol,op,o3,tw['vtype'],PV0) for sd in range(NSEED)]
        out[lab]={'L':np.mean([r[0] for r in runs],0),'P':np.mean([r[1] for r in runs],0),'G':np.mean([r[2] for r in runs],0)}
    plant={'L':g('P1_LIT01'),'P':g('P1_PIT01'),'G':g('P1_FT03Z')}
    return out,plant
def metrics(out,plant,var):
    y=plant[var]; yt=out['with'][var]; yc=out['without'][var]; sl=slice(PRE,None)
    dy=y[sl]-y[PRE]; dt=yt[sl]-yt[PRE]; dc=yc[sl]-yc[PRE]
    rm=lambda z: float(np.sqrt(np.mean((dy-z)**2)))
    i=np.argmax(np.abs(dy))
    return dict(peak_plant=float(dy[i]),peak_twin=float(dt[np.argmax(np.abs(dt))]),corr=float(np.corrcoef(dy,dt)[0,1]),
                rmse_twin=rm(dt),rmse_persist=rm(np.zeros_like(dy)),rmse_counterfactual=rm(dc),
                skill_vs_persist=1-rm(dt)/rm(np.zeros_like(dy)),skill_vs_cf=1-rm(dt)/rm(dc))
if __name__=='__main__':
    C=pd.read_csv(f'{R}/attack_classification.csv'); E=select(C); print(len(E),'interventions:',pd.Series([k for *_,k in E]).value_counts().to_dict(),flush=True)
    D={1:load_test(1),2:load_test(2)}; rows=[]; traces={}
    for f,ep,s,e,kind in E:
        f,ep=int(f),int(ep)
        for twn,tw in TW.items():
            out,plant=replay(D[f],int(s),int(e),kind,tw)
            for var in ['L','P','G']:
                rows.append(dict(file=f,ep=ep,kind=kind,dur=int(e-s),twin=twn,var=var,**metrics(out,plant,var)))
            if twn=='calibrated': traces[f'{f}_{ep}']=dict(kind=kind,s=int(s),e=int(e),plant={k:v.tolist() for k,v in plant.items()},
                                                            twin={k:v.tolist() for k,v in out['with'].items()},cf={k:v.tolist() for k,v in out['without'].items()})
    M=pd.DataFrame(rows); M.to_csv(f'{R}/intervention_metrics.csv',index=False); json.dump(traces,open(f'{R}/intervention_traces.json','w'))
    pd.set_option('display.width',250)
    prim={'LCV01 command':'L','level SP':'L','PCV01 command':'P','FCV03 command':'G'}
    M['primary']=[prim[k]==v for k,v in zip(M.kind,M['var'])]
    for twn in TW:
        q=M[(M.twin==twn)]
        print('\n==',twn); print(q[q.primary][['file','ep','kind','dur','peak_plant','peak_twin','corr','rmse_twin','rmse_persist','rmse_counterfactual']].round(3).to_string())
        print('level response, all interventions:'); print(q[q['var']=='L'].groupby('kind')[['corr','skill_vs_persist','skill_vs_cf']].median().round(2))
