"""Reimplementation of the K-means stiction method (Zheng et al., 2021) with a noise-robust variant.

Inputs: results/three_loop_calibration_lag3.json, ../benchmark/reference/T1_truth.csv
Outputs: results/kmeans_baseline.csv
Paper: Table 4.
"""
from common import lcv01_scenarios
# Recent data-driven baseline: K-means clustering based moving-window stiction detection and quantification
# (Zheng, Sun, Damarla, Shah, Amalraj & Huang, Ind. Eng. Chem. Res. 60 (2021) 2563-2577), reimplemented from the
# authors' published paper. Our implementation choices where the text leaves them open are marked 'choice'.
#   1. Denoise OP and PV (Symlet wavelet; choice: sym4, level 4, universal soft threshold).
#   2. For each step size dt = 1..ws-1: d_i = (OP_i - OP_{i+dt}) / (PV_i - PV_{i+dt}); 1-D K-means, K = 3 (best of 10 inits);
#      the middle cluster C2 gives thresholds [alpha1, alpha2] = [min C2, max C2].
#   3. Moving window of ws = 7 samples, step 1: h_k = share of the ws-1 ratios d (one per dt, from the window's first sample)
#      outside [alpha1, alpha2]; s_k = 1 if h_k >= 0.3.
#   4. Stiction index beta = 100 * mean(s_k); stiction if beta > 0.
#   5. Stuck episodes = runs of s_k = 1; band Y = |OP(last window start + ws - 1) - OP(first window start)|; S = max Y.
# Applied to LCV01 with PV = inflow FT01 (a flow signal, the loop class the method targets) and PV = level LIT01,
# at the native 1 s and decimated to 10 s (choice, because ws = 7 samples is short relative to a 300-s oscillation).
import numpy as np, pandas as pd, json, pywt, warnings
from sklearn.cluster import KMeans
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, noise3, NOC
warnings.filterwarnings('ignore'); W=21600; WS=7; HTH=0.3

def denoise(x):
    c=pywt.wavedec(x,'sym4',level=4); s=np.median(np.abs(c[-1]))/0.6745; t=s*np.sqrt(2*np.log(len(x)))
    c=[c[0]]+[pywt.threshold(ci,t,'soft') for ci in c[1:]]; return pywt.waverec(c,'sym4')[:len(x)]

def zheng(op,pv,dec=1,robust=True,WS=WS,HTH=HTH):
    op=op[::dec]; pv=pv[::dec]; npv=np.std(np.diff(pv))/np.sqrt(2)   # PV noise level, raw signal
    op=denoise(op); pv=denoise(pv); n=len(op); lo=np.zeros(WS); hi=np.zeros(WS); D={}
    for dt in range(1,WS):
        dpv=pv[:-dt]-pv[dt:]; dpv=np.where(np.abs(dpv)<1e-12,1e-12,dpv); d=(op[:-dt]-op[dt:])/dpv; D[dt]=d
        if robust:   # choice: ratios with |dPV| below the PV noise level are undefined; winsorise at 1st/99th percentiles
            dd=d[np.abs(dpv)>=npv]; q1,q99=np.percentile(dd,[1,99]); x=np.clip(dd,q1,q99)
        else: x=np.clip(d,-1e6,1e6)
        km=KMeans(3,n_init=10,random_state=0).fit(x.reshape(-1,1)); mid=np.argsort(km.cluster_centers_.ravel())[1]
        c2=x[km.labels_==mid]; lo[dt],hi[dt]=c2.min(),c2.max()
    K=n-WS+1; f=np.zeros((K,WS-1))
    for dt in range(1,WS):
        d=D[dt][:K]; f[:,dt-1]=(d<lo[dt])|(d>hi[dt])
    s=(f.mean(1)>=HTH).astype(int); beta=100*s.mean()
    Y=[]; k=0
    while k<K:
        if s[k]:
            j=k
            while j+1<K and s[j+1]: j+=1
            Y.append(abs(op[min(j+WS-1,n-1)]-op[k])); k=j+1
        else: k+=1
    return beta,(max(Y) if Y else 0.0),len(Y)

if __name__=='__main__':
    rows=[]
    C3=json.load(open('../results/three_loop_calibration_lag3.json')); I=inputs3(3)
    _b=lcv01_scenarios()['as identified']
    for fs,fd in [(0.0,0.0),(0.5*_b[0],0.5*_b[1]),_b,(2*_b[0],2*_b[1])]:
        th=theta3(I,C3['kappa'],C3['alpha'],stiction=dict(fs=fs,fd=fd)); ct=ctrl3(3); nz=noise3(I)
        for seed in [0,1,2]:
            L,P,F,G,ZL,ZP,Z3,DL,DP,D3=sim3(I['SPL'],I['SPP'],I['SP3'],x03(I),th,ct,NOC,nz,3,seed)
            for w0 in range(1800,len(L)-W+1,W):
                s=slice(w0,w0+W)
                for pvn,pv in [('flow',F),('level',L)]:
                    for dec in [1,10]:
                        for rb in [False,True]:
                            b,S,m=zheng(DL[s],pv[s],dec,rb); rows.append(dict(source='twin',true_fs=fs,seed=seed,start=w0,pv=pvn,dec=dec,robust=rb,beta=b,S=S,episodes=m))
        print('twin',fs,flush=True)
    T=pd.read_csv('../benchmark/reference/T1_truth.csv'); T=T[T.valve=='LCV01']; cache={}
    for _,t in T.iterrows():
        f=int(t.file); s0=int(round(t.start_h*3600))
        if f not in cache: cache[f]=inputs3(f)
        J=cache[f]; s=slice(s0,s0+W)
        for pvn,key in [('flow','F1'),('level','L')]:
            for dec in [1,10]:
                for rb in [False,True]:
                    b,S,m=zheng(J['DL'][s],J[key][s],dec,rb); rows.append(dict(source='plant',true_fs=t.fs,file=f,start=s0,pv=pvn,dec=dec,robust=rb,beta=b,S=S,episodes=m))
    R=pd.DataFrame(rows); R.to_csv('../results/kmeans_baseline.csv',index=False)
    print(R[R.source=='twin'].groupby(['robust','pv','dec','true_fs'])[['beta','S']].agg(['mean','min','max']).round(2))
    P=R[R.source=='plant']
    print(P.groupby(['robust','pv','dec'])[['beta','S']].agg(['min','median','max']).round(2))
    for (rb,pv,dec),g in P.groupby(['robust','pv','dec']):
        print(rb,pv,dec,'MAE',round((g.S-g.true_fs).abs().mean(),2),'corr',round(np.corrcoef(g.S,g.true_fs)[0,1],2),'within0.05',int(((g.S-g.true_fs).abs()<=0.05).sum()))
