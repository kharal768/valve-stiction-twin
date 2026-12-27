"""Force-balance pneumatic valve with Karnopp friction (Eq. 7), fitted to LCV01 positions and used in the twin.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/physvalve_params.json
Paper: Eq. (7); physics-valve column of Table 7; Fig. 3a.
"""
import numpy as np, json, itertools, sys
from numba import njit
from common import load_all
from stiction_identification import feats
WN=20.0; DT=0.005; NSUB=int(round(1/DT))
@njit(cache=True)
def pv_step(u, st, fs, fc, zeta, taup):
    """advance one 1-s sample; st=[p,x,v]; returns sampled position x"""
    p,x,v=st[0],st[1],st[2]; ap=DT/taup; w2=WN*WN; c=2*zeta*WN
    for i in range(NSUB):
        p+=ap*(u-p)
        net=p-x
        if v==0.0:
            if abs(net)<=fs: continue
            acc=w2*(net-fc*np.sign(net))
        else:
            acc=w2*(net-fc*np.sign(v))-c*v
        vn=v+DT*acc
        if v!=0.0 and vn*v<0.0:          # velocity reverses -> stick unless break-away exceeded
            vn=0.0
        v=vn; x+=DT*v
    st[0]=p; st[1]=x; st[2]=v
    return x
@njit(cache=True)
def pv_sim(d, fs, fc, zeta, taup, x0):
    n=d.shape[0]; out=np.empty(n); st=np.array([x0,x0,0.0]); out[0]=x0
    for k in range(1,n): out[k]=pv_step(d[k],st,fs,fc,zeta,taup)
    return out
def objective(d,z,par,off):
    H=len(d)/3600; x=pv_sim(d,*par,z[0]-off)+off; fr=feats(z,H); fsim=feats(x,H)
    rl=np.sqrt(np.mean((z[20:]-d[20:]-off)**2)); r=np.sqrt(np.mean((z[20:]-x[20:])**2))
    return np.sum(np.abs(np.log((fsim+1e-6)/(fr+1e-6))))+2*r/rl, fsim, fr, r
if __name__=='__main__':
    dfs=load_all(); v='LCV01'; N=43200
    d=dfs[0][f'P1_{v}D'].values.astype(float)[:N]; z=dfs[0][f'P1_{v}Z'].values.astype(float)[:N]; off=np.median(z-d)
    best=None
    for fs in np.arange(0.2,1.01,0.05):
        for r_ in [0.2,0.4,0.6,0.8,0.95]:
            for zeta in [0.1,0.3,0.7,1.5]:
                for taup in [0.3,1.0,3.0]:
                    par=(fs,r_*fs,zeta,taup); J,fsim,fr,r=objective(d,z,par,off)
                    if best is None or J<best[0]: best=(J,par,fsim,fr,r)
    print('best',best,flush=True)
    J,par,_,_,_=best
    # local refinement
    for it in range(60):
        rng=np.random.default_rng(it); p=list(par)
        p[0]=float(np.clip(p[0]+rng.normal(0,0.03),0.1,1.2)); p[1]=float(np.clip(p[1]+rng.normal(0,0.03),0,p[0]))
        p[2]=float(np.clip(p[2]*np.exp(rng.normal(0,0.3)),0.05,3)); p[3]=float(np.clip(p[3]*np.exp(rng.normal(0,0.3)),0.1,10))
        Jn=objective(d,z,tuple(p),off)[0]
        if Jn<J: J,par=Jn,tuple(p)
    res={'fs':par[0],'fc':par[1],'zeta':par[2],'taup':par[3],'offset':float(off),'J':float(J),'wn':WN}
    # held-out files 2-4
    for fi in [1,2,3]:
        dd=dfs[fi][f'P1_{v}D'].values.astype(float); zz=dfs[fi][f'P1_{v}Z'].values.astype(float)
        J2,fsim,fr,r=objective(dd,zz,par,off); res[f'file{fi+1}']=dict(J=float(J2),sim=fsim.tolist(),real=fr.tolist(),rmse=float(r))
    json.dump(res,open('../results/physvalve_params.json','w'),indent=1); print(res)
