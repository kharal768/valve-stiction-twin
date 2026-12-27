"""Tunes the OP/PV baselines with position labels on file 1 and scores them on held-out windows.

Inputs: ../benchmark/reference/T1_truth.csv, results/opv_inference_windows_0.csv
Outputs: results/tune_detectors_grid.csv, results/tune_detectors.json
Paper: Table 4 (tuned MAE).
"""
import numpy as np, pandas as pd, itertools, json
import ellipse_baseline as E, kmeans_baseline as KM
from twin_three_loop import inputs3
W=21600
T=pd.read_csv('../benchmark/reference/T1_truth.csv'); T=T[T.valve=='LCV01'].reset_index(drop=True)
cache={f:inputs3(f) for f in [1,2,3,4]}
def seg(t,key): s0=int(round(t.start_h*3600)); return cache[int(t.file)][key][s0:s0+W]
tr=T[T.file==1]; te=T[T.file>1]
def score(fn,rows): est=np.array([fn(t) for _,t in rows.iterrows()]); return est,np.abs(est-rows.fs.values).mean()
res=[]
# ellipse fitting
for lo,hi,pv in itertools.product([0.25,0.5,0.75],[1.5,2,3,4],['F1','L']):
    f=lambda t: E.apparent(seg(t,'DL'),seg(t,pv),lo,hi)[0]
    _,m=score(f,tr); res.append(dict(method='ellipse',cfg=json.dumps(dict(lo=lo,hi=hi,pv=pv)),train_mae=m))
print('ellipse grid done',flush=True)
# K-means moving window
for ws,h,dec,rb in itertools.product([5,7,10,15],[0.2,0.3,0.5,0.7],[1,5,10],[False,True]):
    f=lambda t: KM.zheng(seg(t,'DL'),seg(t,'F1'),dec,rb,ws,h)[1]
    _,m=score(f,tr); res.append(dict(method='kmeans',cfg=json.dumps(dict(ws=ws,hth=h,dec=dec,robust=rb)),train_mae=m))
print('kmeans grid done',flush=True)
R=pd.DataFrame(res); R.to_csv('../results/tune_detectors_grid.csv',index=False)
out=[]
for meth,g in R.groupby('method'):
    best=g.loc[g.train_mae.idxmin()]; c=json.loads(best.cfg)
    if meth=='ellipse': f=lambda t: E.apparent(seg(t,'DL'),seg(t,c['pv']),c['lo'],c['hi'])[0]; d=lambda t: E.apparent(seg(t,'DL'),seg(t,'F1'))[0]
    else: f=lambda t: KM.zheng(seg(t,'DL'),seg(t,'F1'),c['dec'],c['robust'],c['ws'],c['hth'])[1]; d=lambda t: KM.zheng(seg(t,'DL'),seg(t,'F1'),1,False)[1]
    est,m=score(f,te); est0,m0=score(d,te)
    ts=(te.fs+te.fd).values if 'fd' in te else te.fs.values   # apparent stiction = deadband + stickband = fs + fd
    out.append(dict(method=meth,best_cfg=c,train_mae=float(best.train_mae),test_mae_tuned=float(m),test_mae_default=float(m0),
                    test_mae_tuned_vs_fs_plus_fd=float(np.abs(est-ts).mean()),test_mae_default_vs_fs_plus_fd=float(np.abs(est0-ts).mean()),
                    test_range_tuned=[float(est.min()),float(est.max())],test_corr_tuned=float(np.corrcoef(est,te.fs)[0,1])))
B=pd.read_csv('../results/opv_inference_windows_0.csv').merge(te[['file','start_h','fs']],on=['file','start_h'],suffixes=('','_t'))
out.append(dict(method='indirect_inference',test_mae=float((B.fs-B.fs_t).abs().mean()),n=int(len(B))))
c0=tr.fs.mean(); out.append(dict(method='constant_file1_mean',value=float(c0),test_mae=float((te.fs-c0).abs().mean())))
out.append(dict(test_truth_range=[float(te.fs.min()),float(te.fs.max())],n_test=int(len(te))))
json.dump(out,open('../results/tune_detectors.json','w'),indent=1); print(json.dumps(out,indent=1))
