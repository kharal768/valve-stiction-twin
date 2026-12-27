"""HAI stiction/twin benchmark: scoring.  python score.py T1 estimates.csv | T2 signatures.csv | T3a predictions.csv | T3b recovery.csv
T1  stick-slip identification from OP/PV per 6-h window. estimates.csv: valve,file,start_h,fs,fd (start_h = 0,6,12,...).
    Reference: position-referenced values (reference/T1_truth.csv, 40 windows per valve, grid step 0.05 %).
    Primary score: mean absolute error (MAE) of fs and of fd over the windows (percentage points).
    Secondary: share of windows with |fs_hat-fs| <= 0.05 and |fd_hat-fd| <= 0.05; this interval equals the grid step of the
    reference, so the share partly reflects grid resolution and is reported for comparison only.
T2  closed-loop simulation of 23.05 files 3-4 from the set-points only. signatures.csv: file,iaeL,eL_std,periodL,revL_h,slipsL_h,
    iaeP,e3_std,rev3_h,slips3_h (computed after a 30-min warm-up as in sig3 of the reference code).
    Score: mean |log(sim/plant)| over the nine statistics and the two files (0 = perfect).
T3a level-IAE prediction for releases 21.03 and 22.04 per 6-h window. predictions.csv: release,win,pred.  Score: mean over the two
    releases of the mean absolute relative error |pred-plant|/plant over windows.
T3b level trajectory for 600 s after each of the 24 recovery episodes. recovery.csv: file,ep,rmse (mm, against the plant).
    Score: median RMSE and share of episodes with RMSE below the tuned exponential return (reference/T3b_baselines.csv)."""
import sys, numpy as np, pandas as pd, os
REF=os.path.join(os.path.dirname(os.path.abspath(__file__)),'reference')
STATS=['iaeL','eL_std','periodL','revL_h','slipsL_h','iaeP','e3_std','rev3_h','slips3_h']
def t1(E):
    T=pd.read_csv(f'{REF}/T1_truth.csv'); M=T.merge(E,on=['valve','file','start_h'],suffixes=('','_hat'),how='left')
    ok=(np.abs(M.fs_hat-M.fs)<=0.05+1e-9)&(np.abs(M.fd_hat-M.fd)<=0.05+1e-9)
    out={'fs_mae':float(np.nanmean(np.abs(M.fs_hat-M.fs))),'fd_mae':float(np.nanmean(np.abs(M.fd_hat-M.fd))),
         'within_interval':float(ok.mean()),'n_windows':int(len(M))}
    for v,g in M.assign(ok=ok).groupby('valve'): out[f'within_interval_{v}']=float(g.ok.mean())
    return out
def t2(S):
    P=pd.read_csv(f'{REF}/T2_plant.csv').set_index('file'); S=S.set_index('file')
    return {'mean_abs_log_ratio':float(np.mean([abs(np.log(S.loc[f,k]/P.loc[f,k])) for f in [3,4] for k in STATS]))}
def t3a(Pr):
    P=pd.read_csv(f'{REF}/T3a_plant.csv',dtype={'release':str}); M=P.merge(Pr.astype({'release':str}),on=['release','win'])
    e=M.assign(r=np.abs(M.pred-M.plant)/M.plant).groupby('release').r.mean()
    return {'mean_abs_rel_error':float(e.mean()),**{f'mean_abs_rel_error_{k}':float(v) for k,v in e.items()}}
def t3b(R):
    B=pd.read_csv(f'{REF}/T3b_baselines.csv'); M=B.merge(R,on=['file','ep'])
    return {'median_rmse_mm':float(M.rmse.median()),'share_better_than_exp_return':float(np.mean(M.rmse<M.rmse_exp)),
            'share_better_than_persistence':float(np.mean(M.rmse<M.rmse_persist)),'n':int(len(M))}
if __name__=='__main__':
    task,f=sys.argv[1],sys.argv[2]; d=pd.read_csv(f)
    print({'T1':t1,'T2':t2,'T3a':t3a,'T3b':t3b}[task](d))
