"""Builds the reference files and the reference scores of this paper from the result files in ../results."""
import numpy as np, pandas as pd, json, os, ast
import score as S
R='../results'; os.makedirs('reference',exist_ok=True); os.makedirs('reference_submissions',exist_ok=True)
T=pd.read_csv(f'{R}/stiction_tracking.csv'); T['fs']=T.fs.round(2); T['fd']=T.fd.round(2); T.to_csv('reference/T1_truth.csv',index=False)
C=pd.read_csv(f'{R}/three_loop_fidelity_stats.csv'); C=C[C.file.isin([3,4])]
C[C.source=='plant'].groupby('file')[S.STATS].mean().reset_index().to_csv('reference/T2_plant.csv',index=False)
F=pd.read_csv(f'{R}/factorial_windows.csv',dtype={'release':str}); full=F[(F.Kp==1)&(F.Ki==1)&(F.Kf==1)&(F.valves==1)]
full[['release','win','plant']].to_csv('reference/T3a_plant.csv',index=False)
Q=pd.read_csv(f'{R}/recovery_metrics.csv'); q=Q[(Q.kind!='normal operation')&(Q.integrity_flag<0.05)]
q[q.twin=='calibrated'][['file','ep','L_rmse_persist','L_rmse_exp']].rename(columns={'L_rmse_persist':'rmse_persist','L_rmse_exp':'rmse_exp'}).to_csv('reference/T3b_baselines.csv',index=False)
scores={}
# T1 reference: OP/PV-only indirect inference run under the T1 protocol, separately on each 6-h window (code/opv_inference_windows.py)
E=pd.read_csv(f'{R}/opv_inference_windows_0.csv')[['valve','file','start_h','fs','fd']]
E.to_csv('reference_submissions/T1_opv_indirect_inference.csv',index=False)
r=S.t1(E); tl=pd.read_csv('reference/T1_truth.csv'); m=tl[tl.valve=='LCV01'].merge(E,on=['valve','file','start_h'],suffixes=('','_hat'))
scores['T1_OPV_indirect_inference_LCV01']={'protocol':'per 6-h window','n_windows':int(len(m)),'within_interval':float(((abs(m.fs_hat-m.fs)<=0.05)&(abs(m.fd_hat-m.fd)<=0.05)).mean()),
    'fs_within_0.05':float((abs(m.fs_hat-m.fs)<=0.05).mean()),'fs_mae':float(abs(m.fs_hat-m.fs).mean()),'fd_mae':float(abs(m.fd_hat-m.fd).mean()),
    'fs_hat_median':float(m.fs_hat.median()),'fs_hat_range':[float(m.fs_hat.min()),float(m.fs_hat.max())],'n_fs_zero':int((m.fs_hat==0).sum())}
for src,lab in [('all sticky','calibrated twin'),('uncalibrated (kappa=1), all sticky','kappa=1 twin'),('all repaired','calibrated twin, ideal valves')]:
    s=C[C.source==src].groupby('file')[S.STATS].mean().reset_index(); s.to_csv(f'reference_submissions/T2_{lab.replace(" ","_").replace(",","").replace("=","")}.csv',index=False)
    scores[f'T2_{lab}']=S.t2(s)
P=full[['release','win','twin']].rename(columns={'twin':'pred'}); P.to_csv('reference_submissions/T3a_calibrated_twin.csv',index=False); scores['T3a_calibrated_twin']=S.t3a(P)
nc=F[(F.Kp==0)&(F.Ki==0)&(F.Kf==0)&(F.valves==0)][['release','win','twin']].rename(columns={'twin':'pred'}); scores['T3a_no_change_twin']=S.t3a(nc)
for tw in ['calibrated','kappa=1','physics valve']:
    r_=Q[(Q.twin==tw)&(Q.kind!='normal operation')&(Q.integrity_flag<0.05)][['file','ep','L_rmse_twin']].rename(columns={'L_rmse_twin':'rmse'})
    r_.to_csv(f'reference_submissions/T3b_{tw.replace(" ","_").replace("=","")}.csv',index=False); scores[f'T3b_{tw}']=S.t3b(r_)
E=pd.read_csv('../results/ellipse_baseline.csv'); E=E[E.source=='plant']   # classical baseline: ellipse fitting
scores['T1_ellipse_fitting_LCV01']=dict(protocol='per 6-h window, apparent stiction (Choudhury et al. 2006) vs position-referenced fs',
    n_windows=int(len(E)),fs_mae_inflow=round(float((E.app_flow-E.true_fs).abs().mean()),2),fs_mae_level=round(float((E.app_level-E.true_fs).abs().mean()),2),
    range_inflow=[round(float(E.app_flow.min()),2),round(float(E.app_flow.max()),2)],range_level=[round(float(E.app_level.min()),2),round(float(E.app_level.max()),2)])
K_=pd.read_csv('../results/kmeans_baseline.csv'); K_=K_[(K_.source=='plant')&(K_.pv=='flow')&(K_.dec==1)]   # recent baseline: K-means moving window
for rb,nm in [(False,'literal'),(True,'noise_robust')]:
    k_=K_[K_.robust==rb]; scores[f'T1_kmeans_{nm}_LCV01']=dict(protocol='per 6-h window, band estimate (Zheng et al. 2021) vs position-referenced fs',
        n_windows=int(len(k_)),fs_mae=round(float((k_.S-k_.true_fs).abs().mean()),2),fs_median=round(float(k_.S.median()),2),beta_median=round(float(k_.beta.median()),1))
json.dump(scores,open('reference/reference_scores.json','w'),indent=1); print(json.dumps(scores,indent=1))
