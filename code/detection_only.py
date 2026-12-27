"""Yes/no detection scores (AUC, flagged windows) of the OP/PV baselines.

Inputs: results/ellipse_baseline.csv, results/kmeans_baseline.csv, results/opv_inference_windows_0.csv,
    results/he_curvefit.csv
Outputs: results/detection_only.json
Paper: Table 4 (right).
"""
import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
R = '../results/'
E = pd.read_csv(R + 'ellipse_baseline.csv'); Km = pd.read_csv(R + 'kmeans_baseline.csv'); B = pd.read_csv(R + 'opv_inference_windows_0.csv')
H = pd.read_csv(R + 'he_curvefit.csv'); out = {}
et = E[E.source == 'twin']; y = (et.true_fs > 0).astype(int); ep = E[E.source == 'plant']
for col, nm in [('app_flow', 'ellipse_inflow'), ('app_level', 'ellipse_level')]:
    thr = np.sort(et[col].unique())
    ba = [(((et[col] > t) & (y == 1)).sum() / y.sum() + ((et[col] <= t) & (y == 0)).sum() / (1 - y).sum()) / 2 for t in thr]
    t = thr[int(np.argmax(ba))]
    out[nm] = dict(auc=roc_auc_score(y, et[col]), threshold=float(t), tpr=float(((et[col] > t) & (y == 1)).sum() / y.sum()),
                   fpr=float(((et[col] > t) & (y == 0)).sum() / (1 - y).sum()), plant_flagged=int((ep[col] > t).sum()), n_plant=len(ep))
for (pv, dec, rob), g in Km.groupby(['pv', 'dec', 'robust']):
    gt = g[g.source == 'twin']; yy = (gt.true_fs > 0).astype(int); gp = g[g.source == 'plant']
    out[f'kmeans_{pv}_dec{dec}_{"robust" if rob else "literal"}'] = dict(
        auc=roc_auc_score(yy, gt.beta), tpr=float(((gt.beta > 0) & (yy == 1)).sum() / yy.sum()),
        fpr=float(((gt.beta > 0) & (yy == 0)).sum() / (1 - yy).sum()), ideal_flagged=int(((gt.beta > 0) & (yy == 0)).sum()),
        n_ideal=int((yy == 0).sum()), plant_flagged=int((gp.beta > 0).sum()), n_plant=len(gp))
hp = H[H.source == 'plant']
out['he_index'] = dict(plant_flagged=int((hp.SI_level > 0.6).sum()), plant_undetermined=int(((hp.SI_level >= 0.4) & (hp.SI_level <= 0.6)).sum()),
                       n_plant_files=len(hp), twin_with_stiction_SI=float(H[H.source == 'twin_both'].SI_level.iloc[0]),
                       twin_ideal_SI=float(H[H.source == 'twin_none'].SI_level.iloc[0]))
out['indirect_inference'] = dict(plant_flagged=int((B.fs > 0).sum()), n_plant=len(B))
# AUC intervals from a bootstrap over set-point windows (the 15 window starts x seeds are not independent)
rng = np.random.default_rng(0)
def auc_ci(d, score):
    yy = (d.true_fs > 0).astype(int).values; sc = d[score].values; st = d.start.values; u = np.unique(st); bs = []
    for _ in range(2000):
        k = rng.choice(u, len(u)); idx = np.concatenate([np.where(st == v)[0] for v in k])
        if len(set(yy[idx])) == 2: bs.append(roc_auc_score(yy[idx], sc[idx]))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out['ellipse_inflow']['auc_ci'] = auc_ci(et, 'app_flow'); out['ellipse_level']['auc_ci'] = auc_ci(et, 'app_level')
for (pv, dec, rob), g in Km.groupby(['pv', 'dec', 'robust']):
    out[f'kmeans_{pv}_dec{dec}_{"robust" if rob else "literal"}']['auc_ci'] = auc_ci(g[g.source == 'twin'], 'beta')
json.dump(out, open(R + 'detection_only.json', 'w'), indent=1)
pd.set_option('display.width', 220); print(pd.DataFrame(out).T.round(3).to_string())
