"""Transfer of the ellipse detection threshold to windows with the Karnopp valve.

Inputs: results/detection_only.json
Outputs: results/ellipse_karnopp.csv, results/ellipse_karnopp.json
Paper: Section 5.1.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.metrics import roc_auc_score
import published_compensator_tests as PT
from compensation_design import inputs3, theta3, ctrl3, x03, noise3, K, A
from published_compensators import sim3x
from ellipse_baseline import apparent, W
I = inputs3(3); th = theta3(I, K, A); ct = ctrl3(3); nz = noise3(I); n = len(I['SPL'])
rows = []
for sc in [0.0, 0.5, 1.0, 2.0]:
    pv = PT.PV0 * np.array([sc, sc, 1, 1])
    for seed in [0, 1, 2]:
        L, P, F, G, ZL, ZP, Z3, DL, DP, D3, U, na, nc = sim3x(I['SPL'], I['SPP'], I['SP3'], x03(I), th, ct, np.zeros(4), nz, 3, seed, 1, pv, PT.FH, np.zeros(n))
        for w0 in range(1800, len(L) - W + 1, W):
            s = slice(w0, w0 + W)
            rows.append(dict(scale=sc, fsK=float(pv[0]), seed=seed, start=w0, app_flow=apparent(DL[s], F[s])[0], app_level=apparent(DL[s], L[s])[0]))
E = pd.DataFrame(rows); E.to_csv('../results/ellipse_karnopp.csv', index=False)
thr = json.load(open('../results/detection_only.json'))['ellipse_inflow']['threshold']
y = (E.scale > 0).astype(int); ok = E.app_flow.notna()
out = dict(auc=float(roc_auc_score(y[ok], E.app_flow[ok])), threshold_from_he_twin=thr,
           fpr=float(((E.app_flow > thr) & (y == 0)).sum() / (y == 0).sum()), tpr=float(((E.app_flow > thr) & (y == 1)).sum() / (y == 1).sum()),
           n_ideal=int((y == 0).sum()), n_sticky=int((y == 1).sum()),
           apparent_by_scale=E.groupby('scale').app_flow.agg(['median', 'min', 'max']).round(2).to_dict('index'))
json.dump(out, open('../results/ellipse_karnopp.json', 'w'), indent=1); print(json.dumps(out, indent=1))
