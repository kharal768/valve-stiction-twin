"""Gradient-boosting stiction detector trained on labelled simulated windows (OP and PV only).

Inputs: none read directly.
    read by imported functions: results/stiction_params.json, results/stiction_bootstrap.csv,
    data/raw/train*.parquet, results/three_loop_calibration_lag3.json, results/twin_params.json,
    results/pressure_params.json, results/outflow_params.json, results/pi_oe.json,
    ../benchmark/reference/T1_truth.csv, results/disturbance_model.json, results/physvalve_params.json,
    results/compensator_designs.json
Outputs: results/trained_detector.json
Paper: Table 4.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import find_peaks
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import published_compensator_tests as PT
from compensation_design import inputs3, theta3, ctrl3, x03, noise3, K, A
from twin_three_loop import sim3
from published_compensators import sim3x
from common import count_reversals, lcv01_scenarios
from ellipse_baseline import apparent
W = 21600; NOC = np.zeros(4)


def feat(op, e):
    x = e - e.mean(); ac = np.correlate(x[::5], x[::5], 'full')[len(x[::5]) - 1:]; ac /= ac[0]
    pk, _ = find_peaks(ac[12:400], height=0.05); per = (pk[0] + 12) * 5 if len(pk) else 2000; acp = ac[pk[0] + 12] if len(pk) else 0
    o = op - op.mean(); cc = [np.corrcoef(o[:-400], np.roll(x, -l)[:-400])[0, 1] for l in range(-200, 201, 10)]; i = int(np.argmax(np.abs(cc)))
    try: app = apparent(op, e)[0]
    except Exception: app = np.nan
    d = np.diff(op)
    return [op.std(), e.std(), count_reversals(op, 0.15) / 6, np.abs(d).mean(), acp, per, cc[i], i * 10 - 200, kurtosis(d), app]


def windows(I, valve, fsfd, seeds, vtype=0, pv=None):
    out = []
    for sd in seeds:
        if vtype == 0:
            th = theta3(I, K, A, stiction=dict(fs=fsfd[0], fd=fsfd[1]))
            L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, ctrl3(3), NOC, noise3(I), 3, sd)
        else:
            th = theta3(I, K, A)
            L, P, F, G, ZL, ZP, Z3, DL, DP, D3, U, na, nc = sim3x(I['SPL'], I['SPP'], I['SP3'], x03(I), th, ctrl3(3), NOC, noise3(I), 3, sd, 1, pv, PT.FH, np.zeros(len(I['SPL'])))
        for w0 in range(1800, len(L) - W + 1, W):
            s = slice(w0, w0 + W); out.append(dict(valve=valve, seed=sd, start=w0, f=feat(DL[s], (L - I['SPL'])[s])))
    return out


b = lcv01_scenarios()['as identified']; I3, I4 = inputs3(3), inputs3(4)
lvl = [(0.0, 0.0), (0.5 * b[0], 0.5 * b[1]), b, (2 * b[0], 2 * b[1])]
tr = sum([windows(I3, int(f[0] > 0), f, [0, 1, 2]) for f in lvl], [])
te = sum([windows(I4, int(f[0] > 0), f, [10, 11, 12]) for f in lvl], [])
kp = sum([windows(I4, int(s > 0), None, [10, 11], 1, PT.PV0 * np.array([s, s, 1, 1])) for s in (0.0, 1.0, 2.0)], [])
X = lambda L_: np.nan_to_num(np.array([w['f'] for w in L_])); y = lambda L_: np.array([w['valve'] for w in L_])
clf = make_pipeline(StandardScaler(), GradientBoostingClassifier(random_state=0)).fit(X(tr), y(tr))
rng = np.random.default_rng(0)


def auc_ci(L_):
    p = clf.predict_proba(X(L_))[:, 1]; yy = y(L_); st = np.array([w['start'] for w in L_]); u = np.unique(st); bs = []
    for _ in range(1000):
        k = rng.choice(u, len(u)); idx = np.concatenate([np.where(st == v)[0] for v in k])
        if len(set(yy[idx])) == 2: bs.append(roc_auc_score(yy[idx], p[idx]))
    return float(roc_auc_score(yy, p)), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], float(((p > 0.5) & (yy == 0)).sum() / max(1, (yy == 0).sum()))


from common import load
pl = []
for fi in (1, 2, 3, 4):
    df = load(fi); op = df.P1_LCV01D.values.astype(float); e = (df.P1_LIT01 - df.x1002_07_SETPOINT_OUT).values.astype(float)
    for w0 in range(0, len(op) - W + 1, W): pl.append(feat(op[w0:w0 + W], e[w0:w0 + W]))
pp = clf.predict_proba(np.nan_to_num(np.array(pl)))[:, 1]
a1, c1, f1 = auc_ci(te); a2, c2, f2 = auc_ci(kp)
out = dict(n_train=len(tr), n_test=len(te), auc_he_test=a1, auc_he_test_ci=c1, fpr_he_test=f1, auc_karnopp=a2, auc_karnopp_ci=c2, fpr_karnopp=f2,
           plant_flagged=int((pp > 0.5).sum()), plant_windows=len(pp))
json.dump(out, open('../results/trained_detector.json', 'w'), indent=1); print(json.dumps(out, indent=1))
