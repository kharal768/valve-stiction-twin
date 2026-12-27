"""Out-of-sample prediction of release 20.07 by the frozen 23.05 twin.

Inputs: data/repo/hai-20.07/train1-2.csv.gz, results/release_2007.csv
Outputs: results/prospective_2007.json
Paper: Table 9; Section 5.4.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prospective import ctrl_of, stiction_of, theta_with, offsets_of
from release_2007 import load_rel
from twin_three_loop import x03, noise3, sim3
from common import count_reversals
df = load_rel('20.07', ['train1.csv.gz', 'train2.csv.gz']); g = lambda c: df[c].values.astype(float)
I = dict(SPL=g('SPL'), SPP=g('SPP'), SP3=g('SP3'), L=g('P1_LIT01'), P=g('P1_PIT01'), F1=g('P1_FT01Z'), F3Z=g('P1_FT03Z'), F3=g('P1_FT03'),
         ZL=g('P1_LCV01Z'), DL=g('P1_LCV01D'), ZP=g('P1_PCV01Z'), DP=g('P1_PCV01D'), Z3=g('P1_FCV03Z'), D3=g('P1_FCV03D'))
R7 = pd.read_csv('../results/release_2007.csv', dtype={'release': str}).set_index('release').loc['20.07']
c_rel = np.array([R7.L_kp, R7.L_ki, R7.L_kf, R7.P_kp, R7.P_ki, R7.F_kp, R7.F_ki, 0.]); lag_rel = int(R7.L_lag)
s_rel = [(R7.LCV01_fs, R7.LCV01_fd), (R7.PCV01_fs, R7.PCV01_fd), (R7.FCV03_fs, R7.FCV03_fd)]
c_new, lag_new = ctrl_of('23.05'); s_new = stiction_of('23.05'); off = offsets_of(I); n = len(I['L']); W = 21600
c_ki = c_new.copy(); c_ki[1] = c_rel[1]; c_ki[3:7] = c_rel[3:7]
c_lvl = c_rel.copy(); c_nc = c_new.copy(); c_nc[3:7] = c_rel[3:7]
variants = {'prediction': (c_rel, lag_rel, s_rel), 'no change': (c_nc, lag_rel, s_new), 'only level Ki': (c_ki, lag_rel, s_new),
            'level gains only (23.05 valves)': (c_lvl, lag_rel, s_new)}
wins = list(range(1800, n - W + 1, W)); e_pl = np.abs(I['L'] - I['SPL'])
plant = dict(iae=float(e_pl[1800:].mean()), rev_h=float(count_reversals(I['ZL'][1800:], 0.15) / ((n - 1800) / 3600)))
pw = np.array([e_pl[s:s + W].mean() for s in wins])
out = dict(plant=plant, gains_2007=dict(kp=float(R7.L_kp), ki=float(R7.L_ki), kf=float(R7.L_kf), R2=float(R7.L_R2)),
           ki_ratio_to_2305=float(R7.L_ki / c_new[1]), valves_2007=s_rel, hours=n / 3600)
WW = {}
for nm, (c, lag, s) in variants.items():
    th = theta_with(I, s, off); iae, rv, ww = [], [], []
    for sd in range(5):
        L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, c, np.zeros(4), noise3(I), lag, sd)
        e = np.abs(L - I['SPL']); iae.append(e[1800:].mean()); rv.append(count_reversals(ZL[1800:], 0.15) / ((n - 1800) / 3600))
        ww.append([e[s0:s0 + W].mean() for s0 in wins])
    out[nm] = dict(iae=float(np.mean(iae)), rev_h=float(np.mean(rv))); WW[nm] = np.mean(ww, 0)
    if nm == 'prediction':
        tw = np.mean(ww, 0); rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            k = rng.integers(0, len(wins), len(wins)); bs.append(tw[k].mean() / pw[k].mean() - 1)
        out['prediction_error_pct'] = [100 * (tw.mean() / pw.mean() - 1), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
rng = np.random.default_rng(1); ex = []
for _ in range(2000):
    k = rng.integers(0, len(wins), len(wins)); a, b, p = WW['no change'][k].mean(), WW['prediction'][k].mean(), pw[k].mean()
    ex.append(100 * (a - b) / (a - p))
out['explained_ci95'] = [float(np.percentile(ex, 2.5)), float(np.percentile(ex, 97.5))]
e = (I['SPL'] - I['L']); x = (e - e.mean())[:40000]; ac = np.correlate(x, x, 'full')[len(x) - 1:]; ac /= ac[0]
from scipy.signal import find_peaks
pk, _ = find_peaks(ac[60:2000], height=0.05); out['plant_period_s'] = float(pk[0] + 60) if len(pk) else None
nc, pr = out['no change']['iae'], out['prediction']['iae']
out['explained_pct'] = 100 * (nc - pr) / (nc - plant['iae']) if nc != plant['iae'] else None
json.dump(out, open('../results/prospective_2007.json', 'w'), indent=1); print(json.dumps(out, indent=1, default=float))
