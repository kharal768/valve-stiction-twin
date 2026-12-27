"""Additional rows of the identification and twin ablation tables.

Inputs: results/three_loop_calibration_lag3.json, results/arx_twin.json
Outputs: results/ablation_identification_extra.csv, results/ablation_twin_extra.csv
Paper: Supplementary Tables S5 and S8.
"""
import numpy as np, pandas as pd, json
import stiction_identification as SM
from common import load_all
from direct_band import direct
from compensation_design import inputs3, theta3, ctrl3, x03, noise3
from twin_three_loop import sim3
from calibration_objective import sig3
import data_driven_twin as dd
R = '../results/'
dfs = load_all()
d1 = dfs[0]['P1_LCV01D'].values.astype(float); z1 = dfs[0]['P1_LCV01Z'].values.astype(float)
fs, fd, n, off = direct(d1, z1); fsg, fdg = round(fs / 0.05) * 0.05, round(min(fd, fs) / 0.05) * 0.05
ev = [SM.evaluate(df['P1_LCV01D'].values.astype(float), df['P1_LCV01Z'].values.astype(float), fsg, fdg, 0, off) for df in dfs[1:]]
m = {k: float(np.mean([e[k] for e in ev])) for k in ev[0]}
row5 = dict(criterion='direct reading (gap at slip)', fs=fsg, fd=fdg, delay=0, rate_err=100 * (m['sim_rate'] / m['real_rate'] - 1),
            size_err=100 * (m['sim_move'] / m['real_move'] - 1), dwell_err=100 * (m['sim_dwell'] / m['real_dwell'] - 1),
            rev_err=100 * (m['sim_rev'] / m['real_rev'] - 1), rmse=m['rmse_stiction'], rmse_linear=m['rmse_linear'])
print(row5, flush=True)
C = json.load(open(R + 'three_loop_calibration_lag3.json')); K, A = C['kappa'], C['alpha']
STATS = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']
files = {f: inputs3(f) for f in (3, 4)}
plant = {f: sig3(I['L'], I['SPL'], I['P'], I['SPP'], I['ZL'], I['ZP'], I['Z3'], I['DL'], I['F3Z'], I['SP3']) for f, I in files.items()}
AR = dd.pack(json.load(open(R + 'arx_twin.json')))
rows = []
for nm in ['LCV01 band from direct reading', 'black-box ARX process, no calibration', 'black-box ARX process, flow gain x kappa']:
    sc = []; dI = []; dR = []
    for f, I in files.items():
        S = []
        for sd in range(3):
            if nm.startswith('LCV01'):
                L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), theta3(I, K, A, stiction=dict(fs=fsg, fd=fdg)), ctrl3(3), np.zeros(4), noise3(I), 3, sd)
            else:
                kap = 1.0 if 'no calibration' in nm else K
                L, P, G, ZL, ZP, Z3, DL = dd.sim_arx(I['SPL'], I['SPP'], I['SP3'], x03(I), theta3(I, K, None), ctrl3(3), np.zeros(4), noise3(I), 3, sd, *AR, kap)
            S.append(sig3(L, I['SPL'], P, I['SPP'], ZL, ZP, Z3, DL, G, I['SP3']))
        s = {k: np.nanmean([x[k] for x in S]) for k in STATS}
        sc += [abs(np.log(s[k] / plant[f][k])) for k in STATS if np.isfinite(s[k]) and s[k] > 0]
        dI.append(100 * (s['iaeL'] / plant[f]['iaeL'] - 1)); dR.append(100 * (s['revL_h'] / plant[f]['revL_h'] - 1))
    rows.append(dict(variant=nm, T2=float(np.mean(sc)), iae_err=float(np.mean(dI)), rev_err=float(np.mean(dR))))
    print(rows[-1], flush=True)
pd.DataFrame([row5]).to_csv(R + 'ablation_identification_extra.csv', index=False)
pd.DataFrame(rows).to_csv(R + 'ablation_twin_extra.csv', index=False)
