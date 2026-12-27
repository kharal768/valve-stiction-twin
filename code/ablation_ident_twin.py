"""Ablations of the identification criterion and of the twin components.

Inputs: results/three_loop_calibration_lag3.json
Outputs: results/ablation_identification.csv, results/ablation_twin.csv
Paper: Supplementary Tables S5 and S8.
"""
import json, numpy as np, pandas as pd
from common import load_all, he_stiction, count_reversals
import stiction_identification as SM
from twin_three_loop import inputs3, sim3, theta3, ctrl3, x03, noise3
from calibration_objective import sig3

R = '../results/'
# ---------------- (a) identification criterion ----------------
dfs = load_all()
d1 = dfs[0]['P1_LCV01D'].values.astype(float); z1 = dfs[0]['P1_LCV01Z'].values.astype(float)


def fit_var(d, z, mode):
    H = len(d) / 3600; fr = SM.feats(z, H); off = np.median(z - d); best = None
    for dl in range(0, 9):
        xl = np.roll(d, dl) + off; rl = np.sqrt(np.mean((z[20:] - xl[20:]) ** 2))
        for fs in np.arange(0.1, 1.61, 0.05):
            for fd in np.arange(0, fs + 1e-9, 0.05):
                x = he_stiction(d, fs, fd, dl, 0.0, z[0] - off) + off
                r = np.sqrt(np.mean((z[20:] - x[20:]) ** 2)); mom = np.sum(np.abs(np.log((SM.feats(x, H) + 1e-6) / (fr + 1e-6))))
                J = {'full': mom + 2 * r / rl, 'moments only': mom, 'RMSE only': r}[mode]
                if best is None or J < best[0]: best = (J, round(fs, 2), round(fd, 2), dl, off)
    return best


ident = []
for mode in ['full', 'moments only', 'RMSE only']:
    J, fs, fd, dl, off = fit_var(d1, z1, mode)
    ev = [SM.evaluate(df['P1_LCV01D'].values.astype(float), df['P1_LCV01Z'].values.astype(float), fs, fd, dl, off) for df in dfs[1:]]
    m = {k: float(np.mean([e[k] for e in ev])) for k in ev[0]}
    ident.append(dict(criterion=mode, fs=fs, fd=fd, delay=dl,
                      rate_err=100 * (m['sim_rate'] / m['real_rate'] - 1), size_err=100 * (m['sim_move'] / m['real_move'] - 1),
                      dwell_err=100 * (m['sim_dwell'] / m['real_dwell'] - 1), rev_err=100 * (m['sim_rev'] / m['real_rev'] - 1),
                      rmse=m['rmse_stiction'], rmse_linear=m['rmse_linear']))
    print(ident[-1], flush=True)
pd.DataFrame(ident).to_csv(R + 'ablation_identification.csv', index=False)

# ---------------- (b) twin components ----------------
C = json.load(open(R + 'three_loop_calibration_lag3.json')); K, A = C['kappa'], C['alpha']
STATS = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']
files = {f: inputs3(f) for f in (3, 4)}
plant = {f: sig3(I['L'], I['SPL'], I['P'], I['SPP'], I['ZL'], I['ZP'], I['Z3'], I['DL'], I['F3Z'], I['SP3']) for f, I in files.items()}
# LCV01 bands from (a), to propagate the identification ablation into the twin
bands = {r['criterion']: dict(fs=r['fs'], fd=r['fd']) for r in ident}


def variant(name, I):
    th = theta3(I, K, A); c = ctrl3(3); lag = 3
    if name == 'kappa only (a\'=a)': th = theta3(I, K, None)
    elif name == 'a\' only (kappa=1)': th = theta3(I, 1.0, A)
    elif name == 'identified flow law (kappa=1)': th = theta3(I, 1.0, None)
    elif name == 'controller lag 1 s': lag = 1
    elif name == 'no feed-forward': c[2] = 0.0
    elif name == 'no LCV01-pressure coupling': th[19] = 0.0
    elif name == 'no level-dependent outflow': th[24] = 0.0
    elif name == 'ideal LCV01': th = theta3(I, K, A, (False, True, True))
    elif name == 'ideal PCV01 and FCV03': th = theta3(I, K, A, (True, False, False))
    elif name == 'ideal valves': th = theta3(I, K, A, (False, False, False))
    elif name.startswith('LCV01 band from'): th = theta3(I, K, A, stiction=bands[name.split('from ')[1]])
    return th, c, lag


names = ['full calibrated twin', "kappa only (a'=a)", "a' only (kappa=1)", 'identified flow law (kappa=1)', 'controller lag 1 s',
         'no feed-forward', 'no LCV01-pressure coupling', 'no level-dependent outflow', 'ideal LCV01', 'ideal PCV01 and FCV03',
         'ideal valves', 'LCV01 band from moments only', 'LCV01 band from RMSE only']
rows = []
for nm in names:
    sc = []; dI = []; dR = []
    for f, I in files.items():
        th, c, lag = variant(nm, I); S = []
        for sd in range(3):
            o = sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, c, np.zeros(4), noise3(I), lag, sd)
            L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = o
            S.append(sig3(L, I['SPL'], P, I['SPP'], ZL, ZP, Z3, DL, G, I['SP3']))
        s = {k: np.nanmean([x[k] for x in S]) for k in STATS}
        sc += [abs(np.log(s[k] / plant[f][k])) for k in STATS if np.isfinite(s[k]) and s[k] > 0]
        dI.append(100 * (s['iaeL'] / plant[f]['iaeL'] - 1)); dR.append(100 * (s['revL_h'] / plant[f]['revL_h'] - 1))
    rows.append(dict(variant=nm, T2=float(np.mean(sc)), iae_err=float(np.mean(dI)), rev_err=float(np.mean(dR))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R + 'ablation_twin.csv', index=False)
