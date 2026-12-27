"""Check of the K-means reimplementation on self-regulating benchmark loops.

Inputs: none read directly.
    read by imported functions: results/three_loop_calibration_lag3.json,
    ../benchmark/reference/T1_truth.csv, results/twin_params.json, results/pressure_params.json,
    results/stiction_params.json, results/outflow_params.json, results/pi_oe.json, data/raw/train*.parquet,
    results/stiction_bootstrap.csv
Outputs: results/kmeans_selfreg_check.csv, results/kmeans_selfreg_check.json
Paper: Supplementary Section S5.
"""
import sys, os, numpy as np, pandas as pd, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numba import njit
from twin_two_loop import stick
from twomove_selfreg_check import CASES, TS
from kmeans_baseline import zheng


@njit(cache=True)
def pi_loop(n, Ad, Bd, Cd, dly, kp, ki, fs, fd, noise, seed, sp, damp, dper):
    np.random.seed(seed); xs = np.zeros(Ad.shape[0]); y = np.zeros(n); x = np.zeros(n); D = np.zeros(n); E = np.zeros(n); xv = 0.0
    for k in range(1, n):
        E[k - 1] = sp - (y[k - 1] + damp * np.sin(2 * np.pi * (k - 1) * 0.5 / dper) + noise * np.random.randn())
        D[k] = D[k - 1] + kp * (E[k - 1] - (E[k - 2] if k >= 2 else 0.0)) + ki * E[k - 1]
        xv = stick(D[k], xv, fs, fd); x[k] = xv
        j = k - dly if k - dly >= 0 else 0
        xs = Ad @ xs + Bd[:, 0] * x[j]; y[k] = (Cd @ xs)[0]
    return y, x, D


rows = []; n = int(20000 / TS)
for lab, ((Ad, Bd, Cd), dly, kc, kint, fs, fd, sp) in list(CASES.items())[:2]:
    for valve, (f1, f2, da) in [('sticky', (fs, fd, 0.0)), ('ideal, external oscillation', (0.0, 0.0, 0.1 * sp))]:
        for sd in range(10):
            y, x, D = pi_loop(n, Ad, Bd, Cd, dly, kc, kint * TS, f1, f2, 0.01, sd, sp, da, 200.0)
            ym = y + da * np.sin(2 * np.pi * np.arange(n) * TS / 200.0) + 0.01 * np.random.default_rng(sd).standard_normal(n)   # measured PV
            k0 = n // 2
            for rb in [False, True]:
                try: b, S, m = zheng(D[k0:], ym[k0:], 1, rb)
                except (IndexError, ValueError): b, S, m = 0.0, 0.0, 0   # no PV change above noise: nothing to flag
                rows.append(dict(case=lab, valve=valve, true_fs=f1, seed=sd, robust=rb, beta=b, band=S, episodes=m))
R = pd.DataFrame(rows); R.to_csv('../results/kmeans_selfreg_check.csv', index=False)
G = R.groupby(['case', 'valve', 'robust']).agg(beta_mean=('beta', 'mean'), band_median=('band', 'median'), flagged=('beta', lambda v: int((v > 0).sum())), n=('beta', 'size'))
print(G.round(2).to_string())
json.dump({f'{c}|{v}|{"robust" if r else "literal"}': d for (c, v, r), d in G.round(3).to_dict('index').items()}, open('../results/kmeans_selfreg_check.json', 'w'), indent=1)
