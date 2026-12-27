"""Frozen calibration rule: multi-start Nelder-Mead on file 1, selection among local optima on design file 2.

Inputs: none read directly.
    read by imported functions: results/stiction_params.json, results/stiction_bootstrap.csv,
    results/three_loop_calibration_lag3.json, results/twin_params.json, results/pressure_params.json,
    results/outflow_params.json, results/pi_oe.json, data/raw/train*.parquet
Outputs: results/calib_select_starts.csv, results/calib_selected.json, results/calib_profile.csv
Paper: kappa = 2.24, a' = 0.954 (Section 5.2).
"""
import json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
from calibration_objective import run3, sigrun, KEYS, sig3
from compensation_design import inputs3
R = '../results/'
N = 100000
I = {f: inputs3(f) for f in (1, 2)}
tgt = {f: sig3(I[f]['L'][:N], I[f]['SPL'][:N], I[f]['P'][:N], I[f]['SPP'][:N], I[f]['ZL'][:N], I[f]['ZP'][:N], I[f]['Z3'][:N], I[f]['DL'][:N]) for f in I}


def mismatch(f, k, a):
    v = []
    for sd in range(4):
        s = sigrun(I[f], run3(I[f], k, a, 3, nmax=N, seed=sd), N)
        x = sum(abs(np.log((s[q] + 1e-6) / (tgt[f][q] + 1e-6))) for q in KEYS if np.isfinite(s[q]))
        v.append(x if np.isfinite(x) else 1e6)
    return float(np.mean(v))


rows = []
for k0 in [1.3, 1.6, 2.0, 2.4, 3.0]:
    obj = lambda x: mismatch(1, float(np.exp(x[0])), float(1 / (1 + np.exp(-x[1]))))
    r = minimize(obj, [np.log(k0), np.log(0.95 / 0.05)], method='Nelder-Mead', options=dict(maxiter=120, xatol=1e-3, fatol=1e-3))
    k, a = float(np.exp(r.x[0])), float(1 / (1 + np.exp(-r.x[1])))
    rows.append(dict(start=k0, kappa=k, alpha=a, mismatch_file1=float(r.fun), mismatch_file2=mismatch(2, k, a)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(R + 'calib_select_starts.csv', index=False)
# also evaluate the frozen calibration (kappa = 2.24, a' = 0.954)
rows.append(dict(start='reported', kappa=2.1673270558496074, alpha=0.9562253198212871,
                 mismatch_file1=mismatch(1, 2.1673270558496074, 0.9562253198212871), mismatch_file2=mismatch(2, 2.1673270558496074, 0.9562253198212871)))
print(rows[-1], flush=True)
S = pd.DataFrame(rows); S.to_csv(R + 'calib_select_starts.csv', index=False)
best = S.iloc[:-1].sort_values('mismatch_file2').iloc[0]
sel = dict(kappa=float(best.kappa), alpha=float(best.alpha), mismatch_file1=float(best.mismatch_file1),
           mismatch_file2=float(best.mismatch_file2), rule='lowest file-2 mismatch among file-1 local optima from five starts')
json.dump(sel, open(R + 'calib_selected.json', 'w'), indent=1); print('selected', sel, flush=True)
prof = [dict(kappa=k, mismatch_file1=mismatch(1, k, sel['alpha']), mismatch_file2=mismatch(2, k, sel['alpha'])) for k in np.arange(1.2, 2.81, 0.1)]
pd.DataFrame(prof).to_csv(R + 'calib_profile.csv', index=False); print(pd.DataFrame(prof).round(3).to_string())
