"""Predictive interval for release 20.07, as predictive_interval.py.

Inputs: results/kp_spread_2305.csv
Outputs: results/predictive_interval_2007.json
Paper: Table 9 (20.07).
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prospective_2007 as P7  # runs the point predictions and defines I, c_rel, lag_rel, s_rel, off
from prospective import theta_with
from twin_three_loop import x03, noise3, sim3
from common import count_reversals
S = pd.read_csv('../results/kp_spread_2305.csv'); cv_kp = S.kp.std() / S.kp.mean(); cv_ki = S.ki.std() / S.ki.mean(); sd_kf = S.kf.std()
rng = np.random.default_rng(42); I = P7.I; th = theta_with(I, P7.s_rel, P7.off); n = len(I['L']); v, r = [], []
for d in range(40):
    c = P7.c_rel.copy(); c[0] *= 1 + cv_kp * rng.standard_normal(); c[1] *= 1 + cv_ki * rng.standard_normal(); c[2] += sd_kf * rng.standard_normal()
    out = sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, c, np.zeros(4), noise3(I), P7.lag_rel, int(rng.integers(1e6)))
    v.append(np.abs((out[0] - I['SPL'])[1800:]).mean()); r.append(count_reversals(out[4][1800:], 0.15) / ((n - 1800) / 3600))
res = dict(iae_pi90=[float(x) for x in np.percentile(v, [5, 50, 95])], rev_pi90=[float(x) for x in np.percentile(r, [5, 50, 95])])
json.dump(res, open('../results/predictive_interval_2007.json', 'w'), indent=1); print(json.dumps(res))
