"""Joint (kappa, a') grid of the calibration mismatch on files 1 and 2.

Inputs: none read directly.
Outputs: results/calib_joint_grid.csv, results/calib_joint_grid.json
Paper: Section 5.2.
"""
import json, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open('calib_select.py').read().split('rows = []')[0])   # data, targets and mismatch() of the frozen rule
rows = []
for a in [0.94, 0.945, 0.95, 0.955, 0.957, 0.96, 0.965, 0.97]:
    for k in np.round(np.arange(1.2, 2.81, 0.1), 2):
        rows.append(dict(alpha=a, kappa=float(k), mismatch_file1=mismatch(1, k, a), mismatch_file2=mismatch(2, k, a)))
G = pd.DataFrame(rows); G['sum'] = G.mismatch_file1 + G.mismatch_file2
G.to_csv(R + 'calib_joint_grid.csv', index=False)
out = {c: G.loc[G[c].idxmin(), ['kappa', 'alpha', 'mismatch_file1', 'mismatch_file2', 'sum']].to_dict()
       for c in ('mismatch_file1', 'mismatch_file2', 'sum')}
json.dump(out, open(R + 'calib_joint_grid.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
print(G.pivot(index='kappa', columns='alpha', values='mismatch_file2').round(2).to_string())
