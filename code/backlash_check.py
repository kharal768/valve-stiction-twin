"""Mechanical backlash test: demand-position gap before reversing and continuing movements.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/backlash_check.csv
Paper: Section 5.1; Supplementary Section S2.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, movements

rows = []
for f in range(1, 5):
    df = load(f)
    for v in ('LCV01', 'PCV01', 'FCV03'):
        d = df[f'P1_{v}D'].values.astype(float); z = df[f'P1_{v}Z'].values.astype(float)
        off = float(np.median(z - d)); st, sz = movements(np.ascontiguousarray(z), 0.15)
        st, sz = st[1:], sz[1:]; prev = np.sign(movements(np.ascontiguousarray(z), 0.15)[1][:-1])
        rev = np.sign(sz) != prev
        gap = np.abs(d[st - 1] + off - z[st - 1])
        end = st.copy(); n = len(z)
        for i, k in enumerate(st):      # end of the merged movement
            s = np.sign(sz[i]); k += 1
            while k < n and abs(z[k] - z[k - 1]) > 0.15 and np.sign(z[k] - z[k - 1]) == s: k += 1
            end[i] = min(k, n - 1)
        resid = np.abs(d[end] + off - z[end])
        rows.append(dict(valve=v, file=f, n=len(st), share_reversing=float(rev.mean()),
                         gap_continue=float(np.median(gap[~rev])), gap_reverse=float(np.median(gap[rev])),
                         size_continue=float(np.median(np.abs(sz[~rev]))), size_reverse=float(np.median(np.abs(sz[rev]))),
                         residual_after=float(np.median(resid))))
D = pd.DataFrame(rows); D.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../results/backlash_check.csv'), index=False)
print(D.round(3).to_string())
print(D.groupby('valve')[['gap_continue', 'gap_reverse', 'residual_after']].mean().round(3).to_string())
