"""Fixed designs re-tested with the LCV01 band set to the direct reading.

Inputs: results/pub_designs.json
Outputs: results/direct_band_designs.csv
Paper: Section 5.3.
"""
import numpy as np, pandas as pd, json
import published_compensator_tests as pt
from compensation_design import inputs3, windows, ensemble
R = '../results/'
I3, I4 = inputs3(3), inputs3(4)
tew = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000]); tee = ensemble(I3, 25, 2)
D2 = json.load(open(R + 'pub_designs.json')); rows = []
ens = [(np.r_[np.array([0.95, 0.25]), th[2:]], sd) for th, sd in tee]
T = {st: pt.evaluate(tew, ens, st, D2[st]) for st in ['none', 'retune', 'twomove_retune', 'retune_ki', 'retune_ki57', 'deadband', 'knocker', 'twomove']}
b = T['none']
for st, t in T.items():
    rows.append(dict(case='direct reading', strategy=st, iae=t.iae.mean(), revL=t.revL.mean(), d_iae=100 * (t.iae.mean() / b.iae.mean() - 1),
                     d_rev=100 * (t.revL.mean() / b.revL.mean() - 1), n_both=int(((t.iae.values < b.iae.values) & (t.revL.values < b.revL.values)).sum())))
S = pd.DataFrame(rows); S.to_csv(R + 'direct_band_designs.csv', index=False); print(S.round(2).to_string())
