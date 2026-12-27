"""Designs and rankings at the calibrations kappa = 1.6 and 2.1 chosen from the joint grid.

Inputs: results/calib_joint_grid.json, results/pub_designs.json, results/pub_summary.csv
Outputs: results/kappa_joint_grid_fidelity_*.csv, results/kappa_joint_grid_summary_*.csv,
    results/kappa_joint_grid_*.json
Paper: Section 5.3.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import kendalltau
import published_compensator_tests as PT
from compensation_design import inputs3, windows, ensemble
from calibration_objective import run3, sigrun, sig3
R = '../results'
which = sys.argv[1] if len(sys.argv) > 1 else 'sum'
g = json.load(open(f'{R}/calib_joint_grid.json'))[which]; k, a = float(g['kappa']), float(g['alpha'])
I3, I4 = inputs3(3), inputs3(4)
rows = []
for fi, I in [(3, I3), (4, I4)]:
    n = len(I['L'])
    rows.append(dict(file=fi, source='plant', **sig3(I['L'][1800:], I['SPL'][1800:], I['P'][1800:], I['SPP'][1800:], I['ZL'][1800:], I['ZP'][1800:], I['Z3'][1800:], I['DL'][1800:], I['F3Z'][1800:], I['SP3'][1800:])))
    for sd in range(3):
        L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = run3(I, k, a, 3, seed=sd)
        rows.append(dict(file=fi, source='twin', **sig3(L[1800:], I['SPL'][1800:n], P[1800:], I['SPP'][1800:n], ZL[1800:], ZP[1800:], Z3[1800:], DL[1800:], G[1800:], I['SP3'][1800:n])))
F = pd.DataFrame(rows); F.to_csv(f'{R}/kappa_joint_grid_fidelity_{which}.csv', index=False)
cols = ['iaeL', 'eL_std', 'periodL', 'acpkL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std']
fid = F.groupby('source')[cols].mean(); print(fid.round(3).T.to_string())
D = {s: p for s, p in json.load(open(f'{R}/pub_designs.json')).items() if not s.endswith('_k1')}
tew = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000]); tee = ensemble(I3, 25, 2, kappa=k, alpha=a)
T = {st: PT.evaluate(tew, tee, st, p) for st, p in D.items()}
S = PT.summ(T, T['none']); S.to_csv(f'{R}/kappa_joint_grid_summary_{which}.csv', index=False)
print(S[['strategy', 'iae', 'revL', 'n_both', 'd_iae_pct', 'd_rev_pct']].round(2).to_string())
H = pd.read_csv(f'{R}/pub_summary.csv').set_index('strategy'); Sp = S.set_index('strategy'); idx = [i for i in Sp.index if i in H.index]
win = {st: int(((t.groupby('win').iae.mean() < T['none'].groupby('win').iae.mean()) & (t.groupby('win').revL.mean() < T['none'].groupby('win').revL.mean())).sum()) for st, t in T.items()}
out = dict(kappa=k, alpha=a, which=which, fidelity_twin=fid.loc['twin'].to_dict(), fidelity_plant=fid.loc['plant'].to_dict(),
           kendall_tau_iae=float(kendalltau(H.loc[idx, 'iae'], Sp.loc[idx, 'iae']).statistic), n_strategies=len(idx), windows_both=win,
           designs=S.set_index('strategy')[['d_iae_pct', 'd_rev_pct', 'n_both']].round(2).to_dict('index'))
json.dump(out, open(f'{R}/kappa_joint_grid_{which}.json', 'w'), indent=1); print(json.dumps({x: out[x] for x in ['kappa', 'alpha', 'kendall_tau_iae']}, indent=1))
