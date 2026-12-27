"""Persistence (file-1 plant statistics) as a model-free forecast of the test-file statistics.

Inputs: results/three_loop_fidelity_independent.csv, results/three_loop_fidelity_stats.csv,
    results/releases_comparison.csv, results/prospective_validation.csv, results/prospective_2007.json
Outputs: results/no_model_T2.csv, results/no_model_baselines.json
Paper: Table 5; benchmark task T2.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_three_loop import inputs3
from calibration_objective import sig3
R = '../results'
cols = ['iaeL', 'eL_std', 'periodL', 'acpkL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']


def plant_sig(fi):
    I = inputs3(fi); s = slice(1800, None)
    return sig3(I['L'][s], I['SPL'][s], I['P'][s], I['SPP'][s], I['ZL'][s], I['ZP'][s], I['Z3'][s], I['DL'][s], I['F3Z'][s], I['SP3'][s])


p1 = plant_sig(1); p34 = {k: np.mean([plant_sig(3)[k], plant_sig(4)[k]]) for k in cols}
C = pd.read_csv(f'{R}/three_loop_fidelity_independent.csv') if os.path.exists(f'{R}/three_loop_fidelity_independent.csv') else None
T = pd.read_csv(f'{R}/three_loop_fidelity_stats.csv') if os.path.exists(f'{R}/three_loop_fidelity_stats.csv') else None
rows = []
tw = None
if T is not None:
    t = T[(T.source == 'all sticky') & (T.file.isin([3, 4]))]; tw = {k: float(t[k].mean()) for k in cols if k in t}
for k in cols:
    r = dict(stat=k, plant_files34=p34[k], file1_prediction=p1[k], file1_error_pct=100 * (p1[k] / p34[k] - 1) if p34[k] else np.nan)
    if tw and k in tw: r.update(twin=tw[k], twin_error_pct=100 * (tw[k] / p34[k] - 1) if p34[k] else np.nan)
    rows.append(r)
D = pd.DataFrame(rows); D.to_csv(f'{R}/no_model_T2.csv', index=False); print(D.round(3).to_string())
# T3a
rel = pd.read_csv(f'{R}/releases_comparison.csv', dtype={'release': str}).set_index('release')
pv = pd.read_csv(f'{R}/prospective_validation.csv', dtype={'release': str})
base = float(rel.loc['23.05', 'L_iae']); out = {'base_2305_measured_iae': base}
for tag in ['21.03', '22.04']:
    pl = float(rel.loc[tag, 'L_iae']); tp = float(pv[(pv.release == tag) & (pv.source.str.contains('prediction'))].iaeL.mean()) if 'source' in pv else np.nan
    out[tag] = dict(plant=pl, no_model_error_pct=100 * (base / pl - 1), twin=tp, twin_error_pct=100 * (tp / pl - 1))
p7 = json.load(open(f'{R}/prospective_2007.json')) if os.path.exists(f'{R}/prospective_2007.json') else None
if p7:
    pl = p7['plant']['iae']; out['20.07'] = dict(plant=pl, no_model_error_pct=100 * (base / pl - 1), twin=p7['prediction']['iae'], twin_error_pct=100 * (p7['prediction']['iae'] / pl - 1))
json.dump(dict(T2=D.to_dict('records'), T3a=out), open(f'{R}/no_model_baselines.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
