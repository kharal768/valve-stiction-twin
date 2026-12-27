"""Whether a larger or slower level disturbance makes the twin's oscillation as irregular as the plant's.

Inputs: results/disturbance_model.json, results/pub_designs.json, results/pub_summary.csv
Outputs: results/disturbance_acf_fidelity.csv, results/disturbance_acf_summary.csv,
    results/disturbance_acf.json
Paper: Section 5.2.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import kendalltau
import published_compensator_tests as PT
from compensation_design import inputs3, windows, ensemble, K, A
from twin_three_loop import theta3, ctrl3, x03, noise3
from calibration_objective import sig3
from disturbance import ar1
from published_compensators import sim3x
R = '../results'
DM0 = json.load(open(f'{R}/disturbance_model.json'))
var0 = DM0['s'] ** 2 / (1 - DM0['phi'] ** 2)          # stationary variance of the fitted disturbance
I3, I4 = inputs3(3), inputs3(4)


def setting(scale, tau):
    phi = float(np.exp(-1.0 / tau)); s = float(np.sqrt(var0 * (1 - phi ** 2)) * scale)   # stationary std x scale
    return phi, s


rows = []
for fi, I in [(3, I3), (4, I4)]:
    n = len(I['L']); th = theta3(I, K, A)
    rows.append(dict(file=fi, scale=np.nan, tau=np.nan, model='plant', **sig3(I['L'][1800:], I['SPL'][1800:], I['P'][1800:], I['SPP'][1800:], I['ZL'][1800:], I['ZP'][1800:], I['Z3'][1800:], I['DL'][1800:], I['F3Z'][1800:], I['SP3'][1800:])))
    for tau in [95.0, 600.0, 1800.0]:
        for scale in [0.0, 1.0, 2.0, 4.0, 8.0]:
            if scale == 0 and tau != 95.0: continue
            phi, s = setting(scale, tau)
            for sd in range(3):
                d = ar1(n, phi, s, sd + 777) if scale > 0 else np.zeros(n)
                L, P, F, G, ZL, ZP, Z3, DL, DP, D3, U, na, nc = sim3x(I['SPL'], I['SPP'], I['SP3'], x03(I), th, ctrl3(3), np.zeros(4), noise3(I), 3, sd, 0, np.zeros(4), PT.FH, d)
                rows.append(dict(file=fi, scale=scale, tau=tau, model='twin', **sig3(L[1800:], I['SPL'][1800:n], P[1800:], I['SPP'][1800:n], ZL[1800:], ZP[1800:], Z3[1800:], DL[1800:], G[1800:], I['SP3'][1800:n])))
F = pd.DataFrame(rows); F.to_csv(f'{R}/disturbance_acf_fidelity.csv', index=False)
cols = ['iaeL', 'eL_std', 'periodL', 'acpkL', 'revL_h', 'slipsL_h']
plant = F[F.model == 'plant'][cols].mean()
tw = F[F.model == 'twin'].groupby(['tau', 'scale'])[cols].mean()
print('plant', plant.round(3).to_dict()); print(tw.round(3).to_string())
best = (tw.acpkL - plant.acpkL).abs().idxmin(); tau_b, scale_b = best
phi_b, s_b = setting(scale_b, tau_b)
print('closest autocorrelation: tau', tau_b, 'scale', scale_b, tw.loc[best].round(3).to_dict(), flush=True)

# (2) fixed designs under that disturbance
D = json.load(open(f'{R}/pub_designs.json'))
D = {k: v for k, v in D.items() if not k.endswith('_k1')}
tew = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000]); tee = ensemble(I3, 25, 2)
PT.DIST['on'] = True; PT.DM['phi'] = phi_b; PT.DM['s'] = s_b
T = {st: PT.evaluate(tew, tee, st, p) for st, p in D.items()}
S = PT.summ(T, T['none']); S.to_csv(f'{R}/disturbance_acf_summary.csv', index=False)
print(S[['strategy', 'iae', 'revL', 'travelL', 'n_both', 'd_iae_pct', 'd_rev_pct']].round(2).to_string())
H = pd.read_csv(f'{R}/pub_summary.csv').set_index('strategy'); Sp = S.set_index('strategy'); idx = [i for i in Sp.index if i in H.index]
tau_k = kendalltau(H.loc[idx, 'iae'], Sp.loc[idx, 'iae'])
win = {st: int(((t.groupby('win').iae.mean() < T['none'].groupby('win').iae.mean()) & (t.groupby('win').revL.mean() < T['none'].groupby('win').revL.mean())).sum()) for st, t in T.items()}
out = dict(tau_s=float(tau_b), scale=float(scale_b), phi=phi_b, s=s_b, plant_acpk=float(plant.acpkL), twin_acpk=float(tw.loc[best].acpkL),
           twin_iae=float(tw.loc[best].iaeL), plant_iae=float(plant.iaeL), kendall_tau_iae=float(tau_k.statistic), n_strategies=len(idx), windows_both=win)
json.dump(out, open(f'{R}/disturbance_acf.json', 'w'), indent=1); print(json.dumps(out, indent=1))
