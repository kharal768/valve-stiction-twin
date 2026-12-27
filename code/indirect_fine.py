"""Indirect inference on a finer and wider fs grid with 20 synthetic replicates per known band.

Inputs: results/calibration.json
Outputs: results/indirect_fine.csv, results/indirect_fine.json
Paper: Section 5.1; Supplementary Section S5.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
from scipy.optimize import minimize
from opv_identifiability import feats, sim, J
from twin_two_loop import inputs
from calibrate_two_loop import run
CAL = json.load(open('../results/calibration.json')); N = 40000
GRID = [(round(fs, 2), round(r * fs, 3)) for fs in np.arange(0.0, 1.81, 0.1) for r in (0.0, 0.3) if not (fs == 0 and r > 0)]


def estimate(args):
    tag, I_, fr = args; res = []
    for fs, fd in GRID:
        x0 = [np.log(CAL['kappa']), np.log(CAL['alpha'] / (1 - CAL['alpha']))]
        r = minimize(lambda x: J(fr, sim(I_, fs, fd, np.exp(x[0]), 1 / (1 + np.exp(-x[1])), N)), x0, method='Nelder-Mead',
                     options=dict(maxfev=20, xatol=1e-2, fatol=1e-3))
        res.append((fs, fd, float(r.fun)))
    res.sort(key=lambda t: t[2]); jmin = res[0][2]
    flat = [t[0] for t in res if t[2] <= 1.05 * jmin]
    return dict(data=tag, fs_hat=res[0][0], fd_hat=res[0][1], J=jmin, flat_fs_min=min(flat), flat_fs_max=max(flat))


if __name__ == '__main__':
    I1 = inputs(1); jobs = []
    for fs0 in (0.45, 0.90, 1.35):
        for sd in range(20):
            import calibrate_two_loop as CB
            keep = dict(CB.S['LCV01']); CB.S['LCV01'].update(fs=fs0, fd=0.0)
            (L, P, F, ZL, ZP, DL, DP), _ = run(I1, CAL['kappa'], CAL['alpha'], None, sd); CB.S['LCV01'].update(keep)
            S_ = dict(I1)
            S_['L'] = L; S_['P'] = P; S_['DL'] = DL; S_['DP'] = DP
            jobs.append((f'synth:{fs0}:{sd}', S_, feats(L[:N], I1['SPL'][:N], DL[:N], P[:N], I1['SPP'][:N])))
    for fi in (1, 2, 3, 4):
        I = inputs(fi); jobs.append((f'plant:{fi}', I, feats(I['L'][:N], I['SPL'][:N], I['DL'][:N], I['P'][:N], I['SPP'][:N])))
    with Pool(2) as p:
        out = p.map(estimate, jobs)
    D = pd.DataFrame(out); D.to_csv('../results/indirect_fine.csv', index=False)
    syn = D[D.data.str.startswith('synth')].copy(); syn['fs_true'] = syn.data.str.split(':').str[1].astype(float)
    syn['err'] = syn.fs_hat - syn.fs_true
    summ = syn.groupby('fs_true').agg(mae=('err', lambda e: float(np.abs(e).mean())), bias=('err', 'mean'),
                                      within_0p1=('err', lambda e: float((np.abs(e) <= 0.1 + 1e-9).mean())),
                                      flat_width=('flat_fs_max', 'mean')).reset_index()
    summ['flat_width'] = syn.groupby('fs_true').apply(lambda g: float((g.flat_fs_max - g.flat_fs_min).mean())).values
    out = dict(synthetic=summ.to_dict('records'), plant=D[D.data.str.startswith('plant')].to_dict('records'))
    json.dump(out, open('../results/indirect_fine.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
