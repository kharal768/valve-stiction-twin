"""Controllers read from the DCS-internal log (HAIEnd) and the twin calibrated with them.

Inputs: data/raw/end-train1.csv, results/pi_oe.json, results/outflow_params.json,
    results/kappa_series_calib_starts.csv, results/kappa_series_profile.csv
Outputs: results/dcs_lag1_designs.csv, results/dcs_controllers.json
Paper: Section 5.2.
"""
import json, os, sys, numpy as np, pandas as pd
from paths import DATA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import minimize
import kappa_series as ks
from twin_three_loop import inputs3, theta3, x03, noise3, ctrl3
from calibration_objective import sig3
R = '../results/'
END = DATA+'/raw/end-train1.csv'


def fitpi(u, sp, pv, ff=None, lags=range(0, 4), lo=0.5, hi=99.5):
    err = sp - pv; out = []
    for le in lags:
        idx = np.arange(6, len(u))
        X = [err[idx - le] - err[idx - le - 1], err[idx - le]]
        if ff is not None: X.append(ff[idx] - ff[idx - 1])
        X = np.column_stack(X); y = u[idx] - u[idx - 1]
        m = (u[idx] > lo) & (u[idx] < hi) & (u[idx - 1] > lo) & (u[idx - 1] < hi)
        c = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; r2 = 1 - np.var(y[m] - X[m] @ c) / np.var(y[m])
        out.append(dict(lag=le, r2=float(r2), coef=[float(v) for v in c]))
    return max(out, key=lambda d: d['r2'])


def read_dcs():
    E = pd.read_csv(END)
    lv = fitpi(E['1002.21-OUT'].values, E['1002.7-OUT'].values, E['DM-LIT01'].values, E['1002.20-OUT'].values)
    sc = np.polyfit(E['1002.30-OUT'], E['1002.31-OUT'], 1)
    pr = fitpi(E['1001.16-OUT'].values, E['1001.15-OUT'].values, E['DM-PIT01'].values)
    f3 = fitpi(E['1002.9-OUT'].values, E['1002.8-OUT'].values, E['DM-FT03Z'].values)
    chk = dict(ff_equals_fcv03_cmd_corr=float(np.corrcoef(E['1002.20-OUT'], E['DM-FCV03-D'])[0, 1]),
               level_out_to_LCV01D_maxabs=float(np.abs(E['1002.31-OUT'] - E['DM-LCV01-D']).max()),
               pressure_out_to_PCV01D_maxabs=float(np.abs(E['1001.20-OUT'] - E['DM-PCV01-D']).max()),
               level_pid_to_select_maxabs=float(np.abs(E['1002.30-OUT'] - E['1002.21-OUT']).max()))
    s = float(sc[0])
    gains = dict(level=dict(kp=lv['coef'][0] * s, ki=lv['coef'][1] * s, kf=lv['coef'][2] * s, lag=lv['lag'], r2=lv['r2'], out_scale=s),
                 pressure=dict(kp=pr['coef'][0], ki=pr['coef'][1], lag=pr['lag'], r2=pr['r2']),
                 outflow=dict(kp=f3['coef'][0], ki=f3['coef'][1], lag=f3['lag'], r2=f3['r2']))
    C = json.load(open(R + 'pi_oe.json')); O = json.load(open(R + 'outflow_params.json'))
    ident = dict(level=C['level'], pressure=C['pressure'], outflow=dict(kp=O['kp'], ki=O['ki']))
    return gains, ident, chk


def ctrl_dcs(g):
    c = ctrl3(3).copy()
    c[0], c[1], c[2] = g['level']['kp'], g['level']['ki'], g['level']['kf']
    c[3], c[4] = g['pressure']['kp'], g['pressure']['ki']; c[5], c[6] = g['outflow']['kp'], g['outflow']['ki']
    return c


def make_run(ctrl, lag):
    def run3s(I, cs, kap, seed=0, nmax=None, ctrl_=None, cmpL=np.zeros(4), th=None):
        sl = slice(0, nmax) if nmax else slice(None)
        return ks.sim3s(I['SPL'][sl], I['SPP'][sl], I['SP3'][sl], x03(I), theta3(I) if th is None else th,
                        ctrl if ctrl_ is None else ctrl_, cmpL, noise3(I), lag, seed, cs, kap, float(I['ZL'].mean()))
    return run3s


if __name__ == '__main__':
    import glob, shutil
    keep = {p: open(p, 'rb').read() for p in glob.glob(R + 'kappa_series_*')}   # ks.calibrate/score_designs overwrite these
    g, ident, chk = read_dcs()
    print(json.dumps(dict(dcs=g, identified=ident, checks=chk), indent=1), flush=True)
    cs, _, _ = ks.fit_series()
    out = dict(dcs=g, identified=ident, checks=chk, twins={})
    base = ctrl_dcs(g)
    for lag in (1, 3):
        rr = make_run(base, lag)
        ks.run3s = lambda I, cs_, kap, seed=0, nmax=None, ctrl=None, cmpL=np.zeros(4), th=None, rr=rr: rr(I, cs_, kap, seed, nmax, ctrl, cmpL, th)
        D1, T1 = ks.fidelity(cs, 1.0, 'dcs twin, kappa=1')
        kap, S = ks.calibrate(cs)
        D2, T2 = ks.fidelity(cs, kap, 'dcs twin, calibrated')
        m = D2.groupby('source').mean(numeric_only=True)
        out['twins'][f'lag{lag}'] = dict(T2_kappa1=T1, kappa_selected=kap, T2_calibrated=T2,
                                         starts=S.round(4).to_dict('records'), stats=m.drop(columns=['file', 'seed'], errors='ignore').round(4).to_dict('index'))
        print(lag, dict(T2_kappa1=T1, kappa=kap, T2=T2), flush=True)
        for f in ('kappa_series_calib_starts.csv', 'kappa_series_profile.csv'):
            pd.read_csv(R + f).to_csv(R + f.replace('kappa_series', f'dcs_lag{lag}'), index=False)
        if lag == 1:
            ks.DESIGNS = ks.DESIGNS; ks.ctrl3 = lambda lag_=3: base.copy()
            S2 = ks.score_designs(cs, kap)
            S2.to_csv(R + 'dcs_lag1_designs.csv', index=False)
            out['designs_lag1'] = S2.round(3).to_dict('records')
        json.dump(out, open(R + 'dcs_controllers.json', 'w'), indent=1)
    for p, b in keep.items(): open(p, 'wb').write(b)
