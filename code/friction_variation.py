"""Twin with a static band redrawn after each slip (slip-to-slip variation).

Inputs: results/stiction_params.json, results/three_loop_calibration_lag3.json,
    results/no_model_baselines.json, results/compensator_designs.json
Outputs: results/friction_var_grid_*.csv, results/friction_var_params.json, results/friction_var_heldout.csv,
    results/friction_var_calib_starts.csv, results/friction_var_calib.json,
    results/friction_var_fidelity.csv, results/friction_var_test.json, results/friction_var_designs_runs.csv,
    results/friction_var_designs.csv
Paper: Section 5.2.
"""
import json, numpy as np, pandas as pd
from numba import njit
from scipy.stats import ks_2samp
from scipy.optimize import minimize
from common import load_all, movements, count_reversals
from stiction_identification import feats
from twin_three_loop import inputs3, theta3, ctrl3, x03, noise3
from twin_two_loop import comp
from calibration_objective import sig3, KEYS
from compensation_design import windows, W, strat
R = '../results/'
SEEDS = range(5)
VALVES = ['LCV01', 'PCV01', 'FCV03']
T2KEYS = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']


@njit(cache=True)
def he_var(u, fs, fd, sig, seed, x0):
    np.random.seed(seed); n = u.shape[0]; x = np.empty(n); xp = x0
    f = fs * np.exp(sig * np.random.randn() - 0.5 * sig * sig)
    for k in range(n):
        ur = u[k] - xp
        if abs(ur) > f:
            xp = u[k] - np.sign(ur) * min(fd, f)
            f = fs * np.exp(sig * np.random.randn() - 0.5 * sig * sig)
        x[k] = xp
    return x


def sizes(z):
    return np.abs(movements(np.ascontiguousarray(z, dtype=float), 0.15)[1])


def crit(d, z, off, fs, fd, sig, H, fr, rl, sz_pl, seeds=SEEDS):
    J = []
    for sd in seeds:
        x = he_var(d, fs, fd, sig, sd, z[0] - off) + off
        fsim = feats(x, H); r = np.sqrt(np.mean((z[20:] - x[20:]) ** 2))
        J.append(np.sum(np.abs(np.log((fsim + 1e-6) / (fr + 1e-6)))) + 2 * r / rl + ks_2samp(sz_pl, sizes(x)).statistic)
    return float(np.mean(J))


def identify(dfs):
    P, rows = {}, []
    for v in VALVES:
        d = dfs[0][f'P1_{v}D'].values.astype(float); z = dfs[0][f'P1_{v}Z'].values.astype(float)
        H = len(d) / 3600; fr = feats(z, H); off = np.median(z - d); rl = np.sqrt(np.mean((z[20:] - d[20:] - off) ** 2)); szp = sizes(z)
        best = None; grid = []
        for fs in np.arange(0.5, 1.301, 0.05):
            for fd in np.arange(0, min(0.3, fs) + 1e-9, 0.05):
                for sig in np.arange(0, 0.601, 0.1):
                    J = crit(d, z, off, fs, fd, sig, H, fr, rl, szp); grid.append((v, fs, fd, sig, J))
                    if best is None or J < best[0]: best = (J, fs, fd, sig)
        g = pd.DataFrame(grid, columns=['valve', 'fs', 'fd', 'sigma', 'J'])
        b0 = g[g.sigma == 0].sort_values('J').iloc[0]
        P[v] = dict(fs=round(best[1], 2), fd=round(best[2], 2), sigma=round(best[3], 1), offset=float(off), J=best[0],
                    best_sigma0=dict(fs=round(b0.fs, 2), fd=round(b0.fd, 2), J=float(b0.J)))
        print(v, P[v], flush=True)
        g.to_csv(R + f'friction_var_grid_{v}.csv', index=False)
        S0 = json.load(open(R + 'stiction_params.json'))[v]
        for fi, df in enumerate(dfs, 1):
            d = df[f'P1_{v}D'].values.astype(float); z = df[f'P1_{v}Z'].values.astype(float); H = len(d) / 3600; fr = feats(z, H)
            for lab, fs, fd, sig in [('He model (paper)', S0['fs'], S0['fd'], 0.0), ('variable band', P[v]['fs'], P[v]['fd'], P[v]['sigma'])]:
                m = []
                for sd in SEEDS:
                    x = he_var(d, fs, fd, sig, sd, z[0] - off) + off; f = feats(x, H)
                    m.append([f[0] / fr[0] - 1, f[1] / fr[1] - 1, f[2] / fr[2] - 1, count_reversals(x, 0.15) / count_reversals(z, 0.15) - 1,
                              ks_2samp(sizes(z), sizes(x)).statistic])
                m = np.mean(m, 0)
                rows.append(dict(valve=v, file=fi, model=lab, rate_err=m[0], size_err=m[1], dwell_err=m[2], rev_err=m[3], size_KS=m[4]))
    json.dump(P, open(R + 'friction_var_params.json', 'w'), indent=1)
    pd.DataFrame(rows).to_csv(R + 'friction_var_heldout.csv', index=False)
    return P


@njit(cache=True)
def sim3v(SPL, SPP, SP3, x0, th, ctrl, cmpL, noise, lagL, seed, sig):
    """twin3.sim3 with a stick band redrawn after each slip (sig: [sigL, sigP, sig3])."""
    np.random.seed(seed)
    (fsL, fdL, offL, fsP, fdP, offP, fs3, fd3, off3, al, b0, b1, b2, c0, c1, c2, pa, pg0, pg1, pg2, oa, oh0, oh1, oh2, oh3, ma, mb) = th
    kpL, kiL, kfL, kpP, kiP, kp3, ki3, dbL = ctrl
    n = SPL.shape[0]
    L = np.empty(n); P = np.empty(n); F = np.empty(n); G = np.empty(n); ZL = np.empty(n); ZP = np.empty(n); Z3 = np.empty(n); DL = np.empty(n); DP = np.empty(n); D3 = np.empty(n)
    L[0], F[0], P[0], G[0], ZL[0], DL[0], ZP[0], DP[0], Z3[0], D3[0] = x0
    zl = ZL[0] - offL; zp = ZP[0] - offP; z3 = Z3[0] - off3
    EL = np.zeros(n); EP = np.zeros(n); E3 = np.zeros(n)
    stL = np.array([0.0, DL[0], DL[0]])
    fl = fsL * np.exp(sig[0] * np.random.randn() - 0.5 * sig[0] ** 2)
    fp = fsP * np.exp(sig[1] * np.random.randn() - 0.5 * sig[1] ** 2)
    f3 = fs3 * np.exp(sig[2] * np.random.randn() - 0.5 * sig[2] ** 2)
    for k in range(1, n):
        EL[k-1] = SPL[k-1] - (L[k-1] + noise[0] * np.random.randn())
        if dbL > 0:
            e = EL[k-1]; EL[k-1] = 0.0 if abs(e) < dbL else e - np.sign(e) * dbL
        EP[k-1] = SPP[k-1] - (P[k-1] + noise[1] * np.random.randn())
        E3[k-1] = SP3[k-1] - (G[k-1] + noise[2] * np.random.randn())
        j = k - lagL if k - lagL >= 1 else 1
        dff = D3[j] - D3[j-1] if j < k else 0.0
        DL[k] = min(max(DL[k-1] + kpL * (EL[j] - EL[j-1]) + kiL * EL[j] + kfL * dff, 0.), 100.)
        DP[k] = min(max(DP[k-1] + kpP * (EP[k-1] - (EP[k-2] if k >= 2 else EP[0])) + kiP * EP[k-1], 0.), 100.)
        D3[k] = min(max(D3[k-1] + kp3 * (E3[k-1] - (E3[k-2] if k >= 2 else E3[0])) + ki3 * E3[k-1], 0.), 100.)
        uL = comp(int(cmpL[0]), k, DL[k], DL[k-1], fsL, stL, cmpL[1], cmpL[2], cmpL[3])
        r = uL - zl
        if abs(r) > fl:
            zl = uL - np.sign(r) * min(fdL, fl); fl = fsL * np.exp(sig[0] * np.random.randn() - 0.5 * sig[0] ** 2)
        r = DP[k] - zp
        if abs(r) > fp:
            zp = DP[k] - np.sign(r) * min(fdP, fp); fp = fsP * np.exp(sig[1] * np.random.randn() - 0.5 * sig[1] ** 2)
        r = D3[k] - z3
        if abs(r) > f3:
            z3 = D3[k] - np.sign(r) * min(fd3, f3); f3 = fs3 * np.exp(sig[2] * np.random.randn() - 0.5 * sig[2] ** 2)
        ZL[k] = zl + offL; ZP[k] = zp + offP; Z3[k] = z3 + off3
        P[k] = min(max(pa * P[k-1] + (1 - pa) * (pg0 + pg1 * ZP[k-1] + pg2 * ZL[k-1]), 0.4), 2.2)
        F[k] = max(al * F[k-1] + b0 + b1 * ZL[k-1] + b2 * ZL[k-1] * np.sqrt(max(P[k-1], 1e-3)), 0.0)
        G[k] = oa * G[k-1] + (1 - oa) * (oh0 + oh1 * Z3[k-1] + oh2 * np.sqrt(max(P[k-1], 1e-3)) + oh3 * L[k-1])
        fo = ma + mb * G[k-1]
        L[k] = L[k-1] + c0 + c1 * F[k-1] + c2 * fo
    return L, P, F, G, ZL, ZP, Z3, DL, DP, D3


def theta_v(I, kappa, alpha, PV, valves=(1, 1, 1)):
    th = theta3(I, kappa, alpha)
    for i, v, on in [(0, 'LCV01', valves[0]), (3, 'PCV01', valves[1]), (6, 'FCV03', valves[2])]:
        th[i] = PV[v]['fs'] * on; th[i+1] = PV[v]['fd'] * on
    return th


def sigv(PV, valves=(1, 1, 1)):
    return np.array([PV[v]['sigma'] * on for v, on in zip(VALVES, valves)])


def run3v(I, kappa, alpha, PV, seed=0, nmax=None, ctrl=None, cmpL=np.zeros(4), valves=(1, 1, 1)):
    sl = slice(0, nmax) if nmax else slice(None)
    return sim3v(I['SPL'][sl], I['SPP'][sl], I['SP3'][sl], x03(I), theta_v(I, kappa, alpha, PV, valves),
                 ctrl3(3) if ctrl is None else ctrl, cmpL, noise3(I), 3, seed, sigv(PV, valves))


def sigrun(I, out):
    L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = out; n = len(L)
    return sig3(L, I['SPL'][:n], P, I['SPP'][:n], ZL, ZP, Z3, DL, G, I['SP3'][:n])


def calibrate(PV):
    N = 100000; I = {f: inputs3(f) for f in (1, 2)}
    tgt = {f: sig3(I[f]['L'][:N], I[f]['SPL'][:N], I[f]['P'][:N], I[f]['SPP'][:N], I[f]['ZL'][:N], I[f]['ZP'][:N], I[f]['Z3'][:N], I[f]['DL'][:N]) for f in I}

    def mismatch(f, k, a):
        v = []
        for sd in range(4):
            s = sigrun(I[f], run3v(I[f], k, a, PV, sd, N))
            x = sum(abs(np.log((s[q] + 1e-6) / (tgt[f][q] + 1e-6))) for q in KEYS if np.isfinite(s[q]))
            v.append(x if np.isfinite(x) else 1e6)
        return float(np.mean(v))
    rows = []
    for k0 in [1.3, 1.6, 2.0, 2.4, 3.0]:
        obj = lambda x: mismatch(1, float(np.exp(x[0])), float(1 / (1 + np.exp(-x[1]))))
        r = minimize(obj, [np.log(k0), np.log(0.95 / 0.05)], method='Nelder-Mead', options=dict(maxiter=120, xatol=1e-3, fatol=1e-3))
        k, a = float(np.exp(r.x[0])), float(1 / (1 + np.exp(-r.x[1])))
        rows.append(dict(start=k0, kappa=k, alpha=a, mismatch_file1=float(r.fun), mismatch_file2=mismatch(2, k, a))); print(rows[-1], flush=True)
    S = pd.DataFrame(rows); S.to_csv(R + 'friction_var_calib_starts.csv', index=False)
    b = S.sort_values('mismatch_file2').iloc[0]
    sel = dict(kappa=float(b.kappa), alpha=float(b.alpha), mismatch_file1=float(b.mismatch_file1), mismatch_file2=float(b.mismatch_file2))
    json.dump(sel, open(R + 'friction_var_calib.json', 'w'), indent=1); print('selected', sel, flush=True)
    return sel


def test_fidelity(PV, sel):
    C = json.load(open(R + 'three_loop_calibration_lag3.json')); rows = []
    from calibration_objective import run3
    for fi in (3, 4):
        I = inputs3(fi); s = sig3(I['L'], I['SPL'], I['P'], I['SPP'], I['ZL'], I['ZP'], I['Z3'], I['DL'], I['F3Z'], I['SP3'])
        rows.append(dict(file=fi, source='plant', **s)); szp = sizes(I['ZL'])
        for sd in range(3):
            o = run3(I, C['kappa'], C['alpha'], 3, seed=sd); rows.append(dict(file=fi, source='He-model twin (paper)', seed=sd, slip_KS=ks_2samp(szp, sizes(o[4])).statistic, **sigrun(I, o)))
            o = run3v(I, sel['kappa'], sel['alpha'], PV, sd); rows.append(dict(file=fi, source='variable-band twin', seed=sd, slip_KS=ks_2samp(szp, sizes(o[4])).statistic, **sigrun(I, o)))
    D = pd.DataFrame(rows); D.to_csv(R + 'friction_var_fidelity.csv', index=False)
    m = D.groupby(['source', 'file']).mean(numeric_only=True)
    pers = json.load(open(R + 'no_model_baselines.json'))['T2']; p1 = {x['stat']: x['file1_prediction'] for x in pers}
    T2 = {}
    for src in ['He-model twin (paper)', 'variable-band twin']:
        T2[src] = float(np.mean([abs(np.log(m.loc[(src, f), k] / m.loc[('plant', f), k])) for f in (3, 4) for k in T2KEYS]))
    T2['file-1 persistence'] = float(np.mean([abs(np.log(p1[k] / m.loc[('plant', f), k])) for f in (3, 4) for k in T2KEYS]))
    ac = D.groupby('source').acpkL.mean().to_dict()
    ok_T2 = T2['variable-band twin'] < T2['file-1 persistence']
    ok_ac = abs(ac['variable-band twin'] - ac['plant']) < abs(ac['He-model twin (paper)'] - ac['plant'])
    out = dict(T2=T2, acpk=ac, slip_KS=D.groupby('source').slip_KS.mean().dropna().to_dict(),
               criterion_T2_below_persistence=bool(ok_T2), criterion_acpk_closer=bool(ok_ac), success=bool(ok_T2 and ok_ac),
               stats=D.groupby('source').mean(numeric_only=True).drop(columns=['file', 'seed'], errors='ignore').round(4).to_dict('index'))
    json.dump(out, open(R + 'friction_var_test.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ['T2', 'acpk', 'slip_KS', 'criterion_T2_below_persistence', 'criterion_acpk_closer', 'success']}, indent=1), flush=True)
    return out


DESIGNS = json.load(open(R + 'compensator_designs.json'))
EXTRA = {'step_response': ('retune', [3.05, 0.51]), 'simc_tuned': ('retune', [1.37, 0.196])}


def score_designs(PV, sel):
    I3, I4 = inputs3(3), inputs3(4)
    wins = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000])
    rng = np.random.default_rng(2); mem = [(rng.uniform(0.8, 1.2), int(rng.integers(1e9))) for _ in range(25)]
    base = ctrl3(3); res = []
    names = ['none', 'retune', 'twomove_retune', 'retune_ki', 'retune_ki57', 'df_retune', 'deadband', 'knocker', 'twomove'] + list(EXTRA)
    for st in names:
        s0, p = EXTRA[st] if st in EXTRA else (st, DESIGNS[st])
        c, cL = strat(s0, p, base)
        for wi, w in enumerate(wins):
            nz = noise3(w); x0 = x03(w)
            for mi, (kg, sd) in enumerate(mem):
                th = theta_v(w, sel['kappa'], sel['alpha'], PV); th[11] *= kg; th[12] *= kg
                L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = sim3v(w['SPL'], w['SPP'], w['SP3'], x0, th, c, cL, nz, 3, sd, sigv(PV))
                sl = slice(1800, None); H = (W - 1800) / 3600; e = L[sl] - w['SPL'][sl]
                res.append(dict(strategy=st, win=wi, member=mi, iae=np.abs(e).mean(), revL=count_reversals(ZL[sl], 0.15) / H))
    D = pd.DataFrame(res); D.to_csv(R + 'friction_var_designs_runs.csv', index=False)
    b = D[D.strategy == 'none'].set_index(['win', 'member']); rows = []
    for st, g in D.groupby('strategy', sort=False):
        g = g.set_index(['win', 'member']).loc[b.index]
        wi = g.groupby('win').iae.mean() / b.groupby('win').iae.mean() - 1; wr = g.groupby('win').revL.mean() / b.groupby('win').revL.mean() - 1
        rows.append(dict(strategy=st, iae=g.iae.mean(), revL=g.revL.mean(), d_iae_pct=100 * (g.iae.mean() / b.iae.mean() - 1), d_rev_pct=100 * (g.revL.mean() / b.revL.mean() - 1),
                         n_both=int(((g.iae < b.iae) & (g.revL < b.revL)).sum()), win_both=int(((wi < 0) & (wr < 0)).sum())))
    S = pd.DataFrame(rows); S.to_csv(R + 'friction_var_designs.csv', index=False); print(S.round(2).to_string(), flush=True)
    return S


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['designs']:      # reuse the identified valves and the frozen calibration
        PV = json.load(open(R + 'friction_var_params.json')); sel = json.load(open(R + 'friction_var_calib.json'))
    else:
        PV = identify(load_all()); sel = calibrate(PV); test_fidelity(PV, sel)
    score_designs(PV, sel)
