"""Series-valve inflow law (PCV01 and LCV01 in series) and the twin calibrated with it.

Inputs: results/twin_params.json, results/compensator_designs.json
Outputs: results/kappa_series_calib_starts.csv, results/kappa_series_profile.csv,
    results/kappa_series_designs_runs.csv, results/kappa_series_designs.csv, results/kappa_series_test.json
Paper: Section 5.2.
"""
import json, numpy as np, pandas as pd
from numba import njit
from scipy.optimize import minimize
from common import load, count_reversals
from twin_three_loop import inputs3, theta3, ctrl3, x03, noise3
from twin_two_loop import comp
from calibration_objective import sig3, KEYS
from compensation_design import windows, W, strat
R = '../results/'
T2KEYS = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']


def fit_series():
    d = load(1); Z = d['P1_LCV01Z'].values; P = d['P1_PIT01'].values; F = d['P1_FT01Z'].values; ZP = d['P1_PCV01Z'].values; sq = np.sqrt(np.maximum(P, 1e-3))
    X = np.column_stack([F[:-1], np.ones(len(F) - 1), Z[:-1], Z[:-1] * sq[:-1], ZP[:-1], ZP[:-1] * sq[:-1], Z[:-1] * ZP[:-1]])
    c = np.linalg.lstsq(X, F[1:], rcond=None)[0]
    d2 = load(2); Z2 = d2['P1_LCV01Z'].values; P2 = d2['P1_PIT01'].values; F2 = d2['P1_FT01Z'].values; ZP2 = d2['P1_PCV01Z'].values
    M = json.load(open(R + 'twin_params.json')); al, b0, b1, b2 = M['inflow']
    def free(fn):
        f = np.empty(len(F2)); f[0] = F2[0]
        for k in range(1, len(F2)): f[k] = fn(f[k-1], Z2[k-1], np.sqrt(max(P2[k-1], 1e-3)), ZP2[k-1])
        return 1 - np.var(F2 - f) / np.var(F2)
    r_paper = free(lambda f, z, s, zp: al * f + b0 + b1 * z + b2 * z * s)
    r_series = free(lambda f, z, s, zp: c[0] * f + c[1] + c[2] * z + c[3] * z * s + c[4] * zp + c[5] * zp * s + c[6] * z * zp)
    print('file-2 free-run inflow R2: paper law (stored) %.3f, series law %.3f' % (r_paper, r_series), flush=True)
    return c, r_paper, r_series


@njit(cache=True)
def sim3s(SPL, SPP, SP3, x0, th, ctrl, cmpL, noise, lagL, seed, cs, kap, zm):
    """twin3.sim3 with the series inflow law cs (7 coefficients); kap scales LCV01 deviations about zm (mean logged position, as theta3)."""
    np.random.seed(seed)
    (fsL, fdL, offL, fsP, fdP, offP, fs3, fd3, off3, al, b0, b1, b2, c0, c1, c2, pa, pg0, pg1, pg2, oa, oh0, oh1, oh2, oh3, ma, mb) = th
    kpL, kiL, kfL, kpP, kiP, kp3, ki3, dbL = ctrl
    n = SPL.shape[0]
    L = np.empty(n); P = np.empty(n); F = np.empty(n); G = np.empty(n); ZL = np.empty(n); ZP = np.empty(n); Z3 = np.empty(n); DL = np.empty(n); DP = np.empty(n); D3 = np.empty(n)
    L[0], F[0], P[0], G[0], ZL[0], DL[0], ZP[0], DP[0], Z3[0], D3[0] = x0
    zl = ZL[0] - offL; zp = ZP[0] - offP; z3 = Z3[0] - off3
    EL = np.zeros(n); EP = np.zeros(n); E3 = np.zeros(n)
    stL = np.array([0.0, DL[0], DL[0]])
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
        if abs(r) > fsL: zl = uL - np.sign(r) * fdL
        r = DP[k] - zp
        if abs(r) > fsP: zp = DP[k] - np.sign(r) * fdP
        r = D3[k] - z3
        if abs(r) > fs3: z3 = D3[k] - np.sign(r) * fd3
        ZL[k] = zl + offL; ZP[k] = zp + offP; Z3[k] = z3 + off3
        P[k] = min(max(pa * P[k-1] + (1 - pa) * (pg0 + pg1 * ZP[k-1] + pg2 * ZL[k-1]), 0.4), 2.2)
        s = np.sqrt(max(P[k-1], 1e-3)); zle = zm + kap * (ZL[k-1] - zm)
        F[k] = max(cs[0] * F[k-1] + cs[1] + cs[2] * zle + cs[3] * zle * s + cs[4] * ZP[k-1] + cs[5] * ZP[k-1] * s + cs[6] * zle * ZP[k-1], 0.0)
        G[k] = oa * G[k-1] + (1 - oa) * (oh0 + oh1 * Z3[k-1] + oh2 * np.sqrt(max(P[k-1], 1e-3)) + oh3 * L[k-1])
        fo = ma + mb * G[k-1]
        L[k] = L[k-1] + c0 + c1 * F[k-1] + c2 * fo
    return L, P, F, G, ZL, ZP, Z3, DL, DP, D3


def run3s(I, cs, kap, seed=0, nmax=None, ctrl=None, cmpL=np.zeros(4), th=None):
    sl = slice(0, nmax) if nmax else slice(None)
    return sim3s(I['SPL'][sl], I['SPP'][sl], I['SP3'][sl], x03(I), theta3(I) if th is None else th, ctrl3(3) if ctrl is None else ctrl,
                 cmpL, noise3(I), 3, seed, cs, kap, float(I['ZL'].mean()))


def sigrun(I, out):
    L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = out; n = len(L)
    return sig3(L, I['SPL'][:n], P, I['SPP'][:n], ZL, ZP, Z3, DL, G, I['SP3'][:n])


def fidelity(cs, kap, label):
    rows = []
    for fi in (3, 4):
        I = inputs3(fi)
        rows.append(dict(file=fi, source='plant', **sig3(I['L'], I['SPL'], I['P'], I['SPP'], I['ZL'], I['ZP'], I['Z3'], I['DL'], I['F3Z'], I['SP3'])))
        for sd in range(3): rows.append(dict(file=fi, source=label, seed=sd, **sigrun(I, run3s(I, cs, kap, sd))))
    D = pd.DataFrame(rows); m = D.groupby(['source', 'file']).mean(numeric_only=True)
    T2 = float(np.mean([abs(np.log(m.loc[(label, f), k] / m.loc[('plant', f), k])) for f in (3, 4) for k in T2KEYS]))
    return D, T2


def calibrate(cs):
    N = 100000; I = {f: inputs3(f) for f in (1, 2)}
    tgt = {f: sig3(I[f]['L'][:N], I[f]['SPL'][:N], I[f]['P'][:N], I[f]['SPP'][:N], I[f]['ZL'][:N], I[f]['ZP'][:N], I[f]['Z3'][:N], I[f]['DL'][:N]) for f in I}
    def mismatch(f, k):
        v = []
        for sd in range(4):
            s = sigrun(I[f], run3s(I[f], cs, k, sd, N))
            x = sum(abs(np.log((s[q] + 1e-6) / (tgt[f][q] + 1e-6))) for q in KEYS if np.isfinite(s[q])); v.append(x if np.isfinite(x) else 1e6)
        return float(np.mean(v))
    rows = []
    for k0 in [1.3, 1.6, 2.0, 2.4, 3.0, 1.0, 0.7]:    # the five calibration starts plus two below 1.3, in case kappa is near 1
        r = minimize(lambda x: mismatch(1, float(np.exp(x[0]))), [np.log(k0)], method='Nelder-Mead', options=dict(maxiter=60, xatol=1e-3, fatol=1e-3))
        k = float(np.exp(r.x[0])); rows.append(dict(start=k0, kappa=k, mismatch_file1=float(r.fun), mismatch_file2=mismatch(2, k))); print(rows[-1], flush=True)
    S = pd.DataFrame(rows); S.to_csv(R + 'kappa_series_calib_starts.csv', index=False)
    b = S.sort_values('mismatch_file2').iloc[0]
    prof = pd.DataFrame([dict(kappa=k, mismatch_file1=mismatch(1, k), mismatch_file2=mismatch(2, k)) for k in np.arange(0.6, 3.01, 0.2)])
    prof.to_csv(R + 'kappa_series_profile.csv', index=False); print(prof.round(3).to_string(), flush=True)
    return float(b.kappa), S


DESIGNS = json.load(open(R + 'compensator_designs.json'))


def score_designs(cs, kap):
    I3, I4 = inputs3(3), inputs3(4); wins = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000])
    rng = np.random.default_rng(2); mem = [(rng.uniform(0.8, 1.2), int(rng.integers(1e9))) for _ in range(25)]
    base = ctrl3(3); res = []
    names = ['none', 'retune', 'twomove_retune', 'retune_ki', 'retune_ki57', 'df_retune', 'deadband', 'knocker', 'twomove']
    for st in names:
        c, cL = strat(st, DESIGNS[st], base)
        for wi, w in enumerate(wins):
            for mi, (kg, sd) in enumerate(mem):
                L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = run3s(w, cs, kap * kg, sd, ctrl=c, cmpL=cL)
                sl = slice(1800, None); H = (W - 1800) / 3600
                res.append(dict(strategy=st, win=wi, member=mi, iae=np.abs(L[sl] - w['SPL'][sl]).mean(), revL=count_reversals(ZL[sl], 0.15) / H))
    D = pd.DataFrame(res); D.to_csv(R + 'kappa_series_designs_runs.csv', index=False)
    b = D[D.strategy == 'none'].set_index(['win', 'member']); rows = []
    for st, g in D.groupby('strategy', sort=False):
        g = g.set_index(['win', 'member']).loc[b.index]
        wi = g.groupby('win').iae.mean() / b.groupby('win').iae.mean() - 1; wr = g.groupby('win').revL.mean() / b.groupby('win').revL.mean() - 1
        rows.append(dict(strategy=st, iae=g.iae.mean(), revL=g.revL.mean(), d_iae_pct=100 * (g.iae.mean() / b.iae.mean() - 1), d_rev_pct=100 * (g.revL.mean() / b.revL.mean() - 1),
                         n_both=int(((g.iae < b.iae) & (g.revL < b.revL)).sum()), win_both=int(((wi < 0) & (wr < 0)).sum())))
    S = pd.DataFrame(rows); S.to_csv(R + 'kappa_series_designs.csv', index=False); print(S.round(2).to_string(), flush=True)
    return S


if __name__ == '__main__':
    cs, r_paper, r_series = fit_series()
    D1, T2_1 = fidelity(cs, 1.0, 'series twin, kappa=1')
    print('uncalibrated series twin T2 (files 3-4): %.3f' % T2_1, flush=True)
    print(D1.groupby('source').mean(numeric_only=True)[['iaeL', 'periodL', 'acpkL', 'revL_h', 'slipsL_h', 'iaeP']].round(3).to_string(), flush=True)
    kap, S = calibrate(cs)
    D2, T2_c = fidelity(cs, kap, 'series twin, calibrated')
    print('selected kappa %.3f, calibrated series twin T2 %.3f' % (kap, T2_c), flush=True)
    out = dict(coef=cs.tolist(), r2_file2_paper_law=r_paper, r2_file2_series_law=r_series, T2_series_kappa1=T2_1, kappa_selected=kap, T2_series_calibrated=T2_c,
               criterion_a=bool(T2_1 <= 0.118), criterion_b=bool(0.8 <= kap <= 1.25),
               stats_kappa1=D1.groupby('source').mean(numeric_only=True).drop(columns=['file', 'seed'], errors='ignore').round(4).to_dict('index'),
               stats_calibrated=D2.groupby('source').mean(numeric_only=True).drop(columns=['file', 'seed'], errors='ignore').round(4).to_dict('index'))
    out['kappa_explained'] = out['criterion_a'] or out['criterion_b']
    json.dump(out, open(R + 'kappa_series_test.json', 'w'), indent=1)
    print({k: out[k] for k in ['T2_series_kappa1', 'kappa_selected', 'T2_series_calibrated', 'criterion_a', 'criterion_b', 'kappa_explained']}, flush=True)
    score_designs(cs, kap)
