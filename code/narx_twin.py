"""Richer black-box twins: wider ARX order search and an orifice-type nonlinear regressor.

Inputs: results/three_loop_calibration_lag3.json, results/pub_designs.json, results/pub_test_runs.csv
Outputs: results/narx_twin_*.json, results/narx_twin_fidelity_*.csv, results/narx_twin_test_runs_*.csv,
    results/narx_twin_ranking_*.json
Paper: Section 5.3.
"""
import numpy as np, pandas as pd, json
from numba import njit
from scipy import stats
from common import count_reversals
from compensation_design import inputs3, theta3, ctrl3, x03, noise3, windows, ensemble, K, W
from published_compensator_tests import spec
from published_compensators import knock
from twin_two_loop import stick
from calibration_objective import sig3
R = '../results'
from common import bands as _b; FH = np.array([_b()['LCV01']['fs'], _b()['LCV01']['fd']])


def lagmat(x, lags, k0):
    return np.column_stack([x[k0 - j:len(x) - j] for j in lags])


def fit_arx(y, U, na, nb):
    k0 = max(na, nb)
    X = [lagmat(y, range(1, na + 1), k0)] + [lagmat(u, range(1, nb + 1), k0) for u in U] + [np.ones((len(y) - k0, 1))]
    X = np.hstack(X); th, *_ = np.linalg.lstsq(X, y[k0:], rcond=None)
    return th


def unpack(th, na, nb, nu):
    a = th[:na]; b = [th[na + i * nb: na + (i + 1) * nb] for i in range(nu)]; d = th[-1]
    return a, b, d


def pred_h(y, U, th, na, nb, h=60, step=600):
    """h-step-ahead free-run prediction error (logged inputs), restarted every `step` samples"""
    a, b, d = unpack(th, na, nb, len(U)); k0 = max(na, nb); err = []
    for s in range(k0, len(y) - h, step):
        yy = list(y[s - na:s])
        for k in range(s, s + h):
            v = d + sum(a[i] * yy[-1 - i] for i in range(na)) + sum(b[m][j] * U[m][k - 1 - j] for m in range(len(U)) for j in range(nb))
            yy.append(v)
        err.append(yy[-1] - y[s + h - 1])
    return float(np.sqrt(np.mean(np.square(err))))


def identify(variant):
    I1, I2 = inputs3(1), inputs3(2); out = {}
    for I in (I1, I2): I['Q'] = I['ZL'] * np.sqrt(np.maximum(I['P'], 1e-3)) if variant == 'NARX' else np.zeros_like(I['ZL'])
    spec_ = {'L': ('L', ['ZL', 'Z3', 'P', 'Q']), 'P': ('P', ['ZP', 'ZL']), 'G': ('F3Z', ['Z3', 'P', 'L'])}
    for nm, (y, us) in spec_.items():
        best = None
        for na in (1, 2, 3, 4, 6):
            for nb in (2, 4, 8, 16, 30):
                if variant == 'ARX' and 'Q' in us: us = [u for u in us if u != 'Q']
                th = fit_arx(I1[y], [I1[u] for u in us], na, nb)
                e = pred_h(I2[y], [I2[u] for u in us], th, na, nb)
                if not np.isfinite(e): continue
                if best is None or e < best[0]: best = (e, na, nb, th)
        e, na, nb, th = best
        out[nm] = dict(na=na, nb=nb, theta=[float(t) for t in th], rmse60_file2=e, inputs=us)
        print(nm, 'na', na, 'nb', nb, '60-s RMSE file 2 %.4f' % e, flush=True)
    json.dump(out, open(f'{R}/narx_twin_{variant}.json', 'w'), indent=1)
    return out


def pack(M):
    """fixed-size coefficient arrays for numba: (3 outputs) x (na<=3) and inputs x (nb<=8)"""
    A = np.zeros((3, 6)); B = np.zeros((3, 4, 30)); D = np.zeros(3); NA = np.zeros(3, np.int64); NB = np.zeros(3, np.int64)
    for i, nm in enumerate(['L', 'P', 'G']):
        m = M[nm]; a, b, d = unpack(np.array(m['theta']), m['na'], m['nb'], len(m['inputs']))
        NA[i] = m['na']; NB[i] = m['nb']; A[i, :m['na']] = a; D[i] = d
        for j in range(len(b)): B[i, j, :m['nb']] = b[j]
    return A, B, D, NA, NB


@njit(cache=True)
def sim_arx(SPL, SPP, SP3, x0, th, ctrl, cmp, noise, lagL, seed, A, B, D, NA, NB, gL):
    """same controllers, He valves and compensators as comp_pub.sim3x; process = ARX (gL scales bL)"""
    np.random.seed(seed)
    fsL, fdL, offL, fsP, fdP, offP, fs3, fd3, off3 = th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]
    kpL, kiL, kfL, kpP, kiP, kp3, ki3, dbL = ctrl
    kind = int(cmp[0]); n = SPL.shape[0]
    L = np.empty(n); P = np.empty(n); G = np.empty(n); ZL = np.empty(n); ZP = np.empty(n); Z3 = np.empty(n)
    DL = np.empty(n); DP = np.empty(n); D3 = np.empty(n)
    L0, F0, P0, G0, ZL0, DL0, ZP0, DP0, Z30, D30 = x0
    for k in range(31):
        L[k] = L0; P[k] = P0; G[k] = G0; ZL[k] = ZL0; ZP[k] = ZP0; Z3[k] = Z30; DL[k] = DL0; DP[k] = DP0; D3[k] = D30
    zl = ZL0 - offL; zp = ZP0 - offP; z3 = Z30 - off3
    EL = np.zeros(n); EP = np.zeros(n); E3 = np.zeros(n); st = np.array([0.0, DL0, DL0])
    mode = 0; sgn = 0.0; ncross = 0; opmin = 1e9; opmax = -1e9; pk = 0.0; pks = 0.0; npk = 0; step = -1
    xss = 0.0; elim = 0.0; uhold = 0.0; dirn = 1.0; hyst = 2.0 * noise[0]
    for k in range(31, n):
        EL[k-1] = SPL[k-1] - (L[k-1] + noise[0] * np.random.randn())
        if dbL > 0:
            e = EL[k-1]; EL[k-1] = 0.0 if abs(e) < dbL else e - np.sign(e) * dbL
        EP[k-1] = SPP[k-1] - (P[k-1] + noise[1] * np.random.randn())
        E3[k-1] = SP3[k-1] - (G[k-1] + noise[2] * np.random.randn())
        j = k - lagL
        dff = D3[j] - D3[j-1]
        DL[k] = min(max(DL[k-1] + kpL * (EL[j] - EL[j-1]) + kiL * EL[j] + kfL * dff, 0.), 100.)
        DP[k] = min(max(DP[k-1] + kpP * (EP[k-1] - EP[k-2]) + kiP * EP[k-1], 0.), 100.)
        D3[k] = min(max(D3[k-1] + kp3 * (E3[k-1] - E3[k-2]) + ki3 * E3[k-1], 0.), 100.)
        if kind == 1: uL = knock(k, DL[k], DL[k-1], cmp[1], cmp[2], cmp[3])
        elif kind == 3:
            if st[0] > 0: st[0] -= 1; uL = st[1]
            else:
                delta = DL[k] - st[2]
                if abs(delta) >= cmp[3]: st[2] = DL[k]; st[1] = DL[k] + np.sign(delta) * cmp[1] * fsL; st[0] = cmp[2]
                uL = st[1]
        elif kind == 4 or kind == 5:
            e = EL[k-1]
            if mode == 0:
                uL = DL[k]; opmin = min(opmin, DL[k]); opmax = max(opmax, DL[k]); pk = max(pk, abs(e)); s = sgn
                if e > hyst: s = 1.0
                elif e < -hyst: s = -1.0
                if sgn != 0.0 and s != sgn:
                    ncross += 1; pks += pk; npk += 1; pk = 0.0
                    if ncross >= 2 * int(cmp[2]):
                        if kind == 4: xss = 0.5 * (opmin + opmax)
                        else:   # oracle balance position of the ARX level model (dL = 0)
                            sa = 0.0; sb = 0.0; rest = D[0]
                            for i in range(NA[0]): sa += A[0, i]
                            for jj in range(NB[0]):
                                sb += gL * (B[0, 0, jj] + B[0, 3, jj] * np.sqrt(max(P[k-1], 1e-3))); rest += B[0, 1, jj] * Z3[k-1] + B[0, 2, jj] * P[k-1]
                            xss = (L[k-1] * (1.0 - sa) - rest) / sb - offL
                        elim = cmp[3] * pks / npk; dirn = 1.0 if DL[k-1] >= xss else -1.0
                        mode = 1; step = 0
                sgn = s
            if mode == 1:
                if step == 0: uL = DL[k-1] + dirn * cmp[1] * FH_[0]; step = 1
                elif step == 1: uL = xss - dirn * FH_[1]; uhold = uL; step = 2
                else: uL = uhold
                uL = min(max(uL, 0.), 100.); DL[k] = uL
                if step == 2 and abs(e) > elim:
                    mode = 0; ncross = 0; opmin = 1e9; opmax = -1e9; pk = 0.0; pks = 0.0; npk = 0; sgn = 0.0
        else: uL = DL[k]
        zl = stick(uL, zl, fsL, fdL); zp = stick(DP[k], zp, fsP, fdP); z3 = stick(D3[k], z3, fs3, fd3)
        ZL[k] = zl + offL; ZP[k] = zp + offP; Z3[k] = z3 + off3
        # ARX process (inputs use positions up to k-1)
        v = D[1]
        for i in range(NA[1]): v += A[1, i] * P[k-1-i]
        for jj in range(NB[1]): v += B[1, 0, jj] * ZP[k-1-jj] + B[1, 1, jj] * ZL[k-1-jj]
        P[k] = min(max(v, 0.4), 2.2)
        v = D[0]
        for i in range(NA[0]): v += A[0, i] * L[k-1-i]
        for jj in range(NB[0]): v += gL * (B[0, 0, jj] * ZL[k-1-jj] + B[0, 3, jj] * ZL[k-1-jj] * np.sqrt(max(P[k-1-jj], 1e-3))) + B[0, 1, jj] * Z3[k-1-jj] + B[0, 2, jj] * P[k-1-jj]
        L[k] = v
        v = D[2]
        for i in range(NA[2]): v += A[2, i] * G[k-1-i]
        for jj in range(NB[2]): v += B[2, 0, jj] * Z3[k-1-jj] + B[2, 1, jj] * P[k-1-jj] + B[2, 2, jj] * L[k-1-jj]
        G[k] = v
    return L, P, G, ZL, ZP, Z3, DL


FH_ = FH


def evaluate(wins, ens, th0, st, p, AR, kap):
    A, B, D, NA, NB = AR; c, cm = spec(st, p); rows = []
    for wi, w in enumerate(wins):
        for mi, (th, sd) in enumerate(ens):
            gL = kap * th[12] / th0[12]          # member inflow-gain draw (0.8-1.2) carried over (b1 = 0, gain sits in b2)
            L, P, G, ZL, ZP, Z3, DL = sim_arx(w['SPL'], w['SPP'], w['SP3'], x03(w), th, c, cm, noise3(w), 3, sd, A, B, D, NA, NB, gL)
            sl = slice(1800, None); H = (W - 1800) / 3600; e = L[sl] - w['SPL'][sl]
            rows.append(dict(win=wi, member=mi, iae=np.abs(e).mean(), revL=count_reversals(ZL[sl], 0.15) / H))
    return pd.DataFrame(rows)


if __name__ == '__main__':
  import sys
  for VARIANT in (sys.argv[1:] or ['ARX', 'NARX']):
    M = identify(VARIANT); AR = pack(M)
    I2, I3, I4 = inputs3(2), inputs3(3), inputs3(4)
    tew = windows(I3, [0, 60000]) + windows(I4, [0, 80000, 160000]); tee = ensemble(I3, 25, 2)
    th0 = theta3(I3, K, json.load(open(f'{R}/three_loop_calibration_lag3.json'))['alpha'])   # members' inflow gain = th0[12] x U(0.8,1.2)
    # closed-loop fidelity of the installed loop, unseen files 2-4 (whole files, three seeds)
    fid = []
    for fi, I in [(2, I2), (3, I3), (4, I4)]:
        th = theta3(I, K, None)
        for lab, kap in [(VARIANT + ' (wide orders)', 1.0)]:
            for sd in range(3):
                L, P, G, ZL, ZP, Z3, DL = sim_arx(I['SPL'], I['SPP'], I['SP3'], x03(I), th, ctrl3(3), np.zeros(4), noise3(I), 3, sd, *AR, kap)
                if not np.all(np.isfinite(L)): fid.append(dict(file=fi, model=lab, seed=sd, unstable=True)); continue
                s = sig3(L[1800:], I['SPL'][1800:], P[1800:], I['SPP'][1800:], ZL[1800:], ZP[1800:], Z3[1800:], DL[1800:])
                fid.append(dict(file=fi, model=lab, seed=sd, **s))
        s = sig3(I['L'][1800:], I['SPL'][1800:], I['P'][1800:], I['SPP'][1800:], I['ZL'][1800:], I['ZP'][1800:], I['Z3'][1800:], I['DL'][1800:])
        fid.append(dict(file=fi, model='plant', seed=-1, **s))
    F = pd.DataFrame(fid); F.to_csv(f'{R}/narx_twin_fidelity_{VARIANT}.csv', index=False)
    print(F.groupby('model')[['iaeL', 'eL_std', 'periodL', 'acpkL', 'revL_h', 'iaeP']].mean().round(3).to_string(), flush=True)
    D2 = json.load(open(f'{R}/pub_designs.json')); cal = pd.read_csv(f'{R}/pub_test_runs.csv')
    out = {}; allrows = []
    rng = np.random.default_rng(0); bm = rng.choice(25, (2000, 25))
    for lab, kap in [(VARIANT + ' (wide orders)', 1.0)]:
        T = pd.concat([evaluate(tew, tee, th0, st, pp, AR, kap).assign(strategy=st) for st, pp in D2.items()])
        T['model'] = lab; allrows.append(T)
        res = {}
        for col in ['iae', 'revL']:
            a = cal.groupby(['strategy', 'member'])[col].mean().unstack(); b = T.groupby(['strategy', 'member'])[col].mean().unstack().loc[a.index, a.columns]
            tau = stats.kendalltau(a.mean(axis=1), b.mean(axis=1)).statistic
            v = [stats.kendalltau(a.iloc[:, bm[i]].mean(axis=1), b.iloc[:, bm[i]].mean(axis=1)).statistic for i in range(2000)]
            res[col] = dict(tau=float(tau), ci=[float(x) for x in np.percentile(v, [2.5, 97.5])])
        base = T[T.strategy == 'none'].sort_values(['win', 'member'])
        summ = {}
        for st in D2:
            t = T[T.strategy == st].sort_values(['win', 'member'])
            summ[st] = dict(d_iae=float(100 * (t.iae.mean() / base.iae.mean() - 1)), d_rev=float(100 * (t.revL.mean() / base.revL.mean() - 1)),
                            n_both=int(np.sum((t.iae.values < base.iae.values) & (t.revL.values < base.revL.values))), iae=float(t.iae.mean()), revL=float(t.revL.mean()))
        res['designs'] = summ
        # does the twin's choice (Ki-only, Ki>=0.57) still win on both criteria?
        out[lab] = res
        print(lab, {k: (round(v['tau'], 3), [round(x, 3) for x in v['ci']]) for k, v in res.items() if k != 'designs'}, flush=True)
        print(pd.DataFrame(summ).T.round(2).to_string(), flush=True)
    pd.concat(allrows).to_csv(f'{R}/narx_twin_test_runs_{VARIANT}.csv', index=False)
    json.dump(out, open(f'{R}/narx_twin_ranking_{VARIANT}.json', 'w'), indent=1)
