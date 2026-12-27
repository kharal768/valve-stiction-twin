"""Exploratory overshoot-and-return valve model for the LCV01 reversal rate.

Inputs: results/stiction_params.json, results/three_loop_calibration_lag3.json, results/heldout/confirm_refs.json
Outputs: results/reversal_model/fit_grid.csv, results/reversal_model/fit.json,
    results/reversal_model/closed_file2.json, results/reversal_model/releases_heldout.csv,
    results/reversal_model/releases_heldout.json
Usage: python reversal_overshoot_model.py fit closed releases
Paper: Supplementary Section S4.4.
"""
import os, sys, json, numpy as np, pandas as pd
from paths import RESULTS, CODE
from numba import njit
os.chdir(CODE); sys.path.insert(0, CODE)
from common import movements, count_reversals
from twin_two_loop import stick, comp
OUT = RESULTS+'/reversal_model/'; os.makedirs(OUT, exist_ok=True)


@njit(cache=True)
def he_over(d, fs, fd, q, m, sig, seed, x0):
    np.random.seed(seed); n = d.shape[0]; x = np.empty(n); xp = x0; pend = 0.0
    for k in range(n):
        ur = d[k] - xp
        if abs(ur) > fs:
            xn = d[k] - np.sign(ur) * fd; s = np.sign(xn - xp); xp = xn
            if np.random.rand() < q:
                o = m * np.exp(sig * np.random.randn()); x[k] = xp + s * o; continue
        x[k] = xp
    return x


def mstats(z, H):
    st, sz = movements(np.ascontiguousarray(z), 0.15); sg = np.sign(sz); n = len(z)
    end = st.copy()
    for i in range(len(st)):
        k = st[i] + 1
        while k < n and abs(z[k] - z[k - 1]) > 0.15 and np.sign(z[k] - z[k - 1]) == sg[i]: k += 1
        end[i] = k
    rev = np.r_[False, sg[1:] != sg[:-1]]; dt = np.r_[np.inf, st[1:] - end[:-1]]
    return dict(rev_h=rev.sum() / H, slips_h=len(st) / H, short_rev_share=float(((rev) & (dt <= 2)).sum() / max(rev.sum(), 1)),
                med_size=float(np.median(np.abs(sz))))


def run_fit():
    from twin_three_loop import inputs3
    S = json.load(open('../results/stiction_params.json'))['LCV01']; fs, fd, off = S['fs'], S['fd'], S['offset']
    res = {}; rows = []
    for fi in (1, 2):
        I = inputs3(fi); d = I['DL']; z = I['ZL']; H = len(d) / 3600; res[fi] = mstats(z, H)
    tgt = res[1]
    I1 = inputs3(1)
    for q in [0.0, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3]:
        for m in [0.2, 0.3, 0.5, 0.8]:
            v = [mstats(he_over(I1['DL'], fs, fd, q, m, 0.5, sd, I1['ZL'][0] - off) + off, len(I1['DL']) / 3600) for sd in range(3)]
            s = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
            J = abs(np.log(s['rev_h'] / tgt['rev_h'])) + abs(np.log((s['short_rev_share'] + 1e-3) / (tgt['short_rev_share'] + 1e-3))) + abs(np.log(s['slips_h'] / tgt['slips_h']))
            rows.append(dict(q=q, m=m, J=J, **s))
    G = pd.DataFrame(rows).sort_values('J'); G.to_csv(OUT + 'fit_grid.csv', index=False); b = G.iloc[0]
    I2 = inputs3(2); chk = {}
    for lab, (q, m) in (('He', (0.0, 0.5)), ('overshoot', (b.q, b.m))):
        v = [mstats(he_over(I2['DL'], fs, fd, q, m, 0.5, sd, I2['ZL'][0] - off) + off, len(I2['DL']) / 3600) for sd in range(3)]
        chk[lab] = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
    out = dict(plant_file1=res[1], plant_file2=res[2], best=dict(q=float(b.q), m=float(b.m), J=float(b.J)), file2_openloop=chk)
    json.dump(out, open(OUT + 'fit.json', 'w'), indent=1); print(G.head(6).round(3).to_string()); print(json.dumps(out, indent=1))


@njit(cache=True)
def sim3o(SPL, SPP, SP3, x0, th, ctrl, noise, lagL, seed, q, m, sig):
    """twin3.sim3 (no compensator) with the overshoot-and-return LCV01; the overshoot is in the reported (and flow-relevant) position."""
    np.random.seed(seed)
    (fsL, fdL, offL, fsP, fdP, offP, fs3, fd3, off3, al, b0, b1, b2, c0, c1, c2, pa, pg0, pg1, pg2, oa, oh0, oh1, oh2, oh3, ma, mb) = th
    kpL, kiL, kfL, kpP, kiP, kp3, ki3, dbL = ctrl
    n = SPL.shape[0]
    L = np.empty(n); P = np.empty(n); F = np.empty(n); G = np.empty(n); ZL = np.empty(n); ZP = np.empty(n); Z3 = np.empty(n); DL = np.empty(n); DP = np.empty(n); D3 = np.empty(n)
    L[0], F[0], P[0], G[0], ZL[0], DL[0], ZP[0], DP[0], Z3[0], D3[0] = x0
    zl = ZL[0] - offL; zp = ZP[0] - offP; z3 = Z3[0] - off3
    EL = np.zeros(n); EP = np.zeros(n); E3 = np.zeros(n)
    rs = np.random.rand(n); ro = np.random.randn(n)
    for k in range(1, n):
        EL[k-1] = SPL[k-1] - (L[k-1] + noise[0] * np.random.randn())
        EP[k-1] = SPP[k-1] - (P[k-1] + noise[1] * np.random.randn())
        E3[k-1] = SP3[k-1] - (G[k-1] + noise[2] * np.random.randn())
        j = k - lagL if k - lagL >= 1 else 1
        dff = D3[j] - D3[j-1] if j < k else 0.0
        DL[k] = min(max(DL[k-1] + kpL * (EL[j] - EL[j-1]) + kiL * EL[j] + kfL * dff, 0.), 100.)
        DP[k] = min(max(DP[k-1] + kpP * (EP[k-1] - (EP[k-2] if k >= 2 else EP[0])) + kiP * EP[k-1], 0.), 100.)
        D3[k] = min(max(D3[k-1] + kp3 * (E3[k-1] - (E3[k-2] if k >= 2 else E3[0])) + ki3 * E3[k-1], 0.), 100.)
        zold = zl; zl = stick(DL[k], zl, fsL, fdL); zp = stick(DP[k], zp, fsP, fdP); z3 = stick(D3[k], z3, fs3, fd3)
        ZL[k] = zl + offL
        if zl != zold and rs[k] < q: ZL[k] += np.sign(zl - zold) * m * np.exp(sig * ro[k])
        ZP[k] = zp + offP; Z3[k] = z3 + off3
        P[k] = min(max(pa * P[k-1] + (1 - pa) * (pg0 + pg1 * ZP[k-1] + pg2 * ZL[k-1]), 0.4), 2.2)
        F[k] = max(al * F[k-1] + b0 + b1 * ZL[k-1] + b2 * ZL[k-1] * np.sqrt(max(P[k-1], 1e-3)), 0.0)
        G[k] = oa * G[k-1] + (1 - oa) * (oh0 + oh1 * Z3[k-1] + oh2 * np.sqrt(max(P[k-1], 1e-3)) + oh3 * L[k-1])
        f3 = ma + mb * G[k-1]
        L[k] = L[k-1] + c0 + c1 * F[k-1] + c2 * f3
    return L, P, F, G, ZL, ZP, Z3, DL, DP, D3


def halfcycle_rev(e, z, period):
    from scipy.signal import butter, filtfilt
    f0 = 1 / period; b, a = butter(2, [f0, min(4 * f0, 0.99)], 'band'); ef = filtfilt(b, a, e - e.mean())
    zc = np.where(np.diff(np.sign(ef)) != 0)[0]; st, sz = movements(np.ascontiguousarray(z), 0.15); sg = np.sign(sz)
    rev = st[1:][sg[1:] != sg[:-1]]; nr = np.histogram(rev, bins=zc)[0]
    return float(nr.mean()), float((nr > 1).mean())


def run_closed():
    from twin_three_loop import inputs3, theta3, ctrl3, x03, noise3, sim3
    from calibration_objective import sig3
    C3 = json.load(open('../results/three_loop_calibration_lag3.json')); F = json.load(open(OUT + 'fit.json')); q, m = F['best']['q'], F['best']['m']
    I = inputs3(2); T2K = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']
    pl = sig3(I['L'], I['SPL'], I['P'], I['SPP'], I['ZL'], I['ZP'], I['Z3'], I['DL'], I['F3Z'], I['SP3']); res = {}
    hp = halfcycle_rev(I['L'] - I['SPL'], I['ZL'], pl['periodL']); res['plant'] = dict(**{k: pl[k] for k in ('iaeL', 'periodL', 'revL_h', 'acpkL')}, rev_per_half=hp[0], share_extra=hp[1])
    th = theta3(I, C3['kappa'], C3['alpha']); c = ctrl3(3)
    for lab, qq in (('paper twin', 0.0), ('overshoot twin', q)):
        ss = []; hh = []
        for sd in range(10):
            o = sim3o(I['SPL'], I['SPP'], I['SP3'], x03(I), th, c, noise3(I), 3, sd, qq, m, 0.5)
            s = sig3(o[0], I['SPL'], o[1], I['SPP'], o[4], o[5], o[6], o[7], o[3], I['SP3']); ss.append(s); hh.append(halfcycle_rev(o[0] - I['SPL'], o[4], s['periodL']))
        ms = {k: float(np.mean([x[k] for x in ss])) for k in ss[0]}
        res[lab] = dict(**{k: ms[k] for k in ('iaeL', 'periodL', 'revL_h', 'acpkL')}, rev_per_half=float(np.mean([h[0] for h in hh])), share_extra=float(np.mean([h[1] for h in hh])),
                        T2=float(np.mean([abs(np.log(ms[k] / pl[k])) for k in T2K])))
    json.dump(dict(q=q, m=m, file2=res), open(OUT + 'closed_file2.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def run_releases():
    import heldout_followup as HF
    from twin_three_loop import theta3, x03, noise3
    T = HF.Twins(); F = json.load(open(OUT + 'fit.json')); q, m = F['best']['q'], F['best']['m']
    refs = json.load(open(RESULTS+'/heldout/confirm_refs.json')); P23 = refs['P23']
    def run(I, tag, sd, qq):
        return sim3o(I['SPL'], I['SPP'], I['SP3'], x03(I), T.th_with(tag, theta3(I, T.K, T.A)), np.array(T.S[tag]['ctrl']), noise3(I), T.S[tag]['lag'], sd, qq, m, 0.5)
    rows = []
    D = HF.changed_windows()
    for _, w in D.iterrows():
        I = HF.load_window(w.release, w.file, w.start); sl = slice(HF.WARM, None); pl = T.st(I, sl)
        r = dict(release=w.release, file=w.file, start=int(w.start), plant_rev=pl['revL_h'], plant_sign=float(np.sign(pl['revL_h'] - P23['revL_h'])))
        for lab, qq in (('paper', 0.0), ('overshoot', q)):
            new = HF.mstat([T.st(I, sl, run(I, w.release, sd, qq)) for sd in range(10)]); old = HF.mstat([T.st(I, sl, run(I, '23.05', sd, qq)) for sd in range(10)])
            r[f'{lab}_rev'] = new['revL_h']; r[f'{lab}_sign'] = float(np.sign(new['revL_h'] - old['revL_h'])); r[f'{lab}_rev_err'] = float(abs(np.log(new['revL_h'] / pl['revL_h'])))
            r[f'{lab}_rel_change'] = new['revL_h'] / old['revL_h'] - 1
        rows.append(r); print(r, flush=True)
    X = pd.DataFrame(rows); X.to_csv(OUT + 'releases_heldout.csv', index=False)
    out = dict(n=len(X), sign_agree=dict(paper=float((X.paper_sign == X.plant_sign).mean()), overshoot=float((X.overshoot_sign == X.plant_sign).mean())),
               rev_err_median=dict(paper=float(X.paper_rev_err.median()), overshoot=float(X.overshoot_rev_err.median())),
               predicted_rel_change_median=dict(paper=float(X.paper_rel_change.median()), overshoot=float(X.overshoot_rel_change.median())),
               plant_rel_change_median=float((X.plant_rev / P23['revL_h'] - 1).median()))
    json.dump(out, open(OUT + 'releases_heldout.json', 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    for s in sys.argv[1:]: {'fit': run_fit, 'closed': run_closed, 'releases': run_releases}[s]()
