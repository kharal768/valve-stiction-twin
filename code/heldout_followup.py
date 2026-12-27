"""Follow-up analyses of the held-out windows: dependence, gain uncertainty, regularity, magnitude, reversal mechanism, transfer.

Inputs: results/three_loop_calibration_lag3.json, results/dcs_controllers.json,
    results/heldout/confirm_windows.csv, results/heldout/confirm_refs.json,
    results/kp_spread_2305.csv, data/repo/hai-21.03/train2.csv.gz, data/repo/hai-21.03/train3.csv.gz,
    data/repo/hai-20.07/train1.csv.gz, data/repo/hai-20.07/train2.csv.gz, data/raw_old/hai-22.04_train1.csv,
    data/raw_old/hai-22.04_train2.csv, data/repo/hai-21.03/train*.csv.gz, data/repo/hai-20.07/train*.csv.gz
Outputs: results/heldout_followup/dependence.json, results/heldout_followup/gain_draws.csv,
    results/heldout_followup/gain_uncertainty.json, results/heldout_followup/regularity_windows.csv,
    results/heldout_followup/regularity_test.json, results/heldout_followup/magnitude.csv,
    results/heldout_followup/magnitude.json, results/heldout_followup/reversal_mechanism.csv,
    results/heldout_followup/reversal_summary.csv, results/heldout_followup/transfer.csv,
    results/heldout_followup/transfer.json
Usage: python heldout_followup.py dependence gains regularity magnitude reversals transfer  (any subset;
    regularity is the pre-specified test; transfer uses 22.04 as the starting state)
Paper: Supplementary Section S4.4.
"""
import os, sys, json, numpy as np, pandas as pd
from paths import DATA, RESULTS, CODE
sys.path.insert(0, CODE)
import heldout_confirmation as CF  # also sets the working directory to the code folder
from heldout_confirmation import read_any, inputs_df, settings, train_offsets, T2KEYS, W, WARM, NS, HELD
OUT = RESULTS+'/heldout_followup/'; os.makedirs(OUT, exist_ok=True)
CON = RESULTS+'/heldout/'
RNG = np.random.default_rng(0)


def boot_ci(d, B=10000, groups=None):
    d = np.asarray(d); out = []
    if groups is None:
        for _ in range(B): out.append(np.median(d[RNG.integers(0, len(d), len(d))]))
    else:
        g = np.asarray(groups); ug = np.unique(g)
        for _ in range(B):
            pick = RNG.choice(ug, len(ug)); out.append(np.median(np.concatenate([d[g == u] for u in pick])))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


class Twins:
    def __init__(self):
        from twin_three_loop import theta3, x03, noise3, sim3, inputs3
        import kappa_series as ks
        from calibration_objective import sig3
        self.theta3, self.x03, self.noise3, self.sim3, self.ks, self.sig3 = theta3, x03, noise3, sim3, ks, sig3
        C3 = json.load(open('../results/three_loop_calibration_lag3.json')); self.K, self.A = C3['kappa'], C3['alpha']
        D = json.load(open('../results/dcs_controllers.json')); self.kapS = D['twins']['lag1']['kappa_selected']
        self.S = settings(); self.cs, _, _ = ks.fit_series(); self.I1 = inputs3(1); self.zm = float(self.I1['ZL'].mean())
        g = D['dcs']; dcs = np.array([g['level']['kp'], g['level']['ki'], g['level']['kf'], g['pressure']['kp'], g['pressure']['ki'], g['outflow']['kp'], g['outflow']['ki']])
        self.corr = dcs / np.array(self.S['23.05']['ctrl'][:7]); self.offs = {t: train_offsets(t) for t in self.S}

    def th_with(self, tag, base):
        th = base.copy()
        for (fs, fd), i0 in zip(self.S[tag]['stic'], [0, 3, 6]): th[i0] = fs; th[i0 + 1] = fd
        th[2], th[5], th[8] = self.offs[tag]; return th

    def paper(self, I, tag, sd, ctrl=None):
        c = np.array(self.S[tag]['ctrl']) if ctrl is None else ctrl
        return self.sim3(I['SPL'], I['SPP'], I['SP3'], self.x03(I), self.th_with(tag, self.theta3(I, self.K, self.A)), c, np.zeros(4), self.noise3(I), self.S[tag]['lag'], sd)

    def sdcs(self, I, tag, sd):
        c = np.append(np.array(self.S[tag]['ctrl'][:7]) * self.corr, 0.)
        return self.ks.sim3s(I['SPL'], I['SPP'], I['SP3'], self.x03(I), self.th_with(tag, self.theta3(I)), c, np.zeros(4), self.noise3(I), 1, sd, self.cs, self.kapS, self.zm)

    def st(self, I, sl, o=None):
        if o is None: return self.sig3(I['L'][sl], I['SPL'][sl], I['P'][sl], I['SPP'][sl], I['ZL'][sl], I['ZP'][sl], I['Z3'][sl], I['DL'][sl], I['F3Z'][sl], I['SP3'][sl])
        L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = o[:10]
        return self.sig3(L[sl], I['SPL'][sl], P[sl], I['SPP'][sl], ZL[sl], ZP[sl], Z3[sl], DL[sl], G[sl], I['SP3'][sl])


def mstat(L): return {k: float(np.nanmean([d[k] for d in L])) for k in L[0]}
def t2(f, p): return float(np.mean([abs(np.log(f[k] / p[k])) for k in T2KEYS]))


def changed_windows():
    D = pd.read_csv(CON + 'confirm_windows.csv', dtype={'release': str})
    return D[D.release.isin(['20.07', '21.03'])].reset_index(drop=True)


def load_window(tag, fname, start):
    df = read_any(f'{HELD}/{tag}/{fname}'); return {k: v[int(start):int(start) + W] for k, v in inputs_df(df).items()}


# ------------------------------------------------------------------ analysis: dependence of the changed windows
def run_dependence():
    from scipy.stats import binomtest
    D = changed_windows(); D['fid'] = D.release + '/' + D.file
    D['d_twin'] = D['T2|paper twin'] - D['T2|persistence']; D['d_hyb'] = D['T2|hybrid'] - D['T2|persistence']
    D['dir_ok'] = (D.iae_sign_plant == D.iae_sign_paper_twin).astype(int)
    F = D.groupby('fid').agg(release=('release', 'first'), n=('d_twin', 'size'), d_twin=('d_twin', 'median'), d_hyb=('d_hyb', 'median'), dir_ok=('dir_ok', 'mean')).reset_index()
    R = D.groupby('release').agg(n=('d_twin', 'size'), d_twin=('d_twin', 'median'), d_hyb=('d_hyb', 'median'), dir_ok=('dir_ok', 'mean')).reset_index()
    out = dict(n_windows=len(D), n_files=len(F), n_releases=len(R),
               files_twin_better=int((F.d_twin < 0).sum()), files_hybrid_better=int((F.d_hyb < 0).sum()), files_dir_all=int((F.dir_ok == 1).sum()),
               sign_p_files_twin=float(binomtest(int((F.d_twin < 0).sum()), len(F), 0.5, 'greater').pvalue),
               sign_p_files_hybrid=float(binomtest(int((F.d_hyb < 0).sum()), len(F), 0.5, 'greater').pvalue),
               sign_p_windows_twin=float(binomtest(int((D.d_twin < 0).sum()), len(D), 0.5, 'greater').pvalue),
               cluster_ci_twin=boot_ci(D.d_twin.values, groups=D.fid.values), cluster_ci_hybrid=boot_ci(D.d_hyb.values, groups=D.fid.values),
               median_d_twin=float(D.d_twin.median()), median_d_hybrid=float(D.d_hyb.median()),
               releases=R.round(4).to_dict('records'), files=F.round(4).to_dict('records'))
    json.dump(out, open(OUT + 'dependence.json', 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ analysis: gain uncertainty
def run_gain_uncertainty():
    T = Twins(); D = changed_windows(); refs = json.load(open(CON + 'confirm_refs.json')); P23 = refs['P23']
    sp = pd.read_csv('../results/kp_spread_2305.csv'); cv_kp = sp.kp.std() / sp.kp.mean(); cv_ki = sp.ki.std() / sp.ki.mean(); sd_kf = sp.kf.std()
    rows = []
    for _, w in D.iterrows():
        I = load_window(w.release, w.file, w.start); sl = slice(WARM, None); pl = T.st(I, sl)
        base = np.array(T.S[w.release]['ctrl']); infl = 1 / 0.78 if w.release == '20.07' else 1.0
        nochange = T.st(I, sl, T.paper(I, '23.05', 0))
        for dr in range(40):
            c = base.copy()
            c[0] *= np.exp(RNG.normal(0, cv_kp * infl)); c[1] *= np.exp(RNG.normal(0, cv_ki * infl)); c[2] += RNG.normal(0, sd_kf * infl)
            s = T.st(I, sl, T.paper(I, w.release, dr, ctrl=c))
            rows.append(dict(release=w.release, file=w.file, start=int(w.start), draw=dr, kp=c[0], ki=c[1], kf=c[2],
                             dir_ok=int(np.sign(s['iaeL'] - nochange['iaeL']) == np.sign(pl['iaeL'] - P23['iaeL'])),
                             beats_pers=int(t2(s, pl) < t2(P23, pl)), T2_twin=t2(s, pl), T2_pers=t2(P23, pl)))
        print(w.release, w.file, int(w.start), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT + 'gain_draws.csv', index=False)
    g = R.groupby(['release', 'file', 'start'])[['dir_ok', 'beats_pers']].mean()
    out = dict(cv_kp=float(cv_kp), cv_ki=float(cv_ki), sd_kf=float(sd_kf), inflation_2007=1 / 0.78,
               share_dir_ok=float(R.dir_ok.mean()), share_beats_pers=float(R.beats_pers.mean()),
               windows_majority_dir=int((g.dir_ok > 0.5).sum()), windows_majority_beats=int((g.beats_pers > 0.5).sum()), n_windows=len(g),
               min_window_share_dir=float(g.dir_ok.min()), min_window_share_beats=float(g.beats_pers.min()),
               by_release=R.groupby('release')[['dir_ok', 'beats_pers']].mean().round(4).to_dict('index'))
    json.dump(out, open(OUT + 'gain_uncertainty.json', 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ analysis: oscillation regularity (pre-specified test)
def run_regularity():
    from scipy.stats import wilcoxon
    T = Twins(); rows = []
    files = [('21.03', DATA+'/repo/hai-21.03/train2.csv.gz'), ('21.03', DATA+'/repo/hai-21.03/train3.csv.gz'),
             ('20.07', DATA+'/repo/hai-20.07/train1.csv.gz'), ('20.07', DATA+'/repo/hai-20.07/train2.csv.gz')]
    for tag, path in files:
        df = read_any(path); Iall = inputs_df(df); n = len(Iall['L'])
        for k0 in range(0, n - W + 1, W):
            I = {k: v[k0:k0 + W] for k, v in Iall.items()}; sl = slice(WARM, None); pl = T.st(I, sl)
            Tp = mstat([T.st(I, sl, T.paper(I, tag, sd)) for sd in range(NS)]); Ts = mstat([T.st(I, sl, T.sdcs(I, tag, sd)) for sd in range(NS)])
            rows.append(dict(release=tag, file=os.path.basename(path), start=k0, plant_acpk=pl['acpkL'], acpk_paper=Tp['acpkL'], acpk_sdcs=Ts['acpkL'],
                             gap_paper=abs(Tp['acpkL'] - pl['acpkL']), gap_sdcs=abs(Ts['acpkL'] - pl['acpkL']),
                             T2_paper=t2(Tp, pl), T2_sdcs=t2(Ts, pl)))
            print(tag, os.path.basename(path), k0, round(rows[-1]['gap_sdcs'], 3), round(rows[-1]['gap_paper'], 3), flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT + 'regularity_windows.csv', index=False)
    d = (R.gap_sdcs - R.gap_paper).values; rk = pd.Series(np.abs(d)).rank().values
    p = float(wilcoxon(d).pvalue); lo, hi = boot_ci(d)
    out = dict(n=len(d), median_diff=float(np.median(d)), ci=[lo, hi], p=p, rank_biserial=float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()),
               wins=int((d < 0).sum()), mean_gap_sdcs=float(R.gap_sdcs.mean()), mean_gap_paper=float(R.gap_paper.mean()),
               mean_acpk=dict(plant=float(R.plant_acpk.mean()), paper=float(R.acpk_paper.mean()), sdcs=float(R.acpk_sdcs.mean())),
               success=bool(p < 0.05 and hi < 0), secondary_T2=dict(paper=float(R.T2_paper.mean()), sdcs=float(R.T2_sdcs.mean())))
    json.dump(out, open(OUT + 'regularity_test.json', 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ analysis: magnitude decomposition (exploratory)
def run_magnitude():
    T = Twins(); D = changed_windows(); refs = json.load(open(CON + 'confirm_refs.json')); P23 = refs['P23']; Tpo = refs['Told_paper']
    rows = []
    for _, w in D.iterrows():
        I = load_window(w.release, w.file, w.start); sl = slice(WARM, None); pl = T.st(I, sl)
        Tn = mstat([T.st(I, sl, T.paper(I, w.release, sd)) for sd in range(NS)]); To = mstat([T.st(I, sl, T.paper(I, '23.05', sd)) for sd in range(NS)])
        rows.append(dict(release=w.release, file=w.file, start=int(w.start), plant_iae=pl['iaeL'], twin_iae=Tn['iaeL'], twin_nochange_iae=To['iaeL'],
                         R_plant=pl['iaeL'] / P23['iaeL'], R_twin=Tn['iaeL'] / To['iaeL'],
                         log_err=np.log(Tn['iaeL'] / pl['iaeL']), base_bias=np.log(Tpo['iaeL'] / P23['iaeL']), sp_effect=np.log(To['iaeL'] / Tpo['iaeL'])))
    R = pd.DataFrame(rows); R['sens_part'] = R.log_err - R.base_bias - R.sp_effect - np.log(R.R_plant) + np.log(R.R_plant)
    # decomposition: log(Tn/pl) = log(Tpo/P23) [base bias] + log(To/Tpo) [set-point effect in twin] + log(Tn/To) [twin change] - log(pl/P23) [plant change]
    R['twin_change'] = np.log(R.R_twin); R['plant_change'] = np.log(R.R_plant); R['sens_part'] = R.twin_change - R.plant_change
    R.to_csv(OUT + 'magnitude.csv', index=False)
    slope = float((R.twin_change * R.plant_change).sum() / (R.plant_change ** 2).sum())
    out = dict(n=len(R), median_log_err=float(R.log_err.median()), base_bias=float(R.base_bias.iloc[0]), median_sp_effect=float(R.sp_effect.median()),
               median_sens_part=float(R.sens_part.median()), slope_twin_on_plant_change=slope,
               median_R_plant=float(R.R_plant.median()), median_R_twin=float(R.R_twin.median()),
               twin_overpredicts=int((R.log_err > 0).sum()))
    json.dump(out, open(OUT + 'magnitude.json', 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ analysis: reversal mechanism (descriptive)
def run_reversals():
    from scipy.signal import butter, filtfilt
    from common import movements
    from twin_three_loop import inputs3
    T = Twins()
    def halfcycles(e, z, period):
        f0 = 1 / period; b, a = butter(2, [0.5 * f0 / 0.5, min(2 * f0 / 0.5, 0.99)], 'band'); ef = filtfilt(b, a, e - e.mean())
        zc = np.where(np.diff(np.sign(ef)) != 0)[0]
        st, sz = movements(np.ascontiguousarray(z), 0.15); sg = np.sign(sz)
        rev = st[1:][sg[1:] != sg[:-1]]
        nrev = np.histogram(rev, bins=zc)[0]; nsl = np.histogram(st, bins=zc)[0]
        return nrev, nsl
    def period_of(e):
        from scipy.signal import find_peaks
        x = (e - e.mean())[:40000]; ac = np.correlate(x, x, 'full')[len(x) - 1:]; ac /= ac[0]; pk, _ = find_peaks(ac[60:2000], height=0.05); return float(pk[0] + 60)
    srcs = [('23.05', None)] + [(t, p) for t, p in [('22.04', [DATA+'/raw_old/hai-22.04_train1.csv', DATA+'/raw_old/hai-22.04_train2.csv']),
            ('21.03', [f'{DATA}/repo/hai-21.03/train{i}.csv.gz' for i in (1, 2, 3)]), ('20.07', [f'{DATA}/repo/hai-20.07/train{i}.csv.gz' for i in (1, 2)])]]
    REL = settings(); rows = []
    for tag, paths in srcs:
        if paths is None: Is = [inputs3(i) for i in (1, 2, 3, 4)]
        else: Is = [inputs_df(read_any(p)) for p in paths]
        for I in Is:
            e = I['L'] - I['SPL']; Tp = period_of(e); nr, ns = halfcycles(e, I['ZL'], Tp)
            rows.append(dict(src='plant', release=tag, ki=REL[tag]['ctrl'][1], period=Tp, halfcycles=len(nr), rev_per_half=float(nr.mean()), slips_per_half=float(ns.mean()),
                             share_half_extra=float((nr > 1).mean()), share_half_none=float((nr == 0).mean())))
    I2 = inputs3(2)
    for sd in range(3):
        o = T.paper(I2, '23.05', sd); e = o[0] - I2['SPL']; Tp = period_of(e); nr, ns = halfcycles(e, o[4], Tp)
        rows.append(dict(src='paper twin (23.05 file 2)', release='23.05', ki=REL['23.05']['ctrl'][1], period=Tp, halfcycles=len(nr), rev_per_half=float(nr.mean()),
                         slips_per_half=float(ns.mean()), share_half_extra=float((nr > 1).mean()), share_half_none=float((nr == 0).mean())))
    R = pd.DataFrame(rows); R.to_csv(OUT + 'reversal_mechanism.csv', index=False)
    S = R.groupby(['src', 'release']).mean(numeric_only=True).round(3); S.to_csv(OUT + 'reversal_summary.csv'); print(S.to_string())


# ------------------------------------------------------------------ analysis: transfer from 22.04 (exploratory)
def run_transfer():
    T = Twins(); D = changed_windows(); refs = json.load(open(CON + 'confirm_refs.json')); P23 = refs['P23']
    paths = [DATA+'/raw_old/hai-22.04_train1.csv', DATA+'/raw_old/hai-22.04_train2.csv']
    I22 = inputs_df(pd.concat([read_any(p) for p in paths], ignore_index=True)); P22 = T.st(I22, slice(None))
    I22a = inputs_df(read_any(paths[0])); Told22 = mstat([T.st(I22a, slice(None), T.sdcs(I22a, '22.04', sd)) for sd in range(NS)])
    rows = []
    for _, w in D.iterrows():
        I = load_window(w.release, w.file, w.start); sl = slice(WARM, None); pl = T.st(I, sl)
        Ts = mstat([T.st(I, sl, T.sdcs(I, w.release, sd)) for sd in range(NS)])
        h22 = {k: P22[k] * Ts[k] / Told22[k] for k in T2KEYS}
        rows.append(dict(release=w.release, file=w.file, start=int(w.start), T2_hybrid22=t2(h22, pl), T2_pers22=t2(P22, pl),
                         T2_hybrid23=float(w['T2|hybrid']), T2_pers23=float(w['T2|persistence'])))
    R = pd.DataFrame(rows); R.to_csv(OUT + 'transfer.csv', index=False)
    out = dict(n=len(R), medians=R[['T2_hybrid22', 'T2_pers22', 'T2_hybrid23', 'T2_pers23']].median().round(4).to_dict(),
               hybrid22_beats_pers22=int((R.T2_hybrid22 < R.T2_pers22).sum()), hybrid22_vs_hybrid23_better=int((R.T2_hybrid22 < R.T2_hybrid23).sum()))
    json.dump(out, open(OUT + 'transfer.json', 'w'), indent=1); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    for s in sys.argv[1:]: {'dependence': run_dependence, 'gains': run_gain_uncertainty, 'regularity': run_regularity, 'magnitude': run_magnitude, 'reversals': run_reversals, 'transfer': run_transfer}[s]()
