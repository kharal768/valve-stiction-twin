"""One-time confirmation of the frozen methods on untouched attack-free 6-h windows of releases 20.07, 21.03 and 22.04.

Inputs: data/repo/hai-20.07/train1-2.csv.gz, data/raw_old/hai-21.03_train1.csv.gz,
    data/raw_old/hai-22.04_train1-2.csv, data/heldout/<release>/<file>, results/releases_comparison.csv,
    results/release_2007.csv, results/stiction_params.json, results/three_loop_calibration_lag3.json, results/dcs_controllers.json
Outputs: results/heldout/release_valve_models.json, results/heldout/windows.csv,
    results/heldout/confirm_windows.csv, results/heldout/confirm_valves.csv,
    results/heldout/confirm_refs.json, results/heldout/confirm_primary.csv,
    results/heldout/confirm_secondary.csv, results/heldout/confirm_summary.json
Usage: python heldout_confirmation.py {fitvalves|screen|run|stats}  (run in this order)
Paper: Section 5.4; Supplementary Section S4.4.
"""
import os, sys, json, glob, numpy as np, pandas as pd
from paths import DATA, RESULTS, CODE
os.chdir(CODE); sys.path.insert(0, CODE)
OUT = RESULTS+'/heldout/'; os.makedirs(OUT, exist_ok=True)
HELD = DATA+'/heldout'
T2KEYS = ['iaeL', 'eL_std', 'periodL', 'revL_h', 'slipsL_h', 'iaeP', 'e3_std', 'rev3_h', 'slips3_h']
W = 6 * 3600; WARM = 1800; MARGIN = 1800; NS = 10
REN = {'P1_B3004': 'SPL', 'P1_B2016': 'SPP', 'P1_B3005': 'SP3'}
TRAIN = {'20.07': (DATA+'/repo/hai-20.07', ['train1.csv.gz', 'train2.csv.gz']),
         '21.03': (DATA+'/raw_old', ['hai-21.03_train1.csv.gz']),
         '22.04': (DATA+'/raw_old', ['hai-22.04_train1.csv', 'hai-22.04_train2.csv'])}


def read_any(path):
    d = pd.read_csv(path, sep=None, engine='python') if '20.07' in path else pd.read_csv(path)
    d.columns = [c.strip() for c in d.columns]; return d.rename(columns=REN)


def inputs_df(df):
    g = lambda c: df[c].values.astype(float)
    return dict(SPL=g('SPL'), SPP=g('SPP'), SP3=g('SP3'), L=g('P1_LIT01'), P=g('P1_PIT01'), F1=g('P1_FT01Z'), F3Z=g('P1_FT03Z'), F3=g('P1_FT03'),
                ZL=g('P1_LCV01Z'), DL=g('P1_LCV01D'), ZP=g('P1_PCV01Z'), DP=g('P1_PCV01D'), Z3=g('P1_FCV03Z'), D3=g('P1_FCV03D'))


def settings():
    REL = pd.read_csv('../results/releases_comparison.csv', dtype={'release': str}).set_index('release')
    R7 = pd.read_csv('../results/release_2007.csv', dtype={'release': str}).set_index('release')
    S = {}
    for tag in ('20.07', '21.03', '22.04', '23.05'):
        r = R7.loc[tag] if tag == '20.07' else REL.loc[tag]
        S[tag] = dict(ctrl=[r.L_kp, r.L_ki, r.L_kf, r.P_kp, r.P_ki, r.F_kp, r.F_ki, 0.], lag=int(r.L_lag),
                      stic=[(r.LCV01_fs, r.LCV01_fd), (r.PCV01_fs, r.PCV01_fd), (r.FCV03_fs, r.FCV03_fd)])
    return S


def train_offsets(tag):
    if tag == '23.05':
        s = json.load(open('../results/stiction_params.json')); return [s['LCV01']['offset'], s['PCV01']['offset'], s['FCV03']['offset']]
    folder, files = TRAIN[tag]; df = pd.concat([read_any(f'{folder}/{f}') for f in files], ignore_index=True)
    return [float(np.median(df[f'P1_{v}Z'] - df[f'P1_{v}D'])) for v in ('LCV01', 'PCV01', 'FCV03')]


# ---------------------------------------------------------------------------------------------- fitvalves
def run_fitvalves():
    from stiction_identification import fit as smm_fit, feats
    from physics_valve import pv_sim, objective
    res = {}
    for tag, (folder, files) in TRAIN.items():
        df = pd.concat([read_any(f'{folder}/{f}') for f in files], ignore_index=True); res[tag] = {}
        for v in ('PCV01', 'FCV03'):
            N = 43200; d = df[f'P1_{v}D'].values.astype(float)[:N]; z = df[f'P1_{v}Z'].values.astype(float)[:N]; off = float(np.median(z - d))
            b = smm_fit(d, z); he = dict(fs=float(b[1]), fd=float(b[2]), delay=int(b[3]) if len(b) > 3 else 0, offset=off)
            best = None
            for fs in np.arange(0.2, 1.21, 0.05):
                for r_ in [0.2, 0.4, 0.6, 0.8, 0.95]:
                    for zeta in [0.1, 0.3, 0.7, 1.5]:
                        for taup in [0.3, 1.0, 3.0]:
                            par = (fs, r_ * fs, zeta, taup); J = objective(d, z, par, off)[0]
                            if best is None or J < best[0]: best = (J, par)
            J, par = best
            for it in range(60):
                rng = np.random.default_rng(it); p = list(par)
                p[0] = float(np.clip(p[0] + rng.normal(0, 0.03), 0.1, 1.4)); p[1] = float(np.clip(p[1] + rng.normal(0, 0.03), 0, p[0]))
                p[2] = float(np.clip(p[2] * np.exp(rng.normal(0, 0.3)), 0.05, 3)); p[3] = float(np.clip(p[3] * np.exp(rng.normal(0, 0.3)), 0.1, 10))
                Jn = objective(d, z, tuple(p), off)[0]
                if Jn < J: J, par = Jn, tuple(p)
            res[tag][v] = dict(he=he, karnopp=dict(fs=par[0], fc=par[1], zeta=par[2], taup=par[3], offset=off, J=float(J)))
            print(tag, v, res[tag][v], flush=True)
    json.dump(res, open(OUT + 'release_valve_models.json', 'w'), indent=1)


# ---------------------------------------------------------------------------------------------- screen
def attack_col(df):
    for c in ('attack', 'Attack', 'ATTACK'):
        if c in df.columns: return c
    raise KeyError('no attack column: ' + ','.join(df.columns[-6:]))


def run_screen():
    rows = []
    for path in sorted(glob.glob(f'{HELD}/*/*')):
        tag = path.split('/')[-2]; df = read_any(path)
        try: a = df[attack_col(df)].values.astype(float) > 0
        except KeyError:
            assert os.path.basename(path).startswith('train'), path   # HAI train files are attack-free and carry no label column
            a = np.zeros(len(df), bool)
        n = len(a)
        bad = np.convolve(a.astype(float), np.ones(MARGIN + 1), 'full')[:n] > 0      # attack now or within MARGIN s before
        k = 0
        while k + W <= n:
            if not bad[k:k + W].any(): rows.append(dict(release=tag, file=os.path.basename(path), start=k, n_file=n, attack_share=float(a.mean()))); k += W
            else: k += 60
        print(tag, os.path.basename(path), 'hours %.1f' % (n / 3600), 'attack share %.3f' % a.mean(), flush=True)
    D = pd.DataFrame(rows); D.to_csv(OUT + 'windows.csv', index=False); print(D.groupby('release').size())


# ---------------------------------------------------------------------------------------------- run
def run_run():
    from calibration_objective import sig3
    from twin_three_loop import theta3, x03, noise3, sim3, inputs3
    import kappa_series as ks
    from stiction_identification import feats
    from physics_valve import pv_sim
    from common import he_stiction
    C3 = json.load(open('../results/three_loop_calibration_lag3.json')); K, A = C3['kappa'], C3['alpha']
    D = json.load(open('../results/dcs_controllers.json')); kapS = D['twins']['lag1']['kappa_selected']
    S = settings(); VM = json.load(open(OUT + 'release_valve_models.json'))
    cs, _, _ = ks.fit_series()
    I1 = inputs3(1); zm = float(I1['ZL'].mean())
    # DCS/identified gain correction learned on 23.05 (same identification procedure as the releases)
    g = D['dcs']; dcs = np.array([g['level']['kp'], g['level']['ki'], g['level']['kf'], g['pressure']['kp'], g['pressure']['ki'], g['outflow']['kp'], g['outflow']['ki']])
    corr = dcs / np.array(S['23.05']['ctrl'][:7])
    offs = {t: train_offsets(t) for t in S}

    def th_with(I, tag, base):
        th = base.copy()
        for (fs, fd), i0 in zip(S[tag]['stic'], [0, 3, 6]): th[i0] = fs; th[i0 + 1] = fd
        th[2], th[5], th[8] = offs[tag]; return th

    def paper_twin(I, tag, sd):
        return sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th_with(I, tag, theta3(I, K, A)), np.array(S[tag]['ctrl']), np.zeros(4), noise3(I), S[tag]['lag'], sd)

    def sdcs_twin(I, tag, sd):
        c = np.append(np.array(S[tag]['ctrl'][:7]) * corr, 0.)
        return ks.sim3s(I['SPL'], I['SPP'], I['SP3'], x03(I), th_with(I, tag, theta3(I)), c, np.zeros(4), noise3(I), 1, sd, cs, kapS, zm)

    def st(I, sl, o=None):
        if o is None: return sig3(I['L'][sl], I['SPL'][sl], I['P'][sl], I['SPP'][sl], I['ZL'][sl], I['ZP'][sl], I['Z3'][sl], I['DL'][sl], I['F3Z'][sl], I['SP3'][sl])
        L, P, F, G, ZL, ZP, Z3, DL, DP, D3 = o[:10]
        return sig3(L[sl], I['SPL'][sl], P[sl], I['SPP'][sl], ZL[sl], ZP[sl], Z3[sl], DL[sl], G[sl], I['SP3'][sl])
    mstat = lambda L: {k: float(np.nanmean([d[k] for d in L])) for k in L[0]}
    # fixed references
    P23 = st(I1, slice(None))                                                 # persistence: 23.05 file-1 plant statistics
    Told = mstat([st(I1, slice(None), sdcs_twin(I1, '23.05', sd)) for sd in range(NS)])
    Told_paper = mstat([st(I1, slice(None), paper_twin(I1, '23.05', sd)) for sd in range(NS)])
    own = {}
    for tag, (folder, files) in TRAIN.items():
        own[tag] = st(inputs_df(pd.concat([read_any(f'{folder}/{f}') for f in files], ignore_index=True)), slice(None))
    WIN = pd.read_csv(OUT + 'windows.csv', dtype={'release': str}); rows = []; vrows = []
    import time
    for (tag, fname), grp in WIN.groupby(['release', 'file'], sort=False):
        df = read_any(f'{HELD}/{tag}/{fname}')
        for _, w in grp.iterrows():
            I = {k: v[int(w.start):int(w.start) + W] for k, v in inputs_df(df).items()}; sl = slice(WARM, None)
            pl = st(I, sl)
            t0 = time.time(); op = [paper_twin(I, tag, sd) for sd in range(NS)]; rt_p = (time.time() - t0) / (NS * W)
            t0 = time.time(); osd = [sdcs_twin(I, tag, sd) for sd in range(NS)]; rt_s = (time.time() - t0) / (NS * W)
            Tp = mstat([st(I, sl, o) for o in op]); Ts = mstat([st(I, sl, o) for o in osd])
            Tp_nochange = mstat([st(I, sl, paper_twin(I, '23.05', sd)) for sd in range(NS)])
            hyb = {k: P23[k] * Ts[k] / Told[k] for k in T2KEYS}
            fc = {'hybrid': hyb, 'persistence': P23, 'paper twin': Tp, 'series+DCS twin': Ts, 'release-own train stats (reference)': own[tag]}
            r = dict(release=tag, file=fname, start=int(w.start), runtime_paper_s_per_sample=rt_p, runtime_sdcs_s_per_sample=rt_s,
                     plant_iaeL=pl['iaeL'], plant_revL=pl['revL_h'], plant_acpk=pl['acpkL'], plant_period=pl['periodL'])
            for m, f in fc.items():
                r[f'T2|{m}'] = float(np.mean([abs(np.log(f[k] / pl[k])) for k in T2KEYS]))
                r[f'iae_err|{m}'] = float(abs(np.log(f['iaeL'] / pl['iaeL']))); r[f'rev_err|{m}'] = float(abs(np.log(f['revL_h'] / pl['revL_h'])))
            r['rev_sign_plant'] = float(np.sign(pl['revL_h'] - P23['revL_h'])); r['rev_sign_paper_twin'] = float(np.sign(Tp['revL_h'] - Tp_nochange['revL_h']))
            r['iae_sign_plant'] = float(np.sign(pl['iaeL'] - P23['iaeL'])); r['iae_sign_paper_twin'] = float(np.sign(Tp['iaeL'] - Tp_nochange['iaeL']))
            r['acpk|paper twin'] = Tp['acpkL']; r['acpk|series+DCS twin'] = Ts['acpkL']
            rows.append(r)
            # H4: open-loop valve replay, release-fitted He vs Karnopp
            Hh = (W - WARM) / 3600
            for v in ('PCV01', 'FCV03'):
                d_ = I[{'PCV01': 'DP', 'FCV03': 'D3'}[v]]; z_ = I[{'PCV01': 'ZP', 'FCV03': 'Z3'}[v]]
                he = VM[tag][v]['he']; ka = VM[tag][v]['karnopp']
                xh = he_stiction(d_, he['fs'], he['fd'], he.get('delay', 0), 0.0, z_[0] - he['offset']) + he['offset']
                xk = pv_sim(d_, ka['fs'], ka['fc'], ka['zeta'], ka['taup'], z_[0] - ka['offset']) + ka['offset']
                fr = feats(z_[WARM:], Hh)
                for nm, x in (('He', xh), ('Karnopp', xk)):
                    e = feats(x[WARM:], Hh) / fr - 1
                    vrows.append(dict(release=tag, file=fname, start=int(w.start), valve=v, model=nm, rate_err=e[0], size_err=e[1], dwell_err=e[2], mean_abs_err=float(np.mean(np.abs(e)))))
            print(tag, fname, int(w.start), {k: round(v, 3) for k, v in r.items() if k.startswith('T2|')}, flush=True)
            pd.DataFrame(rows).to_csv(OUT + 'confirm_windows.csv', index=False); pd.DataFrame(vrows).to_csv(OUT + 'confirm_valves.csv', index=False)
    json.dump(dict(P23=P23, Told_sdcs=Told, Told_paper=Told_paper, own=own, gain_correction=corr.tolist(), zm=zm, kappa_sdcs=kapS),
              open(OUT + 'confirm_refs.json', 'w'), indent=1)


# ---------------------------------------------------------------------------------------------- stats
def run_stats():
    from scipy.stats import wilcoxon
    D = pd.read_csv(OUT + 'confirm_windows.csv', dtype={'release': str}); V = pd.read_csv(OUT + 'confirm_valves.csv', dtype={'release': str}); rng = np.random.default_rng(0)
    def test(a, b, label, subset='all'):
        d = np.asarray(a) - np.asarray(b); n = len(d)
        p = float(wilcoxon(d, alternative='two-sided').pvalue) if n > 0 and np.any(d != 0) else 1.0
        boots = [np.median(d[rng.integers(0, n, n)]) for _ in range(10000)]
        rk = pd.Series(np.abs(d)).rank().values; rbc = float((rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum())
        return dict(test=label, subset=subset, n=n, median_diff=float(np.median(d)), mean_diff=float(np.mean(d)), sd_diff=float(np.std(d, ddof=1)),
                    ci_lo=float(np.percentile(boots, 2.5)), ci_hi=float(np.percentile(boots, 97.5)), p=p, rank_biserial=rbc, wins=int((d < 0).sum()))
    prim = [test(D['T2|hybrid'], D['T2|persistence'], 'H1a T2 hybrid - persistence'),
            test(D['T2|hybrid'], D['T2|paper twin'], 'H1b T2 hybrid - paper twin'),
            test(D['T2|series+DCS twin'], D['T2|paper twin'], 'H3 T2 series+DCS twin - paper twin')]
    for v in ('PCV01', 'FCV03'):
        a = V[(V.valve == v) & (V.model == 'Karnopp')].mean_abs_err.values; b = V[(V.valve == v) & (V.model == 'He')].mean_abs_err.values
        prim.append(test(a, b, f'H4 {v} slip error Karnopp - He'))
    P = pd.DataFrame(prim); m = 5; order = np.argsort(P.p.values); adj = np.empty(len(P)); run = 0
    for i, j in enumerate(order): run = max(run, min(1, (m - i) * P.p.values[j])); adj[j] = run
    P['p_holm'] = adj; P.to_csv(OUT + 'confirm_primary.csv', index=False)
    sec = []
    chg = D.release.isin(['20.07', '21.03'])
    for sub, mask in (('changed (20.07, 21.03)', chg), ('near-replicate (22.04)', ~chg)):
        sec.append(test(D.loc[mask, 'T2|hybrid'], D.loc[mask, 'T2|persistence'], 'T2 hybrid - persistence', sub))
        sec.append(test(D.loc[mask, 'T2|hybrid'], D.loc[mask, 'T2|paper twin'], 'T2 hybrid - paper twin', sub))
        sec.append(test(D.loc[mask, 'iae_err|hybrid'], D.loc[mask, 'iae_err|persistence'], 'level IAE err hybrid - persistence', sub))
        sec.append(test(D.loc[mask, 'T2|hybrid'], D.loc[mask, 'T2|release-own train stats (reference)'], 'T2 hybrid - release-own stats (reference)', sub))
    pd.DataFrame(sec).to_csv(OUT + 'confirm_secondary.csv', index=False)
    summ = dict(n_windows=int(len(D)), by_release=D.groupby('release').size().to_dict(),
                means={c: float(D[c].mean()) for c in D.columns if '|' in c},
                means_by_release=D.groupby('release')[[c for c in D.columns if c.startswith('T2|') or c.startswith('iae_err|') or c.startswith('rev_err|')]].mean().round(4).to_dict('index'),
                rev_sign_agreement_changed=float((D.loc[chg, 'rev_sign_plant'] == D.loc[chg, 'rev_sign_paper_twin']).mean()) if chg.any() else None,
                iae_sign_agreement_changed=float((D.loc[chg, 'iae_sign_plant'] == D.loc[chg, 'iae_sign_paper_twin']).mean()) if chg.any() else None,
                valve_share_le10={f'{v}|{mdl}': float((V[(V.valve == v) & (V.model == mdl)].mean_abs_err <= 0.10).mean()) for v in ('PCV01', 'FCV03') for mdl in ('He', 'Karnopp')},
                runtime_s_per_sample=dict(paper=float(D.runtime_paper_s_per_sample.mean()), sdcs=float(D.runtime_sdcs_s_per_sample.mean())))
    json.dump(summ, open(OUT + 'confirm_summary.json', 'w'), indent=1)
    pd.set_option('display.width', 250); print(P.round(4).to_string()); print(pd.DataFrame(sec).round(4).to_string()); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    {'fitvalves': run_fitvalves, 'screen': run_screen, 'run': run_run, 'stats': run_stats}[sys.argv[1]]()
