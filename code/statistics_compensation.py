"""Statistical validation of the compensator comparison: intervals, paired tests, effect sizes.

Inputs: results/pub_test_runs.csv, results/step_test_runs.csv, results/simc_test_runs.csv,
    results/disturbance_test_runs.csv, results/physvalve_test_runs.csv
Outputs: results/statistics_compensation.csv, results/statistics_ranking.json
Paper: Supplementary Table S7.
"""
import itertools, json
import numpy as np, pandas as pd
from scipy import stats

R = '../results/'
pub = pd.read_csv(R + 'pub_test_runs.csv')
extra = pd.concat([pd.read_csv(R + 'step_test_runs.csv'), pd.read_csv(R + 'simc_test_runs.csv')])
runs = pd.concat([pub, extra[pub.columns.intersection(extra.columns)]], ignore_index=True)
base = runs[runs.strategy == 'none'].set_index(['win', 'member']).sort_index()
order = ['deadband', 'knocker', 'twomove', 'retune', 'twomove_retune', 'retune_ki', 'retune_ki57',
         'step_response', 'df_retune', 'simc_tight', 'simc_tuned', 'bdcs', 'bdcs_tuned', 'sr_oracle']
label = {'deadband': 'Error deadband', 'knocker': 'Knocker', 'twomove': 'Two-move-type (own)',
         'retune': 'Robust retune', 'twomove_retune': 'Two-move + retune', 'retune_ki': 'Ki-only retune',
         'retune_ki57': 'Ki-only, Ki>=0.57', 'step_response': 'Step-response retune', 'df_retune': 'DF retune',
         'simc_tight': 'SIMC default', 'simc_tuned': 'SIMC tau_c=8theta', 'bdcs': 'Published two-move',
         'bdcs_tuned': 'Published two-move, re-tuned', 'sr_oracle': 'Two-move, true x_ss'}
rng = np.random.default_rng(0)
W = base.index.get_level_values(0).unique().values
M = base.index.get_level_values(1).unique().values
NB = 2000
boot_w = rng.choice(len(W), (NB, len(W)))
boot_m = rng.choice(len(M), (NB, len(M)))


def matrix(df, col):
    return df[col].unstack('member').loc[W, M].values  # windows x members


def ratio_ci(T, B):
    est = 100 * (T.mean() / B.mean() - 1)
    v = np.empty(NB)
    for k in range(NB):
        t = T[np.ix_(boot_w[k], boot_m[k])]; b = B[np.ix_(boot_w[k], boot_m[k])]
        v[k] = 100 * (t.mean() / b.mean() - 1)
    return est, np.percentile(v, [2.5, 97.5])


def signflip_p(d):
    obs = abs(d.mean()); cnt = 0; n = 0
    for s in itertools.product([-1, 1], repeat=len(d)):
        n += 1; cnt += abs((np.array(s) * d).mean()) >= obs - 1e-12
    return cnt / n


rows = []
for st in order:
    t = runs[runs.strategy == st].set_index(['win', 'member']).sort_index()
    r = {'strategy': label[st]}
    for col, nm in [('iae', 'IAE'), ('revL', 'rev')]:
        T, B = matrix(t, col), matrix(base, col)
        est, ci = ratio_ci(T, B)
        rel = 100 * (T / B - 1)
        dm = (T - B).mean(axis=0)        # member means of paired difference (25)
        dw = (T - B).mean(axis=1)        # window means (5)
        r[f'd{nm}'] = est; r[f'd{nm}_lo'] = ci[0]; r[f'd{nm}_hi'] = ci[1]
        r[f'sd_rel_{nm}'] = rel.std(ddof=1)
        r[f'dz_{nm}'] = dm.mean() / dm.std(ddof=1) if dm.std(ddof=1) > 0 else np.inf * np.sign(dm.mean())
        r[f'p_member_{nm}'] = stats.wilcoxon(dm, method='exact').pvalue if np.any(dm != 0) else 1.0
        r[f'p_window_{nm}'] = signflip_p(dw)
    rows.append(r)
S = pd.DataFrame(rows)
for test in ['member', 'window']:
    cols = [f'p_{test}_IAE', f'p_{test}_rev']
    p = S[cols].values.ravel(); m = len(p); idx = np.argsort(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(idx):
        run = max(run, min(1, (m - rank) * p[i])); adj[i] = run
    S[[c + '_holm' for c in cols]] = adj.reshape(-1, 2)
S.to_csv(R + 'statistics_compensation.csv', index=False)

# ranking stability with member bootstrap
cal = pub.groupby(['strategy', 'member']).iae.mean().unstack()
out = {}
for f, nm in [('disturbance_test_runs.csv', 'disturbance'), ('physvalve_test_runs.csv', 'physics valve')]:
    oth = pd.read_csv(R + f).groupby(['strategy', 'member']).iae.mean().unstack().loc[cal.index, cal.columns]
    tau = stats.kendalltau(cal.mean(1), oth.mean(1)).statistic
    v = []
    for k in range(NB):
        mm = cal.columns[boot_m[k]]
        v.append(stats.kendalltau(cal[mm].mean(1), oth[mm].mean(1)).statistic)
    out[nm] = dict(tau=tau, ci=list(np.percentile(v, [2.5, 97.5])), n_strategies=len(cal))
json.dump(out, open(R + 'statistics_ranking.json', 'w'), indent=1)
pd.set_option('display.width', 250)
print(S.round(4).to_string()); print(out)
