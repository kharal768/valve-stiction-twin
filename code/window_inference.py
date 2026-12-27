"""Small-sample inference over the five test windows and travel as an alternative wear criterion.

Inputs: results/pub_test_runs.csv, results/step_test_runs.csv, results/simc_test_runs.csv
Outputs: results/window_inference.csv, results/window_inference.json
Paper: Section 5.3; Supplementary Table S7.
"""
import json, numpy as np, pandas as pd
from scipy import stats
R = '../results/'
pub = pd.read_csv(R + 'pub_test_runs.csv')
extra = pd.concat([pd.read_csv(R + 'step_test_runs.csv'), pd.read_csv(R + 'simc_test_runs.csv')])
runs = pd.concat([pub, extra[pub.columns.intersection(extra.columns)]], ignore_index=True)
runs = runs[~runs.strategy.str.endswith('_k1')]
wm = runs.groupby(['strategy', 'win'])[['iae', 'revL', 'travelL']].mean()
base = wm.loc['none']
rows = []
for st in wm.index.get_level_values(0).unique():
    if st == 'none': continue
    r = dict(strategy=st)
    for q in ['iae', 'revL', 'travelL']:
        d = 100 * (wm.loc[st][q] / base[q] - 1)        # five window-mean changes (%)
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d)); t = stats.t.ppf(0.975, len(d) - 1)
        k = int((d < 0).sum())
        r.update({f'{q}_pct': m, f'{q}_lo': m - t * se, f'{q}_hi': m + t * se, f'{q}_win_improved': k,
                  f'{q}_sign_p_one_sided': float(stats.binomtest(k, len(d), 0.5, alternative='greater').pvalue)})
    rows.append(r)
S = pd.DataFrame(rows); S.to_csv(R + 'window_inference.csv', index=False)
print(S[['strategy', 'iae_pct', 'iae_lo', 'iae_hi', 'revL_pct', 'revL_lo', 'revL_hi', 'travelL_pct', 'revL_win_improved', 'revL_sign_p_one_sided']].round(3).to_string())
tau = stats.kendalltau(S.revL_pct, S.travelL_pct)
both = S[(S.iae_hi < 0) & (S.revL_hi < 0)]
out = dict(kendall_tau_rev_vs_travel=float(tau.statistic), p=float(tau.pvalue),
           strategies_both_t_interval_below_zero=both.strategy.tolist(),
           travel_change_of_those=both.set_index('strategy').travelL_pct.round(1).to_dict())
json.dump(out, open(R + 'window_inference.json', 'w'), indent=1); print(json.dumps(out, indent=1))
