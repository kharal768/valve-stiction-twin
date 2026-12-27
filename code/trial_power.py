"""Sample sizes for a randomised testbed trial of the Ki reduction.

Inputs: results/statistics_compensation.csv, results/kappa_joint_grid_mismatch_file2.json,
    results/arx_twin_ranking.json
Outputs: results/trial_power.json
Paper: Supplementary Section S6.
"""
import json, sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import stats
from common import load, count_reversals
W = 21600; iae, rev = [], []
for f in (1, 2, 3, 4):
    df = load(f); L = df.P1_LIT01.values; SP = df.x1002_07_SETPOINT_OUT.values; Z = df.P1_LCV01Z.values
    for s in range(0, len(L) - W + 1, W):
        iae.append(np.abs(L[s:s + W] - SP[s:s + W]).mean()); rev.append(count_reversals(Z[s:s + W], 0.15) / 6.0)
iae, rev = np.log(np.array(iae)), np.log(np.array(rev))
sd = dict(iae=float(iae.std(ddof=1)), rev=float(rev.std(ddof=1)))
dsd = dict(iae=float(np.diff(iae).std(ddof=1) / np.sqrt(2)), rev=float(np.diff(rev).std(ddof=1) / np.sqrt(2)))   # within-pair sd


def n_needed(effect, s, paired):
    d = abs(np.log(1 + effect)) / s
    for n in range(2, 400):
        df_ = n - 1 if paired else 2 * n - 2
        nc = d * np.sqrt(n) if paired else d * np.sqrt(n / 2)   # paired: n differences of sd sqrt(2)*s -> scaled below
        if paired: nc = d * np.sqrt(n) / np.sqrt(2)
        crit = stats.t.ppf(0.95, df_)
        if 1 - stats.nct.cdf(crit, df_, nc) >= 0.8: return n
    return None


out = dict(n_windows=len(iae), log_sd_between_windows=sd, log_sd_adjacent=dsd, windows_per_arm={})
_st = pd.read_csv('../results/statistics_compensation.csv').set_index('strategy').loc['Ki-only, Ki>=0.57']
_ka = json.load(open('../results/kappa_joint_grid_mismatch_file2.json')); _kk = _ka['designs']['retune_ki57']
_bb = json.load(open('../results/arx_twin_ranking.json'))['ARX']['designs']['retune_ki57']
EFFECTS = [('twin prediction', _st.dIAE / 100, _st.drev / 100), (f"kappa {_ka['kappa']}", _kk['d_iae_pct'] / 100, _kk['d_rev_pct'] / 100),
           ('smallest over twins (black-box)', _bb['d_iae'] / 100, _bb['d_rev'] / 100), ('plant records 21.03 (reversals -6%)', _st.dIAE / 100, -0.06)]
for lab, e_i, e_r in EFFECTS:
    out['windows_per_arm'][lab] = dict(iae_unpaired=n_needed(e_i, sd['iae'], False), rev_unpaired=n_needed(e_r, sd['rev'], False),
                                       iae_paired=n_needed(e_i, dsd['iae'], True), rev_paired=n_needed(e_r, dsd['rev'], True))
# H2: non-inferiority of reversals, H0: ratio >= 1.05, at a true ratio of 1.00 or 0.94
def n_noninf(true_ratio, s, paired, margin=1.05):
    d = (np.log(margin) - np.log(true_ratio)) / s
    for n in range(2, 600):
        df_ = n - 1 if paired else 2 * n - 2; nc = d * np.sqrt(n / 2)
        if 1 - stats.nct.cdf(stats.t.ppf(0.95, df_), df_, nc) >= 0.8: return n
    return None
out['H2_noninferiority_blocks_per_arm'] = {f'true ratio {r}': dict(unpaired=n_noninf(r, sd['rev'], False), paired=n_noninf(r, dsd['rev'], True)) for r in (1.0, 0.94)}
# what ten blocks per arm detect (80% power, one-sided 5%): smallest relative change
def mde(s, n, paired):
    df_ = n - 1 if paired else 2 * n - 2
    for e in np.arange(0.001, 0.8, 0.001):
        nc = abs(np.log(1 - e)) / s * np.sqrt(n / 2)
        if 1 - stats.nct.cdf(stats.t.ppf(0.95, df_), df_, nc) >= 0.8: return float(e)
out['ten_blocks_detect'] = dict(iae_pct=100 * mde(sd['iae'], 10, False), rev_pct=100 * mde(sd['rev'], 10, False))
json.dump(out, open('../results/trial_power.json', 'w'), indent=1); print(json.dumps(out, indent=1))
