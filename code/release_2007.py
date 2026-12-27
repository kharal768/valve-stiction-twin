"""Identifies controllers and valves of release 20.07 (HAI 1.0) and its level-loop performance.

Inputs: data/repo/hai-20.07/train1-2.csv.gz, data/repo/hai-21.03/train1-3.csv.gz
Outputs: results/release_2007.csv
Paper: Table 8 (20.07).
"""
import sys, os, numpy as np, pandas as pd
from paths import DATA
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from releases import pi_fit
from stiction_identification import fit as smm_fit, MOVE
from common import count_reversals
REPO = DATA+'/repo'
REN = {'P1_B3004': 'SPL', 'P1_B2016': 'SPP', 'P1_B3005': 'SP3'}


def load_rel(tag, files):
    dfs = []
    for f in files:
        d = pd.read_csv(f'{REPO}/hai-{tag}/{f}', sep=None, engine='python') if tag == '20.07' else pd.read_csv(f'{REPO}/hai-{tag}/{f}')
        d.columns = [c.strip() for c in d.columns]; dfs.append(d)
    return pd.concat(dfs, ignore_index=True).rename(columns=REN)


rows = []
for tag, files in [('20.07', ['train1.csv.gz', 'train2.csv.gz']), ('21.03', ['train1.csv.gz', 'train2.csv.gz', 'train3.csv.gz'])]:
    df = load_rel(tag, files); g = lambda c: df[c].values.astype(float); n = len(df)
    r = dict(release=tag, files=len(files), hours=n / 3600)
    for loop, (sp, pv, dd, ff) in {'L': ('SPL', 'P1_LIT01', 'P1_LCV01D', 'P1_FCV03D'), 'P': ('SPP', 'P1_PIT01', 'P1_PCV01D', None), 'F': ('SP3', 'P1_FT03Z', 'P1_FCV03D', None)}.items():
        e = g(sp) - g(pv); f = g(ff) if ff else np.zeros(n)
        p = pi_fit(e[:100000], f[:100000], g(dd)[:100000], ff is not None)
        r.update({f'{loop}_{k}': v for k, v in p.items()})
        r[f'{loop}_sp_std'] = g(sp).std(); r[f'{loop}_iae'] = np.abs(e[1800:]).mean()
        # window-level IAE (6 h) for intervals
        W = 21600; wi = [np.abs(e[s:s + W]).mean() for s in range(1800, n - W + 1, W)]
        r[f'{loop}_iae_win_mean'] = float(np.mean(wi)); r[f'{loop}_iae_win_sd'] = float(np.std(wi, ddof=1)); r[f'{loop}_nwin'] = len(wi)
    for v in ['LCV01', 'PCV01', 'FCV03']:
        d = g(f'P1_{v}D')[:43200]; z = g(f'P1_{v}Z')[:43200]
        b_ = smm_fit(d, z); r[f'{v}_fs'] = b_[1]; r[f'{v}_fd'] = b_[2]
        H = n / 3600; r[f'{v}_rev_h'] = count_reversals(g(f'P1_{v}Z'), MOVE) / H
    rows.append(r); print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv('../results/release_2007.csv', index=False)
