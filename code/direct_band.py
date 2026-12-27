"""Direct reading of the friction band from the demand-position record.

Inputs: results/stiction_params.json
Outputs: results/direct_band.csv, results/direct_band_synthetic.csv
Paper: Section 5.1.
"""
import numpy as np, pandas as pd, json
from common import load_all, he_stiction
from stiction_identification import feats, MOVE
R = '../results'


def direct(d, z, mv=MOVE):
    off = np.median(z - d); x = z - off
    k = np.where(np.abs(np.diff(x)) > mv)[0] + 1
    before = np.abs(d[k] - x[k - 1]); after = np.abs(d[k] - x[k])
    return float(np.median(before)), float(np.median(after)), len(k), off


def score(d, z, fs, fd, off):
    H = len(d) / 3600; x = he_stiction(d, fs, fd, 0, 0.0, z[0] - off) + off
    fr = feats(z, H); fsim = feats(x, H)
    return dict(rate_err=100 * (fsim[0] / fr[0] - 1), size_err=100 * (fsim[1] / fr[1] - 1), dwell_err=100 * (fsim[2] / fr[2] - 1),
                rmse=float(np.sqrt(np.mean((z[20:] - x[20:]) ** 2))))


if __name__ == '__main__':
    dfs = load_all(); S = json.load(open(f'{R}/stiction_params.json')); rows = []
    for v in ['LCV01', 'PCV01', 'FCV03']:
        for fi, df in enumerate(dfs, 1):
            d = df[f'P1_{v}D'].values.astype(float); z = df[f'P1_{v}Z'].values.astype(float)
            fs, fd, n, off = direct(d, z)
            r = dict(valve=v, file=fi, window='whole', fs_dir=fs, fd_dir=fd, slips=n, fs_mom=S[v]['fs'], fd_mom=S[v]['fd'])
            if fi == 1:
                r.update({f'dir_{k}': x for k, x in score(d, z, round(fs / 0.05) * 0.05, round(min(fd, fs) / 0.05) * 0.05, off).items()})
                r.update({f'mom_{k}': x for k, x in score(d, z, S[v]['fs'], S[v]['fd'], S[v]['offset']).items()})
            rows.append(r)
            for w0 in range(0, len(d) - 21600 + 1, 21600):
                fs, fd, n, off = direct(d[w0:w0 + 21600], z[w0:w0 + 21600])
                rows.append(dict(valve=v, file=fi, window=w0 // 21600, fs_dir=fs, fd_dir=fd, slips=n, fs_mom=S[v]['fs'], fd_mom=S[v]['fd']))
    T = pd.DataFrame(rows); T.to_csv(f'{R}/direct_band.csv', index=False)
    pd.set_option('display.width', 250)
    print(T[T.window == 'whole'].round(3).to_string())
    win = T[T.window != 'whole']
    print(win.groupby('valve')[['fs_dir', 'fd_dir']].describe(percentiles=[.05, .5, .95]).round(3).to_string())
    # synthetic bias check on file-1 demand
    d = dfs[0]['P1_LCV01D'].values.astype(float)[:86400]; syn = []
    rng = np.random.default_rng(0)
    for fs0, fd0 in [(0.3, 0.1), (0.5, 0.2), (0.7, 0.2), (0.7, 0.4), (1.0, 0.3)]:
        for noise in [0.0, 0.02, 0.05]:
            for alpha in [0.0, 0.5]:
                x = he_stiction(d, fs0, fd0, 0, alpha, d[0]) + noise * rng.standard_normal(len(d))
                fs, fd, n, _ = direct(d, x)
                syn.append(dict(fs_true=fs0, fd_true=fd0, noise=noise, lag_alpha=alpha, fs_dir=fs, fd_dir=fd, slips=n))
    Y = pd.DataFrame(syn); Y.to_csv(f'{R}/direct_band_synthetic.csv', index=False); print(Y.round(3).to_string())
