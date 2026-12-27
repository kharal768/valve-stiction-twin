"""Noise-matched variant of the identification criterion of Eq. (2).

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/robust_noise_matched.csv
Paper: Supplementary Section S2.
"""
import numpy as np, pandas as pd
from common import load_all, he_stiction
import stiction_identification as SM

R = '../results/'
dfs = load_all()
d1 = dfs[0]['P1_LCV01D'].values.astype(float); z1 = dfs[0]['P1_LCV01Z'].values.astype(float)


def sigma(z):
    dz = np.diff(z); return 1.4826 * np.median(np.abs(dz - np.median(dz))) / np.sqrt(2)


def fit_nm(d, z):
    H = len(d) / 3600; fr = SM.feats(z, H); off = np.median(z - d); s = sigma(z)
    e = np.random.default_rng(1).normal(0, s, len(d)); best = None
    for dl in range(0, 9):
        xl = np.roll(d, dl) + off + e; rl = np.sqrt(np.mean((z[20:] - xl[20:]) ** 2))
        for fs in np.arange(0.1, 1.61, 0.05):
            for fd in np.arange(0, fs + 1e-9, 0.05):
                x = he_stiction(d, fs, fd, dl, 0.0, z[0] - off) + off + e
                r = np.sqrt(np.mean((z[20:] - x[20:]) ** 2))
                J = np.sum(np.abs(np.log((SM.feats(x, H) + 1e-6) / (fr + 1e-6)))) + 2 * r / rl
                if best is None or J < best[0]: best = (J, round(fs, 2), round(fd, 2), dl, off)
    return best, s


def heldout(fs, fd, dl, off):
    ev = [SM.evaluate(df['P1_LCV01D'].values.astype(float), df['P1_LCV01Z'].values.astype(float), fs, fd, dl, off) for df in dfs[1:]]
    m = {k: np.mean([x[k] for x in ev]) for k in ev[0]}
    return 100 * (m['sim_rate'] / m['real_rate'] - 1), 100 * (m['sim_move'] / m['real_move'] - 1)


rng = np.random.default_rng(0); rows = []
for sd in [0.0, 0.02, 0.05, 0.10]:
    z = z1 + (rng.normal(0, sd, len(z1)) if sd > 0 else 0)
    (J, fs, fd, dl, off), s = fit_nm(d1, z); re, se = heldout(fs, fd, dl, off)
    rows.append(dict(condition=f'noise-matched, added noise sd {sd}%', sigma_est=s, fs=fs, fd=fd, delay=dl, rate_err=re, size_err=se))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R + 'robust_noise_matched.csv', index=False)
