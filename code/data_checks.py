"""Checks of the demand-position gap with and without the positioner offset and related data properties.

Inputs: none read directly.
    read by imported functions: data/raw/train*.parquet
Outputs: results/data_checks.json
Paper: Section 5.1.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numba import njit
from common import load_all, he_stiction
from stiction_identification import feats, move_stats_per_sample, MOVE
dfs = load_all(); out = {}


@njit(cache=True)
def move_stats_merged(z, mv):
    n = z.shape[0]; cnt = 0; last = -1; sizes = np.empty(n); dw = np.empty(n); nd = 0; k = 1
    while k < n:
        dz = z[k] - z[k - 1]
        if abs(dz) > mv:
            s = np.sign(dz); start = k; tot = dz; k += 1
            while k < n and abs(z[k] - z[k - 1]) > mv and np.sign(z[k] - z[k - 1]) == s:
                tot += z[k] - z[k - 1]; k += 1
            sizes[cnt] = abs(tot); cnt += 1
            if last >= 0: dw[nd] = start - last; nd += 1
            last = start
        else:
            k += 1
    return cnt, (np.median(sizes[:cnt]) if cnt > 0 else 0.0), (np.median(dw[:nd]) if nd > 0 else 0.0)


def feats_m(z, H):
    c, m, d = move_stats_merged(z, MOVE); return np.array([c / H, m, d])


def feats_ps(z, H):
    """Slip statistics with every 1-s change above MOVE counted as a slip (per-sample rule)."""
    c, m, d = move_stats_per_sample(z, MOVE); return np.array([c / H, m, d])


for v in ['LCV01', 'PCV01', 'FCV03']:
    d = np.concatenate([df[f'P1_{v}D'].values for df in dfs]).astype(float); z = np.concatenate([df[f'P1_{v}Z'].values for df in dfs]).astype(float)
    off = float(np.median(z - d)); idx = np.where(np.abs(np.diff(z)) > MOVE)[0] + 1; size = np.abs(z[idx] - z[idx - 1])
    r_raw = float(np.corrcoef(np.abs(d[idx - 1] - z[idx - 1]), size)[0, 1]); r_off = float(np.corrcoef(np.abs(d[idx - 1] + off - z[idx - 1]), size)[0, 1])
    H = len(z) / 3600; fs_, fm = feats_ps(z, H), feats_m(z, H)
    # share of per-sample slips that belong to a multi-sample movement
    multi = np.mean([(i - 1 in set_) or (i + 1 in set_) for set_ in [set(idx.tolist())] for i in idx.tolist()])
    out[v] = dict(offset=off, corr_gap_size_raw=r_raw, corr_gap_size_offset_removed=r_off, per_sample=fs_.tolist(), merged=fm.tolist(), share_slips_in_multisample_moves=float(multi))
# He-model fit on file 1 under both rules (LCV01)
d1 = dfs[0]['P1_LCV01D'].values.astype(float); z1 = dfs[0]['P1_LCV01Z'].values.astype(float); H = len(d1) / 3600; off = np.median(z1 - d1)
for rule, F in [('per_sample', feats_ps), ('merged', feats_m)]:
    fr = F(z1, H); best = None
    for dl in range(0, 9):
        xl = np.roll(d1, dl) + off; rl = np.sqrt(np.mean((z1[20:] - xl[20:]) ** 2))
        for fs in np.arange(0.1, 1.61, 0.05):
            for fd in np.arange(0, fs + 1e-9, 0.05):
                x = he_stiction(d1, fs, fd, dl, 0.0, z1[0] - off) + off; fsim = F(x, H); r = np.sqrt(np.mean((z1[20:] - x[20:]) ** 2))
                J = np.sum(np.abs(np.log((fsim + 1e-6) / (fr + 1e-6)))) + 2 * r / rl
                if best is None or J < best[0]: best = (float(J), float(fs), float(fd), dl, fsim.tolist(), fr.tolist())
    out[f'LCV01_fit_{rule}'] = dict(J=best[0], fs=best[1], fd=best[2], lag=best[3], sim=best[4], real=best[5])
json.dump(out, open('../results/data_checks.json', 'w'), indent=1); print(json.dumps(out, indent=1))
