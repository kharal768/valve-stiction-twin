"""Shared data loading, He stick-slip model, slip and reversal counting and window helpers.

Inputs: data/raw/train*.parquet, results/stiction_params.json, results/stiction_bootstrap.csv
Outputs: none (imported by other scripts).
Paper: used by all scripts.
"""
import numpy as np, pandas as pd
from paths import DATA, RESULTS
from numba import njit
DATA = DATA+'/raw'
def load(i):
    return pd.read_parquet(f'{DATA}/train{i}.parquet')
def load_all():
    return [load(i) for i in range(1,5)]

@njit(cache=True)
def he_stiction(u, fs, fd, d, alpha, x0):
    """He et al. (2007) two-parameter stiction model with input dead time d (samples)
    and first-order actuator lag alpha (x_f[k]=alpha*x_f[k-1]+(1-alpha)*x[k]).
    fs: static friction band, fd: dynamic friction band (fd<=fs). Units of u (%)."""
    n = u.shape[0]
    x = np.empty(n); xf = np.empty(n)
    xp = x0; xfp = x0
    for k in range(n):
        uk = u[k-d] if k >= d else u[0]
        ur = uk - xp
        if abs(ur) > fs:
            xn = uk - np.sign(ur)*fd
        else:
            xn = xp
        x[k] = xn; xp = xn
        xfp = alpha*xfp + (1.0-alpha)*xn
        xf[k] = xfp
    return xf

@njit(cache=True)
def count_reversals(z, tol):
    """number of direction reversals of a signal, ignoring moves smaller than tol"""
    n = z.shape[0]; last = z[0]; dirn = 0; rev = 0
    for k in range(1, n):
        dz = z[k]-last
        if abs(dz) >= tol:
            s = 1 if dz > 0 else -1
            if dirn != 0 and s != dirn:
                rev += 1
            dirn = s; last = z[k]
    return rev


@njit(cache=True)
def movements(z, mv):
    """Whole valve movements: consecutive 1-s position changes larger than mv in the same direction are merged into
    one movement. Returns start indices (first sample after the movement began) and signed sizes."""
    n = z.shape[0]; st = np.empty(n, np.int64); sz = np.empty(n); cnt = 0; k = 1
    while k < n:
        dz = z[k] - z[k - 1]
        if abs(dz) > mv:
            s = np.sign(dz); start = k; tot = dz; k += 1
            while k < n and abs(z[k] - z[k - 1]) > mv and np.sign(z[k] - z[k - 1]) == s:
                tot += z[k] - z[k - 1]; k += 1
            st[cnt] = start; sz[cnt] = tot; cnt += 1
        else:
            k += 1
    return st[:cnt], sz[:cnt]


def slips_per_hour(z, mv=0.15):
    """Whole movements per hour (the slip rate used throughout)."""
    return len(movements(np.ascontiguousarray(z, dtype=np.float64), mv)[0]) / (len(z) / 3600)


def gap_and_size(d, z, mv=0.15):
    """Demand-position gap just before each whole movement, with the positioner offset (median of z - d) removed,
    and the movement's size (after removing the positioner offset)."""
    d = np.asarray(d, float); z = np.asarray(z, float); off = float(np.median(z - d))
    st, sz = movements(np.ascontiguousarray(z), mv)
    gap = np.abs(d[st - 1] + off - z[st - 1])
    return gap, np.abs(sz), np.sign(sz), np.sign(d[st - 1] + off - z[st - 1]), off


def bands(R=RESULTS):
    """Identified He bands per valve (stiction_params.json) with their 6-h window 5-95% ranges (stiction_bootstrap.csv)."""
    import json, os
    S = json.load(open(f'{R}/stiction_params.json')); out = {}
    B = pd.read_csv(f'{R}/stiction_bootstrap.csv').set_index('valve') if os.path.exists(f'{R}/stiction_bootstrap.csv') else None
    for v in ['LCV01', 'PCV01', 'FCV03']:
        fs, fd = float(S[v]['fs']), float(S[v]['fd'])
        if B is not None and v in B.index:
            p5, p95, q5, q95 = B.loc[v, 'fs_window_p5'], B.loc[v, 'fs_window_p95'], B.loc[v, 'fd_window_p5'], B.loc[v, 'fd_window_p95']
        else:
            p5, p95, q5, q95 = fs, fs, fd, fd
        out[v] = dict(fs=fs, fd=fd, fs_lo=max(0.05, float(p5) - 0.10), fs_hi=float(p95) + 0.10, fd_lo=max(0.0, float(q5) - 0.05), fd_hi=float(q95) + 0.05)
    return out


def lcv01_scenarios():
    """Valve-health scenarios for LCV01: as identified, repaired, degraded (band +0.5, Coulomb +0.2 points)."""
    b = bands()['LCV01']
    return {'as identified': (b['fs'], b['fd']), 'repaired': (0.0, 0.0), 'degraded': (b['fs'] + 0.5, b['fd'] + 0.2)}
