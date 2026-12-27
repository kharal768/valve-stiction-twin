"""Check of the step-response retuning on self-regulating benchmark loops.

Inputs: none read directly.
Outputs: results/stepresp_selfreg_check.json
Paper: Supplementary Section S4.3.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from numba import njit
from twin_two_loop import stick
from twomove_selfreg_check import CASES, TS, rev


@njit(cache=True)
def loop(n, Ad, Bd, Cd, dly, kp, ki, fs, fd, noise, seed, SP):
    np.random.seed(seed); xs = np.zeros(Ad.shape[0]); y = np.zeros(n); x = np.zeros(n); D = np.zeros(n); E = np.zeros(n); xv = 0.0
    for k in range(1, n):
        E[k - 1] = SP[k - 1] - (y[k - 1] + noise * np.random.randn())
        D[k] = D[k - 1] + kp * (E[k - 1] - (E[k - 2] if k >= 2 else 0.0)) + ki * E[k - 1]
        xv = stick(D[k], xv, fs, fd); x[k] = xv
        j = k - dly if k - dly >= 0 else 0
        xs = Ad @ xs + Bd[:, 0] * x[j]; y[k] = (Cd @ xs)[0]
    return y, x


out = {}
for lab, ((Ad, Bd, Cd), dly, kc, kint, fs, fd, sp) in list(CASES.items())[:2]:
    ns = int(8000 / TS); SP = np.full(ns, sp); k1 = ns // 2; SP[k1:] = 1.1 * sp
    def J(a, b):
        y, x = loop(ns, Ad, Bd, Cd, dly, kc * a, kint * TS * b, fs, fd, 0.0, 0, SP)
        e = SP[k1:] - y[k1:]; r = np.argmax(e <= 0) if (e <= 0).any() else len(e)
        return np.abs(e).mean() / sp + (max(0.0, -e[r:].min()) / sp if r < len(e) else 0.0)
    G = [(a, b, J(a, b)) for a in np.geomspace(0.3, 4.0, 20) for b in np.geomspace(0.05, 1.5, 20)]
    a, b, j = min(G, key=lambda t: t[2])
    n = int(20000 / TS); SPc = np.full(n, sp); res = {}
    for name, (sa, sb) in [('installed', (1.0, 1.0)), ('retuned', (a, b))]:
        iae, rv = [], []
        for sd in range(10):
            y, x = loop(n, Ad, Bd, Cd, dly, kc * sa, kint * TS * sb, fs, fd, 0.01, sd, SPc)
            k0 = n // 2; iae.append(np.abs(sp - y[k0:]).mean()); rv.append(rev(x[k0:], 0.1 * fs) / ((n - k0) * TS / 3600))
        res[name] = dict(iae=float(np.mean(iae)), rev_per_h=float(np.mean(rv)))
    out[lab] = dict(kp_scale=float(a), ki_scale=float(b), step_J=float(j), step_J_installed=float(J(1.0, 1.0)), **res,
                    d_iae_pct=100 * (res['retuned']['iae'] / res['installed']['iae'] - 1),
                    d_rev_pct=100 * (res['retuned']['rev_per_h'] / max(res['installed']['rev_per_h'], 1e-9) - 1))
    print(lab, json.dumps(out[lab]), flush=True)
json.dump(out, open('../results/stepresp_selfreg_check.json', 'w'), indent=1)
