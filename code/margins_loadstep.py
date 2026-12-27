"""Stability margins and 1% load-step response of the linearised level loop for each retune.

Inputs: results/three_loop_calibration_lag3.json, results/pub_designs.json, results/simc_test.json,
    results/daiguji_test.json
Outputs: results/margins_loadstep.csv
Paper: Section 5.3; Supplementary Table S6.
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from twin_three_loop import params3, inputs3, ctrl3
R = '../results'
M, Pp, S, O, C = params3(); al, b0, b1, b2 = M['inflow']; c0, c1, c2 = M['level'][:3]
I = inputs3(2); Pm = I['P'].mean(); g = (b1 + b2 * np.sqrt(Pm)) / (1 - al)
C3 = json.load(open(f'{R}/three_loop_calibration_lag3.json')); base = ctrl3(3); LAG = 3
D = json.load(open(f'{R}/pub_designs.json')); simc = json.load(open(f'{R}/simc_test.json')); dg = json.load(open(f'{R}/daiguji_test.json'))
gains = {'installed': (1.0, 1.0), 'robust retune': tuple(D['retune'][:2]), 'Ki-only': (1.0, D['retune_ki'][1]), 'Ki-only restricted': (1.0, D['retune_ki57'][1]),
         'two-move + retune (gains)': (D['twomove_retune'][3], D['twomove_retune'][4]), 'DF retune': tuple(D['df_retune'][:2]),
         'step-response': (dg['kp_scale'], dg['ki_scale'])}
if 'simc_tuned' in simc: gains['SIMC tuned'] = (simc['simc_tuned']['kp_scale'], simc['simc_tuned']['ki_scale'])


def loop_fr(kp, ki, kappa, a, w):
    z = np.exp(1j * w)
    Cz = kp + ki / (1 - 1 / z)                                   # PI (per-sample integral gain)
    P = c1 * kappa * g * (1 - a) / (z - a) / (z - 1) * z ** (-LAG)  # valve -> inflow lag -> integrating level, controller lag
    return -Cz * P * (-1)                                         # error = SP - L, OP raises inflow: negative feedback


def margins(kp, ki, kappa, a):
    w = np.logspace(-5, np.log10(np.pi), 20000); Lw = loop_fr(kp, ki, kappa, a, w)
    mag = np.abs(Lw); ph = np.degrees(np.unwrap(np.angle(Lw)))
    i_c = np.where(np.diff(np.sign(mag - 1)))[0]                       # gain crossover (highest one)
    pm = float(((ph[i_c[-1]] + 180) + 180) % 360 - 180) if len(i_c) else np.nan
    i_p = [i for i in np.where(np.diff(np.sign(((ph + 180) + 180) % 360 - 180)))[0] if len(i_c) and i > i_c[-1] and mag[i] < 1]
    gm = float(-20 * np.log10(mag[i_p[0]])) if i_p else np.inf          # phase crossover above the gain crossover
    Ms = float(np.max(1 / np.abs(1 + Lw)))
    return gm, pm, Ms


def load_step(kp, ki, kappa, a, n=20000):
    L = np.zeros(n); F = np.zeros(n); x = np.zeros(n); u = np.zeros(n); e = np.zeros(n); dist = c1 * kappa * g * 1.0   # 1 % demand-equivalent load
    for k in range(1, n):
        e[k - 1] = -L[k - 1]
        u[k] = u[k - 1] + kp * (e[k - 1] - (e[k - 2] if k >= 2 else 0)) + ki * e[k - 1]
        x[k] = u[k - LAG] if k >= LAG else 0.0
        F[k] = a * F[k - 1] + kappa * g * (1 - a) * x[k - 1]
        L[k] = L[k - 1] + c1 * F[k - 1] - (dist if k >= 100 else 0.0)
    err = np.abs(L[100:]); out = np.where(err > 2.0)[0]
    return float(err.mean()), float(out[-1] + 1) if len(out) else 0.0, float(err.max())


rows = []
for nm, (sk, si) in gains.items():
    kp, ki = base[0] * sk, base[1] * si
    for lab, kap, a in [('calibrated', C3['kappa'], C3['alpha']), ('kappa=1', 1.0, al)]:
        gm, pm, Ms = margins(kp, ki, kap, a); iae, ts, peak = load_step(kp, ki, kap, a)
        rows.append(dict(design=nm, flow_law=lab, kp=kp, ki=ki, gain_margin_dB=gm, phase_margin_deg=pm, Ms=Ms, load_iae_mm=iae, settle_2mm_s=ts, load_peak_mm=peak))
T = pd.DataFrame(rows); T.to_csv(f'{R}/margins_loadstep.csv', index=False); print(T.round(3).to_string())
