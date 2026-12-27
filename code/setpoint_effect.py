"""Effect of the 21.03 and 22.04 set-point schedules alone on the twin's level error.

Inputs: none read directly.
    read by imported functions: data/raw_old/hai-21.03_train1.csv.gz, data/raw_old/hai-22.04_train1-2.csv,
    results/twin_params.json, results/pressure_params.json, results/stiction_params.json,
    results/outflow_params.json, results/pi_oe.json, data/raw/train*.parquet,
    results/three_loop_calibration_lag3.json, results/releases_comparison.csv
Outputs: results/setpoint_effect.json
Paper: Section 5.4.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prospective import inputs_old, ctrl_of, stiction_of, theta_with, offsets_of
from twin_three_loop import x03, noise3, sim3, inputs3
SEEDS = range(5)
out = {}
cN, lagN = ctrl_of('23.05'); sN = stiction_of('23.05')
for tag in ['21.03', '22.04']:
    I = inputs_old(tag); cR, lagR = ctrl_of(tag); c = cN.copy(); c[3:7] = cR[3:7]     # as in release_factorial6 'no change'
    th = theta_with(I, sN, offsets_of(I))
    v = [np.abs(sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, c, np.zeros(4), noise3(I), lagR, sd)[0][1800:] - I['SPL'][1800:]).mean() for sd in SEEDS]
    out[f'twin_2305_settings_on_{tag}_setpoints'] = float(np.mean(v))
I = inputs3(1); n = int(83.3333 * 3600); I = {k: (v[:n] if hasattr(v, '__len__') and len(v) >= n else v) for k, v in I.items()}
th = theta_with(I, sN, offsets_of(I))
v = [np.abs(sim3(I['SPL'], I['SPP'], I['SP3'], x03(I), th, cN, np.zeros(4), noise3(I), lagN, sd)[0][1800:] - I['SPL'][1800:]).mean() for sd in SEEDS]
out['twin_2305_settings_on_2305_setpoints'] = float(np.mean(v)); out['seed_sd_2305'] = float(np.std(v))
out['plant_2305'] = float(np.abs(I['L'][1800:] - I['SPL'][1800:]).mean())
for tag in ['21.03', '22.04']:
    out[f'setpoint_effect_{tag}_pct'] = 100 * (out[f'twin_2305_settings_on_{tag}_setpoints'] / out['twin_2305_settings_on_2305_setpoints'] - 1)
json.dump(out, open('../results/setpoint_effect.json', 'w'), indent=1); print(json.dumps(out, indent=1))
