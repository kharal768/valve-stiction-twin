"""Fixed designs under changed set-point schedules, noise levels and member seeds.

Inputs: results/pub_designs.json, results/daiguji_test.json, results/simc_test.json
Outputs: results/robust_identification.csv, results/robust_conditions.csv
Paper: Supplementary Table S11.
"""
import json, numpy as np, pandas as pd
from common import load_all, he_stiction
import stiction_identification as SM
import compensation_design as C3
from twin_three_loop import inputs3
from prospective import inputs_old

R = '../results/'
rng = np.random.default_rng(0)
dfs = load_all()
d1 = dfs[0]['P1_LCV01D'].values.astype(float); z1 = dfs[0]['P1_LCV01Z'].values.astype(float)


def fit(d, z, valid=None, step=1):
    d = d[::step]; z = z[::step]; v = np.ones(len(d), bool) if valid is None else valid[::step]
    H = v.sum() * step / 3600
    def F(x):
        c, m, dw = SM.move_stats(x, SM.MOVE); return np.array([c / H, m, dw * step])
    fr = F(z); off = np.median(z[v] - d[v]); best = None
    for dl in range(0, 9 // step + 1):
        xl = np.roll(d, dl) + off; rl = np.sqrt(np.mean((z[v][20:] - xl[v][20:]) ** 2))
        for fs in np.arange(0.1, 1.61, 0.05):
            for fd in np.arange(0, fs + 1e-9, 0.05):
                x = he_stiction(d, fs, fd, dl, 0.0, z[0] - off) + off
                r = np.sqrt(np.mean((z[v][20:] - x[v][20:]) ** 2))
                J = np.sum(np.abs(np.log((F(x) + 1e-6) / (fr + 1e-6)))) + 2 * r / rl
                if best is None or J < best[0]: best = (J, round(fs, 2), round(fd, 2), dl * step, off)
    return best


def heldout(fs, fd, dl, off):
    ev = [SM.evaluate(df['P1_LCV01D'].values.astype(float), df['P1_LCV01Z'].values.astype(float), fs, fd, dl, off) for df in dfs[1:]]
    m = {k: np.mean([e[k] for e in ev]) for k in ev[0]}
    return 100 * (m['sim_rate'] / m['real_rate'] - 1), 100 * (m['sim_move'] / m['real_move'] - 1)


import sys
PART = sys.argv[1] if len(sys.argv) > 1 else 'all'
rows = []
def add(cond, best):
    J, fs, fd, dl, off = best; re, se = heldout(fs, fd, dl, off)
    rows.append(dict(condition=cond, fs=fs, fd=fd, delay=dl, rate_err=re, size_err=se)); print(rows[-1], flush=True)


if PART in ('a', 'all'):
  add('clean (reference)', fit(d1, z1))
  for sd in [0.02, 0.05, 0.10]:
      add(f'position noise sd {sd}%', fit(d1, z1 + rng.normal(0, sd, len(z1))))
  for frac in [0.05, 0.10, 0.20]:
      n = len(d1); v = np.ones(n, bool); B = 600
      for s in rng.choice(n // B, int(frac * n / B), replace=False): v[s * B:(s + 1) * B] = False
      dd, zz = d1.copy(), z1.copy()
      for k in range(1, n):
          if not v[k]: dd[k] = dd[k - 1]; zz[k] = zz[k - 1]
      add(f'missing data {int(frac*100)}%', fit(dd, zz, v))
  for step in [2, 5]:
      add(f'sampling {step} s', fit(d1, z1, step=step))
  pd.DataFrame(rows).to_csv(R + 'robust_identification.csv', index=False)

# ---------------- (b) compensators under changed conditions ----------------
if PART in ('b', 'all'):
  D = json.load(open(R + 'pub_designs.json')); dg = json.load(open(R + 'daiguji_test.json')); sm = json.load(open(R + 'simc_test.json'))['simc_tuned']
  designs = {'Robust retune': ('retune', D['retune']), 'Two-move + retune': ('twomove_retune', D['twomove_retune']),
             'Ki-only retune': ('retune', D['retune_ki']), 'Ki-only, Ki>=0.57': ('retune', D['retune_ki57']),
             'Step-response retune': ('retune', [dg['kp_scale'], dg['ki_scale']]), 'DF retune': ('retune', D['df_retune']),
             'SIMC tau_c=8theta': ('retune', [sm['kp_scale'], sm['ki_scale']]), 'Knocker': ('knocker', D['knocker'])}
  I3, I4 = inputs3(3), inputs3(4)
  tew = C3.windows(I3, [0, 60000]) + C3.windows(I4, [0, 80000, 160000])
  tee = C3.ensemble(I3, 25, 2)
  noise0 = C3.noise3
  conds = {}
  for tag in ['21.03', '22.04']:
      Io = inputs_old(tag); conds[f'set-points of {tag}'] = (C3.windows(Io, [0, 25000, 50000]), tee, 1.0)
  conds['measurement noise x0.5'] = (tew, tee, 0.5)
  conds['measurement noise x2'] = (tew, tee, 2.0)
  conds['new member seed'] = (tew, C3.ensemble(I3, 25, 7), 1.0)
  out = []
  for cn, (w, e, ns) in conds.items():
      C3.noise3 = lambda I, s=ns: noise0(I) * s
      b = C3.evaluate(w, e, 'none', []).reset_index(drop=True)
      for nm, (st, p) in designs.items():
          d = C3.evaluate(w, e, st, p).reset_index(drop=True)
          out.append(dict(condition=cn, design=nm, d_iae=100 * (d.iae.mean() / b.iae.mean() - 1), d_rev=100 * (d.revL.mean() / b.revL.mean() - 1),
                          n_both=int(((d.iae < b.iae) & (d.revL < b.revL)).sum()), n=len(d), base_iae=b.iae.mean(), base_rev=b.revL.mean()))
          print(out[-1], flush=True)
  C3.noise3 = noise0
  pd.DataFrame(out).to_csv(R + 'robust_conditions.csv', index=False)
