"""Ablations of the designs and of the design procedure.

Inputs: results/pub_designs.json
Outputs: results/ablation_comp_a.csv, results/ablation_comp_b1.csv, results/ablation_comp_b2.csv
Paper: Supplementary Table S18.
"""
import json, sys, numpy as np, pandas as pd
import compensation_design as C3
from twin_three_loop import inputs3, theta3

R = '../results/'
D = json.load(open(R + 'pub_designs.json'))
I2 = inputs3(2); trw = C3.windows(I2, [0, 100000, 200000]); tre = C3.ensemble(I2, 12, 1)
I3, I4 = inputs3(3), inputs3(4); tew = C3.windows(I3, [0, 60000]) + C3.windows(I4, [0, 80000, 160000]); tee = C3.ensemble(I3, 25, 2)
n0 = C3.evaluate(tew, tee, 'none', []).reset_index(drop=True)


def score(st, p, label, part):
    d = C3.evaluate(tew, tee, st, p).reset_index(drop=True)
    win = d.assign(b_i=n0.iae, b_r=n0.revL).groupby('win')[['iae', 'revL', 'b_i', 'b_r']].mean()
    r = dict(part=part, variant=label, strategy=st, params=[round(float(x), 3) for x in p],
             d_iae=float(100 * (d.iae.mean() / n0.iae.mean() - 1)), d_rev=float(100 * (d.revL.mean() / n0.revL.mean() - 1)),
             n_both=int(((d.iae < n0.iae) & (d.revL < n0.revL)).sum()),
             windows_both=int(((win.iae < win.b_i) & (win.revL < win.b_r)).sum()))
    print(r, flush=True); return r


def optimize(wins, ens, space, risk='cvar', w_rev=0.5, seed=0, n_rand=100, n_ref=40):
    agg = C3.cvar if risk == 'cvar' else np.mean
    b = C3.evaluate(wins, ens, 'none', []); ref_i, ref_r = agg(b.iae), agg(b.revL)
    obj = lambda d: agg(d.iae) / ref_i + w_rev * agg(d.revL) / ref_r
    rng = np.random.default_rng(seed); best = None
    for i in range(n_rand):
        p = [rng.uniform(a, b_) for a, b_ in space]; J = obj(C3.evaluate(wins, ens, 'retune', p))
        if best is None or J < best[0]: best = (J, p)
    for it in range(n_ref):
        p = list(best[1]); j = rng.integers(len(p)); a, b_ = space[j]
        p[j] = float(np.clip(p[j] + rng.normal(0, 0.15 * (b_ - a) if b_ > a else 0), a, b_))
        J = obj(C3.evaluate(wins, ens, 'retune', p))
        if J < best[0]: best = (J, p)
    return best[1]


part = sys.argv[1] if len(sys.argv) > 1 else 'all'
rows = []
if part in ('a', 'all'):
    kp, ki = D['retune']
    rows += [score('retune', [kp, ki], 'Robust retune, full', 'a'), score('retune', [kp, 1.0], 'Robust retune, K_p part only', 'a'),
             score('retune', [1.0, ki], 'Robust retune, K_i part only', 'a')]
    t = D['twomove_retune']
    rows += [score('twomove_retune', t, 'Two-move + retune, full', 'a'), score('twomove', t[:3], 'Two-move + retune, two-move part only', 'a'),
             score('retune', t[3:], 'Two-move + retune, gain part only', 'a')]
    pd.DataFrame(rows).to_csv(R + 'ablation_comp_a.csv', index=False)
if part in ('b1', 'all'):
    rows = []
    rows.append(score('retune', optimize(trw, tre, [(0.3, 4.0), (1.0, 1.0)]), 'K_p-only retune (K_i fixed)', 'b'))
    rows.append(score('retune', optimize(trw, tre, [(0.3, 4.0), (0.05, 1.5)], risk='mean'), 'Risk-neutral objective (mean)', 'b'))
    pd.DataFrame(rows).to_csv(R + 'ablation_comp_b1.csv', index=False)
if part in ('b2', 'all'):
    rows = []
    rows.append(score('retune', optimize(trw, tre, [(0.3, 4.0), (0.05, 1.5)], w_rev=0.0), 'IAE-only objective (reversal weight 0)', 'b'))
    nom = [(theta3(I2, C3.K, C3.A), 1000 + j) for j in range(12)]
    rows.append(score('retune', optimize(trw, nom, [(0.3, 4.0), (0.05, 1.5)]), 'Nominal design (no parameter ensemble)', 'b'))
    pd.DataFrame(rows).to_csv(R + 'ablation_comp_b2.csv', index=False)
