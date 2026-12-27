"""Checks of plant-side sources of the calibration factor in the logged data.

Inputs: results/pressure_params.json, results/twin_params.json
Outputs: results/kappa_fcv03_inflow.json
Paper: Section 5.2.
"""
import json, numpy as np
from common import load
R = '../results/'

for f in (1, 2, 3, 4):
    d = load(f)
    print(f, {c: (round(d[c].std(), 4), round(d[c].mean(), 3)) for c in ['P1_PCV02D', 'P1_PCV02Z', 'P1_PP01AR', 'P1_PP01BR', 'P1_PP02R', 'P1_FCV01Z', 'P1_FCV02Z']})
d = load(1)
dDL = np.abs(np.diff(d['P1_LCV01D'].values)); cap = np.percentile(dDL, 99.9)
print('LCV01D |step| p50/p90/p99/p99.9', np.percentile(dDL, [50, 90, 99, 99.9]).round(4), 'max', dDL.max().round(4),
      'share within 2% of p99.9', np.mean(np.abs(dDL - cap) < 0.02 * cap).round(5))
L = d['P1_LIT01'].values; net = d['P1_FT01Z'].values - d['P1_FT03Z'].values; net -= net.mean(); dL = np.diff(L); dL -= dL.mean()
k = 30; nets = np.convolve(net[:-1], np.ones(k) / k, 'valid'); dls = np.convolve(dL, np.ones(k) / k, 'valid')
cc = [np.corrcoef(nets[:len(nets) - l], dls[l:])[0, 1] for l in range(0, 61, 2)]
print('net inflow -> level change: peak lag', 2 * int(np.argmax(cc)), 's, corr', round(max(cc), 3))
Pp = json.load(open(R + 'pressure_params.json')); M = json.load(open(R + 'twin_params.json')); al, b0, b1, b2 = M['inflow']
for f in (1, 2):
    d = load(f); Z = d['P1_LCV01Z'].values; P = d['P1_PIT01'].values; F = d['P1_FT01Z'].values; ZP = d['P1_PCV01Z'].values
    r = F[1:] - (al * F[:-1] + b0 + b1 * Z[:-1] + b2 * Z[:-1] * np.sqrt(np.maximum(P[:-1], 1e-3)))
    rp = P[1:] - (Pp['a'] * P[:-1] + (1 - Pp['a']) * (Pp['g0'] + Pp['g1'] * ZP[:-1] + Pp['g2'] * Z[:-1]))
    sm = lambda x: np.convolve(x, np.ones(60) / 60, 'valid')
    for c in ['P1_FCV01Z', 'P1_FCV02Z', 'P1_FT02Z', 'P1_FCV03Z']:
        x = d[c].values[:-1]; print(f, c, 'corr with inflow residual %+.3f, pressure residual %+.3f' % (np.corrcoef(sm(r), sm(x))[0, 1], np.corrcoef(sm(rp), sm(x))[0, 1]))
    X = np.column_stack([np.ones(len(P) - 1), P[:-1], ZP[:-1], Z[:-1]]); X2 = np.column_stack([X, d['P1_FCV01Z'].values[:-1], d['P1_FCV02Z'].values[:-1]]); y = P[1:]
    c1 = np.linalg.lstsq(X, y, rcond=None)[0]; c2 = np.linalg.lstsq(X2, y, rcond=None)[0]
    print(f, 'pressure model with temperature valves: LCV01 coeff', c1[3].round(6), '->', c2[3].round(6), 'MSE ratio', (np.mean((y - X2 @ c2) ** 2) / np.mean((y - X @ c1) ** 2)).round(4))
d = load(1); Z = d['P1_LCV01Z'].values; P = d['P1_PIT01'].values; F = d['P1_FT01Z'].values; Z3 = d['P1_FCV03Z'].values
X0 = np.column_stack([F[:-1], np.ones(len(F) - 1), Z[:-1], Z[:-1] * np.sqrt(np.maximum(P[:-1], 1e-3))]); X1 = np.column_stack([X0, Z3[:-1]]); y = F[1:]
c0 = np.linalg.lstsq(X0, y, rcond=None)[0]; c1 = np.linalg.lstsq(X1, y, rcond=None)[0]; Pm = P.mean()
g = lambda c: (c[2] + c[3] * np.sqrt(Pm)) / (1 - c[0])
print('LCV01 -> inflow gain', round(g(c0), 2), '->', round(g(c1), 2), 'l/h per %; FCV03 -> inflow', round(c1[4] / (1 - c1[0]), 2))
d2 = load(2); Z_ = d2['P1_LCV01Z'].values; P_ = d2['P1_PIT01'].values; F_ = d2['P1_FT01Z'].values; Z3_ = d2['P1_FCV03Z'].values
for lab, c, u in [('without', c0, False), ('with FCV03', c1, True)]:
    f = np.empty(len(F_)); f[0] = F_[0]
    for k in range(1, len(F_)):
        f[k] = c[0] * f[k-1] + c[1] + c[2] * Z_[k-1] + c[3] * Z_[k-1] * np.sqrt(max(P_[k-1], 1e-3)) + (c[4] * Z3_[k-1] if u else 0)
    print('file-2 free-run inflow', lab, 'R2 %.3f' % (1 - np.var(F_ - f) / np.var(F_)))
json.dump(dict(without=c0.tolist(), with_fcv03=c1.tolist()), open(R + 'kappa_fcv03_inflow.json', 'w'), indent=1)
