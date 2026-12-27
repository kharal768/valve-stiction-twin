"""Writes the LaTeX rows of the slip-threshold and weight sensitivity table.

Inputs: results/sensitivity_threshold_weight.csv
Outputs: results/sens_table.tex
Paper: Supplementary Table S3.
"""
import pandas as pd
d = pd.read_csv('../results/sensitivity_threshold_weight.csv')
L = [r'\begin{tabular}{@{}lccccrr@{}}', r'\toprule',
     r'Valve & Threshold (\%) & Weight & $f_s$ & $f_d$ & Slip-rate error (\%) & Slip-size error (\%)\\', r'\midrule']
for i, v in enumerate(['LCV01', 'PCV01', 'FCV03']):
    if i: L.append(r'\addlinespace')
    for _, r in d[d.valve == v].iterrows():
        L.append(f"{v} & {r.threshold:.2f} & {r.weight:.0f} & {r.fs:.2f} & {r.fd:.2f} & {r.rate_err_pct:+.1f} & {r.size_err_pct:+.1f}\\\\")
    if v == 'LCV01':
        L.append(r"LCV01, per-sample counting$^a$ & 0.15 & 2 & 0.70 & 0.20 & -- & --\\")
L += [r'\bottomrule', r'\end{tabular}']
open('../results/sens_table.tex', 'w').write('\n'.join(L) + '\n')
