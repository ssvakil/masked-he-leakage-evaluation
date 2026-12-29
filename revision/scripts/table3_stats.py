#!/usr/bin/env python3
"""20-seed rho_correct / rank / success stats from full20.csv for the revised Table 3."""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats

H = os.path.join(REPO, 'data', '')
f20 = pd.read_csv(H + 'full20.csv')


def ci95(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    return m, stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))


print('scenario      order n      rho_correct      rank_med  succ   t1 (95%CI)      td (95%CI)')
for sc in ('NONE', 'MASK_d2', 'MASK_d3', 'SHUFFLE', 'MASK2_SHUF'):
    for order in (1, 2, 3):
        for n in (500, 2000, 8000, 20000):
            sub = f20[(f20.scenario == sc) & (f20.attack_order == order) & (f20.n_traces == n)]
            if not len(sub):
                continue
            m, c = ci95(sub.rho_correct)
            t1m, t1c = ci95(sub.tvla_1st)
            td = sub.tvla_dth.dropna()
            tds = f'{td.mean():6.2f}+-{ci95(td)[1]:4.2f}' if len(td) > 2 else '   -    '
            print(f'{sc:12s} {order}  {n:5d}  {m:.3f}+-{ci95(sub.rho_correct)[1]:.3f}  '
                  f'{sub.key_rank.median():6.0f}  {sub.recovered.sum():3.0f}/20  '
                  f'{t1m:6.2f}+-{t1c:4.2f}  {tds}')

print('\nNONE t1 per-seed at 2e4 (provenance of 167.8 vs 201.1):')
sub = f20[(f20.scenario == 'NONE') & (f20.n_traces == 20000)]
print('  20-seed:', [round(x, 1) for x in sub.tvla_1st.tolist()])
f5 = pd.read_csv(H + 'full.csv')
sub5 = f5[(f5.scenario == 'NONE') & (f5.n_traces == 20000)]
print('  5-seed :', [round(x, 1) for x in sub5.tvla_1st.tolist()])
sub5 = f5[(f5.scenario == 'MASK_d2') & (f5.attack_order == 2) & (f5.n_traces == 20000)]
print('MASK_d2 order2 td 5-seed :', [round(x, 1) for x in sub5.tvla_dth.tolist()])
sub = f20[(f20.scenario == 'MASK_d2') & (f20.attack_order == 2) & (f20.n_traces == 20000)]
print('MASK_d2 order2 td 20-seed:', [round(x, 1) for x in sub.tvla_dth.tolist()])

print('\ntrue secrets nonzero check:', f20[f20.scenario == "MASK_d2"].groupby("seed")["rho_correct"].size().shape)
# recover true shat[0] per seed is not stored; check none of the 'recovered' flags
print('MASK_d2 order2 recovered (raw, buggy):',
      f20[(f20.scenario == 'MASK_d2') & (f20.attack_order == 2) &
          (f20.n_traces == 20000)].recovered.sum())
