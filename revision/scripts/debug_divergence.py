#!/usr/bin/env python3
"""Locate where the corrected campaign's TVLA diverges from the released full20.csv."""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import pandas as pd

D = os.path.join(DATA, '')
new = pd.read_csv(D + 'corrected_full20.csv')
old = pd.read_csv(os.path.join(REPO, 'data', 'full20.csv'))

m = new.merge(old, on=['seed', 'scenario', 'attack_order', 'n_traces'], suffixes=('_new', '_old'))
m['dt1'] = (m.tvla_1st_new - m.tvla_1st_old).abs()
m['dtd'] = (m.tvla_dth_new - m.tvla_dth_old).abs()
m['drho'] = (m.rho_correct_new - m.rho_correct_old).abs()

print('Per (scenario) max diffs:')
print(m.groupby('scenario')[['dt1', 'dtd', 'drho']].max())

print('\nRows with dt1 > 0.01 or dtd > 0.01 (first 30):')
bad = m[(m.dt1 > 0.01) | (m.dtd > 0.01)]
print(bad[['seed', 'scenario', 'attack_order', 'n_traces', 'tvla_1st_new', 'tvla_1st_old',
           'tvla_dth_new', 'tvla_dth_old']].head(30).to_string(index=False))
print(f'\ntotal divergent rows: {len(bad)} of {len(m)}')
print('\nDivergence onset: first divergent (seed, scenario, n):')
if len(bad):
    b = bad.sort_values(['seed', 'n_traces'])
    print(b.iloc[0][['seed', 'scenario', 'attack_order', 'n_traces']])
# exact-match check for MASK_d2 up to 2e4 (the exact replay region)
for sc in ('NONE', 'MASK_d2'):
    sub = m[(m.scenario == sc)]
    print(f'\n{sc}: max dt1={sub.dt1.max():.3f}, max dtd={sub.dtd.max():.3f}, max drho={sub.drho.max():.4f}')
    for n in (500, 2000, 8000, 20000):
        s2 = sub[sub.n_traces == n]
        print(f'  n={n:5d}: max dt1={s2.dt1.max():.3f} max dtd={s2.dtd.max():.3f} max drho={s2.drho.max():.4f}')
