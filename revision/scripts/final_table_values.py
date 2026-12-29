#!/usr/bin/env python3
"""Final exact corrected values for Table 3 (d3 order-3 medians, MASK2_SHUF order-2
median, corrected guessing entropies)."""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import numpy as np
import pandas as pd

D = os.path.join(DATA, '')
new = pd.read_csv(D + 'corrected_full20.csv')
old = pd.read_csv(os.path.join(REPO, 'data', 'full20.csv'))

# MASK_d3 order-3: exact-replay corrected (stream identical)
sub = new[(new.scenario == 'MASK_d3') & (new.attack_order == 3)]
print('MASK_d3 ord3 corrected rank medians:')
for n in (500, 2000, 8000, 20000):
    s2 = sub[sub.n_traces == n]
    print(f'  n={n:5d}: median={s2.key_rank.median():7.1f}  (paper rounds half up)  mean={s2.key_rank.mean():7.1f}  succ={s2.recovered.sum()}/20')

print('\nGE at 2e4 (corrected, exact):')
for sc, od in (('MASK_d2', 1), ('MASK_d2', 2), ('MASK_d3', 3)):
    s2 = new[(new.scenario == sc) & (new.attack_order == od) & (new.n_traces == 20000)]
    print(f'  {sc} ord{od}: GE={s2.key_rank.mean():.1f}')

# MASK2_SHUF order-2 at 2e4: hybrid - exact seeds from replay, seeds 1-2 from raw-1
mo = old[(old.scenario == 'MASK2_SHUF') & (old.attack_order == 2) & (old.n_traces == 20000)]
mn = new[(new.scenario == 'MASK2_SHUF') & (new.attack_order == 2) & (new.n_traces == 20000)]
hybrid = {}
for sd in range(20):
    rn = mn[mn.seed == sd]
    if len(rn) and sd not in (1, 2):
        hybrid[sd] = int(rn.iloc[0].key_rank)
    else:
        ro = mo[mo.seed == sd]
        hybrid[sd] = int(ro.iloc[0].key_rank) - 1   # artifact always above correct
vals = list(hybrid.values())
print(f'\nMASK2_SHUF ord2 2e4 corrected (hybrid) median={np.median(vals):.0f}  mean={np.mean(vals):.1f}')
print('  per-seed:', sorted(vals))
# and the pure-replay value
print(f'  pure-replay median={mn.key_rank.median():.1f} (paper value), raw median={mo.key_rank.median():.1f}')

# check artifact always above correct for mask2shuf ord2 (raw rho_best broken values)
print('\nraw MASK2_SHUF ord2 rho_best (artifact) vs rho_correct at 2e4:')
print(mo[['seed', 'rho_correct', 'rho_best']].to_string(index=False))
