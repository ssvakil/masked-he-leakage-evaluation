#!/usr/bin/env python3
"""Verify every disputed/reported number in JCS-26-0644 against the released data files."""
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

D = os.path.join(REPO, 'data', '')
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 200)


def ci95(v):
    v = np.asarray(v, float)
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    return m, h, v.min(), v.max()


print('=' * 100)
print('1. seeds20.csv  (standalone 20-seed TVLA campaign, n=20000, seeds 7000+)')
print('=' * 100)
s20 = pd.read_csv(D + 'seeds20.csv')
for name in ('NONE', 'MASK_d2'):
    for col in ('t1', 'td'):
        v = s20.loc[s20.scenario == name, col].dropna().values
        if len(v) > 1:
            m, h, lo, hi = ci95(v)
            print(f'  {name:8s} {col:3s}: n={len(v):2d}  mean={m:8.2f}  95%CI=+-{h:6.2f}  '
                  f'range=[{lo:.2f}, {hi:.2f}]')

print()
print('=' * 100)
print('2. full20_summary.csv  (full 20-seed campaign: CPA + TVLA)')
print('=' * 100)
f20s = pd.read_csv(D + 'full20_summary.csv')
print(f20s.to_string(index=False))

print()
print('=' * 100)
print('3. full_summary.csv  (original 5-seed campaign)')
print('=' * 100)
fs = pd.read_csv(D + 'full_summary.csv')
print(fs.to_string(index=False))

print()
print('=' * 100)
print('4. campaign_tvla.csv  (order-matched TVLA sweep, source of Table 4 / Fig 2)')
print('=' * 100)
ct = pd.read_csv(D + 'campaign_tvla.csv')
print('  columns:', list(ct.columns))
g = ct.groupby(['d', 'sigma', 'n'])['max_t'].agg(['mean', 'std', 'min', 'max', 'count'])
print(g.to_string())

print()
print('=' * 100)
print('5. campaign_ttd.csv  (released traces-to-detection fits, source of Fig 4)')
print('=' * 100)
ctd = pd.read_csv(D + 'campaign_ttd.csv')
print(ctd.to_string(index=False))

print()
print('=' * 100)
print('6. campaign_sigma.csv  (noise sweep, source of Fig 3)')
print('=' * 100)
cs = pd.read_csv(D + 'campaign_sigma.csv')
print(cs.to_string(index=False))

print()
print('=' * 100)
print('7. full20.csv / full.csv structure (per-seed CPA rows)')
print('=' * 100)
for f in ('full20.csv', 'full.csv', 'b5.csv'):
    df = pd.read_csv(D + f)
    print(f'\n  --- {f}: rows={len(df)}, columns={list(df.columns)}')
    if 'seed' in df.columns:
        print(f'      seeds: {sorted(df.seed.unique())[:25]}')
    if 'scenario' in df.columns:
        print(f'      scenarios: {sorted(df.scenario.unique())}')
        if 'n_traces' in df.columns:
            print(f'      budgets: {sorted(df.n_traces.unique())}')

print()
print('=' * 100)
print('8. Key cross-checks against the manuscript')
print('=' * 100)
# Table 3, 20-seed rows
for sc, order in (('NONE', 1), ('MASK_d2', 1), ('MASK_d2', 2), ('MASK_d3', 3), ('MASK2_SHUF', 1), ('MASK2_SHUF', 2)):
    row = f20s[(f20s.scenario == sc) & (f20s.order == order) & (f20s.n == 20000)]
    if len(row):
        r = row.iloc[0]
        print(f'  full20 {sc:12s} order={order} n=20000: rho={r.rho:.4f} rank_med={r.rank_med} '
              f'succ={r.succ} t1={r.t1:.2f}+-{r.t1_ci:.2f} td={r.td:.2f}+-{r.td_ci:.2f}')

# guessing entropy claims (Sec 3.4): mean rank over 20 seeds
f20 = pd.read_csv(D + 'full20.csv')
for sc, order in (('NONE', 1), ('MASK_d2', 1), ('MASK_d2', 2), ('MASK_d3', 3)):
    sub = f20[(f20.scenario == sc) & (f20.attack_order == order) & (f20.n_traces == 20000)]
    if len(sub):
        print(f'  full20 {sc:12s} order={order} n=20000: seeds={len(sub)} '
              f'mean rank={sub.key_rank.mean():.1f}  median={sub.key_rank.median():.0f} '
              f'success={sub.recovered.mean():.2f}  rho_correct mean={sub.rho_correct.mean():.4f}')
        if sc == 'MASK_d2' and order == 2:
            print(f'      per-seed ranks: {sorted(sub.key_rank.tolist())}')
            print(f'      per-seed rho_correct: {[round(x,3) for x in sub.rho_correct.tolist()]}')
            if 'rho_best' in sub.columns:
                print(f'      per-seed rho_best:    {[round(x,3) for x in sub.rho_best.tolist()]}')

# Text-figure candidates: 167.8 and 29.4
print('\n  Where do 167.8 and 29.4 come from?')
r = fs[(fs.scenario == 'NONE') & (fs.n_traces == 20000) & (fs.attack_order == 1)]
if len(r):
    print(f'    full_summary (5 seeds) NONE n=20000 tvla1_mean = {r.iloc[0].tvla1_mean:.1f}')
r = fs[(fs.scenario == 'MASK_d2') & (fs.n_traces == 20000) & (fs.attack_order == 2)]
if len(r):
    print(f'    full_summary (5 seeds) MASK_d2 order2 n=20000 tvlad_mean = {r.iloc[0].tvlad_mean:.1f}')
# also check 5-seed rows in full.csv directly
f5 = pd.read_csv(D + 'full.csv')
for sc, order, col in (('NONE', 1, 'tvla_1st'), ('MASK_d2', 2, 'tvla_dth')):
    sub = f5[(f5.scenario == sc) & (f5.attack_order == order) & (f5.n_traces == 20000)]
    if len(sub):
        print(f'    full.csv {sc} order{order} n=20000: {col} mean={sub[col].mean():.1f} '
              f'values={[round(x,1) for x in sub[col].tolist()]}')

# The 0.74 +- 0.05 calibration factor claim (Sec 4.5)
print('\n  Noise-floor calibration (failed attacks, Table 3 rho vs sqrt(2 ln|H|)/sqrt(n)):')
Q = 3329
floor = np.sqrt(2 * np.log(Q)) / np.sqrt(20000)
for sc, order in (('MASK_d2', 1), ('MASK_d3', 3), ('SHUFFLE', 1), ('MASK2_SHUF', 1)):
    row = f20s[(f20s.scenario == sc) & (f20s.order == order) & (f20s.n == 20000)]
    if len(row):
        print(f'    {sc:12s} order={order}: rho={row.iloc[0].rho:.4f}  ratio_to_|H|-floor={row.iloc[0].rho/floor:.2f}')
print(f'    sqrt(2 ln|H|)/sqrt(n) at n=20000: {floor:.4f};  sqrt(2 ln 128)/sqrt(n): {np.sqrt(2*np.log(128))/np.sqrt(20000):.4f}')
