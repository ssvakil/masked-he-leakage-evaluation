#!/usr/bin/env python3
"""Follow-up checks: d=1 TVLA zeros, rho_best provenance, batch files, figure data."""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(REPO, 'code'))
import sca_bfv as S

D = os.path.join(REPO, 'data', '')

print('=== A. full.csv rho_best means (5 seeds) - is Table 3 0.034 a 5-seed global peak? ===')
f5 = pd.read_csv(D + 'full.csv')
for sc, order in (('MASK_d2', 1), ('MASK_d2', 2), ('MASK_d3', 3)):
    sub = f5[(f5.scenario == sc) & (f5.attack_order == order) & (f5.n_traces == 20000)]
    print(f'  {sc} order{order} 20000: rho_correct mean={sub.rho_correct.mean():.4f}  '
          f'rho_best mean={sub.rho_best.mean():.4f}  max rho_best={sub.rho_best.max():.4f}')
    sub = f5[(f5.scenario == sc) & (f5.attack_order == order) & (f5.n_traces == 500)]
    print(f'  {sc} order{order}   500: rho_correct mean={sub.rho_correct.mean():.4f}  '
          f'rho_best mean={sub.rho_best.mean():.4f}')
sub = f5[(f5.scenario == 'NONE') & (f5.attack_order == 1) & (f5.n_traces == 20000)]
print(f'  NONE order1 20000: rho_correct mean={sub.rho_correct.mean():.4f}  rho_best mean={sub.rho_best.mean():.4f}')

print('\n=== B. b10/b15 seed ranges ===')
for f in ('b10.csv', 'b15.csv'):
    df = pd.read_csv(D + f)
    print(f'  {f}: seeds {df.seed.min()}..{df.seed.max()}, '
          f'MASK_d2 order2 2e4 rho_best: '
          f'{df[(df.scenario=="MASK_d2") & (df.attack_order==2) & (df.n_traces==20000)].rho_best.tolist()}')

print('\n=== C. tvla_batched d=1 sanity (why are released d=1 rows zero?) ===')
ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
sc1 = S.Scenario('MASK_d1', shares=1, shuffle=False)
import campaign as C  # noqa: E402  (harness campaign module)
for n in (2000, 20000):
    rng = np.random.default_rng(9000 + 31 * 0 + 1)
    shat = rng.integers(0, S.LEAK_Q, size=ntt.n, dtype=np.int64)
    t = C.tvla_batched(shat, n, sc1, 1.0, 4000 + 17 * 0 + 1)
    print(f'  tvla_batched d=1 n={n}: max|t| = {t:.2f}')

print('\n=== D. tvla_batched d=2 sanity vs released campaign rows ===')
sc2 = S.Scenario('MASK_d2', shares=2, shuffle=False)
rng = np.random.default_rng(9000 + 31 * 0 + 2)
shat = rng.integers(0, S.LEAK_Q, size=ntt.n, dtype=np.int64)
t = C.tvla_batched(shat, 2000, sc2, 1.0, 4000 + 17 * 0 + 2)
print(f'  tvla_batched d=2 n=2000 seed0: max|t| = {t:.2f}  (released campaign_tvla: 6.21..9.76)')

print('\n=== E. MASK_d2 order-2: second-order spectrum (population corr of wrong hypotheses) ===')
hw = S.hamming_weight_table(S.LEAK_Q)
h2 = S.order_d_predictor(hw, 2)
q = S.LEAK_Q
rng = np.random.default_rng(12345)
shat0 = int(rng.integers(0, q))
c = np.arange(q, dtype=np.int64)
base = h2[(c * shat0) % q]
base_c = base - base.mean()
# population correlation of every hypothesis g with the correct one
corr = np.zeros(q)
for g in range(q):
    v = h2[(c * g) % q]
    v = v - v.mean()
    corr[g] = float(v @ base_c / (np.linalg.norm(v) * np.linalg.norm(base_c) + 1e-30))
order = np.argsort(-np.abs(corr))
print(f'  true shat_k = {shat0}')
print(f'  top-8 by |population corr|:')
for g in order[:8]:
    rel = (g * pow(shat0, -1, q)) % q if shat0 != 0 else float('nan')
    print(f'    g={g:5d}  rho_pop={corr[g]:+.4f}  g/shat mod q = {rel}')
print(f'  corr[shat]={corr[shat0]:+.4f}  corr[0]={corr[0]:+.4f}  corr[1]={corr[1]:+.4f}')
