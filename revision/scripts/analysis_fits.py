#!/usr/bin/env python3
"""Analysis B (R1.3): traces-to-detection estimation done properly.

1. New d=1 order-matched TVLA campaign (the released tvla_batched zeroes d=1
   because its within-group centring removes the fixed-vs-random mean
   difference; we use S.tvla, the code path behind Table 3, which is correct).
2. d=4 extension to 2e5 and 4e5 traces (3 seeds) so the d=4 estimate is
   anchored beyond the crossing.
3. Reproduce the sigma sweep per-seed (same rng scheme as sigma_sweep.py).
4. Refit TTD for every (d, sigma): fixed sqrt(n) model and free-exponent
   model, bootstrap 95% CIs over the per-(n, seed) points, seed-level
   (cluster) bootstrap CIs, R^2, largest measured n, and extrapolation ratio.
5. False-positive rate of the max-over-128-slots statistic.

Round-2 fix: the fit input previously concatenated the released d=4 rows
twice (`ct` already contains them; `d4_released = ct[ct.d == 4]` appended
them again), so the d=4 fit saw 35 points of which only 21 are unique. The
concat now deduplicates on (d, sigma, n, seed); d=4 uses its 21 unique
points (7 budgets x 3 seeds), d=1..3 use 18 each. A seed-level cluster
bootstrap is reported alongside the point-level intervals because each seed
contributes one point at every budget.

Campaign sections are skipped when their CSVs already exist (pass --rerun
to force), so the fits can be regenerated without re-running ELMO-free
simulations.
"""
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
from scipy import stats as st

RERUN = '--rerun' in sys.argv
if not RERUN:
    sys.path.insert(0, os.path.join(REPO, 'code'))
    import sca_bfv as S
    import campaign as C

THRESH = 4.5


def out(name):
    return os.path.join(DATA, name)


# ---------------------------------------------------------------- new d=1 run
if RERUN or not os.path.exists(out('campaign_tvla_d1.csv')):
    print('=== d=1 order-matched TVLA (S.tvla, 3 seeds, 6 budgets) ===', flush=True)
    ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
    Q, N = S.LEAK_Q, S.LEAK_N
    rows = []
    sc1 = S.Scenario('MASK_d1', shares=1, shuffle=False)
    for sd in range(3):
        rng = np.random.default_rng(9000 + 31 * sd + 1)          # exp_tvla scheme
        shat = rng.integers(0, Q, size=N, dtype=np.int64)
        for n in (2000, 8000, 20000, 50000, 100000, 200000):
            t1, _ = S.tvla(ntt, shat, n, sc1, 1.0, rng)
            rows.append(dict(d=1, sigma=1.0, n=n, seed=sd, max_t=float(t1)))
            print(f'  d=1 n={n:>7} seed={sd} |t|={t1:8.2f}', flush=True)
    pd.DataFrame(rows).to_csv(out('campaign_tvla_d1.csv'), index=False)

# ------------------------------------------------------------- d=4 extension
if RERUN or not os.path.exists(out('campaign_tvla_d4ext.csv')):
    print('=== d=4 extension (tvla_batched, seeds 0-2) ===', flush=True)
    Q, N = S.LEAK_Q, S.LEAK_N
    rows4 = []
    sc4 = S.Scenario('MASK_d4', shares=4, shuffle=False)
    for sd in range(3):
        rng = np.random.default_rng(9000 + 31 * sd + 4)
        shat = rng.integers(0, Q, size=N, dtype=np.int64)
        for n in (100000, 200000, 400000):
            if n == 100000 and sd < 2:
                continue                                     # released data has seeds 0,1
            t = C.tvla_batched(shat, n, sc4, 1.0, 4000 + 17 * sd + 4)
            rows4.append(dict(d=4, sigma=1.0, n=n, seed=sd, max_t=float(t)))
            print(f'  d=4 n={n:>7} seed={sd} |t|={t:8.2f}', flush=True)
    pd.DataFrame(rows4).to_csv(out('campaign_tvla_d4ext.csv'), index=False)

# ------------------------------------------------- sigma sweep, per-seed redo
if RERUN or not os.path.exists(out('campaign_sigma_seeds.csv')):
    print('=== sigma sweep per-seed (reproduces sigma_sweep.py scheme) ===', flush=True)
    ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
    Q, N = S.LEAK_Q, S.LEAK_N
    rows_s = []
    for d in (2, 3):
        sc = S.Scenario(f'd{d}', shares=d, shuffle=False)
        for sigma in (1.0, 2.0, 4.0, 8.0):
            for n in (8000, 20000, 50000):
                vals = []
                for sd in range(3):
                    rng = np.random.default_rng(3000 + sd)     # sigma_sweep.py scheme
                    shat = rng.integers(0, Q, size=N, dtype=np.int64)
                    vals.append(S.tvla(ntt, shat, n, sc, sigma, rng)[1])
                for sd, v in enumerate(vals):
                    rows_s.append(dict(d=d, sigma=sigma, n=n, seed=sd, max_t=float(v)))
                print(f'  d={d} sigma={sigma:>4} n={n:>6} |t|={np.mean(vals):7.2f} '
                      f'+-{np.std(vals, ddof=1):5.2f}  per-seed={[round(v,2) for v in vals]}',
                      flush=True)
    pd.DataFrame(rows_s).to_csv(out('campaign_sigma_seeds.csv'), index=False)

# ------------------------------------------------------------------- fitting
print('\n=== TTD fits (round-2: deduplicated fit input) ===', flush=True)
ct = pd.read_csv(os.path.join(REPO, 'data', 'campaign_tvla.csv'))
d1 = pd.read_csv(out('campaign_tvla_d1.csv'))
d4e = pd.read_csv(out('campaign_tvla_d4ext.csv'))
# drop the broken released d=1 rows, keep d=2,3,4 sigma=1
ct = ct[~((ct.d == 1) | (ct.sigma != 1.0))]
# round-2 fix: ct already contains the released d=4 rows; do NOT append them
# again. Concatenate and deduplicate on the (d, sigma, n, seed) key.
ct = pd.concat([d1, ct, d4e], ignore_index=True)
ct = ct.drop_duplicates(subset=['d', 'sigma', 'n', 'seed']).reset_index(drop=True)
for d in (1, 2, 3, 4):
    print(f'  d={d}: {len(ct[ct.d == d])} unique points', flush=True)


def fit_ttd(sub, model, boot=2000, rngseed=0, cluster=False):
    """model='sqrt' -> |t| = c n^0.5 ; model='free' -> log-log OLS.
    cluster=True -> seed-level (cluster) bootstrap instead of point-level."""
    x = np.log(sub.n.values.astype(float))
    y = np.log(sub.max_t.values.astype(float))
    if model == 'sqrt':
        b = 0.5
        c = np.exp(np.mean(y - b * x))
        ttd = (THRESH / c) ** (1.0 / b)
    else:
        b, la = np.polyfit(x, y, 1)
        c = np.exp(la)
        ttd = np.exp((np.log(THRESH) - la) / b) if b > 0 else np.nan
    rs = np.random.default_rng(rngseed)
    seeds = sub.seed.values
    useeds = np.unique(seeds)
    boots = []
    for _ in range(boot):
        if cluster:
            pick = rs.choice(useeds, len(useeds), replace=True)
            s = np.concatenate([np.where(seeds == u)[0] for u in pick])
        else:
            s = rs.choice(np.arange(len(x)), len(x), replace=True)
        xs, ys = x[s], y[s]
        if model == 'sqrt':
            bb = 0.5
            cc = np.exp(np.mean(ys - bb * xs))
            tt = (THRESH / cc) ** 2
        else:
            bb, laa = np.polyfit(xs, ys, 1)
            tt = np.exp((np.log(THRESH) - laa) / bb) if bb > 0 else np.nan
        boots.append(tt)
    boots = np.array(boots)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    yhat = la + b * x if model == 'free' else np.log(c) + 0.5 * x
    resid = y - (np.log(c) + b * x)
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(c=c, b=b, ttd=ttd, lo=lo, hi=hi, r2=r2,
                n_points=len(sub), n_max=int(sub.n.max()),
                ratio=ttd / sub.n.max())


results = []
for d in (1, 2, 3, 4):
    sub = ct[ct.d == d]
    for model in ('sqrt', 'free'):
        r = fit_ttd(sub, model)
        rc = fit_ttd(sub, model, cluster=True)
        r.update(d=d, sigma=1.0, model=model,
                 lo_cluster=rc['lo'], hi_cluster=rc['hi'])
        results.append(r)
        print(f'  d={d} {model:>4}: TTD={r["ttd"]:10.1f} [{r["lo"]:.1f}, {r["hi"]:.1f}]  '
              f'cluster [{rc["lo"]:.1f}, {rc["hi"]:.1f}]  b={r["b"]:.3f}  R2={r["r2"]:.3f}  '
              f'points={r["n_points"]}  n_max={r["n_max"]}  ttd/n_max={r["ratio"]:.2f}',
              flush=True)

print('\n=== per-(d, n) means for the record ===')
g = ct.groupby(['d', 'n'])['max_t'].agg(['mean', 'std', 'count'])
print(g.to_string())

# sigma-sweep fits (free model over the 3 budgets x 3 seeds, per-seed points)
print('\n=== sigma-sweep TTD (from campaign_sigma_seeds.csv, free-exponent) ===')
sig = pd.read_csv(out('campaign_sigma_seeds.csv'))
for d in (2, 3):
    for sigma in (1.0, 2.0, 4.0, 8.0):
        sub = sig[(sig.d == d) & (sig.sigma == sigma)]
        if not len(sub):
            continue
        r = fit_ttd(sub, 'free')
        print(f'  d={d} sigma={sigma:>4}: TTD={r["ttd"]:10.1f} [{r["lo"]:.1f}, {r["hi"]:.1f}]  '
              f'b={r["b"]:.3f}  R2={r["r2"]:.3f}  n_max={r["n_max"]}  ttd/n_max={r["ratio"]:.2f}',
              flush=True)
        r.update(d=d, sigma=sigma, model='free', lo_cluster=np.nan, hi_cluster=np.nan)
        results.append(r)

pd.DataFrame(results).to_csv(out('analysis_ttd_fits.csv'), index=False)

# ------------------------------------------------- multiple-comparison FPR
print('\n=== multiple comparisons ===')
p1 = 2 * (1 - st.norm.cdf(4.5))
for m, lab in ((128, 'main experiment: 128 slots'),
               (190, 'ELMO order-2 pairs'),
               (630, 'ELMO order-2 pairs d=3'),
               (7140, 'ELMO order-3 triples')):
    print(f'  {lab:>32}: per-test p = {p1:.2e}, expected exceedances = {m*p1:.4f}, '
          f'FWER = {1-(1-p1)**m:.2e}')

print('\nDone.')
