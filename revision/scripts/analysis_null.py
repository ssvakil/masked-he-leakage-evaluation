#!/usr/bin/env python3
"""Analysis A (R1.1): null distribution of the peak correlation with no true
correlation, over the same search space (3329 hypotheses x 128 samples).

Two nulls:
  N1 pure noise   - traces are Gaussian noise only (wrong-model limit)
  N2 masked share - first-order CPA against the two-share implementation
                    (correct model, order-masking failure; from analysis_corrected)

Reports mean +- sd, min/max and quantiles of:
  rho_correct  - peak |corr| of the correct hypothesis over the 128 samples
  rho_best     - global peak of the search over all (hypothesis, sample) pairs
against the candidate floors sqrt(2 ln M)/sqrt(n) for M = 128, 3329, 3329*128.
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

sys.path.insert(0, os.path.join(REPO, 'code'))
import sca_bfv as S

ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
Q, N = S.LEAK_Q, S.LEAK_N
HW = S.hamming_weight_table(Q)
BUDGETS = [500, 2000, 8000, 20000]
Q_H, T_SLOTS = Q, N
M_glob = (Q - 1) * T_SLOTS   # valid hypotheses (g=0 excluded) x samples


def cpa_null(combined, chat1, predictor=HW, true_g=None):
    n_tr, n_slots = combined.shape
    T = combined - combined.mean(axis=0, keepdims=True)
    T /= (T.std(axis=0, keepdims=True) + 1e-12)
    T = T.astype(np.float32)
    c = chat1[:, 0].astype(np.int64)
    best = np.zeros(Q, dtype=np.float32)
    for lo in range(0, Q, 256):
        hi = min(lo + 256, Q)
        g = np.arange(lo, hi, dtype=np.int64)
        v = (c[:, None] * g[None, :]) % Q
        H = predictor[v].astype(np.float32)
        H -= H.mean(axis=0, keepdims=True)
        sd = H.std(axis=0, keepdims=True)
        ok = (sd > 0).astype(np.float32)
        H = H / (sd + 1e-12) * ok
        r = np.abs(H.T @ T) / n_tr
        best[lo:hi] = r.max(axis=1)
    best[0] = 0.0
    return float(best.max()), (float(best[true_g]) if true_g is not None else np.nan)


def main():
    rows = []
    for seed in range(20):
        rng = np.random.default_rng(31337 + seed)
        s = rng.integers(-1, 2, size=N, dtype=np.int64)
        shat = ntt.forward(s % Q)
        true_g = int(shat[0])
        for n in BUDGETS:
            # N1: pure noise traces, public input as in the campaign
            c1 = rng.integers(0, Q, size=(n, N), dtype=np.int64)
            chat1 = ntt.forward(c1)
            noise_tr = rng.normal(0, 1.0, size=(n, N, 1)).astype(np.float32)
            comb = S.combine(noise_tr, 1)
            rb, rc = cpa_null(comb, chat1, HW, true_g)
            rows.append(dict(seed=seed, n=n, null='pure-noise',
                             rho_best=rb, rho_correct=rc))
        print(f'seed {seed:2d} pure-noise done', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, 'analysis_null.csv'), index=False)

    # masked null from the corrected campaign replay
    dfm = pd.read_csv(os.path.join(DATA, 'analysis_corrected_cpa.csv'))
    dfm = dfm[(dfm.order == 1)]

    print('\n=== Null distribution of the CPA search (20 seeds) ===')
    print(f'{"n":>6} {"statistic":>10} {"pure-noise mean+-sd":>22} {"[min,max]":>22} '
          f'{"masked-d2 mean+-sd":>22} {"[min,max]":>22} {"floor M=128":>11} {"floor M=3328x128":>16}')
    for n in BUDGETS:
        f128 = np.sqrt(2 * np.log(128)) / np.sqrt(n)
        fglob = np.sqrt(2 * np.log(M_glob)) / np.sqrt(n)
        for stat in ('rho_correct', 'rho_best'):
            a = df[df.n == n][stat]
            b = dfm[dfm.n == n]['rho_true' if stat == 'rho_correct' else 'rho_best']
            print(f'{n:>6} {stat:>10} {a.mean():>10.4f} +- {a.std():<9.4f} '
                  f'[{a.min():.4f},{a.max():.4f}]  {b.mean():>10.4f} +- {b.std():<9.4f} '
                  f'[{b.min():.4f},{b.max():.4f}] {f128:>11.4f} {fglob:>16.4f}')
        print()

    print('=== where does 0.017 sit? (n = 20000) ===')
    a = df[df.n == 20000]
    b = dfm[dfm.n == 20000]
    for lab, arr in (('pure-noise rho_correct', a['rho_correct']),
                     ('pure-noise rho_best', a['rho_best']),
                     ('masked rho_correct', b['rho_true']),
                     ('masked rho_best', b['rho_best'])):
        arr = np.asarray(arr)
        pct = 100.0 * (arr < 0.017).mean()
        print(f'  {lab:22s}: range [{arr.min():.4f}, {arr.max():.4f}], '
              f'0.017 at percentile {pct:.0f}')

    print('\n=== ratio to candidate floors (means over 20 seeds) ===')
    for n in BUDGETS:
        f128 = np.sqrt(2 * np.log(128)) / np.sqrt(n)
        fH = np.sqrt(2 * np.log(Q)) / np.sqrt(n)
        fg = np.sqrt(2 * np.log(M_glob)) / np.sqrt(n)
        a = df[df.n == n]
        b = dfm[dfm.n == n]
        print(f'  n={n:>5}: rho_correct/floor(M=128) = {a["rho_correct"].mean()/f128:.3f} '
              f'(masked {b["rho_true"].mean()/f128:.3f});  '
              f'rho_best/floor(M=3328x128) = {a["rho_best"].mean()/fg:.3f} '
              f'(masked {b["rho_best"].mean()/fg:.3f});  '
              f'rho_correct/floor(|H|) = {a["rho_correct"].mean()/fH:.3f}')


if __name__ == '__main__':
    main()
