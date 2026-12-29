#!/usr/bin/env python3
"""Practical-scale parameter validation (Reviewer 2, comment 4).

Repeats the headline order-mismatch experiment in the simulator at
N = 1024, q = 12289  (vs the published leakage instance N = 128, q = 3329):
  * 8x more polynomial slots (T = 1024 time samples),
  * 3.7x larger hypothesis space (|H| = 12289),
  * q = 12289 is the classic NTT-friendly prime used by real BFV libraries
    for entry-level parameter sets; N = 1024 is an entry-level ring degree.

Runs, for 10 seeds at n = 2 x 10^4 traces, sigma = 1:
  E1  NONE  first-order CPA            (unprotected baseline)
  E2  MASK_d2 first-order CPA          (must fail: peak at the analytic floor)
  E3  MASK_d2 second-order CPA         (fault-6-fixed harness)
  E4  pure-noise first-order CPA       (null reference for the floor)
  E5  TVLA order 1 / order 2 on MASK_d2

Outputs campaign_practical_scale.csv + printed summary with the analytic
floors  sqrt(2 ln m_eff) / sqrt(n)  for both statistics.
"""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(REPO, 'code'))
import sca_bfv as S

N, Q = 1024, 12289
NTT = S.NegacyclicNTT(N, Q)
SEEDS = 10
NTR = 20_000
SIGMA = 1.0


def cpa_fixed(combined, chat1, target_k, predictor, q, true_shat_k,
              hyp_block=256):
    """Fault-6-fixed CPA (identical to corrected_campaign.py)."""
    n_tr, n_slots = combined.shape
    T = combined - combined.mean(axis=0, keepdims=True)
    T /= (T.std(axis=0, keepdims=True) + 1e-12)
    T = T.astype(np.float32)
    c = chat1[:, target_k].astype(np.int64)
    best_per_hyp = np.empty(q, dtype=np.float32)
    for lo in range(0, q, hyp_block):
        hi = min(lo + hyp_block, q)
        g = np.arange(lo, hi, dtype=np.int64)
        v = (c[:, None] * g[None, :]) % q
        H = predictor[v].astype(np.float32)
        H -= H.mean(axis=0, keepdims=True)
        sd = H.std(axis=0, keepdims=True)
        ok = (sd > 0).astype(np.float32)
        H = H / (sd + 1e-12) * ok
        r = np.abs(H.T @ T) / n_tr
        best_per_hyp[lo:hi] = r.max(axis=1)
    best_per_hyp[0] = 0.0
    guess = int(np.argmax(best_per_hyp))
    top2 = int(np.argsort(-best_per_hyp)[1])
    return (float(best_per_hyp[true_shat_k]), float(best_per_hyp.max()),
            int((best_per_hyp > best_per_hyp[true_shat_k]).sum()), guess,
            top2, float(best_per_hyp[top2]))


rows = []
hw = S.hamming_weight_table(Q)
pred1, pred2 = S.order_d_predictor(hw, 1), S.order_d_predictor(hw, 2)
sc_none = S.Scenario("NONE", shares=1, shuffle=False)
sc_mask = S.Scenario("MASK_d2", shares=2, shuffle=False)
target_k = 0

for seed in range(SEEDS):
    t0 = time.time()
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=N, dtype=np.int64)
    shat = NTT.forward(s % Q)
    true_k = int(shat[target_k])

    # ---- E1: NONE baseline (first order) ----
    tr, chat1, _ = S.simulate_traces(NTT, shat, NTR, sc_none, SIGMA, rng)
    rc, rb, rk, gs, t2, t2r = cpa_fixed(tr[:, :, 0], chat1, target_k,
                                        pred1, Q, true_k)
    rows.append(dict(seed=seed, scenario="NONE", order=1, n=NTR,
                     rho_correct=rc, rho_best=rb, rank=rk,
                     recovered=int(gs == true_k), top2=t2, top2_rho=t2r,
                     true=true_k))

    # ---- E2/E3: MASK_d2 first and second order ----
    tr, chat1, _ = S.simulate_traces(NTT, shat, NTR, sc_mask, SIGMA, rng)
    for order, pred in ((1, pred1), (2, pred2)):
        comb = S.combine(tr[:, :, :order], order)
        rc, rb, rk, gs, t2, t2r = cpa_fixed(comb, chat1, target_k,
                                            pred, Q, true_k)
        rows.append(dict(seed=seed, scenario="MASK_d2", order=order, n=NTR,
                         rho_correct=rc, rho_best=rb, rank=rk,
                         recovered=int(gs == true_k), top2=t2, top2_rho=t2r,
                         true=true_k))

    # ---- E4: pure-noise null, first order, same public inputs ----
    noise = rng.normal(0, SIGMA, size=(NTR, N)).astype(np.float32)
    rc, rb, rk, gs, t2, t2r = cpa_fixed(noise, chat1, target_k,
                                        pred1, Q, true_k)
    rows.append(dict(seed=seed, scenario="PURE_NOISE", order=1, n=NTR,
                     rho_correct=rc, rho_best=rb, rank=rk,
                     recovered=int(gs == true_k), top2=t2, top2_rho=t2r,
                     true=true_k))

    # ---- E5: TVLA on MASK_d2 ----
    rng2 = np.random.default_rng(5000 + seed)
    t1, td = S.tvla(NTT, shat, NTR, sc_mask, SIGMA, rng2)
    rows.append(dict(seed=seed, scenario="MASK_d2_TVLA", order=0, n=NTR,
                     rho_correct=np.nan, rho_best=np.nan, rank=-1,
                     recovered=-1, top2=-1, top2_rho=np.nan, true=true_k,
                     tvla_1st=t1, tvla_dth=td))
    print(f"seed {seed}: NONE rec={rows[-5]['recovered']} "
          f"| MASK ord1 rho={rows[-4]['rho_correct']:.4f} rank={rows[-4]['rank']} "
          f"| ord2 rho={rows[-3]['rho_correct']:.4f} rank={rows[-3]['rank']} "
          f"rec={rows[-3]['recovered']} "
          f"| noise peak={rows[-2]['rho_best']:.4f} "
          f"| t1={t1:.1f} td={td:.1f}  [{time.time()-t0:.0f}s]", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(DATA, 'campaign_practical_scale.csv'),
          index=False)

print("\n=== Practical-scale summary: N=1024, q=12289, n=2e4, "
      f"{SEEDS} seeds ===")
for sc_, order in (("NONE", 1), ("MASK_d2", 1), ("MASK_d2", 2),
                   ("PURE_NOISE", 1)):
    sub = df[(df.scenario == sc_) & (df.order == order)]
    if not len(sub):
        continue
    print(f"  {sc_:10s} ord{order}: rho_correct={sub.rho_correct.mean():.4f}"
          f"+-{sub.rho_correct.std():.4f}  rho_best={sub.rho_best.mean():.4f}"
          f"+-{sub.rho_best.std():.4f}  median rank={sub['rank'].median():.0f}"
          f"  success={sub.recovered.sum()}/{len(sub)}")
tv = df[df.scenario == "MASK_d2_TVLA"]
print(f"  TVLA: |t1|={tv.tvla_1st.mean():.2f}+-{tv.tvla_1st.std():.2f} "
      f"|td|={tv.tvla_dth.mean():.2f}+-{tv.tvla_dth.std():.2f}")

n = NTR
floor_correct = np.sqrt(2 * np.log(Q)) / np.sqrt(n)          # 1 hyp, T slots
floor_full = np.sqrt(2 * np.log(Q * N)) / np.sqrt(n)         # |H| x T tests
print(f"\n  analytic floors at n={n}: correct-hyp sqrt(2 ln {Q})/sqrt(n)"
      f" = {floor_correct:.4f}   full-search sqrt(2 ln {Q*N})/sqrt(n)"
      f" = {floor_full:.4f}")
m2 = df[(df.scenario == 'MASK_d2') & (df.order == 2)]
ghost = ((m2.top2 * pow(1, -1, Q)) % Q)  # placeholder, ratio below
ratios = []
for _, r in m2.iterrows():
    if r['true']:
        ratios.append((r.top2 * pow(int(r['true']), -1, Q)) % Q)
print(f"  ghost structure: runner-up/true ratios {sorted(set(ratios))} "
      f"({sum(1 for r in ratios if r in (2,))} of {len(ratios)} equal 2)")
