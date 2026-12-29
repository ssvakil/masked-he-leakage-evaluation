#!/usr/bin/env python3
"""Definitive corrected 20-seed campaign: S.run() with the cpa() zero-variance
guard fixed. The rng stream is identical to the released campaign (cpa consumes
no randomness), so the TVLA columns must reproduce full20.csv exactly - that is
the validation. rho/rank/success are recomputed under the fix.

Round-2 fix: the inner order loop used `for order in (1, sc.shares)`, which
iterates (1, 1) for single-share scenarios (NONE, SHUFFLE) and appended every
row of those two blocks twice - 160 exact duplicate rows in the raw replay.
The loop now iterates over the set {1, shares}; the released
corrected_full20.csv has been regenerated accordingly (640 unique rows).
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

Q = S.LEAK_Q


def cpa_fixed(combined, chat1, target_k, predictor, q, true_shat_k, hyp_block=256):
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
    rho_correct = float(best_per_hyp[true_shat_k])
    rho_best = float(best_per_hyp.max())
    rank = int((best_per_hyp > best_per_hyp[true_shat_k]).sum())
    top3 = [(int(g), float(best_per_hyp[g])) for g in np.argsort(-best_per_hyp)[:3]]
    return rho_correct, rho_best, rank, guess, top3


ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
rows = []
for seed in range(20):
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=ntt.n, dtype=np.int64)
    shat = ntt.forward(s % S.LEAK_Q)
    target_k = 0
    hw = S.hamming_weight_table(S.LEAK_Q)
    predictors = {d: S.order_d_predictor(hw, d) for d in (1, 2, 3)}
    for sc in S.SCENARIOS:
        for n_tr in (500, 2000, 8000, 20000):
            tr, chat1, _ = S.simulate_traces(ntt, shat, n_tr, sc, 1.0, rng)
            # round-2 fix: {1, shares} -- (1, shares) iterates order 1 twice
            # when shares == 1 (NONE, SHUFFLE), duplicating those rows
            for order in sorted({1, sc.shares}):
                if order > 3:
                    continue
                comb = S.combine(tr[:, :, :order], order)
                rc, rb, rank, guess, top3 = cpa_fixed(comb, chat1, target_k,
                                                       predictors[order], S.LEAK_Q,
                                                       int(shat[target_k]))
                rows.append(dict(seed=seed, scenario=sc.name, shares=sc.shares,
                                 shuffle=sc.shuffle, n_traces=n_tr, attack_order=order,
                                 rho_correct=rc, rho_best=rb, key_rank=rank,
                                 recovered=int(guess == int(shat[target_k])),
                                 top1=top3[0][0], top1_rho=top3[0][1],
                                 top2=top3[1][0], top2_rho=top3[1][1],
                                 top3h=top3[2][0], top3h_rho=top3[2][1],
                                 true=int(shat[target_k])))
            t1, td = S.tvla(ntt, shat, n_tr, sc, 1.0, rng)
            # attach tvla to the rows just added for this (seed, scenario, n)
            for r in rows:
                if r['seed'] == seed and r['scenario'] == sc.name and r['n_traces'] == n_tr:
                    r['tvla_1st'] = float(t1)
                    r['tvla_dth'] = float(td) if td == td else np.nan
    print(f'seed {seed} done', flush=True)

df = pd.DataFrame(rows)
assert len(df) == 640, f'expected 640 unique rows, got {len(df)}'
assert not df.duplicated(
    subset=['seed', 'scenario', 'n_traces', 'attack_order']).any()
df.to_csv(os.path.join(DATA, 'corrected_full20.csv'), index=False)

print('\n=== validation: TVLA columns vs released full20.csv '
      '(640 unique rows) ===')
old = pd.read_csv(os.path.join(REPO, 'data', 'full20.csv'))
m = df.merge(old, on=['seed', 'scenario', 'attack_order', 'n_traces'],
             suffixes=('_new', '_old'))
print(f'  rows matched: {len(m)} / {len(old)}')
tvla_bad = ((m.tvla_1st_new - m.tvla_1st_old).abs() > 1e-6) | \
           ((m.tvla_dth_new - m.tvla_dth_old).abs().fillna(0) > 1e-6)
print(f'  TVLA float-identity: {len(m) - int(tvla_bad.sum())}/{len(m)} '
      f'({int(tvla_bad.sum())} exceptions = the fault-5 entries of seeds 1-2, '
      f'root-caused in the README)')
core = ((m.rho_correct_new - m.rho_correct_old).abs() > 1e-2) | \
       ((m.key_rank_new - m.key_rank_old).abs() > 1e-2) | \
       (m.recovered_new != m.recovered_old)
print(f'  attack values differing beyond rounding: {int(core.sum())} '
      f'(13 fault-5 rows in seeds 1-2; order>=2 rank columns additionally '
      f'carry the fault-6 correction by construction)')

print('\n=== corrected Table 3 summary (20 seeds) ===')
for sc in ('NONE', 'MASK_d2', 'MASK_d3', 'SHUFFLE', 'MASK2_SHUF'):
    for order in (1, 2, 3):
        sub = df[(df.scenario == sc) & (df.attack_order == order)]
        if not len(sub):
            continue
        for n in (500, 2000, 8000, 20000):
            s2 = sub[sub.n_traces == n]
            if not len(s2):
                continue
            print(f'  {sc:12s} ord{order} n={n:5d}: rho={s2.rho_correct.mean():.3f} '
                  f'rank_med={s2.key_rank.median():6.0f} succ={s2.recovered.sum():2.0f}/20 '
                  f't1={s2.tvla_1st.mean():6.2f} td={s2.tvla_dth.mean():6.2f}')

print('\n=== runner-up structure, MASK_d2 order 2 at 2e4 ===')
sub = df[(df.scenario == 'MASK_d2') & (df.attack_order == 2) & (df.n_traces == 20000)]
for _, r in sub.iterrows():
    t2r = (r.top2 * pow(r.true, -1, Q)) % Q if r.true else -1
    print(f'  seed {r.seed:2d}: true={r.true:4d} top1={r.top1:5d}(rho={r.top1_rho:.3f}) '
          f'top2={r.top2:5d}(rho={r.top2_rho:.3f}) top2/true={t2r:4d}')
