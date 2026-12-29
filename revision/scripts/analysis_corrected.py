#!/usr/bin/env python3
"""Corrected CPA analysis across all seeds and budgets (R1.2, R2.3).

Fix: a hypothesis whose prediction column has zero variance (only g=0, whose
prediction is the constant h_d(0)) has an undefined correlation; the released
harness's 1e-12 guard instead amplified float32 centring residue into spurious
|rho| values up to 760. We set rho = 0 for zero-variance predictions and
recompute ranks, success rates, guessing entropy and the global peak.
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
PRED = {1: HW, 2: S.order_d_predictor(HW, 2), 3: S.order_d_predictor(HW, 3)}
SC = {x.name: x for x in S.SCENARIOS}
BUDGETS = [500, 2000, 8000, 20000]


def cpa_corrected(combined, chat1, target_k, predictor, true_g):
    """S.cpa with the zero-variance guard fixed (rho=0 for constant predictions)."""
    n_tr, n_slots = combined.shape
    T = combined - combined.mean(axis=0, keepdims=True)
    T /= (T.std(axis=0, keepdims=True) + 1e-12)
    T = T.astype(np.float32)
    c = chat1[:, target_k].astype(np.int64)
    best = np.zeros(Q, dtype=np.float32)
    artifact = np.zeros(Q, dtype=np.float32)
    for lo in range(0, Q, 256):
        hi = min(lo + 256, Q)
        g = np.arange(lo, hi, dtype=np.int64)
        v = (c[:, None] * g[None, :]) % Q
        H = predictor[v].astype(np.float32)
        H -= H.mean(axis=0, keepdims=True)
        sd = H.std(axis=0, keepdims=True)
        ok = (sd > 0).astype(np.float32)          # 0 where prediction is constant
        H = H / (sd + 1e-12) * ok                  # constant columns -> exactly 0
        r = np.abs(H.T @ T) / n_tr
        best[lo:hi] = r.max(axis=1)
        artifact[lo:hi] = r.max(axis=1)            # same, but g=0 keeps its raw value
    # raw (unfixed) value for g=0 for the record
    lo, hi = 0, 256
    g = np.arange(lo, hi, dtype=np.int64)
    v = (c[:, None] * g[None, :]) % Q
    H = predictor[v].astype(np.float32)
    H -= H.mean(axis=0, keepdims=True)
    H = H / (H.std(axis=0, keepdims=True) + 1e-12)
    r = np.abs(H.T @ T) / n_tr
    artifact[0] = r[0].max()
    best[0] = 0.0

    rank = int((best > best[true_g]).sum())
    winner = int(np.argmax(best))
    return dict(rank=rank, success=int(winner == true_g), rho_true=float(best[true_g]),
                rho_best=float(best.max()), winner=winner, g0_artifact=float(artifact[0]),
                rank_raw=int((np.concatenate([artifact[1:], [0]]) > best[true_g]).sum()) + 1)


def replay_seed_all_budgets(seed):
    """Replay the campaign rng stream; capture MASK_d2 traces at every budget."""
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=N, dtype=np.int64)
    shat = ntt.forward(s % Q)
    out = {}
    for sc_name in ('NONE', 'MASK_d2'):
        sc = SC[sc_name]
        for n_tr in BUDGETS:
            tr, chat1, _ = S.simulate_traces(ntt, shat, n_tr, sc, 1.0, rng)
            if sc_name == 'MASK_d2':
                out[n_tr] = (tr, chat1)
            S.tvla(ntt, shat, n_tr, sc, 1.0, rng)   # advance rng exactly as run()
    return shat, out


def main():
    rows = []
    for seed in range(20):
        shat, caps = replay_seed_all_budgets(seed)
        true_g = int(shat[0])
        assert true_g != 0, 'degenerate secret for this analysis'
        for n_tr, (tr, chat1) in caps.items():
            for order in (1, 2):
                comb = S.combine(tr[:, :, :order], order)
                res = cpa_corrected(comb, chat1, 0, PRED[order], true_g)
                rows.append(dict(seed=seed, n=n_tr, order=order, true=true_g, **res))
            # structural rivals at order 2
            comb2 = S.combine(tr, 2)
            best, _, _ = None, None, None
            print(f'seed {seed:2d} n={n_tr:5d}: '
                  f'ord1 rank={rows[-2]["rank"]:5d} rho={rows[-2]["rho_true"]:.4f} | '
                  f'ord2 rank={rows[-1]["rank"]} succ={rows[-1]["success"]} '
                  f'rho={rows[-1]["rho_true"]:.4f} peak={rows[-1]["rho_best"]:.4f} '
                  f'g0_artifact={rows[-1]["g0_artifact"]:9.2f} rank_raw={rows[-2]["rank_raw"] if False else rows[-1]["rank_raw"]}',
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, 'analysis_corrected_cpa.csv'), index=False)

    print('\n=== corrected summary (MASK_d2, 20 seeds) ===')
    for order in (1, 2):
        for n in BUDGETS:
            sub = df[(df.order == order) & (df.n == n)]
            print(f'  order {order} n={n:5d}: rank median={sub["rank"].median():6.1f} '
                  f'mean={sub["rank"].mean():7.1f}  success={sub["success"].sum()}/20  '
                  f'rho_true={sub["rho_true"].mean():.4f}+-{sub["rho_true"].std():.4f}  '
                  f'peak={sub["rho_best"].mean():.4f}+-{sub["rho_best"].std():.4f}  '
                  f'g0 artifact range=[{sub["g0_artifact"].min():.2f},{sub["g0_artifact"].max():.2f}]')
    print('\n=== guessing entropy (mean rank) at 2e4 ===')
    for order in (1, 2):
        sub = df[(df.order == order) & (df.n == 20000)]
        print(f'  order {order}: GE = {sub["rank"].mean():.1f}')


if __name__ == '__main__':
    main()
