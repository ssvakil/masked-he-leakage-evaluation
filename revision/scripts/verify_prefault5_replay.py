#!/usr/bin/env python3
"""End-to-end proof: replay seeds 1 and 2 with PRE-fault-5-fix tvla()
semantics (no rejection of degenerate fixed inputs) and verify that EVERY
released full20.csv value for these seeds -- including all 18 differing TVLA
values and the 13 downstream attack values -- reproduces exactly.

Pre-fix semantics: the tvla() fixed input is the FIRST draw, used as-is.
The replay must also reproduce rows before the divergence call, where old
and current semantics coincide (no degenerate draw occurred there).
"""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import copy
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(REPO, 'code'))
import sca_bfv as S

ntt = S.NegacyclicNTT(S.LEAK_N, S.LEAK_Q)
Q = S.LEAK_Q
BUDGETS = (500, 2000, 8000, 20000)

# quick fault-6-free rho_correct (only needed to compare trace-level identity)
def rho_correct_only(comb, chat1, target_k, predictor, q, true_k, hyp_block=256):
    n_tr, _ = comb.shape
    T = comb - comb.mean(axis=0, keepdims=True)
    T /= (T.std(axis=0, keepdims=True) + 1e-12)
    T = T.astype(np.float32)
    c = chat1[:, target_k].astype(np.int64)
    best = np.empty(q, dtype=np.float32)
    for lo in range(0, q, hyp_block):
        hi = min(lo + hyp_block, q)
        g = np.arange(lo, hi, dtype=np.int64)
        v = (c[:, None] * g[None, :]) % q
        H = predictor[v].astype(np.float32)
        H -= H.mean(axis=0, keepdims=True)
        H /= (H.std(axis=0, keepdims=True) + 1e-12)
        r = np.abs(H.T @ T) / n_tr
        best[lo:hi] = r.max(axis=1)
    return float(best[true_k])


def clone_gen(rng):
    bg = np.random.PCG64()
    bg.state = copy.deepcopy(rng.bit_generator.state)
    return np.random.Generator(bg)


def replay_seed_prefault5(seed, rel):
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=ntt.n, dtype=np.int64)
    shat = ntt.forward(s % Q)
    hw = S.hamming_weight_table(Q)
    predictors = {d: S.order_d_predictor(hw, d) for d in (1, 2, 3)}
    target_k = 0
    rows = []
    for sc in S.SCENARIOS:
        for n_tr in BUDGETS:
            tr, chat1, _ = S.simulate_traces(ntt, shat, n_tr, sc, 1.0, rng)
            # --- pre-fault-5 tvla: first fixed draw used as-is ---
            fixed_c1 = rng.integers(0, Q, size=ntt.n, dtype=np.int64)
            degenerate = bool((ntt.forward(fixed_c1[None, :])[0] == 0).any())
            half = n_tr // 2
            tf, _, _ = S.simulate_traces(ntt, shat, half, sc, 1.0, rng,
                                         fixed_c1=fixed_c1)
            trr, _, _ = S.simulate_traces(ntt, shat, half, sc, 1.0, rng)
            t1 = float(np.abs(S.welch_t(tf.reshape(half, -1),
                                        trr.reshape(half, -1))).max())
            if sc.shares == 1:
                td = float('nan')
            else:
                td = float(np.abs(S.welch_t(S.combine(tf, sc.shares),
                                            S.combine(trr, sc.shares))).max())
            for order in (1, sc.shares):
                if order > 3:
                    continue
                comb = S.combine(tr[:, :, :order], order)
                rc = rho_correct_only(comb, chat1, target_k,
                                      predictors[order], Q, int(shat[target_k]))
                rows.append(dict(seed=seed, scenario=sc.name, n_traces=n_tr,
                                 attack_order=order, rho_correct=rc,
                                 tvla_1st=t1, tvla_dth=td,
                                 degenerate_fixed=degenerate))
            print(f'  seed {seed} {sc.name:10s} n={n_tr:5d} t1={t1:9.6f} '
                  f'td={td:9.6f} degen={degenerate}', flush=True)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    rel = pd.read_csv(os.path.join(REPO, 'data', 'full20.csv'))
    corr = pd.read_csv(os.path.join(DATA, 'corrected_full20.csv'))
    all_ok = True
    for seed in (1, 2):
        print(f'=== seed {seed}: pre-fault-5 replay ===', flush=True)
        new = replay_seed_prefault5(seed, rel)
        old = rel[rel.seed == seed].drop_duplicates(
            ['scenario', 'attack_order', 'n_traces'])
        m = old.merge(new, on=['scenario', 'attack_order', 'n_traces'],
                      suffixes=('_rel', '_new'))
        print(f'  -- comparison with released full20.csv (seed {seed}, '
              f'{len(m)} rows) --')
        for col in ('tvla_1st', 'tvla_dth', 'rho_correct'):
            a, b = m[f'{col}_rel'], m[f'{col}_new']
            ok = np.allclose(a.astype(float), b.astype(float),
                             atol=1e-9, equal_nan=True)
            n_bad = int((~np.isclose(a.astype(float), b.astype(float),
                                     atol=1e-9, equal_nan=True)).sum())
            all_ok &= ok
            print(f'     {col:12s}: {"ALL MATCH" if ok else f"{n_bad} MISMATCH"}'
                  f'  (max diff '
                  f'{float(np.nanmax(np.abs(a.astype(float)-b.astype(float)))):.2e})')
        deg = new.drop_duplicates(['scenario', 'n_traces'])
        deg = deg[deg.degenerate_fixed]
        print(f'     degenerate fixed inputs used: '
              f'{list(zip(deg.scenario, deg.n_traces))}')
    print()
    print('VERDICT:', 'released full20.csv seeds 1-2 FULLY reproduced by '
          'pre-fault-5 semantics' if all_ok else 'MISMATCH - investigate')
