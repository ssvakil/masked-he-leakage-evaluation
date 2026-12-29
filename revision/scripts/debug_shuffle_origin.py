#!/usr/bin/env python3
"""Root-cause the 18 irreproducible shuffle rows in released full20.csv.

Established facts (see analysis):
  * full20.csv == concat(full.csv[seeds 0-4], b5[5-9], b10[10-14], b15[15-19]).
  * Only seeds 1 and 2 diverge from a current-code replay, and the first
    divergent value in each is a TVLA statistic:
      seed 1: MASK2_SHUF, n=2000  (t1 3.057624 rel vs 3.268996 corrected)
      seed 2: SHUFFLE,    n=8000  (t1 3.360239 rel vs 4.224286 corrected)
  * The ATTACK values at those two (seed, scenario, n) still match exactly,
    so the RNG streams were still aligned when the tvla() call started.
    => the desync happens INSIDE tvla(), in the data-dependent fixed-input
    rejection loop (the only data-dependent RNG consumption in the path).

This script replays each stream up to the divergence call, records every
fixed_c1 candidate draw, and computes the tvla statistic that would result
from accepting each candidate -- identifying exactly which draw the released
run must have used, and what distinguishes the draws its loop rejected.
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
Q, N = S.LEAK_Q, S.LEAK_N
BUDGETS = (500, 2000, 8000, 20000)


def clone_gen(rng):
    bg = np.random.PCG64()
    bg.state = copy.deepcopy(rng.bit_generator.state)
    return np.random.Generator(bg)


def tvla_stat(shat, sc, n_tr, rng, fixed_c1):
    """Mirror of S.tvla's consumption given an already-chosen fixed_c1."""
    half = n_tr // 2
    tf, _, _ = S.simulate_traces(ntt, shat, half, sc, 1.0, rng, fixed_c1=fixed_c1)
    tr, _, _ = S.simulate_traces(ntt, shat, half, sc, 1.0, rng, fixed_c1=None)
    t1 = float(np.abs(S.welch_t(tf.reshape(half, -1), tr.reshape(half, -1))).max())
    if sc.shares == 1:
        return t1, float('nan')
    td = float(np.abs(S.welch_t(S.combine(tf, sc.shares),
                                S.combine(tr, sc.shares))).max())
    return t1, td


def describe(x):
    """Degeneracy profile of a fixed_c1 candidate."""
    cx = ntt.forward(x[None, :])[0]
    zeros = np.where(cx == 0)[0]
    return dict(ntt_zeros=list(map(int, zeros)),
                raw_zeros=list(map(int, np.where(x == 0)[0])),
                target_cx0=int(cx[0]),
                n_ntt_zeros=len(zeros))


def replay(seed, stop_scenario, stop_n, released, extra_candidates=5):
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=ntt.n, dtype=np.int64)
    shat = ntt.forward(s % Q)
    out = []
    for sc in S.SCENARIOS:
        for n_tr in BUDGETS:
            # attack simulation (CPA itself consumes no randomness)
            S.simulate_traces(ntt, shat, n_tr, sc, 1.0, rng)

            is_stop = (sc.name == stop_scenario and n_tr == stop_n)
            cands = []          # (x, rng_state_after_draw, accepted_by_current)
            accepted_idx = None
            for attempt in range(100):
                x = rng.integers(0, Q, size=ntt.n, dtype=np.int64)
                state_after = copy.deepcopy(rng.bit_generator.state)
                acc = not (ntt.forward(x[None, :])[0] == 0).any()
                cands.append((x, state_after, acc))
                if acc and not is_stop:
                    accepted_idx = len(cands) - 1
                    break
                if acc and is_stop:
                    accepted_idx = len(cands) - 1
                    # keep drawing a few extra candidates for probing
                    if len(cands) >= 1 + extra_candidates:
                        break

            if is_stop:
                print(f'\n=== DIVERGENCE CALL  seed {seed}  {sc.name}  n={n_tr} ===')
                print(f'  current code accepted candidate #{accepted_idx} '
                      f'({accepted_idx} rejection(s) before it)')
                for j, (x, state_after, acc) in enumerate(cands):
                    g = clone_gen(rng)
                    g.bit_generator.state = state_after
                    t1j, tdj = tvla_stat(shat, sc, n_tr, g, x)
                    d = describe(x)
                    mark = 'ACC' if acc else 'rej'
                    print(f'  cand#{j} [{mark}] t1={t1j:9.6f} td={tdj:9.6f} '
                          f"ntt_zeros={d['ntt_zeros'] or '-'} raw_zeros={d['raw_zeros'] or '-'} "
                          f"cx[0]={d['target_cx0']}")
                    if abs(t1j - released['t1']) < 1e-9:
                        print(f'      >>> MATCHES RELEASED t1={released["t1"]}')
                    if abs(tdj - released['td']) < 1e-9 and tdj == tdj:
                        print(f'      >>> MATCHES RELEASED td={released["td"]}')
                # current-code value for reference
                g = clone_gen(rng)
                g.bit_generator.state = cands[accepted_idx][1]
                t1c, tdc = tvla_stat(shat, sc, n_tr, g, cands[accepted_idx][0])
                print(f'  current-code value:  t1={t1c:9.6f} td={tdc:9.6f} '
                      f'(corrected csv: t1={released["t1_corr"]:.6f})')
                return out

            # normal path: consume exactly as S.tvla does
            fixed_c1 = cands[accepted_idx][0]
            g = clone_gen(rng)
            g.bit_generator.state = cands[accepted_idx][1]
            t1, td = tvla_stat(shat, sc, n_tr, g, fixed_c1)
            # keep the real rng in step with S.tvla's consumption
            S.simulate_traces(ntt, shat, n_tr // 2, sc, 1.0, rng, fixed_c1=fixed_c1)
            S.simulate_traces(ntt, shat, n_tr // 2, sc, 1.0, rng, fixed_c1=None)
            out.append(dict(seed=seed, scenario=sc.name, n=n_tr, t1=t1, td=td,
                            rejections=accepted_idx))
            print(f'  seed {seed} {sc.name:10s} n={n_tr:5d} t1={t1:9.6f} '
                  f'td={td:9.6f} rejections={accepted_idx}', flush=True)
    return out


REL = {
    (1, 'MASK2_SHUF', 2000): dict(t1=3.057624, td=3.461670, t1_corr=3.268996),
    (2, 'SHUFFLE', 8000):    dict(t1=3.360239, td=float('nan'), t1_corr=4.224286),
}

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if which in ('1', 'both'):
        print(f'--- replaying seed 1 up to MASK2_SHUF/2000 ---', flush=True)
        replay(1, 'MASK2_SHUF', 2000, REL[(1, 'MASK2_SHUF', 2000)])
    if which in ('2', 'both'):
        print(f'--- replaying seed 2 up to SHUFFLE/8000 ---', flush=True)
        replay(2, 'SHUFFLE', 8000, REL[(2, 'SHUFFLE', 8000)])
