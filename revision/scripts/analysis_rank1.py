#!/usr/bin/env python3
"""Analysis C (R2.3): the persistent rank-1 phenomenon in second-order CPA.

Replays the exact rng stream of the released 20-seed campaign for MASK_d2 at
n=20000, runs the second-order CPA, and identifies which hypothesis outranks
the correct one, why, and with what margin.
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
H2 = S.order_d_predictor(HW, 2)
SC_NONE = [x for x in S.SCENARIOS if x.name == 'NONE'][0]
SC_D2 = [x for x in S.SCENARIOS if x.name == 'MASK_d2'][0]
BUDGETS = [500, 2000, 8000, 20000]


def cpa_full(combined, chat1, target_k, predictor, true_g):
    """Same as S.cpa but returns the top hypotheses, their slots and values."""
    n_tr, n_slots = combined.shape
    T = combined - combined.mean(axis=0, keepdims=True)
    T /= (T.std(axis=0, keepdims=True) + 1e-12)
    T = T.astype(np.float32)
    c = chat1[:, target_k].astype(np.int64)
    best = np.empty(Q, dtype=np.float32)
    bslot = np.empty(Q, dtype=np.int64)
    for lo in range(0, Q, 256):
        hi = min(lo + 256, Q)
        g = np.arange(lo, hi, dtype=np.int64)
        v = (c[:, None] * g[None, :]) % Q
        H = predictor[v].astype(np.float32)
        H -= H.mean(axis=0, keepdims=True)
        H /= (H.std(axis=0, keepdims=True) + 1e-12)
        r = np.abs(H.T @ T) / n_tr
        best[lo:hi] = r.max(axis=1)
        bslot[lo:hi] = r.argmax(axis=1)
    top = np.argsort(-best)[:10]
    return best, bslot, top


def population_spectrum(shat0):
    """rho_pop(g) = Corr_c(h2(c g), h2(c shat0)) for the structural rivals."""
    c = np.arange(Q, dtype=np.int64)
    base = H2[(c * shat0) % Q]
    base = base - base.mean()
    nb = np.linalg.norm(base)
    out = {}
    for label, g in (('shat', shat0),
                     ('2*shat', (2 * shat0) % Q),
                     ('shat/2', (shat0 * pow(2, -1, Q)) % Q),
                     ('-shat', (-shat0) % Q),
                     ('4*shat', (4 * shat0) % Q),
                     ('shat/4', (shat0 * pow(4, -1, Q)) % Q)):
        v = H2[(c * g) % Q]
        v = v - v.mean()
        out[label] = float(v @ base / (np.linalg.norm(v) * nb))
    return out


def asymptotic_mc(shat0, n=int(2e6), seed=4242):
    """Monte-Carlo the asymptotic second-order correlations (slot 0 only)."""
    rng = np.random.default_rng(seed)
    c1 = rng.integers(0, Q, size=n)
    r = rng.integers(0, Q, size=n)
    z1 = (c1 * r) % Q
    z2 = (c1 * ((shat0 - r) % Q)) % Q
    X1 = HW[z1] + rng.normal(0, 1.0, n)
    X2 = HW[z2] + rng.normal(0, 1.0, n)
    C = (X1 - X1.mean()) * (X2 - X2.mean())
    C = (C - C.mean()) / C.std()
    res = {}
    for label, g in (('shat', shat0),
                     ('2*shat', (2 * shat0) % Q),
                     ('shat/2', (shat0 * pow(2, -1, Q)) % Q),
                     ('-shat', (-shat0) % Q),
                     ('4*shat', (4 * shat0) % Q)):
        P = H2[(c1 * g) % Q]
        P = (P - P.mean()) / P.std()
        res[label] = float((P * C).mean())
    return res


def replay_seed(seed):
    """Replay the campaign rng stream and capture MASK_d2 traces at n=20000."""
    rng = np.random.default_rng(1000 + seed)
    s = rng.integers(-1, 2, size=N, dtype=np.int64)
    shat = ntt.forward(s % Q)
    for sc in (SC_NONE, SC_D2):
        for n_tr in BUDGETS:
            tr, chat1, _ = S.simulate_traces(ntt, shat, n_tr, sc, 1.0, rng)
            if sc is SC_D2 and n_tr == 20000:
                return shat, tr, chat1
            S.tvla(ntt, shat, n_tr, sc, 1.0, rng)  # advance rng exactly as run()
    raise RuntimeError


def main(nseeds=20, quick=False):
    rows = []
    for seed in range(nseeds):
        shat, tr, chat1 = replay_seed(seed)
        true_g = int(shat[0])
        comb = S.combine(tr, 2)
        best, bslot, top = cpa_full(comb, chat1, 0, H2, true_g)
        win = int(top[0])
        rel = (win * pow(true_g, -1, Q)) % Q if true_g != 0 else -1
        rank = int((best > best[true_g]).sum())
        row = dict(seed=seed, true=true_g, rank=rank,
                   rho_true=float(best[true_g]),
                   winner=win, rho_win=float(best[win]), win_slot=int(bslot[win]),
                   win_over_true=rel,
                   margin=float(best[win] - best[true_g]))
        # where do the structural rivals sit?
        for lab, g in (('r_2s', (2 * true_g) % Q), ('r_half', (true_g * pow(2, -1, Q)) % Q),
                       ('r_neg', (-true_g) % Q)):
            row[lab + '_rho'] = float(best[g])
            row[lab + '_rank'] = int((best > best[g]).sum())
        rows.append(row)
        print(f'seed {seed:2d}: true={true_g:4d} rank={rank} rho_true={best[true_g]:.4f} | '
              f'winner={win:4d} rho_win={best[win]:.4f} slot={bslot[win]} '
              f'winner/true={rel:4d} margin={best[win]-best[true_g]:+.4f} | '
              f'2s: rho={best[(2*true_g)%Q]:.4f} rank={int((best>best[(2*true_g)%Q]).sum())} '
              f'half: rho={best[(true_g*pow(2,-1,Q))%Q]:.4f} rank={int((best>best[(true_g*pow(2,-1,Q))%Q]).sum())}',
              flush=True)
        if quick and seed >= 2:
            break
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA, 'analysis_rank1.csv'), index=False)

    print('\n--- summary ---')
    print(f'rank of correct: {df["rank"].tolist()}')
    print(f'winner/true multiplier across seeds: {df["win_over_true"].tolist()}')
    print(f'winner slot: {df["win_slot"].tolist()}')
    print(f'winners at slot 0: {(df.win_slot == 0).sum()}/{len(df)}')

    # population spectrum + asymptotics for the first seed's secret
    shat0 = int(df.iloc[0]['true'])
    print(f'\n--- population spectrum (shat={shat0}) ---')
    for k, v in population_spectrum(shat0).items():
        print(f'  {k:8s} rho_pop={v:+.4f}')
    print(f'\n--- asymptotic MC correlations (n=2e6, shat={shat0}) ---')
    for k, v in asymptotic_mc(shat0).items():
        print(f'  {k:8s} rho_asymp={v:+.4f}')


if __name__ == '__main__':
    quick = '--quick' in sys.argv
    main(nseeds=3 if quick else 20, quick=quick)
