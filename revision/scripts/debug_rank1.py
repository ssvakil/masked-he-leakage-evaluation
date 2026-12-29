#!/usr/bin/env python3
"""Debug the g=0 winner: inspect H (constant prediction) and T at the winning slot."""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import sys
import numpy as np

sys.path.insert(0, os.path.join(REPO, 'code'))
import sca_bfv as S
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_rank1 import replay_seed, H2, Q

shat, tr, chat1 = replay_seed(0)
true_g = int(shat[0])
comb = S.combine(tr, 2)
n_tr, n_slots = comb.shape
print(f'n_tr={n_tr}, n_slots={n_slots}, true_g={true_g}')

T = comb - comb.mean(axis=0, keepdims=True)
T_std = T.std(axis=0)
T /= (T_std + 1e-12)
T = T.astype(np.float32)

# g = 0 prediction column
c = chat1[:, 0].astype(np.int64)
v0 = (c * 0) % Q
H0 = H2[v0].astype(np.float32)
print(f'\nH0 (g=0 prediction): constant? {np.all(H0 == H0[0])}, value={H0[0]}')
H0c = H0 - H0.mean()
print(f'H0 centred: max|.|={np.abs(H0c).max():.3e}, std={H0c.std():.3e}')
H0n = H0c / (H0c.std() + 1e-12)
print(f'H0 normalised: min={H0n.min():.3e}, max={H0n.max():.3e}, ||H0n||={np.linalg.norm(H0n):.2f} (sqrt(n)={np.sqrt(n_tr):.2f})')

# where is T's std degenerate?
print(f'\nT std per slot (before normalisation): min={T_std.min():.3e} at slot {T_std.argmin()}, '
      f'median={np.median(T_std):.3e}')
small = np.where(T_std < 1e-6)[0]
print(f'slots with std < 1e-6: {small.tolist()}')
for k in small.tolist()[:5]:
    col = comb[:, k]
    print(f'  slot {k}: combined unique values={np.unique(col)[:6]} (n_unique={len(np.unique(col))}), '
          f'T_std={T_std[k]:.3e}')
    print(f'    share values at this slot: shat[{k}]={shat[k]}')

# reproduce r for g=0
r0 = np.abs(H0n @ T) / n_tr
print(f'\nr(g=0) per slot: max={r0.max():.4f} at slot {r0.argmax()}')
top5 = np.argsort(-r0)[:5]
for k in top5:
    print(f'  slot {k}: r={r0[k]:.4f}, T_std={T_std[k]:.3e}')

# what does the raw (unnormalized-centred) correlation look like at the top slot?
k = int(r0.argmax())
print(f'\nAt slot {k}: T column min/max = {T[:,k].min():.3e}/{T[:,k].max():.3e}, '
      f'||T_k||={np.linalg.norm(T[:,k]):.3e}')
num = np.abs(H0n @ T[:, k])
print(f'|H0n . T_k| = {num:.3e};  r = num/n = {num/n_tr:.4f}')
print(f'H0n . T_k / (||H0n||*||T_k||) = {num/(np.linalg.norm(H0n)*np.linalg.norm(T[:,k])):.6f}')

# check: how many distinct values does the combined column have at that slot?
print(f'\ncombined[:,{k}] unique count: {len(np.unique(comb[:, k]))} of {n_tr}')
print(f'traces share samples at slot {k}: share0 uniq={len(np.unique(tr[:,k,0]))}, '
      f'share1 uniq={len(np.unique(tr[:,k,1]))}')
print(f'shat[{k}] = {shat[k]}')
