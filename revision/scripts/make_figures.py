#!/usr/bin/env python3
"""Regenerate Figures 1, 2 and 4 for the revision (Fig 3 unchanged).

Fig 1 (fig2_noise_floor): peak |rho| vs n - corrected framing:
  - three campaign curves (correct-hypothesis peak, 20-seed means)
  - null band from the pure-noise experiment (20 seeds)
  - global search peak curve for the failed d=2 first-order attack
  - both analytic floors: sqrt(2 ln T)/n (T=128 samples) and
    sqrt(2 ln(|H|*T))/n (full search), plus the illustrative 0.017 line.
Fig 2 (fig1_tvla_order): order-matched TVLA vs n for d=1..4 with seed error bars.
Fig 4 (fig4_ttd): traces to detection with bootstrap 95% CIs.

Round-2 fixes:
  - the TVLA concat previously double-counted the released d=4 rows (the
    `d4_rel` block is already inside the released file), which biased the
    d=4 mean/error bars of Fig 2; the concat now deduplicates on
    (d, sigma, n, seed);
  - Fig 4 values are read from analysis_ttd_fits.csv instead of being
    hard-coded;
  - Fig 1 campaign curves read the corrected 20-seed campaign
    (corrected_full20.csv, 640 unique rows) rather than the released
    full20.csv; the plotted scenarios/orders are byte-identical between the
    two files, so the curves are unchanged.
"""
# --- portable paths (round-2 fix) -------------------------------------
import os
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.environ.get('REPO_ROOT',
                      os.path.join(PKG, '..', 'masked-he-leakage-evaluation'))
DATA = os.path.join(PKG, 'data')
# ----------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = os.path.join(PKG, 'figures')
os.makedirs(OUT, exist_ok=True)

Q, T = 3329, 128
BUD = [500, 2000, 8000, 20000]

# ---------------------------------------------------------------- Fig 1
f20 = pd.read_csv(os.path.join(DATA, 'corrected_full20.csv'))
null = pd.read_csv(os.path.join(DATA, 'analysis_null.csv'))
corr = pd.read_csv(os.path.join(DATA, 'analysis_corrected_cpa.csv'))

curves = {
    'unprotected, 1st order (converged)': ('NONE', 1),
    'd= 2 attacked at 1st order (failed)': ('MASK_d2', 1),
    'd= 3 attacked at 3rd order (failed)': ('MASK_d3', 3),
}
fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
for lab, (sc, od) in curves.items():
    y = [f20[(f20.scenario == sc) & (f20.attack_order == od) &
             (f20.n_traces == n)].rho_correct.mean() for n in BUD]
    ax.plot(BUD, y, 'o-', label=lab)

# null band: pure-noise correct-hypothesis peak, mean and range
nm = null.groupby('n')['rho_correct'].agg(['mean', 'min', 'max']).reindex(BUD)
ax.fill_between(BUD, nm['min'], nm['max'], color='0.75', alpha=.5,
                label='null range, no true correlation (20 seeds)')
ax.plot(BUD, nm['mean'], '--', color='0.35', lw=1,
        label='null mean (pure noise)')

# global search peak for the failed first-order attack on d=2
gb = corr[(corr.order == 1)].groupby('n')['rho_best'].mean().reindex(BUD)
ax.plot(BUD, gb, 's--', label='d= 2, 1st order: peak of full search '
        '($3329{\\times}128$ tests)')

n = np.geomspace(400, 30000, 200)
ax.plot(n, np.sqrt(2 * np.log(T)) / np.sqrt(n), ':', color='C3',
        label='floor $\\sqrt{2\\ln T}/\\sqrt{n}$  ($T=128$ samples)')
ax.plot(n, np.sqrt(2 * np.log(Q * T)) / np.sqrt(n), ':', color='C4',
        label='floor $\\sqrt{2\\ln(|H|\\,T)}/\\sqrt{n}$  (full search)')
ax.axhline(0.017, color='C1', lw=1.2, ls='-.',
           label='$\\rho=0.017$ reported as evidence of security')
ax.text(600, 0.0155, 'below the entire null range at $2{\\times}10^4$',
        fontsize=8, color='C1')

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('number of traces $n$')
ax.set_ylabel('peak $|\\rho|$')
ax.set_title('A small peak correlation is the noise floor, not security')
ax.grid(True, which='both', alpha=.3)
ax.legend(fontsize=7.5, loc='lower left')
fig.savefig(os.path.join(OUT, 'fig2_noise_floor.pdf'))
fig.savefig(os.path.join(OUT, 'fig2_noise_floor.png'), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig 2
d1 = pd.read_csv(os.path.join(DATA, 'campaign_tvla_d1.csv'))
ct = pd.read_csv(os.path.join(REPO, 'data', 'campaign_tvla.csv'))
d4e = pd.read_csv(os.path.join(DATA, 'campaign_tvla_d4ext.csv'))
ct = ct[~((ct.d == 1) | (ct.sigma != 1.0))]
# round-2 fix: dedup on the (d, sigma, n, seed) key - the released d=4 rows
# must not be counted twice
tv = pd.concat([d1, ct, d4e], ignore_index=True)
tv = tv.drop_duplicates(subset=['d', 'sigma', 'n', 'seed']).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
colors = {1: 'C0', 2: 'C1', 3: 'C2', 4: 'C3'}
for d in (1, 2, 3, 4):
    g = tv[tv.d == d].groupby('n')['max_t'].agg(['mean', 'std'])
    lab = 'd= 1 (unprotected), 1st order' if d == 1 else f'd= {d}, order-d test'
    ax.errorbar(g.index, g['mean'], yerr=g['std'], fmt='o-',
                capsize=3, color=colors[d], label=lab)
ax.axhline(4.5, color='k', ls='--', lw=1, label='detection threshold 4.5')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('number of traces $n$')
ax.set_ylabel('TVLA max $|t|$')
ax.set_title('Order-matched leakage detection vs masking order')
ax.grid(True, which='both', alpha=.3)
ax.legend(fontsize=8)
fig.savefig(os.path.join(OUT, 'fig1_tvla_order.pdf'))
fig.savefig(os.path.join(OUT, 'fig1_tvla_order.png'), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig 4
# round-2 fix: read the fits (deduplicated d=4) instead of hard-coding
fits = pd.read_csv(os.path.join(DATA, 'analysis_ttd_fits.csv'))
# main campaign rows only (18/21 points); the sigma-sweep refits have 9
fr = fits[(fits.sigma == 1.0) & (fits.model == 'free') &
          (fits.n_points >= 18)].sort_values('d')
ttd = fr.ttd.tolist()
lo = fr.lo.tolist()
hi = fr.hi.tolist()
x = np.arange(len(ttd))
fig, ax = plt.subplots(figsize=(6.0, 3.8), constrained_layout=True)
ax.bar(x, ttd, color='C0', alpha=.85,
       yerr=[np.array(ttd) - np.array(lo), np.array(hi) - np.array(ttd)],
       capsize=5, ecolor='C3')
for i, v in enumerate(ttd):
    lab = f'{v:.1f}' if v < 100 else f'{v:.2e}'
    ax.text(i, hi[i] * 1.35, lab.replace('e+0', 'e').replace('e+', 'e'),
            ha='center', fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(['d=1', 'd=2', 'd=3', 'd=4'])
ax.set_yscale('log')
ax.set_ylabel('traces to detection ($|t|=4.5$)')
ax.set_title('Each share buys trace complexity, not immunity ($\\sigma$= 1)')
ax.set_ylim(3, 1.2e6)
ax.grid(True, axis='y', which='both', alpha=.3)
fig.savefig(os.path.join(OUT, 'fig4_ttd.pdf'))
fig.savefig(os.path.join(OUT, 'fig4_ttd.png'), dpi=200)
plt.close(fig)

print('figures written to', OUT)
