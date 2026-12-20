# Verifiable rating aggregation# JCS-26-0644 Revision - New Data, Scripts and Harness Patch (v2.3)

This bundle contains every new measurement and analysis produced for the
revision of "Reconsidering Peak Correlation as a Security Metric for Masked
Homomorphic Encryption Implementations", plus the patch fixing harness
fault 6. It is the supplementary artefact accompanying the resubmission:
it is not self-contained, but extends the original submission (the public
repository ssvakil/masked-he-leakage-evaluation, file
`masked-he-leakage-evaluation.tar.gz`), on whose harness the scripts build
(they locate it through the `REPO_ROOT` environment variable, default
`../masked-he-leakage-evaluation`). The bundle is intended to be merged
into that repository and released as tag `v1.1` upon acceptance.

**Round-2 corrections in this version of the bundle** (found by an
independent verification pass over every number; all reproducible from the
files below):

1. `corrected_full20.csv` is now the 640 **unique** rows. The raw replay had
   800 rows because an inner loop iterated order 1 twice for the two
   single-share scenarios (`for order in (1, sc.shares)` duplicates order 1
   when `shares == 1`), appending the NONE/order-1 and SHUFFLE/order-1
   blocks twice - 160 exact duplicate rows. `corrected_campaign.py` is
   fixed and asserts 640 unique rows on rerun.
2. The d=4 traces-to-detection fit no longer double-counts the fourteen
   released points (`analysis_fits.py` previously concatenated
   `ct[ct.d == 4]` into `ct` a second time). The fit uses the 21 unique
   points: exponent 0.21, R^2 = 0.85, TTD = 6.9e4 [5.2e4, 1.0e5] (the
   duplicate-weighted fit had given 8.0e4, 0.20, R^2 = 0.82). A seed-level
   **cluster bootstrap** is computed alongside the point-level bootstrap
   (columns `lo_cluster`/`hi_cluster` of `analysis_ttd_fits.csv`).
3. `make_figures.py` reads the TTD bars from `analysis_ttd_fits.csv`
   instead of hard-coding them, uses the deduplicated TVLA concat (Fig 2's
   d=4 error bars were computed over duplicated points), and reads the
   corrected campaign for Fig 1.
4. All scripts use portable paths: the package root (this directory) is
   resolved relative to `scripts/`, and the v1.0 repository checkout is
   taken from the `REPO_ROOT` environment variable if set, else
   `../masked-he-leakage-evaluation`. No absolute local paths remain.
5. The sigma=8 dispersion quote is the sample SD over three seeds
   (4.04 +- 0.25), and the sigma=8 sqrt-model crossing is 3.4e4 (not
   4.5e4; see `campaign_sigma_seeds.csv`).

## 1. Harness patch (fault 6) - apply to code/sca_bfv.py

In `cpa()`, the zero-variance guard amplified the float32 centring residue of
the constant prediction column (hypothesis g = 0, whose prediction is the
constant h_d(0)) into spurious correlations of 12-759 at attack orders
d >= 2. At first order HW(0) = 0 exactly, so the defect was inert there.

Apply `sca_bfv_fault6.patch` (unified diff), or replace in `cpa()`:

    -        H = predictor[v].astype(np.float32)
    -        H -= H.mean(axis=0, keepdims=True)
    -        H /= (H.std(axis=0, keepdims=True) + 1e-12)
    +        H = predictor[v].astype(np.float32)
    +        H -= H.mean(axis=0, keepdims=True)
    +        sd = H.std(axis=0, keepdims=True)
    +        ok = (sd > 0).astype(np.float32)   # fault 6: constant prediction (g=0, d>=2)
    +        H = H / (sd + 1e-12) * ok          # -> correlation 0, not amplified residue

Also note for campaign.py: `tvla_batched` centres each group before the
t-test, which at d = 1 removes the fixed-versus-random mean difference the
test detects; the released campaign_tvla.csv d=1 rows are therefore all
zero. Use `S.tvla` for d = 1 (re-run provided: data/campaign_tvla_d1.csv).

## 2. Root cause of the 16 divergent TVLA entries in released full20.csv (fault 5)

The released `full20.csv` is the concatenation of four five-seed batches
(`full.csv` seeds 0-4, `b5`, `b10`, `b15`). The first batch predates the
fault-5 fix (draw-time rejection of degenerate TVLA fixed inputs, i.e. inputs
whose NTT has a zero coefficient). At two TVLA calls in that batch the drawn
fixed input was degenerate:

  - seed 1, MASK2_SHUF, n=2000: one NTT zero (position 45)
  - seed 2, SHUFFLE,    n=8000: two NTT zeros (positions 7 and 127)

The pre-fix code used those inputs; the fixed code rejects and redraws, which
shifts the shared RNG stream by one draw for the remainder of the two
affected seeds. That is why exactly **16 TVLA entries** (and 13 later attack
values) differ and nothing else does. Shuffling dispersed the zero column
across time slots, so the released statistics looked ordinary - unlike the
|t| = 263 that exposed fault 5 in the un-shuffled validation run.

Row-level accounting, for the record: the raw corrected replay produced 800
rows, of which 160 were exact duplicates of the double-run block described
above; two of the 16 affected entries lie inside that block, which is why an
earlier draft of the documentation said "18 rows". The released
`corrected_full20.csv` (640 unique rows) reproduces the released TVLA
columns to float identity in **624/640 rows**; the 16 exceptions are the
fault-5 entries above.

Proof: `scripts/verify_prefault5_replay.py` replays seeds 1 and 2 under
pre-fix semantics and reproduces every released row of both seeds (t1, td to
1e-14; rho_correct to 6e-8, i.e. float32 rounding). The candidate-draw level
evidence is printed by `scripts/debug_shuffle_origin.py`. The corrected
campaign (`data/corrected_full20.csv`) supersedes `full20.csv`.

## 3. New data files (data/)

| file | what it is | seeds / budgets |
|---|---|---|
| corrected_full20.csv | the released 20-seed campaign replayed with the fault-6 fix, deduplicated to its 640 unique rows; TVLA columns reproduce full20.csv to float identity in 624/640 rows (the 16 exceptions root-caused above) | 20 seeds x 4 budgets x all scenarios |
| analysis_null.csv | null-reference campaign: pure-noise traces, first-order CPA search, both peak statistics | 20 seeds x 4 budgets |
| analysis_corrected_cpa.csv | exact-rng replay of MASK_d2, first- and second-order CPA with the fix (the source of the corrected success rates 1/20, 15/20, 20/20, 20/20) | 20 seeds x 4 budgets |
| campaign_tvla_d1.csv | re-run d=1 order-matched TVLA (S.tvla path; the released rows were zeros) | 3 seeds x 6 budgets (2e3..2e5) |
| campaign_tvla_d4ext.csv | d=4 extension beyond the submitted campaign (with seed 2 at 1e5) | 3 seeds at 2e5 and 4e5 |
| campaign_sigma_seeds.csv | per-seed reproduction of the sigma sweep (sigma_sweep.py rng scheme); means/stds match campaign_sigma.csv | 3 seeds, d=2,3 x sigma 1,2,4,8 x 3 budgets |
| analysis_ttd_fits.csv | all traces-to-detection fits: fixed sqrt and free-exponent models, point-level AND seed-cluster bootstrap CIs, R^2, n_max. d=4 uses the 21 unique points (TTD 6.9e4 [5.2e4, 1.0e5]) | d=1..4, sigma 1..8 |
| campaign_practical_scale.csv | intermediate-scale replication of the headline experiment at N=1024, q=12289 with the fixed harness: NONE ord1 10/10; MASK_d2 ord1 0/10 (median rank 6742/12289, rho_correct 0.0239+-0.0026, rho_best 0.0379+-0.0011); MASK_d2 ord2 10/10 (rho 0.1159+-0.0061, median rank 0); pure-noise null rho_best 0.0383+-0.0018; TVLA |t1| 3.55+-0.27, |td| 37.35+-4.62 (all mean +- SD, 10 seeds); ghost runner-up 2s/-s/s/2 in every seed | 10 seeds, n=2e4, sigma=1 |

(All +- in this README section are mean +- SD as stated; Table 3 and the
abstract of the paper use 95% CIs and say so.)

## 4. Analysis scripts (scripts/)

All scripts resolve the package root relative to their own location and the
v1.0 repository from `REPO_ROOT` (default `../masked-he-leakage-evaluation`).

- verify_data.py - reconciles every number in the submitted paper against the released CSVs (source of the 167.8 vs 201.1 and 29.4 vs 27.64 provenance)
- analysis_null.py - the null experiment (Response, R1.1)
- analysis_corrected.py, corrected_campaign.py - corrected CPA, exact-rng replay (R1.2, R2.3); corrected_campaign.py now emits the 640 unique rows and validates 624/640 float identity
- analysis_rank1.py, debug_rank1.py - the rank-1 investigation that found fault 6
- analysis_fits.py - TTD refits (deduplicated input, point-level + cluster bootstrap), d=1 re-run, d=4 extension, sigma per-seed reproduction, FWER numbers (R1.3). Campaign sections are skipped when their CSVs exist; pass `--rerun` to force.
- make_figures.py - regenerates Figures 1, 2 and 4 (Fig 4 from analysis_ttd_fits.csv)
- debug_shuffle_origin.py, verify_prefault5_replay.py - the fault-5 root-cause investigation and proof (see section 2)
- campaign_practical_scale.py - the intermediate-scale replication (Response, R2.4; data/campaign_practical_scale.csv)
- table3_stats.py, final_table_values.py, check_followup.py, debug_divergence.py - supporting checks

## 5. Where the numbers in the response letter come from

- Null statistics at 2e4, reported per condition (pure noise: correct-hypothesis peak 0.020 +- 0.003, observed range [0.016, 0.028]; full-search peak 0.035 +- 0.002, observed range [0.032, 0.039]. Order-1 attack on the masked target: correct-hypothesis 0.020 +- 0.003, range [0.015, 0.026]; full-search 0.034 +- 0.002, range [0.031, 0.038]. At 500 traces both conditions round to 0.13 +- 0.02 and 0.21 +- 0.01. KS/MWU p >= 0.31 at every budget and statistic): analysis_null.csv, analysis_corrected_cpa.csv
- Corrected second-order results (4.89/9.47/18.79/27.64; ranks 899/0/0/0; 1/20, 15/20, 20/20, 20/20): analysis_corrected_cpa.csv (= Table 3)
- Ghost spectrum (0.41 / 0.36 / 0.25; runner-up 2s, s/2, -s in 19/20 at 2e4; ratio 0.42 [0.34, 0.47]): analysis_rank1.py output + corrected_full20.csv
- TTD table (8.5 / 805 / 1.1e4 / 6.9e4 with CIs and brackets; d=4 on the 21 unique points, exponent 0.21, R^2 = 0.85; cluster bootstrap [6.1e4, 8.6e4] at d=4): analysis_ttd_fits.csv (= Table 5)
- d=4 extension values (5.97 +- 0.35 at 2e5; 7.66 +- 0.40 at 4e5; sample SD, 3 seeds): campaign_tvla_d4ext.csv
- sigma sweep (sigma=2: 1.3e3 [7.0e2, 2.0e3]; sigma=4: 8.0e3 [4.0e3, 1.1e4]; sigma=8: 4.04 +- 0.25 at 5e4, crossing range 3.4e4 sqrt-model to 1.2e5 free-model): campaign_sigma_seeds.csv
- 167.8 (full.csv seeds 0-4) vs 201.1 +- 12.1 (full20.csv, 20 seeds); 29.4 vs 27.64 +- 1.94: verify_data.py
- 624/640 float-identity reproduction: corrected_campaign.py validation block
- Practical-scale numbers (10/10; 0/10 rank 6742; 0.024 vs 0.026 floor; 0.038 vs 0.040 naive bound; KS 0.42 / MWU 0.52; 3.5/37; ghosts 10/10): campaign_practical_scale.csv
- 16-entry root cause (one/two NTT zeros; pre-fix replay reproduces 40+40 rows): verify_prefault5_replay.py

Bibliography: every entry of the revised manuscript (34) was verified against
a primary or authoritative source; see SOURCE_VERIFICATION.md.

## 6. Repository release checklist (to be executed upon acceptance)

The public repository (ssvakil/masked-he-leakage-evaluation) currently
carries the original submission as `masked-he-leakage-evaluation.tar.gz` and
has **no tags yet**; the manuscript's Data Availability statement says so,
and the supplementary archive accompanying the resubmission is the
authoritative artefact until the merge. Upon acceptance:

1. Unpack this archive's `data/` and `scripts/` into the repository (data
   files into `data/`, scripts into `code/`), apply the fault-6 patch, and
   re-run the self-tests.
2. Replace data/full20.csv with corrected_full20.csv (or keep both with a
   README note that full20.csv's first batch predates the fault-5 fix and
   its rho_best column is invalid at attack orders >= 2).
3. The released batch CSVs' rho_best column is invalid at attack orders >= 2
   (values > 1); regenerate those files with the fix.
4. Regenerate the repository README fault list (five -> six faults; add the
   fault-5 root cause of the 16 shuffle entries from section 2).
5. Commit and tag `v1.1`; the supplementary archive accompanying the
   resubmission is byte-identical to the tagged state.

Note on scope: this bundle contains the *revision's* new data, scripts and
patch. The base harness, the ELMO project and the original campaign files
remain in the original repository checkout; the two together form the
complete artefact.


Replication package for **"Privacy-Preserving and Verifiable Product Rating
Aggregation Using Threshold Homomorphic Encryption with Distributed Key
Generation"** — S. S. Vakil, Y. Farjami, University of Qom.[Uploading README.md…]()


Threshold Paillier with dealerless key generation, blind-RSA tokens, an
OR-based range proof over `{1..5}`, and publicly verifiable partial
decryption. Everything here is implemented, self-tested and measured.

## Quick start

```
pip install -r requirements.txt        # numpy, pandas, scipy, matplotlib, gmpy2
python3 code/ratingagg.py --self-test  # run this first
python3 code/dkg.py      --self-test
```

Nothing else in this repository means anything if the self-tests fail. They
check homomorphic addition, threshold reconstruction against centralised
decryption, rejection of a tampered partial decryption, rejection of an
out-of-domain rating, blind-signature round-trip, and — in `dkg.py` — that the
distributed product reconstructs and that the biprimality test accepts a
biprime and rejects a non-biprime.

## Layout

```
code/       implementation and measurement scripts
data/       every JSON the paper's numbers come from
figures/    the five figures, vector PDF and 600-dpi PNG
paper/      LaTeX source, bibliography, compiled PDF
proverif/   symbolic model  (SEE THE WARNING BELOW)
```

## Reproducing the results

| Result in the paper | Command | Data |
|---|---|---|
| Per-operation costs (Table 3) | `python3 code/ratingagg.py --bits 2048 3072` | `data/bench.json` |
| Committee-size scaling (Table 5) | `python3 code/auth_sweep.py` | `data/auth_sweep.json` |
| Dealerless setup (Table 6) | `python3 code/dkg.py --parties 3 5 9 --prime-bits 128 256 --helper-bits 1024` | `data/dkg_small.json` |
| " (512-bit row) | `python3 code/dkg.py --parties 3 9 --prime-bits 512 --helper-bits 2048` | `data/dkg_512.json` |
| End-to-end validation (Table 7) | `python3 code/e2e.py` | `data/e2e.json` |
| Figures | `python3 code/pfigs.py && python3 code/dkgfig.py` | `figures/` |

Build the paper with `bash paper/build.sh`. A single `pdflatex` pass always
reports undefined citations; four steps are required and the script runs them.

## Environment

All timings were taken on an Intel Xeon at 2.10 GHz with **one** available
core, 3.9 GB RAM, Linux 6.18, Python 3.12.3, gmpy2 2.3.1. Absolute numbers
will differ on your machine; the composition of a round should not.

## Known limitations, stated because they bound the claims

- **Single core.** Multi-core figures in the paper are arithmetic projections,
  not measurements, and are labelled as such.
- **Dealerless generation is semi-honest.** The zero-knowledge layer that
  makes Boneh–Franklin robust against a malicious party is not implemented, so
  the reported setup cost is a lower bound.
- **The 2048-bit generation was not run to completion.** Its cost is a
  projection from a measured per-candidate cost and an analytic candidate
  count of about 1.26e5.
- **Python.** Absolute constants would change in C; the 99.9% share of the
  round taken by proof verification is a ratio and should not.
- **`data/` records what each run measured but earlier versions of `dkg.py`
  did not record the helper modulus used.** It does now. If you compare
  against an older JSON, check which helper modulus produced it — two runs at
  different helper sizes are not comparable, and mixing them once put two
  contradictory tables into a draft of this paper.

## ⚠ The ProVerif model is out of date

`proverif/` is a placeholder. The model in the submitted analysis encodes
**blind Schnorr**, and the protocol now uses **blind RSA with a one-time
key**, after the ROS attack made the former unsound. Update the model before
publishing this repository, or remove the directory and say in the paper that
the model accompanies the earlier design.

## Three flaws the symbolic analysis did not find

Recorded because they are the paper's methodological point and because anyone
building on this should look for the same class of problem:

1. **Blind Schnorr under concurrency.** Broken by the ROS attack
   (Benhamouda et al., EUROCRYPT 2021). Abe–Okamoto is broken by the same
   result and is not a repair; we use blind RSA.
2. **A long-term signing key on the submission.** Verifying it requires the
   buyer's public key to travel with the rating, which destroys the
   unlinkability the blind token exists to provide. Replaced by a one-time key
   certified by the token.
3. **Per-authority ledgers.** With a freely chosen authority, one token can be
   spent once per authority. The handling authority is now fixed by
   `k = H(sigma) mod n`, so a local ledger suffices and no consensus is needed.

All three turn on multiplicity — of sessions, of identifiers, of replicas of a
state the model treats as one — which is exactly what a symbolic abstraction
discards.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
