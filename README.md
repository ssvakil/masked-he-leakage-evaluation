# Masked HE leakage evaluation

Replication package for **"Reconsidering Peak Correlation as a Security Metric
for Masked Homomorphic Encryption Implementations"** — S. S. Vakil,
Y. Farjami, University of Qom.

The paper argues that a peak correlation reported at a fixed trace budget is
insufficient as a standalone security metric, and supplies the missing numbers
for BFV. This repository carries the artefact in two layers:

- **`masked-he-leakage-evaluation/`** — the original-submission artefact
  (v1.0): leakage harness, ELMO project, campaign data, figures and paper
  source. Also preserved byte-identically as
  `masked-he-leakage-evaluation.tar.gz`, which is the form the Data
  Availability statement of the original submission refers to.
- **`revision/`** — the journal-revision supplement (v2.3): the corrected
  twenty-seed campaign, the null experiment, the traces-to-detection refits,
  the practical-scale replication, the harness fault-6 patch, and the
  verification scripts. It extends the v1.0 layer; its README documents the
  round-2 corrections and where every number in the response letter comes
  from.

The revision scripts locate the v1.0 layer through their default relative
path (`../masked-he-leakage-evaluation`, overridable via the `REPO_ROOT`
environment variable), which is exactly where the expanded checkout sits in
this repository — no setup is needed beyond cloning.

## Quick start

```
pip install -r requirements.txt
python3 masked-he-leakage-evaluation/code/sca_bfv.py --self-test  # base harness
python3 revision/scripts/verify_data.py                            # paper numbers vs CSVs
python3 revision/scripts/table3_stats.py                           # Table 3 statistics
python3 revision/scripts/final_table_values.py                     # final table values
python3 revision/scripts/make_figures.py                           # Figures 1, 2, 4
```

The harness self-test checks the NTT against schoolbook negacyclic
multiplication and the analytic order-d predictor against a Monte-Carlo
estimate. The BFV correctness block also demonstrates, on purpose, that the
paper's Section 3.5 plaintext-slot blinding does not preserve exact
decryption while the rerandomised variant does. `verify_data.py` reconciles
the paper's headline numbers against the released CSVs (including the
167.8 vs 201.1 and 29.4 vs 27.64 provenance). No figure in this repository
is meaningful if these fail. The heavier replay scripts
(`corrected_campaign.py`, `analysis_null.py`, `campaign_practical_scale.py`,
`verify_prefault5_replay.py`) re-run measurement campaigns and take minutes
to hours; their outputs are already committed under `revision/data/`.

## Layout

```
masked-he-leakage-evaluation/          v1.0 artefact (code, elmo, data, figures, paper)
revision/                              v2.3 supplement (data, scripts, figures, patch)
.github/workflows/ci.yml               CI: self-test + verification scripts on every push
CITATION.cff                           citation metadata (this repository, v1.1.0)
verifiable-rating-aggregation.tar.gz   artefact of a companion paper (README preserved
                                       as verifiable-rating-aggregation.README.md)
```

## Harness fault history — six faults, all documented

Each fault produced a confident but wrong answer before the data contradicted
it. They are recorded because they bound what the results mean.

1. **ELMO: TVLA partitioned on the public input** (see
   `masked-he-leakage-evaluation/README.md`).
2. **ELMO: trusted the tool's built-in leaky-instruction count.**
3. **ELMO: unequal execution length between the two groups.**
4. **ELMO: compiler constant folding across the two builds.**
5. **`sca_bfv.py`: degenerate TVLA fixed input** (NTT zero coefficient) made
   a column carry no leakage and the statistic explode; rejected at draw time
   since. Root cause of the sixteen divergent TVLA entries in the released
   `full20.csv` — full analysis in `revision/README.md` section 2.
6. **`sca_bfv.py`: zero-variance guard** amplified the float32 centring
   residue of the constant prediction column into spurious correlations of
   12–759 at attack orders ≥ 2. Fixed by the patch in
   `revision/sca_bfv_fault6.patch`; see `revision/README.md` section 1.

## Known limitations

Stated in the v1.0 README and unchanged by the revision: **simulation, not
measurement** (ELMO is calibrated against real Cortex-M0/M3 measurements but
is still not a device); **multi-trace adversary only** (single-trace attacks
that have actually broken HE libraries are outside the threat model, and
traces-to-detection says nothing about them); **one compilation, one core,
`-Os`**. The practical-scale replication of the revision is likewise within
the simulator's leakage model, as the response letter states.

## Citation

See `CITATION.cff`.

## License

MIT, see `LICENSE`.
