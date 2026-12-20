# Reproducing the historical v1 analysis

The five notebooks are **results viewers**, not training notebooks. The
computational source is in `pipeline/`. The reviewed stage implementations
are distributed unchanged from the verified reproduction package; private
review packets, raw data, row-level outputs and private checkpoints are excluded.
The small `verify_partitions` utility supports a new local verification record.

## Inputs and environment

Obtain the original PaySim CSV separately from its dataset provider (see
[PaySim on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)).
Follow the dataset's applicable licence and attribution conditions. The code
licence does not grant rights to the data. The expected filename and exact
SHA-256 are in `pipeline/config.py`. Use a separate local directory for
all generated outputs, outside both the repository and the data directory.

The original full reproduction used Python 3.13.18 and the modelling package
versions specified in `pipeline/stage2_development.py` and the repository
dependency files. The modelling CLIs intentionally reject a different frozen
modelling environment. The separate Windows inference/viewer check used
Python 3.13.17 and does not establish full modelling reproducibility there.
Install the pinned dependencies in a virtual environment. Figure rendering
also depends on the local fonts/rendering system.

## Run the public audit and development workflow

From the repository root, replace DATA_DIR and OUTPUT_DIR with actual
directories. Choose a new output directory; never use original checkpoints.

```shell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m pipeline.stage0_audit --data-dir DATA_DIR --output-dir OUTPUT_DIR
python -m pipeline.stage1_split --data-dir DATA_DIR --output-dir OUTPUT_DIR
python -m pipeline.verify_partitions --data-dir DATA_DIR --output-dir OUTPUT_DIR
python -m pipeline.stage2_development --data-dir DATA_DIR --output-dir OUTPUT_DIR
```

Stage 2 development trains five historical baseline specifications from scratch,
selects the champion on validation AP and selects each model's threshold by
maximising validation F1 (highest threshold in an exact tie). It does not score
test or stress rows. Compare aggregate metrics with `reports/baseline_metrics.csv`.
Generating a new run is opt-in; these commands do not replace the shipped model.

## Historical holdouts, explanations and pairing

The following source modules contain the actual scoring, hourly bootstrap,
exact-10M sensitivity, native TreeSHAP and historical matching calculations:

- `pipeline/stage2_holdouts.py`: historical holdout scoring and supplements.
- `pipeline/stage3a_shap.py`: validation-only explanation and diagnostics.
- `pipeline/stage3b_pairing.py`: train/validation-only matching audit.

Their historical CLI entry points retain the original reproduction gates.
They require locally bound development equivalence and holdout authorisation
records, the Stage 2 reproduction review, and the Stage 3A reproduction review
respectively. These records depend on private original reference evidence
and are **not** distributed; do not create fictitious approvals or bypass
the gates. For exact record requirements see each module's `main()`.
The numerical functions and artificial-data tests remain available for
inspection and independent experiments. The public distribution therefore
does not claim one-command, independent regeneration of every historical
checkpoint. It supports local audit/development regeneration, software
verification, and inspection of the complete stage calculation source.

Test and stress partitions were already used in the original study and
profiled during the initial audit. The documented reproduction is a replay
of that study, not new independent validation or performance improvement.

## Completed historical reproduction (20 December 2026)

| Scope | Result |
| --- | --- |
| Dataset audit and chronological partitions | Reproduced; all four canonical partition record fingerprints matched |
| Five baseline models, validation and historical holdouts | 5,203,215 scores compared; zero decision mismatches; maximum score difference 4.441e-16 |
| Ranking-metric exception | Stress random forest AP difference 3.631e-9 and ROC AUC difference 4.570e-9; one original tie group split; original tolerance of 1e-12 retained |
| Champion, confidence intervals and exact-10M sensitivity | Unaffected by the exception |
| Validation TreeSHAP | 25,015 unique explained rows; seven analytical CSVs byte-identical; three JSON audits passed; zero numerical differences; all 18 figure exports equivalent under their stated format comparisons |
| Historical pairing audit | Three aggregate CSVs byte-identical; audit JSON identical; both PNGs byte-identical, six exports present; original rejection preserved |
| Pipeline software | All 14 artificial-data tests passed in the original environment |

The random-forest exceptions were formally accepted without altering the
original results, scores, decisions or acceptance tolerance. The original
champion and threshold remain frozen. No new feature policy, model selection,
or independent holdout evaluation is claimed. All generated checkpoints,
account keys, row-level predictions, SHAP records and individual-case
figures must remain outside the public repository.
