# Fraud Intelligence Lab

[![Live Dashboard](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B)](https://fraud-intelligence-lab.streamlit.app/)

**[Launch the interactive Fraud Intelligence Lab](https://fraud-intelligence-lab.streamlit.app/)**

Explore the frozen model, transaction scoring, native TreeSHAP explanations,
chronological evaluation and data integrity diagnostics.
Synthetic PaySim research demonstration; not a production fraud system.

### Leakage-aware fraud detection on 6.36 million synthetic transactions

**Basil Nwozaku** · [LinkedIn](https://www.linkedin.com/in/nwozaku-basil-890698251) · [GitHub](https://github.com/Bassyfrance)

An end-to-end fraud detection project with chronological evaluation, strict feature exclusions, explainable models and reproducible review gates.

> **Headline result:** XGBoost, using only transaction type and amount, achieved **average precision (AP) of 0.188** (95% CI: 0.159–0.214) on a time-separated test set — about **120× the no-skill AP reference**. It detected **17.5% of frauds at 82.8% precision**, flagging only **0.033% of transactions**. The low recall is reported rather than hidden.

| Data audited | Test transactions | Fraud detected | False alarms |
|---:|---:|---:|---:|
| 6,362,620 | 524,875 | 144 / 822 | 30 |

![Frozen XGBoost performance across validation, test and stress periods, with AP confidence intervals](figures/champion_performance.png)

*Figure 1. XGBoost (type + amount only), validation-frozen threshold 0.989; primary test n = 524,875 (822 frauds); stress n = 154,587 (3,624 frauds).*

## Key findings

- **Leakage-risk controls matter.** Balance arithmetic strongly separates fraud from legitimate activity, and simulation time provides a shortcut. Both were excluded.
- **High precision is not high coverage.** The model misses 678 of 822 test frauds. A model with only two approved predictors has important limitations.
- **The alert rate changes under temporal shift.** It rises from 0.033% to 0.41% in the later period — approximately 12× as a proportion of transactions — despite similar recall.
- **Explainability identifies a narrow detection pattern.** Validation recall is 33.2% for CASH_OUT and 0% for TRANSFER.
- **A proposed historical pairing feature was rejected.** The audit found no account-linked matches under the tested definition, and every historical amount-only match for validation fraud was at exactly 10 million.

## 1. Data and feature policy

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) is a synthetic mobile-money transaction dataset. The audit found 6,362,620 transactions, 11 fields and 8,213 frauds (0.129%). There were no missing values, exact parsed duplicate rows or negative amounts/balances. All 16 zero-amount rows were fraudulent CASH_OUTs and were retained.

Only TRANSFER and CASH_OUT are modelled: **2,770,409 transactions, including all 8,213 frauds**. The other transaction types have no positive labels in this dataset. Results therefore apply to the retained two-type population.

| Field | Treatment |
|---|---|
| Transaction type and amount | Approved predictors |
| All four balance fields | Excluded |
| Origin and destination IDs | Excluded as predictors |
| Recorded fraud flag | Excluded |
| Simulation step, hour, day and other direct time-derived predictors | Excluded as predictors; step used for ordering and splitting only |
| Fraud label | Target only |

### Why exclude these fields?

- Origin-balance arithmetic is inconsistent for 90.5% of legitimate TRANSFER/CASH_OUT rows and 0.5% of fraudulent rows. This strong class separation is consistent with a simulator artefact, not proof of causal leakage.
- Legitimate activity follows a daily cycle and falls sharply after roughly step 400, while fraud continues. Some low-volume hours are almost entirely fraudulent.
- The recorded flag fires on 16 frauds, all TRANSFERs above 200,000, but only 16 of the 409,110 transfers satisfying that hypothetical criterion. Its full rule is not established.
- Origin IDs are almost unique (99.85%); this alone does not establish whether usable historical activity exists.

![Daily transaction volumes, fraud counts and hourly fraud prevalence](figures/temporal_profile.png)

*Figure 2. Full dataset temporal audit: 6,362,620 transactions, 8,213 frauds, steps 1–743. No model fitted.*

![Origin balance arithmetic inconsistency by transaction type and class](figures/balance_diagnostic.png)

*Figure 3. Origin-balance diagnostic for TRANSFER and CASH_OUT (2,770,409 rows; 8,213 frauds). All balance columns excluded from modelling.*

## 2. Chronological split

| Partition | Steps | Transactions | Fraud | Fraud rate |
|---|---:|---:|---:|---:|
| Train | 1–288 | 1,729,766 | 3,279 | 0.190% |
| Validation | 289–336 | 361,181 | 488 | 0.135% |
| Primary test | 337–408 | 524,875 | 822 | 0.157% |
| Stress test | 409–743 | 154,587 | 3,624 | 2.344% |

No random transaction split was used. Development partitions and the primary test follow whole-day boundaries; the stress period ends at the final observed step. Disjoint source row IDs, chronological order and full retention of fraud and zero-amount cases were verified.

## 3. Baselines and frozen evaluation

Five classifiers were fitted on the training partition. The champion was chosen by validation AP. Each model's threshold was chosen by maximising validation F1, with ties resolved using the highest threshold. XGBoost's frozen threshold is shown here rounded to **0.989**; execution uses the original full-precision value.

The champion, threshold, evaluation metrics, bootstrap protocol and exact-10M sensitivity analysis were fixed before model evaluation on the holdouts. No holdout-driven retuning or reselection was performed.

### Average precision

| Model | Validation | Primary test | Stress test |
|---|---:|---:|---:|
| Dummy (no skill) | 0.001 | 0.002 | 0.023 |
| Logistic regression | 0.003 | 0.009 | 0.090 |
| Decision tree | 0.164 | 0.181 | 0.302 |
| Random forest | 0.126 | 0.174 | 0.310 |
| **XGBoost (champion)** | **0.176** | **0.188** | **0.304** |

![Comparison of five baseline classifiers by average precision on a log scale](figures/baseline_comparison.png)

*Figure 4. All five baselines use type and amount only. The model order is set by validation performance. No-skill AP is the fraud prevalence in each partition.*

Random forest has slightly higher stress-period AP; the champion remains XGBoost because selection was made on validation. Differences between models have not been established as statistically significant or equivalent.

### Frozen XGBoost operating point

| Metric | Primary test | Stress test |
|---|---:|---:|
| AP (95% CI) | **0.188 (0.159–0.214)** | 0.304 (0.275–0.340) |
| AP / no-skill AP | ~120× | ~13× |
| ROC-AUC | 0.812 | 0.806 |
| Precision | 82.8% | 99.5% |
| Recall | 17.5% | 17.2% |
| F1 | 0.289 | 0.294 |
| MCC | 0.380 | 0.410 |
| True positives | 144 | 624 |
| False positives | 30 | 3 |
| False negatives | 678 | 3,000 |
| True negatives | 524,023 | 150,960 |
| Total alerts | 174 | 627 |
| Alert rate | 0.033% | 0.41% |
| Alerts per 100,000 transactions | 33 | 406 |

AP confidence intervals use 1,000 percentile bootstrap replicates, resampling simulation hours. The intervals are approximate and may not capture longer temporal dependencies; the primary test covers only three days.

**Operational interpretation:** the late period has approximately 15× the primary test's fraud prevalence. AP and precision rise, but recall and ROC-AUC remain similar. The findings are consistent with a substantial prevalence shift and changed traffic patterns; they neither establish nor rule out concept drift. Higher AP alone does not demonstrate better discrimination. The alert *rate* increases about 12×, not the absolute number of alerts.

### Sensitivity to exact-10M transactions

| Partition | Exact-10M fraud / total |
|---|---:|
| Train | 72 / 72 |
| Validation | 12 / 2,852 |
| Primary test | 36 / 96 |
| Stress test | 167 / 187 |

| Population | AP | Recall | F1 |
|---|---:|---:|---:|
| Primary test, full | 0.188 | 17.5% | 0.289 |
| Primary test, excluding exact 10M | 0.170 | 16.0% | 0.268 |
| Stress test, full | 0.304 | 17.2% | 0.294 |
| Stress test, excluding exact 10M | 0.276 | 15.7% | 0.271 |

![Exact 10M class association and AP and F1 sensitivity](figures/exact_10m_sensitivity.png)

*Figure 5. Sensitivity analysis with the same frozen XGBoost model and threshold, without retraining. Exact 10M exclusion removes 96 test rows (36 frauds) and 187 stress rows (167 frauds).*

The model retains ranking signal without exact-10M transactions, but performance decreases. This is consistent with some dependence on a simulator-specific amount pattern. It does not measure a causal effect of the feature.

## 4. Explainability and failure diagnosis

Native XGBoost TreeSHAP was applied to validation data only. Additivity checks passed, and no model or threshold was changed. Mean absolute SHAP contributions on a uniform 20,000-row sample were **0.894 for amount** and **0.356 for grouped transaction type**, in raw-margin units.

![Global SHAP importance and distribution of contributions](figures/global_shap.png)

*Figure 6. Frozen XGBoost, validation n = 361,181 (488 frauds), threshold 0.989; global sample n = 20,000 (33 frauds). Global importance primarily reflects legitimate traffic.*

![Recall across amount bands for CASH_OUT and TRANSFER](figures/failure_diagnosis.png)

*Figure 7. Frozen XGBoost on the full validation partition, n = 361,181 (488 frauds); type and amount only, threshold 0.989.*

| Validation fraud type | Detected / actual | Recall |
|---|---:|---:|
| CASH_OUT | 81 / 244 | 33.2% |
| TRANSFER | 0 / 244 | 0.0% |

Of the 81 detected frauds, 78 were CASH_OUTs above 1M, including six exact-10M cases; three were in the 100K–1M band. Legitimate CASH_OUTs above 1M were rare (three). That concentration helps explain the high precision and low recall at the frozen threshold. The selected model fails to detect TRANSFER fraud at this operating point; this does not prove that every alternative type-and-amount model must fail.

SHAP explains a model's predictions, not the causal process generating fraud.

## 5. Negative result: transaction pairing audit

Identical validation fraud counts across the two transaction types and amount bands motivated an investigation into historical same-amount TRANSFER matches for CASH_OUT rows. These counts are not proof of individual transaction chains.

| Proposed pairing signal | Finding | Decision |
|---|---|---|
| Equal amount and prior TRANSFER destination equals current CASH_OUT origin | Constant zero across audited development results | Rejected |
| Equal amount, strictly earlier simulation step | Only 6 of 244 validation CASH_OUT frauds matched; all 6 at exactly 10M | Rejected |
| Equal amount within the same hour | Within-hour ordering is unverified | Prohibited |
| Future transaction | Not available at decision time | Prohibited |

![Coverage of strictly historical transfer matches in train and validation](figures/historical_pairing.png)

*Figure 8. Train CASH_OUT n = 1,403,857 (1,649 frauds); validation CASH_OUT n = 290,510 (244 frauds). Earlier-hour and equal-amount matching only; no model fitted.*

The tested pairing features were rejected rather than exploiting unverifiable ordering or future information. No enhanced model was trained during the audit. The negative result is retained alongside the successful experiments.

## 6. Limitations and evaluation discipline

- PaySim is synthetic; no real-bank generalisation, deployment readiness or economic impact is established.
- The retained model uses two predictors and misses most fraud at its frozen threshold.
- Remaining amount/type patterns may be simulator-specific. Class-weighted scores are not calibrated fraud probabilities.
- The test set was previously used for the v1 evaluation; a future v2 comparison would be a second, pre-registered look. The stress partition was also evaluated, and both partitions were descriptively profiled in the initial audit. Neither is a fresh untouched holdout.
- Future model selection must use development data only. No iteration against the evaluated holdouts; later changes require exploratory reporting or genuinely independent new evaluation data.
- A simple rule-only comparator was not included in the frozen baseline comparison.

## 7. Reproducibility and review ledger

| Stage | Revision | Status |
|---|---|---|
| 0 — Data audit | `stage0_v1_4` | Reviewed and locked |
| 1 — Chronological partitioning | `stage1_v1_0` | Reviewed and locked |
| 2 — Baseline evaluation | `stage2_v1_0` | Reviewed and locked |
| 3A — Explainability | `stage3a_shap_v1_0` | Reviewed and locked |
| 3B-I — Pairing audit | `stage3b_pairing_audit_v1_0` | Reviewed and locked |
| 3B-II — Historical feature availability | — | Not started (optional) |

Reviews completed on 19 December 2026. Source fingerprints, versioned checkpoints, environment records and human approval gates support reproducibility. The evaluated models and thresholds remain frozen.

Download the original dataset from its source and verify its fingerprint before reproducing the analyses:

```text
PS_20174392719_1491204439457_log.csv
SHA-256: 16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b
```

### Installation and reproducibility

The public notebooks reproduce the analysis of reviewed aggregate evidence. They do not retrain the original models or recreate the end-to-end raw-data pipeline.

The repository was tested with Python 3.13.18. Direct dependencies are recorded in `requirements.txt` and `environment.json`.

Create and activate a Python virtual environment, then install dependencies:

    python -m pip install -r requirements.txt

Run the automated prediction tests from the repository root:

    python -m unittest discover -s tests -p "test_*.py" -v

The five public notebooks in `notebooks/` can be opened from the repository root or the notebook directory, using a Jupyter-compatible editor connected to the environment.

The raw dataset, original internal notebooks, row-level predictions and private checkpoint directories are not distributed.

**Independent Windows validation (20 December 2026):** The repository was freshly cloned from GitHub and tested in an isolated Python 3.13.17 virtual environment. All pinned direct dependencies installed successfully, and the dependency consistency check passed. All 18 automated prediction tests and all 10 notebook execution tests passed, independently repeating the original Colab software checks. Exact synthetic regression scores and decisions, the frozen model fingerprint and repository integrity were preserved. No model retraining or holdout rescoring was performed. The Python patch version differs from the original Python 3.13.18 environment. These results establish compatibility under the tested configuration, not universal deployment readiness.

### Example: artificial transaction assessment

    from src.prediction import FrozenFraudModel

    model = FrozenFraudModel()
    result = model.predict_one(transaction_type="CASH_OUT", amount=1000000.00)
    print(result)

The returned score is uncalibrated, not a real-world fraud probability.

### Model portability and software validation

The frozen classifier was exported to native XGBoost JSON format. Explicit preprocessing was verified against the original fitted pipeline.

| Software validation | Result |
|---|---:|
| Independent notebook execution tests | 10/10 |
| Artificial model equivalence cases | 9,098 |
| Learned amount-split boundaries tested | 179 |
| Score mismatches | 0 |
| Alert decision mismatches | 0 |
| Automated prediction tests | 18/18 |
| Synthetic regression fixture cases | 24 |

Equivalence was established in the recorded environment on the tested artificial inputs. It is not evidence of real-bank generalisation or production deployment readiness.

The frozen decision threshold is retained at full precision in model metadata and prediction code.

Possible extensions: alternative feature sets subject to availability checks, additional comparator rules, and monitoring of alert volume over time.

## Reference

López-Rojas, E. A., Elmir, A., and Axelsson, S. (2016). *PaySim: A Financial Mobile Money Simulator for Fraud Detection.* [Dataset source](https://www.kaggle.com/datasets/ealaxi/paysim1).

Developed with AI-assisted coding and human-reviewed experimental decisions.

**Author:** Basil Nwozaku · [LinkedIn](https://www.linkedin.com/in/nwozaku-basil-890698251) · [GitHub](https://github.com/Bassyfrance)

*Independent technical portfolio project. Reviewed results as of 19 December 2026.*

## Repository contents

| Path | Purpose |
| --- | --- |
| `pipeline/` | Actual historical audit, split, baseline training, holdout scoring, bootstrap, TreeSHAP and pairing source |
| `notebooks/` | Five aggregate-only results viewers with rendered outputs |
| `src/` | Frozen-model inference utilities |
| `tests/` | Artificial-data pipeline and inference regression tests |
| `models/` | Portable frozen model and decision contract |
| `reports/` | Public aggregate evidence |
| `figures/` | Publication figures |

### Computational reproduction

The historical v1 analysis was reproduced in a separate environment on
20 December 2026. All 14 pipeline software tests passed; the validation-selected
champion, its frozen decisions, confidence intervals, sensitivity conclusions,
SHAP evidence and negative pairing result were preserved. A random-forest
stress-test ranking discrepancy below 5e-9 was documented and accepted
without changing the original 1e-12 numerical acceptance tolerance.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for commands, the exception and the
distinction between public source regeneration and private exact-evidence
verification. Some historical CLI gates require withheld private reference
records; the results-viewer notebooks are not a substitute for the pipeline.

The original project code is MIT-licensed; PaySim is not included and remains
subject to its own dataset terms.



## Versioned inference API (P3)

[![API CI](https://github.com/Bassyfrance/fraud-intelligence-lab/actions/workflows/api-ci.yml/badge.svg)](https://github.com/Bassyfrance/fraud-intelligence-lab/actions/workflows/api-ci.yml)

The optional FastAPI service exposes versioned single and batch inference, model
metadata, health/readiness and privacy-preserving aggregate metrics. Startup
requires the original frozen model fingerprint and metadata to match. The
Dockerfile runs as a non-root user; API CI checks the original prediction and
API regression suites and the container. This is continuous integration, not
continuous deployment. See [API_GUIDE.md](API_GUIDE.md) for setup, examples,
limitations and the synthetic-data-only privacy policy. The Streamlit dashboard
remains independent. No original experimental artefacts or model are changed.

## Related portfolio project

[Credit Risk Intelligence Lab](https://github.com/Bassyfrance/credit-risk-intelligence-lab) · [live app](https://credit-risk-intelligence-lab.streamlit.app/)

An independent historical credit card default modelling project comparing a points scorecard and XGBoost, with calibration, explainability and fairness audits. Research only; neither model is endorsed for operational lending.
