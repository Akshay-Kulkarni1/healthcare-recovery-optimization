# Healthcare Payment Dispute Prediction and Claim Selection

A machine learning framework for healthcare payment dispute prediction and data-driven claim selection using CMS Federal Independent Dispute Resolution (IDR) 2025 public-use data.

The framework combines gradient-boosted decision trees, deep learning, financial feature engineering, probability estimation and claim prioritization to predict provider victories in eligible payment disputes.

## Project architecture

The framework separates dispute-outcome prediction from financial and operational claim selection.

| Component | Responsibility |
|---|---|
| `prediction/` | Saved-model inference, statistical evaluation and training reproduction |
| `selection/` | Capacity-constrained policy evaluation and analyst allocation |
| `data/raw/cms_idr/` | Original CMS public-use records (maintained outside Git) |
| `outputs/idr/` | Frozen model artifacts and prediction diagnostics |
| `outputs/selection/` | Aggregate policy results and local operational outputs |
| `docs/` | Model development history |

The prediction component is complete for the documented retrospective evaluation. The selection component supports historical ranking comparisons and allocation using supplied conditional financial values and analyst capacities. Monetary recovery estimates, operational feedback, and reporting integration remain separate development tasks.

Run the capacity-constrained historical comparison from the repository root:

```bash
python -m selection.select_claims backtest
```

Aggregate results are written to `outputs/selection/selection_metrics.csv`. Run histories and claim-level assignments remain local. The current unit-value benchmark counts favorable outcomes, not collected revenue.

## Model performance

The final hybrid ensemble was evaluated on 540,177 disputes
from Q4 2025.

| Metric | Result |
|---|---:|
| Accuracy | 87.02% |
| ROC-AUC | 0.84829 |
| Log loss | 0.31241 |
| Brier score | 0.09732 |
| Balanced accuracy | 62.83% |
| Provider precision | 87.58% |
| Provider recall | 98.50% |
| Provider F1-score | 0.92719 |
| Insurer precision | 77.63% |
| Insurer recall | 27.16% |
| Insurer F1-score | 0.40243 |

Provider victory is the positive class.

| Actual / Predicted | Insurer | Provider |
|---|---:|---:|
| Insurer | TN: 23,609 | FP: 63,308 |
| Provider | FN: 6,805 | TP: 446,455 |

## Reproducibility prerequisites

The repository contains the trained model artifacts, inference implementation, configuration, evaluation reports and original training source.

Large datasets are maintained separately from Git:

- Original CMS Federal IDR 2025 source archives.
- Encoded evaluation dataset (`evaluation_dataset.npz`).

The source archives can be obtained from the CMS Federal IDR public-use reports. Full saved-model evaluation requires the corresponding encoded evaluation dataset in `outputs/idr/`.

Install the Python dependencies using:

    python -m pip install -r requirements.txt

The existing HTML evaluation report can be viewed without running model inference or rebuilding the datasets.

## Run the final evaluation

From the existing repository, using its trusted local artifacts and the pinned environment:

```bash
source .venv/bin/activate
python -m prediction.evaluate
```

The command independently recalculates the exported metrics, checks the financial reference arrays, replays all four saved estimators against the complete encoded Q4 dataset, rejects malformed encoded data and tests single-row and batch inference consistency. It creates just two reports in `outputs/idr/`: `evaluation_report.html` (all seven original diagnostic plots plus readable metrics and thresholds) and `evaluation_report.json` (metrics, calibration, slices, thresholds, tabular diagnostics, significance and importance results). The default uses isolated CPU subprocesses so CatBoost/LightGBM and PyTorch do not share native library state. Use only trusted local model files.

```bash
python -m prediction.evaluate --metrics-only  # skip estimator replay; report explicitly marks this
python -m prediction.evaluate --importance    # replay plus 3 permutations per group on 10,000 cases
open outputs/idr/evaluation_report.html
```

Grouped permutation results retained during consolidation are explicitly labeled as preserved; `--importance` reruns them using the final estimators. The report-only command does not retrain or retune. Repeated report generation can change runtime and provenance fields. The manifest is a snapshot of the validated installation; generated reports can be refreshed.

## Model and data contract

`outputs/idr/model_config.json` is the single source for the 202-feature schema, compact 60-feature subset, train-only categorical vocabulary, numerical normalization, architecture, threshold and historical training reports. The two original peer reference archives were checked for exact equality and consolidated as `financial_reference.npz`. Unknown categories use code 0; numerical NaN is supported; infinite values, malformed schemas and invalid category codes are rejected. `model.predict(root, encoded_frame)` is the programmatic inference entry point, accepting a DataFrame with the exact configured column order and integer categorical codes. It returns provider probability and binary prediction. It does **not** accept arbitrary raw claim records.

Let G and S denote the global and specialist CatBoost scores. P = (1-w)G+wS when both offer ratios are present, and G otherwise, where w is the original saved 0.70 weight. With L as LightGBM and N as the recency NN, final probability = `0.75*(0.5*P + 0.5*L) + 0.25*N`. The classification threshold of 0.48595 was optimized for accuracy using Q3 development data and held constant during Q4 evaluation. The full-precision threshold is stored in the model configuration. Routing depends on offer-ratio availability, not the eventual default outcome.

The compressed `evaluation_dataset.npz` contains each encoded Q4 feature under `x__<feature>` and prediction/label metadata under `p__<column>`, preserving the original numeric dtypes and strings. No persisted Python pickle is needed for final replay. Use `model.evaluation_features(root)` and `evaluate.load_predictions(root)` to read its two aligned views. The latter contains all eight original exported probability columns. The positive outcome is label 1, insurer victory is 0. Actual default status and actual outcome are evaluation-only. Case classification (TP/TN/FP/FN) is deterministically derived from `actual` and `predicted`; exact ROC, PR and threshold points can be regenerated using sklearn and `evaluate.sweep`.

```python
from pathlib import Path
from prediction import model
from prediction import evaluate
root = Path('outputs/idr')
x = model.evaluation_features(root)
predictions = model.predict(root, x.iloc[:100])
print(predictions)
f = evaluate.load_predictions(root)
print(f.head())
```

## Data source and eligibility

The four source ZIPs and dictionary remain immutable at `data/raw/cms_idr/`. CMS [Federal IDR public-use reports](https://www.cms.gov/initiatives/no-surprise-billing/overview/policies-resources/independent-dispute-resolution-reports) contain identified outcome tables and anonymous offer tables. There is no valid claim-level join between anonymous and identified tables. Dispute is the modeling grain; decision-bearing item majority determines the label; split/tied or inconsistent binary outcomes and cross-quarter histories are excluded by the original cohort logic. Component lines are not independent decisions. Eligible cohort counts: Q1 465,002; Q2 614,287; Q3 601,390; Q4 540,177. Final fit used 551,390 Q3 records and 50,000 deterministic development records.

## Validation scope

The model uses chronological training and evaluation splits, with estimator fitting, ensemble weighting and classification threshold selection performed using Q3 data.

The model estimates the probability of provider victory. Operational deployment requires verification of feature availability at the intended prediction time and integration testing with the claim-processing environment.

## Rebuild from raw data (optional; not required for replay)

The historical preparation and training algorithms are stored unchanged as readable Python source in `prediction/training_source.zip`. Keeping this archive separate from the three active modules is deliberate: old scripts have interdependent names and preserve the original fit and selection behavior. They can be inspected with `python -m prediction.rebuild --list-source` or `unzip -l prediction/training_source.zip`. `prediction/rebuild.py` extracts the trusted source into a temporary location, recreates the Parquet datasets and runs the original training sequence with separate native-library subprocesses. All generated outputs go to a new external directory. New fits may differ by device or library version.

```bash
python -m prediction.rebuild --list-source
python -m prediction.rebuild --device mps --out ~/Downloads/idr-rebuild
```

Use `--device cpu` if MPS is unavailable. A full rebuild is not needed to reproduce the frozen predictions. It is a historical training reproduction, not an assertion that newly fitted weights or metrics must match bit-for-bit. The original experiment journey and decisions remain in `docs/MODEL_BUILDING_JOURNEY.md`.
