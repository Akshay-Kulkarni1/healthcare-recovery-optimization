# Healthcare payment dispute prediction and claim selection

[![Open the live dashboard — compare recovery estimates and test staffing scenarios](.github/dashboard.svg)](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)

Which payment disputes should analysts review when they can handle only a fraction of the queue? This project combines a model of provider win probability with estimates of the additional payment at stake. It compares two ways to select the same number of disputes from the 2025 CMS Federal Independent Dispute Resolution (IDR) program.

**[Open the interactive dashboard ↗](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)** · [Model development and validation](docs/MODEL_BUILDING_JOURNEY.md) · [CMS public-use reports](https://www.cms.gov/initiatives/no-surprise-billing/overview/policies-resources/independent-dispute-resolution-reports)

## Q4 2025 results

At 10% capacity, each policy selected 31,544 of the 315,434 supported single-line disputes. Ranking by estimated amount multiplied by provider win probability yielded **1,185 additional historical provider wins** and **$9.12 million more in estimated recovery**.

| Outcome | Amount ranking | Amount × win probability |
| --- | ---: | ---: |
| Disputes selected | 31,544 | 31,544 |
| Provider wins | 26,115 | 27,300 |
| Unsuccessful disputes | 5,429 | 4,244 |
| Win rate | 82.79% | 86.55% |
| Estimated recovery | $1,059.75M | $1,068.87M |

The estimated difference was 0.86%, or about $289 per selected dispute. Both 95% confidence intervals included zero. Clustering by provider domain gave an interval of −$10.42M to $31.50M. Clustering by payer domain gave −$12.28M to $31.61M. The comparison is inconclusive.

The ranking uses predicted probabilities. The retrospective evaluation credits the estimated additional payment on observed provider wins and assigns zero on losses. It omits collection rates, fees, processing costs and possible refunds. These estimates cannot establish collected revenue or the effect of deploying the policy.

## [Explore the dashboard ↗](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)

Open `docs/index.html` in a browser after cloning the repository. The file contains everything needed for the public demo. To regenerate it from [the aggregate snapshot](reporting/aggregate.json), run the following command from the repository root with Python 3.9 or newer.

```bash
python3 -m reporting.build --public
```

The public build uses only the Python standard library. Optional checks with Node.js 20 or newer run with `node reporting/check.cjs`.

| View | What to explore |
| --- | --- |
| Executive overview | Compare recovery estimates and win rates at 10% capacity. Move across the chart to inspect other capacities. |
| Financial recovery | Change the eligible population, selection capacity and staffing assumptions. |
| Recovery operations | Estimate daily throughput and analyst utilization. |
| Analyst workspace | Inspect an assignment and see how the estimated amount and probability produce its priority score. |
| Model & validation | Examine discrimination, calibration, monetary error, policy comparisons and cluster bootstrap intervals. |

The public dashboard uses historical aggregates for the evaluation and a deterministic synthetic queue for interactive staffing and individual assignments. The saved daily comparison stays fixed when staffing changes. The local dashboard uses detailed records and belongs outside the published site.

## Prediction model

The prediction cohort contains 540,177 Q4 disputes. The monetary comparison uses a smaller subset with sufficient evidence for both offers. The two populations answer different questions.

| Q4 metric | Result |
| --- | ---: |
| Majority-class accuracy | 83.91% |
| Ensemble accuracy | 87.02% |
| Balanced accuracy | 62.83% |
| ROC-AUC | 0.84829 |
| Log loss | 0.31241 |
| Brier score | 0.09732 |

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Provider | 87.58% | 98.50% | 0.92719 |
| Insurer | 77.63% | 27.16% | 0.40243 |

The model identifies most provider wins but misses many insurer wins. The positive class is a provider victory. The confusion matrix shows the trade-off at the threshold selected on Q3 development data.

| Actual outcome | Predicted insurer | Predicted provider |
| --- | ---: | ---: |
| Insurer | 23,609 | 63,308 |
| Provider | 6,805 | 446,455 |

The ensemble combines routed CatBoost (37.5%), LightGBM (37.5%) and a recency-weighted neural network (25%). When both offer ratios are available, CatBoost blends the global model at 30% with a specialist at 70%. Otherwise it uses the global model alone. The classification threshold is approximately 0.48595. Selection uses the continuous probability.

### Evidence and limitations

- The target is the majority outcome among decision-bearing lines within a dispute. The cohort excludes ties, inconsistent outcomes and cross-quarter histories.
- The analysis uses offer-stage features. Their availability at an earlier decision point needs verification. Published missingness can reflect later procedural events.
- Q4 was examined during development. Assess generalization on another unseen period before operational use.
- Anonymous offer tables lack identifiers for a reliable link to the outcome tables. Monetary validation uses anonymous observations separately.
- The model configuration includes training vocabularies for organization and provider identifiers. The aggregate demo does not load the model configuration.

## Reproduce the analysis

The dashboard build and the full research pipeline have different prerequisites. The repository includes frozen estimators and reports. Full replay also requires the matching local encoded dataset at `outputs/idr/evaluation_dataset.npz`. Monetary reconstruction and historical training require the original CMS archives under `data/raw/cms_idr/` named `2025_q1.zip` through `2025_q4.zip` and the accompanying `data_dictionary.xlsx`.

Use an isolated Python environment for the research pipeline. The [manifest](reproducibility_manifest.json) records the original evaluation environment, replay checks and file hashes. Only load trusted model artifacts.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Replay the frozen estimators

```bash
python -m prediction.evaluate
```

This command checks the encoded data, replays the four estimators and regenerates the HTML and JSON reports under `outputs/idr/`. Use `--metrics-only` to skip estimator replay or `--importance` to recompute grouped permutation importance. Repeated runs can change runtime and provenance fields.

The inference API expects encoded features in the configured order. The configuration contains the 202-feature schema, compact 60-feature subset, vocabulary, normalization and full-precision threshold. Unknown categories use code zero. Numerical missing values are supported.

```python
from pathlib import Path
from prediction import model

root = Path("outputs/idr")
features = model.evaluation_features(root)
predictions = model.predict(root, features.iloc[:100])
print(predictions.head())
```

### Recompute financial selection and uncertainty

With the local data and frozen predictions available, run the following sequence. If the matching recovery values and validation reports already exist, start at the selection evaluation.

```bash
python -m selection.amounts
python -m selection.values
python -m selection.evaluate
python -m validation.evaluate
```

The evaluation covers three policies, two populations and 101 selection settings per combination, including a separate top-ten comparison. The dashboard displays the 100 percentage settings. For an HTML-only rebuild from the saved selection report, use `python -m selection.evaluate --html-only`. Optional `--export-estimates` and `--export-top10` diagnostics belong to the amounts and evaluation modules respectively. Keep record-level exports local.

### Simulate staffing and build the private dashboard

```bash
python -m selection.evaluate --self-test
python -m selection.allocate --self-test
python -m selection.allocate --demo
python -m reporting.export
python -m reporting.build
```

The quarterly calculation assumes 30 minutes per dispute, six productive hours per day and 65 working days. Processing 31,544 disputes takes 15,772 hours, equivalent to 41 analysts after rounding up. The separate daily demonstration starts with 40 analysts and one hypothetical arrival day. Use `python -m selection.allocate --help` for roster, deadline and capacity options.

Keep `outputs/reporting/` and the allocation reports, queues and workloads private. To refresh the aggregate snapshot from a new reconciled local export, use `python -m reporting.build --public --refresh`. Review the regenerated snapshot and site before publishing.

### Inspect the historical training pipeline

```bash
python -m prediction.rebuild --list-source
python -m prediction.rebuild --device cpu --out ../idr-rebuild
```

The second command runs the original training sequence in a separate output directory. Apple Silicon users can select `--device mps`. Fitted weights can vary across hardware and library versions. The archived selection experiments in `selection/research_source.zip` include the earlier unit-value benchmark. Active evaluations use `selection/evaluate.py`.
