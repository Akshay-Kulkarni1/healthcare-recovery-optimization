# Prioritizing Payment Disputes Between Providers and Insurers

[![Open the live dashboard — compare recovery estimates and test staffing scenarios](.github/dashboard.svg)](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)

**[Open the interactive dashboard ↗](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)** · [Model development and validation](docs/MODEL_BUILDING_JOURNEY.md) · [CMS public-use reports](https://www.cms.gov/initiatives/no-surprise-billing/overview/policies-resources/independent-dispute-resolution-reports)

**Which disputes should analysts prioritize to maximize expected recovery with limited review time?**

Using 2025 CMS Federal Independent Dispute Resolution (IDR) data, this project compares two ways to rank disputes. One considers only the amount at stake. The other also weighs the provider’s chance of winning.

## TL;DR · Q4 2025

At 10% capacity, each method selected **31,544 disputes**.

| Outcome | Probability weighting vs. amount alone |
| --- | ---: |
| Historical provider wins | **+1,185** |
| Estimated recovery | **+$9.12 million (+0.86%)** |

The weighted ranking performed better on both measures in Q4. **The financial result remains inconclusive.** Both 95% confidence intervals for the recovery difference include zero. A prospective test would need to measure actual collections.

[Project overview](#project-overview) · [Q4 results](#q4-2025-results) · [Prediction model](#prediction-model) · [Reproduce the analysis](#reproduce-the-analysis)

## Project overview

![CMS Federal IDR healthcare disputes → ML estimates of provider win probability → financial ranking by probability times amount at stake → analyst assignments → interactive dashboard. At 10% capacity in Q4 2025, the weighted queue contained 1,185 more historical provider wins than ranking by amount alone. Win rates were 86.55% and 82.79%, respectively.](.github/project-overview.svg)

### How selection works

The baseline ranks disputes by the estimated additional payment if the provider wins. The second method multiplies that amount by the model’s predicted probability of a provider win. Each method fills the available slots from the top of its list.

The two methods agree on 91.3% of the selections. The [difference in results](outputs/validation/evaluation_report.json) comes entirely from the 2,739 disputes unique to each queue.

## Q4 2025 results

The comparison uses single-line disputes with enough information to estimate both offers. After each queue is fixed, the evaluation uses the recorded outcomes to count provider wins and estimate recovery.

| Outcome | Amount ranking | Amount × win probability |
| --- | ---: | ---: |
| Disputes selected | 31,544 | 31,544 |
| Provider wins | 26,115 | 27,300 |
| Unsuccessful disputes | 5,429 | 4,244 |
| Win rate | 82.79% | 86.55% |
| Estimated recovery | &#36;1,059.75M | &#36;1,068.87M |

**Why not rank by win probability alone?** In a [third comparison at the same capacity](outputs/selection/evaluation_metrics.csv), the model picked a queue with a 99.59% historical win rate but only $113.77 million in estimated recovery. That queue favored disputes with much smaller amounts at stake.

### Interpreting the recovery estimate

The estimated difference was 0.86%, or about $289 per selected dispute. The analysis groups related disputes by provider or payer to account for outcomes that may move together.

| Grouping | 95% confidence interval for the difference |
| --- | ---: |
| Provider domain | −&#36;10.42M to &#36;31.50M |
| Payer domain | −&#36;12.28M to &#36;31.61M |

Both intervals include zero. The data are consistent with either a decrease or an increase in recovery.

The retrospective evaluation credits the estimated additional payment on observed provider wins and assigns zero on losses. It omits collection rates, fees, processing costs and possible refunds. These estimates cannot establish collected revenue or the effect of deploying the policy.

## Explore the dashboard

**[Open the live dashboard ↗](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)**

| View | What to explore |
| --- | --- |
| Executive overview | Compare recovery estimates and win rates at 10% capacity. Move across the chart to inspect other capacities. |
| Financial recovery | Change the eligible population, selection capacity and staffing assumptions. |
| Recovery operations | Estimate daily throughput and analyst utilization. |
| Analyst workspace | Inspect an assignment and see how the estimated amount and probability produce its priority score. |
| Model & validation | Examine discrimination, calibration, monetary error, policy comparisons and cluster bootstrap intervals. |

The public dashboard uses historical aggregates for the evaluation and a deterministic synthetic queue for interactive staffing and individual assignments. The saved daily comparison stays fixed when staffing changes. The local dashboard uses detailed records and belongs outside the published site.

### Run the public dashboard locally

Open `docs/index.html` in a browser after cloning the repository. The file contains everything needed for the public demo. To regenerate it from [the aggregate snapshot](reporting/aggregate.json), run the following command from the repository root with Python 3.9 or newer.

```bash
python3 -m reporting.build --public
```

The public build uses only the Python standard library. Optional checks with Node.js 20 or newer run with `node reporting/check.cjs`.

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

### Performance by outcome

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Provider | 87.58% | 98.50% | 0.92719 |
| Insurer | 77.63% | 27.16% | 0.40243 |

The model identifies most provider wins but misses many insurer wins. The positive class is a provider victory. The confusion matrix shows the trade-off at the threshold selected on Q3 development data.

| Actual outcome | Predicted insurer | Predicted provider |
| --- | ---: | ---: |
| Insurer | 23,609 | 63,308 |
| Provider | 6,805 | 446,455 |

### How the ensemble works

The ensemble combines routed CatBoost (37.5%), LightGBM (37.5%) and a recency-weighted neural network (25%). When both offer ratios are available, CatBoost blends the global model at 30% with a specialist at 70%. Otherwise it uses the global model alone. The classification threshold is approximately 0.48595. Selection uses the continuous probability.

### Evidence and limitations

- The target is the majority outcome among decision-bearing lines within a dispute. The cohort excludes ties, inconsistent outcomes and cross-quarter histories.
- The analysis uses offer-stage features. Their availability at an earlier decision point needs verification. Published missingness can reflect later procedural events.
- Q4 was examined during development. Assess generalization on another unseen period before operational use.
- Anonymous offer tables lack identifiers for a reliable link to the outcome tables. Monetary validation uses anonymous observations separately.
- The model configuration includes training vocabularies for organization and provider identifiers. The aggregate demo does not load the model configuration.

## Reproduce the analysis

The repository includes frozen estimators and reports. Choose the inputs for the task you want to run.

| Task | Required inputs |
| --- | --- |
| [Build the public dashboard](#run-the-public-dashboard-locally) | The included [aggregate snapshot](reporting/aggregate.json) and Python 3.9 or newer |
| Replay the frozen estimators | The matching local encoded dataset at `outputs/idr/evaluation_dataset.npz` and the frozen estimators |
| Reconstruct monetary values or retrain the models | The [CMS public-use files](https://www.cms.gov/initiatives/no-surprise-billing/overview/policies-resources/independent-dispute-resolution-reports) in `data/raw/cms_idr/`, named `2025_q1.zip` through `2025_q4.zip`, plus `data_dictionary.xlsx` |

### Set up the research environment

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

[Back to top](#prioritizing-payment-disputes-between-providers-and-insurers) · [Open the live dashboard ↗](https://akshay-kulkarni1.github.io/healthcare-recovery-optimization/)
