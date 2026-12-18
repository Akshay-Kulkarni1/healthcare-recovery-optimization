# How the dispute prediction and selection models were developed

[Project overview](../README.md) · [Prediction diagnostics](../outputs/idr/evaluation_report.json) · [Selection results](../outputs/selection/evaluation_metrics.csv)

The largest improvement came from adding offer ratios, dispute resolution entity information and other late-stage features. In matched CatBoost experiments, Q4 ROC-AUC increased from 0.679 to 0.835. The final ensemble reached 0.848. The timing of those features limits what this analysis can establish about decisions made earlier in the dispute process.

The analysis separates three questions. How well does the model identify provider victories? Which disputes should a team prioritize at a fixed capacity? How certain is the estimated financial difference?

## 1. Data selection and evidence boundaries

The analysis uses 2025 public-use records from the [CMS Federal IDR reports](https://www.cms.gov/initiatives/no-surprise-billing/overview/policies-resources/independent-dispute-resolution-reports). The local pipeline reads the four quarterly archives and data dictionary from `data/raw/cms_idr/`.

The 12 source CSV tables contained 5,783,034 outcome rows and the same number of anonymous offer rows. There were 2,225,185 distinct disputes in the raw outcome tables and 5,777,430 distinct dispute-line identifiers. Repeated line identifiers and cross-quarter disputes required explicit revision and cohort logic. The anonymous offer tables lack dispute identifiers, precluding reliable record-level linkage with the outcome tables. The code therefore uses published dispute-table ratios for individual modeling and only historical aggregate financial reference data where appropriate.

The final binary target is majority provider versus insurer victory at dispute level. Components are not independent decisions. Tied/split or inconsistent outcomes and cross-quarter histories are excluded according to the retained SQL. The cohort is retrospective. Neither the winning offer nor collected cash is the target. This is a No Surprises Act payment-dispute problem.

| Reporting quarter | Eligible disputes | Provider wins | Provider share |
|---|---:|---:|---:|
| 2025 Q1 | 465,002 | 406,930 | 87.51% |
| Q2 | 614,287 | 542,623 | 88.33% |
| Q3 | 601,390 | 522,693 | 86.91% |
| Q4 | 540,177 | 453,260 | 83.91% |
| Total | 2,220,856 | 1,925,506 | 86.70% |

Twelve negative qualifying payment amounts (QPA), 111 negative initial payments and 42 negative cost-sharing values were found. An anonymous prevailing offer reached $263,442,351. No reliable unit correction was available. Published anomalies were retained and flagged for data-quality analysis. CPT (Current Procedural Terminology) represented roughly 91.06% of outcome rows. Service descriptions exhibited substantial redundancy with service codes. Q4 code-to-description dominant mapping was 99.89%. Modifiers introduced late in Q4 were absent in Q3 and excluded from model fitting. Air ambulance disputes represented 1.76% of the Q4 evaluation cohort. Vehicle type and clinical capacity were retained as segment-specific predictors.

## 2. Establish a realistic validation design

Forward reporting-quarter evaluation was used to assess temporal generalization. Experimental folds included Q1→Q2, Q1–Q2→Q3, Q3→Q4 and Q1–Q3→Q4.

The final ensemble used 551,390 Q3 training records and 50,000 deterministic Q3 development records. The neural network selection procedure allocated 25,000 development records to early stopping, 12,500 to ensemble weight selection and 12,500 to classification threshold optimization.

The final model was evaluated on 540,177 Q4 disputes. Earlier experiments used different training sample sizes. Comparisons are therefore interpreted within their respective experimental designs.

Provider victory prevalence declined by 3.00 percentage points from Q3 to Q4. Distributional analysis identified changes in default frequency, service composition and organization-level outcome rates. Within-group outcome-rate changes accounted for a substantial portion of the observed decline, indicating temporal shifts beyond changes in population composition.

Q4 served as a retrospective temporal evaluation period throughout iterative model development. Independent generalization assessment would require an additional unseen reporting period.

## 3. Baseline models and feature discovery

Initial models used eight intake-like structural and service fields. Smoothed service rates, logistic regression, CatBoost and LightGBM were compared. Q3→Q4 CatBoost base AUC was about 0.591. Adding count/bundle structure changed little. Adding provider, payer, plan, group, NPI and email-domain fields improved AUC to approximately 0.672 on the matched 250,000-row CatBoost experiment (log loss 0.4193 vs 0.4376 for the base). Organizational characteristics emerged as important predictors of dispute outcomes.

An organizational identity analysis evaluated provider and payer email domains as complementary identifiers. The ten largest domains represented 61.71% and 89.03% of provider and payer dispute volumes, respectively.

Observed domain features outperformed training-derived name-to-domain mappings in Q3→Q4 evaluation, supporting their retention as additional organizational signals. Email domains group contacts but cannot establish corporate ownership.

Historical outcome rates and pair-specific priors provided predictive information but did not outperform the organizational feature model. Adding 30 historical features and 48 contextual rate features, varying training sizes from 50,000 to full Q3, and testing boosting algorithms did not deliver substantial improvement. The full diagnostic CatBoost reached about 0.680 AUC and 0.4160 log loss. Same-quarter validation AUC was markedly higher than later-quarter AUC. Increasing training volume alone yielded limited incremental improvements.

The next experiments focused on financial inputs and the organization handling the dispute.

## 4. Raw financial and IDRE audit

The exhaustive raw feature screen compared smoothed candidate-plus-context predictions against a common service-code/place context. The table reports incremental Q3→Q4 AUC in that emergency-dispute screen. The final model uses a different feature set.

| Candidate feature | Incremental ROC-AUC |
|---|---:|
| Certified IDR Entity (IDRE) | +0.12335 |
| Insurer offer / median insurer offer | +0.08806 |
| Insurer offer / QPA | +0.07183 |
| QPA / median QPA | +0.06551 |
| Practice specialty | +0.05576 |
| Provider offer / QPA | +0.05092 |
| Provider offer / median provider offer | +0.04030 |

When analysis was restricted to nonmissing single values, effects were smaller, indicating that some predictive power was in missingness itself. For instance, missing insurer-offer/median ratios had very high provider win rates. This pattern raises a leakage concern because the published missingness may reflect later procedural events. Geographic-region and raw-dollar patterns in anonymous offers could not justify individual linkage. Historical anonymous financial benchmark aggregates added comparatively little. Certified IDRE showed large outcome-rate differences across entities.

The prediction scope was extended from intake-stage attributes to late-stage dispute characteristics, incorporating submitted financial offers and IDRE information. The 30-feature model added IDRE, specialty, air-specific fields and six financial inputs. In matched full-Q3 CatBoost fits, Q4 AUC rose from 0.678861 to 0.834810 and accuracy from 83.7825% to 86.6083%. Log loss fell from 0.419141 to 0.323168. This produced a net improvement of 15,264 correct classifications. It is the largest demonstrated improvement, but the public data cannot confirm as-of availability of every feature.

The model retained financial ratios and IDRE. It excluded eventual default, the prevailing offer, outcome and closure information.

## 5. Specialist routing and financial feature engineering

The next model used 60 features. These included practice size, IDRE interactions with organizations and services, ratio ranges, offer gaps and log ratios. A global CatBoost and a specialist fit to disputes with both published offer ratios were combined. The routing rule uses available ratio presence, never eventual default status. The Q3-selected specialist weight was 70% within that subset. Q4 accuracy rose to 86.8286%, AUC 0.844927 and log loss 0.316738.

A 95-feature hierarchical residual alternative used cross-fitted organization/financial analog histories. It reached Q4 AUC 0.836949 and log loss 0.324899, with 34 fewer correct classifications than the incumbent at their respective thresholds. Exact historical analog coverage fell from roughly 37% in development to 5.5% in Q4. The data did not support replacing the incumbent with detailed historical rates.

The richer experiment generated 238 features and retained 202 after eliminating 36 train-constant fields. Additions included explicit raw missingness-token shares, specialty and code families, offer dispersion and same-line log quantities, relative benchmarks, date features, and train-only peer percentiles with minimum support of 30. Published missing-value tokens were preserved as distinct categorical states. Financial features were engineered from observed ratios without imputing unsupported claim-level monetary amounts. The Q3-selected ensemble used 50% of the 60-feature routed CatBoost prediction and 50% of rich LightGBM, with zero weight on rich CatBoost. Q4 accuracy was 86.9258%, AUC 0.847013 and log loss 0.314701. This added 525 net correct predictions over the 60-feature model. Most of that gain came from default cases, not contested cases.

Hyperparameter optimization used earlier and later initiation-date subsets within Q3, evaluating 12 initial configurations, four larger finalists and two refitted estimators. Neither tuned estimator improved upon the incumbent ensemble during Q4 evaluation. Development-based ensemble selection retained the incumbent.

## 6. Neural networks and ensemble weights

The first neural experiment used train-only categorical embeddings, robustly scaled numerical features with explicit missingness indicators, three residual MLP blocks, AdamW and early stopping. Compact (60) and rich (202) networks reached Q4 AUC 0.836784 and 0.843376 respectively. Neither improved the tree ensemble. Validation loss started rising after epoch five. The training implementation isolates data preparation, tree-model inference and PyTorch execution into separate processes to improve runtime reliability across native machine learning libraries. Neural network training supports Apple MPS and CPU execution.

A subsequent neural network experiment evaluated stronger regularization, piecewise-linear numerical representations and initiation-recency weighting. Model capacity was reduced, categorical dropout was increased, and financial variables were represented through piecewise-linear bases to capture nonlinear relationships across numerical ranges.

The three configurations produced the following Q4 results.

| Neural network configuration | Q4 ROC-AUC |
|---|---:|
| Regularized residual network | 0.842268 |
| Piecewise-linear numerical representation | 0.842209 |
| Recency-weighted numerical network | 0.833232 |

The recency-weighted configuration applied a 45-day half-life with a minimum sample-weight floor. This evaluated whether emphasizing more recently initiated disputes could improve temporal generalization and provide complementary predictions to the existing tree ensemble.

Although the recency-weighted neural network had lower standalone discrimination, development-based ensemble selection assigned it a 25% weight.

On Q4 evaluation, the resulting hybrid corrected 2,867 previous errors while introducing 2,356 new errors, producing a net improvement of 511 classifications, including 462 additional correct contested-dispute predictions.

### Final ensemble architecture

The final ensemble combines four estimators.

| Estimator | Role |
|---|---|
| Global CatBoost | General dispute outcome prediction |
| Specialist CatBoost | Prediction for disputes with both financial offer ratios available |
| LightGBM | Prediction using the expanded 202-feature representation |
| Recency-weighted neural network | Complementary nonlinear prediction |

Let G, S, L and N represent the predicted provider victory probabilities from global CatBoost, specialist CatBoost, LightGBM and the neural network, respectively.

The routed CatBoost probability depends on the available offers.

- P = 0.30G + 0.70S when both offer ratios are available.
- P = G otherwise.

The final probability combines the routed prediction with LightGBM and the neural network.

`P(final) = 0.375P + 0.375L + 0.25N`

Ensemble weights were selected using Q3 development data and held constant during Q4 evaluation.

The classification operating point of 0.48595 was selected by maximizing accuracy on Q3 development data and held constant during Q4 evaluation. Full precision is maintained in the model configuration.

This threshold determines the predicted class. The selection policy uses the full probability.

## 7. Model comparison

All numbers below describe Q4. Thresholds and sample sizes differ where noted.

| Candidate | Accuracy | AUC | Log loss | Decision |
|---|---:|---:|---:|---|
| Always provider | 83.9095% | 0.500000 | — | Baseline |
| Full-Q3 CatBoost, 20 features, 0.5 | 83.7825% | 0.678861 | 0.419141 | Superseded |
| Full-Q3 CatBoost, 30 features, 0.5 | 86.6083% | 0.834810 | 0.323168 | Offer-stage features added |
| 60-feature routed CatBoost | 86.8286% | 0.844927 | 0.316738 | Retained component |
| Hierarchical residual | 86.8223% | 0.836949 | 0.324899 | Rejected |
| 202-feature tree ensemble | 86.9258% | 0.847013 | 0.314701 | Retained component |
| Tuned-tree selection | 86.9258% | 0.847013 | 0.314701 | No replacement |
| Original rich NN | 86.8391% | 0.843376 | 0.320381 | Rejected alone |
| Recency NN | 85.7232% | 0.833232 | 0.339344 | Retained in blend |
| **Final hybrid** | **87.0204%** | **0.848294** | **0.312413** | **Frozen** |

## 8. Final diagnostics and interpretation

| Metric | Final value |
|---|---:|
| TP / TN / FP / FN (provider positive) | 446,455 / 23,609 / 63,308 / 6,805 |
| Provider precision / recall / F1 | 87.5809% / 98.4987% / 0.927195 |
| Insurer precision / recall / F1 | 77.6254% / 27.1627% / 0.402434 |
| Balanced accuracy | 62.8307% |
| Matthews correlation coefficient | 0.409058 |
| Average precision, provider / insurer | 0.966381 / 0.584113 |
| Brier score / 10-bin ECE | 0.097319 / 0.020147 |
| Predicted mean / observed provider rate | 85.5852% / 83.9095% |
| Contested accuracy / AUC (468,701 cases) | 85.0606% / 0.803830 |
| Default accuracy / AUC (71,468 cases) | 99.8713% / 0.999929 |
| Within-group contested ROC-AUC | 0.57502 |

Within-group ROC-AUC measures discrimination among contested disputes sharing the same IDRE, provider domain and payer domain. The aggregate metric is weighted by the number of comparable positive-negative outcome pairs within each group.

### Performance interpretation

The selected operating point favors provider recall under the observed class imbalance. Provider recall reached 98.50%, while insurer recall was 27.16%. Insurer victories classified as provider victories account for 90.29% of all classification errors.

Accuracy improved by 3.11 percentage points over the majority-class baseline, corresponding to a 19.33% reduction in classification errors.

The Q3 development-to-Q4 performance decline indicates temporal generalization challenges. Contested-dispute performance and within-organization discrimination identify the principal opportunities for further predictive improvement.

Paired model comparisons showed a net improvement of 511 classifications over the previous ensemble. A provider-domain cluster bootstrap estimated a 95% confidence interval of +0.0019 to +0.2260 percentage points for the accuracy improvement.

Probability calibration was evaluated using the Brier score and expected calibration error. The mean predicted provider victory probability exceeded the observed outcome rate by 1.68 percentage points, indicating aggregate overestimation. Calibration is particularly relevant when predicted probabilities are used as inputs to expected-recovery calculations.

The final ensemble improved overall accuracy, discrimination and probabilistic performance relative to the previous tree ensemble. However, insurer recall and balanced accuracy declined at the selected classification operating point. This trade-off reinforces the distinction between probability estimation, classification threshold selection and operational claim prioritization.

### Classification thresholds

| Optimization criterion | Threshold |
|---|---:|
| Selected classification threshold | 0.48595 |
| Maximum accuracy | 0.46796 |
| Maximum MCC | 0.58834 |
| Maximum insurer F1-score | 0.77775 |
| Maximum Youden's J / KS statistic | 0.87074 |
| Minimum ROC distance to ideal point | 0.86058 |

Alternative operating points were evaluated retrospectively on Q4 to characterize classification trade-offs. The maximum attainable Q4 accuracy through global threshold adjustment was 87.0331%, indicating limited improvement potential from threshold optimization alone.

### Ranking by win probability

| Selection coverage | Disputes selected | Provider victories | Observed win rate | Lift |
|---|---:|---:|---:|---:|
| Top 10% | 54,018 | 54,008 | 99.98% | 1.192× |
| Top 25% | 135,045 | 134,635 | 99.70% | 1.188× |
| Top 50% | 270,089 | 261,946 | 96.99% | 1.156× |
| Entire population | 540,177 | 453,260 | 83.91% | 1.000× |

Default disputes represented 82.84% of the highest-ranked decile. A separate contested-dispute analysis was therefore conducted to assess ranking performance independently of default cases.

| Contested-dispute coverage | Disputes selected | Provider victories | Observed win rate |
|---|---:|---:|---:|
| Top 10% | 46,871 | 46,724 | 99.69% |
| Top 25% | 117,176 | 116,021 | 99.01% |
| Top 50% | 234,351 | 223,190 | 95.24% |
| Entire contested population | 468,701 | 391,257 | 83.48% |

Cumulative gains and lift demonstrate the model's ability to concentrate favorable outcomes within ranked dispute subsets, independently of the binary classification threshold. Dispute status is used here for retrospective performance segmentation.

### Model interpretability

Native CatBoost feature importance and LightGBM gain identified Certified IDR Entity, organizational interactions and financial missingness as prominent predictive signals.

Grouped permutation importance evaluates feature sensitivity across the complete four-estimator ensemble. The analysis measures changes in ROC-AUC, accuracy, log loss and insurer average precision across repeated feature-group permutations.

Feature groups include financial information, IDRE, organizational characteristics, clinical and service information, calendar features, dispute structure, financial missingness and peer-relative benchmarks.

Native and permutation importance measure predictive contribution and sensitivity, not causal effects. Overlapping feature groups are not interpreted as additive contributions.

Detailed results are available in `outputs/idr/evaluation_report.html` and `outputs/idr/evaluation_report.json`.

## 9. Reproducibility

The final implementation separates model inference, evaluation and training reproduction.

| Component | Responsibility |
|---|---|
| `prediction/model.py` | Ensemble inference and encoded feature validation |
| `prediction/evaluate.py` | Statistical evaluation, inference replay and model interpretation |
| `prediction/rebuild.py` | Training pipeline reproduction |
| `prediction/training_source.zip` | Original data preparation and training implementation |
| `model_config.json` | Feature schema, model configuration and historical training metadata |
| `financial_reference.npz` | Financial peer-reference distributions |
| `evaluation_dataset.npz` | Local-only encoded features, labels and predictions |
| `evaluation_report.html` | Visual model evaluation report |
| `evaluation_report.json` | Machine-readable evaluation results |
| `reproducibility_manifest.json` | Artifact integrity and reproducibility metadata |

The four fitted estimators are stored in `outputs/idr/`.

- `catboost_global.cbm`
- `catboost_offer_specialist.cbm`
- `lightgbm_global.txt`
- `neural_network_recency.pt`

Automated validation covers saved-model inference replay, probability and classification consistency, feature-schema validation, missing-value handling, unknown categories and batch inference consistency.

Frozen-model replay reproduces the saved evaluation results without retraining. The original training procedure is retained separately for complete model reconstruction. Newly fitted parameters may vary across hardware and software environments.

Large source and evaluation datasets are maintained separately from Git. See the [reproduction instructions](../README.md#reproduce-the-analysis) for data requirements and commands.

## 10. From predicted wins to estimated recovery

A high probability of winning does not determine the size of a payment. The selection policy multiplies each estimated positive additional payment by the predicted probability of a provider victory. The historical evaluation multiplies that same amount by the observed binary outcome. Losses contribute zero. No collection rate, commission or processing cost enters this comparison.

The earlier unit-value benchmark and illustrative company-contribution scenario are preserved in `selection/research_source.zip`. The active selection pipeline estimates monetary components, validates payment and refund scenarios on anonymous observations, and ranks supported single-line disputes. It compares three policies across 1% through 100% capacity and a separate top-ten setting.

### Compare the same workload

Of the 540,177 prediction cases, 315,434 supported the monetary comparison. At 10% capacity each policy selected 31,544 disputes. The portfolios shared 28,805 disputes and differed by 2,739 selections each.

| Q4 result | Amount ranking | Amount × probability |
| --- | ---: | ---: |
| Provider victories | 26,115 | 27,300 |
| Win rate | 82.79% | 86.55% |
| Estimated recovery | $1,059.75M | $1,068.87M |

The $9.12M estimated difference equals 0.86% of the traditional estimate. This result concerns a different ranking and population from the probability-only top decile in section 8.

### Quantify uncertainty

The paired bootstrap keeps each selected portfolio fixed and resamples entire provider or payer domain clusters. Both policies receive the same resampled clusters within a replicate. Each analysis uses 5,000 replicates.

| Population | Estimated difference | Provider-cluster 95% interval | Payer-cluster 95% interval |
| --- | ---: | ---: | ---: |
| Full supported pool | $9.12M | −$10.42M to $31.50M | −$12.28M to $31.61M |
| Excluding the largest 1% by estimated amount | $8.38M | −$7.58M to $21.93M | −$8.93M to $24.66M |

All four intervals include zero. The result remains inconclusive after excluding the largest 1%. Domain clusters approximate correlated disputes, and the two separate analyses cannot account for all relationships across providers and payers. A prospective study would need to compare actual collections under equal review budgets.

## 11. Analyst assignment and reporting

The allocator filters for eligibility, availability, deadlines and prior assignment. With uniform processing times and compatible skills, it selects the highest-ranked disputes. With different handling times or skill constraints, it uses mixed-integer optimization. The evaluator adds outcomes after assignments are fixed.

The quarterly staffing estimate rounds up to 41 analysts at six productive hours per day across 65 days. The daily simulation uses an independent roster of 40 analysts. Neither assumption comes from observed handling times.

The local dashboard uses a hypothetical arrival day and detailed case-level estimates. The public build uses aggregate evaluation results and a synthetic example queue. The saved daily comparison remains tied to the historical scenario when the user changes staffing.
