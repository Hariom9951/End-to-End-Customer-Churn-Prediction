# Model Card: Telco Customer Churn Prediction Pipeline

## Model Details

- **Model Name:** Logistic Regression (L2 Regularized, `liblinear` solver)
- **Pipeline Artifact:** `models/churn_pipeline.joblib`
- **Framework:** Scikit-learn `Pipeline` (`FeatureEngineer` -> `ColumnTransformer` -> `LogisticRegression`)
- **Hyperparameter Optimization:** Optuna TPE Sampler (25 trials, 5-fold Stratified Cross-Validation on training split only)
  - `C = 4.746055879838281`, `penalty = "l2"`, `class_weight = None`, `solver = "liblinear"`, `max_iter = 1000`
- **Probability Calibration:** Uncalibrated Logistic Regression retained because out-of-fold Brier score (`0.1330`) matched Platt sigmoid calibration (`0.1330`) with no calibration gain required.
- **Selected Decision Threshold:** `0.325` (validated via out-of-fold cost-sensitive optimization with $C_{FN} = \$350$, $C_{FP} = \$50$, and $\le 35\%$ outreach budget constraint; also coincides with the F1-optimal OOF threshold).
- **Author:** Hariom Yadav ([@Hariom9951](https://github.com/Hariom9951))

## Intended Use

- **Primary Use Case:** Identify telecom customers at elevated risk of churning in the next billing cycle to prioritize proactive retention outreach and contract-upgrade incentives.
- **Out-of-Scope Uses:** Automated punitive account actions, credit/underwriting decisions, or causal attribution of churn without randomized A/B testing.

## Training & Evaluation Data

- **Dataset:** IBM Telco Customer Churn (`7,043` unique customers, `26.54%` positive churn rate).
- **Split Strategy:** Stratified `80/20` split (`5,634` train / `1,409` holdout test, `random_state = 42`). All imputers, scalers, encoders, hyperparameter tuning, calibration checks, and threshold sweeps were executed strictly within the training split; the test set remained untouched until final evaluation.
- **Missing Values:** `11` records with `tenure == 0` had blank `TotalCharges`; imputed via `SimpleImputer(strategy="median")` inside the training pipeline.

## Quantitative Performance (Untouched Holdout Test Set, n = 1,409)

| Metric | Estimate (`t = 0.325`) | 95% Bootstrap CI (1,000 resamples) |
|---|---|---|
| ROC-AUC | **0.8484** | [0.8261, 0.8685] |
| PR-AUC | **0.6587** | [0.6078, 0.7083] |
| F1 Score | **0.6246** | [0.5860, 0.6588] |
| Recall (Sensitivity) | **0.7406** | [0.6948, 0.7825] |
| Precision | **0.5400** | [0.4948, 0.5807] |
| Specificity | **0.7720** | [0.7453, 0.7958] |
| Balanced Accuracy | **0.7563** | [0.7314, 0.7807] |
| Accuracy | **0.7637** | [0.7417, 0.7842] |
| Brier Score | **0.1349** | [0.1239, 0.1444] |

## Explainability & Fairness Considerations

- Global SHAP (`LinearExplainer`) and permutation importance identify `MonthlyCharges`, `InternetService` (Fiber optic vs. DSL), `num_services`, `Contract` (`Month-to-month` vs. `Two year`), `charges_per_month`, and `TotalCharges` as top predictive signals.
- Statistical Chi-square testing confirmed `gender` has no significant association with churn ($p = 0.4866$, Cramér's $V = 0.0083$), and permutation importance for `gender` is `-0.00013`.
- Explanations reflect statistical associations in historical observational data, not causal effects.

## Monitoring & Limitations

- Reference-vs-test drift check (`src/drift.py`) shows `Max PSI = 0.01249` across features and `0.00986` on predicted probabilities (well below the `0.10` monitoring threshold).
- Static cross-sectional snapshot lacks temporal behavioral logs (support tickets, network outage events, competitor promos); production deployment should pair monthly PSI monitoring with a randomized A/B retention test.
