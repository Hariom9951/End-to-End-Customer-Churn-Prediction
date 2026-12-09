# End-to-End Customer Churn Prediction

**Live Demo:** [https://end-to-end-customer-churn-prediction-kwzu.onrender.com](https://end-to-end-customer-churn-prediction-kwzu.onrender.com)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render%20Web%20App-46E3B7?logo=render&logoColor=white)](https://end-to-end-customer-churn-prediction-kwzu.onrender.com)
[![CI/CD - Lint, Test, Smoke Check, GHCR & Render](https://github.com/Hariom9951/End-to-End-Customer-Churn-Prediction/actions/workflows/test.yml/badge.svg)](https://github.com/Hariom9951/End-to-End-Customer-Churn-Prediction/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.118-009688?logo=fastapi&logoColor=white)
![Plotly.js](https://img.shields.io/badge/Plotly.js-2.35-3F4F75?logo=plotly&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-3.4-0194E2?logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![GHCR](https://img.shields.io/badge/Registry-GHCR-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Deploy-Render%20Free%20Tier-46E3B7)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end, leakage-free machine learning and customer retention analytics platform built on the IBM Telco Customer Churn dataset (`7,043` customers) and engineered for **completely free production deployment** via **GitHub Container Registry (GHCR)** and a **single Render Free Web Service** (`512 MB RAM`, `0.1 CPU`).

---

## Live Deployment

- **Status:** Deployed & Verified Live on **Render's free tier** using Docker images published through **GitHub Container Registry (GHCR)** and **GitHub Actions CI/CD**.
- **Interactive Dashboard:** https://end-to-end-customer-churn-prediction-kwzu.onrender.com
- **Swagger API Documentation:** https://end-to-end-customer-churn-prediction-kwzu.onrender.com/docs
- **Health Check:** https://end-to-end-customer-churn-prediction-kwzu.onrender.com/health
- **Model Information:** https://end-to-end-customer-churn-prediction-kwzu.onrender.com/model-info

> **Note:** Because Render's free web service sleeps after inactivity, the first request after an idle period may take longer (typically 15–40 seconds) while the container wakes up.

---

## Business Problem & Objectives

Subscription telecom providers lose disproportionate recurring revenue when high-MRR subscribers churn. In the IBM Telco dataset, **26.54% of customers (`1,869 / 7,043`) churned**, representing **\$139,130.85/month (30.50% of total MRR)**.

**Objectives:**
1. **Zero Data Leakage:** Stratified 80/20 split (`5,634` train / `1,409` test) before imputation, scaling, encoding, Optuna tuning, resampling, or threshold optimization.
2. **Fair Model Selection:** Benchmark **Logistic Regression**, **Random Forest**, and **XGBoost** against a **Dummy Baseline** under identical 5-fold stratified CV.
3. **Cost-Sensitive Decisioning:** Replace the default `0.50` cutoff with a validated threshold (`0.325`) minimizing asymmetric FN/FP costs (`$350 / $50`) within a `35%` retention outreach budget.
4. **Separated Training vs. Lightweight Serving:** Run heavy training/analytics offline and deploy a slim `requirements-prod.txt` FastAPI + HTML5/Plotly.js web app consuming read-only artifacts (`164.0 MB` peak RSS locally).

---

## Architecture

```mermaid
flowchart TB
    subgraph Offline["Offline / CI Training Environment (requirements-train.txt)"]
        A["Raw Telco CSV + Pandera Validation"] --> B["Stratified 80/20 Split"]
        B --> C["FeatureEngineer + ColumnTransformer in 5-Fold CV"]
        C --> D["Optuna Tuning: LR / RF / XGBoost + Imbalance Evaluation"]
        D --> E["OOF Selection, Calibration and Cost-Sensitive Threshold"]
        E --> F["SHAP LinearExplainer Baseline + Analytics Bundle"]
        A --> G["K-Means Segmentation + PostgreSQL Analytics"]
    end

    subgraph Artifacts["Packaged Read-Only Production Artifacts"]
        M1["models/churn_pipeline.joblib"]
        M2["Threshold Configuration and Model Metadata"]
        M3["models/explainer_baseline.json"]
        M4["reports/analytics_bundle.json"]
    end

    subgraph Prod["Render Free Web Service (512 MB RAM / 0.1 CPU)"]
        API["FastAPI + Single Uvicorn Worker"]
        UI["HTML5 / CSS3 / JavaScript + Plotly.js Dashboard"]
        REST["Endpoints: /predict, /predict/batch, /health, /model-info, /docs"]
        API --> UI
        API --> REST
    end

    E --> M1
    E --> M2
    F --> M3
    F --> M4
    G --> M4

    M1 --> GHCR
    M2 --> GHCR
    M3 --> GHCR
    M4 --> GHCR

    GHCR["Docker Image - GitHub Container Registry"] --> API
    UI --> USER["Live Customer Churn Analytics Dashboard"]
```

---

## Dataset & Preprocessing

- **Dataset:** IBM Telco Customer Churn (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, `7,043` unique customers, `21` columns).
- **Schema & Quality:** Zero duplicate `customerID`s; `11` rows (`tenure == 0`) have blank `TotalCharges`, coerced to `NaN` in `src/ingest.py` and imputed inside training folds via `SimpleImputer(strategy="median")`.
- **Leakage-Free Engineered Features (`src/features.py`):** `charges_per_month`, `charge_ratio_to_monthly`, `is_long_tenure`, `is_new_customer`, `num_services`, `high_risk`, `has_auto_payment`, and `has_protection_bundle`, transformed into `53` model-ready features inside `ColumnTransformer`.

---

## Exploratory Data Analysis & Statistical Findings

- **EDA (`notebooks/eda.ipynb`):** Month-to-month contracts churn at **42.7%** (vs. **11.3%** 1-year and **2.8%** 2-year); Fiber optic users churn at **41.9%** (vs. **19.0%** DSL); Electronic check payers churn at **45.3%** (vs. **15.2%–16.7%** automatic payments).
- **Hypothesis Testing (`notebooks/statistical_analysis.ipynb`, Holm-Bonferroni corrected):**
  - `Contract` vs. Churn: $\chi^2 = 1184.60$, Cramér's $V = 0.4101$, $p_{adj} = 8.795 \times 10^{-257}$
  - `OnlineSecurity` ($V = 0.3474$), `TechSupport` ($V = 0.3429$), `InternetService` ($V = 0.3225$), `PaymentMethod` ($V = 0.3034$)
  - `gender` vs. Churn: $p_{adj} = 0.4866$, $V = 0.0083$ (non-significant negative control)
  - `tenure` Welch's t-test: diff `-19.59` mo, 95% CI `[-20.69, -18.49]`, Cohen's $d = -0.8522$
  - `MonthlyCharges` Welch's t-test: diff `+$13.18`, 95% CI `[+11.77, +14.58]`, Cohen's $d = +0.4463$
  - VIF: `TotalCharges = 9.544`, `tenure = 5.847` (expected collinearity)

![EDA Churn Drivers](reports/eda_churn_drivers.png)

---

## Model Comparison, Imbalance & Selection (`reports/model_comparison.csv`)

| Model | Threshold | CV ROC-AUC (Mean ± Std) | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---|---|---|---|---|---|---|---|
| Dummy Baseline | 0.500 | 0.5000 ± 0.0000 | 0.2654 | 0.5000 | 0.2654 | 0.0000 | 0.0000 | 0.0000 | 0.2654 |
| **Logistic Regression (Optuna)** | **0.325** | **0.8505 ± 0.0141** | **0.6714** | **0.8484** | **0.6587** | 0.6246 | 0.7406 | 0.5400 | **0.1349** |
| Random Forest (Optuna) | 0.500 | 0.8478 ± 0.0108 | 0.6622 | 0.8440 | 0.6561 | **0.6405** | **0.7861** | 0.5404 | 0.1579 |
| XGBoost (Optuna) | 0.500 | 0.8501 ± 0.0136 | 0.6699 | 0.8452 | **0.6608** | 0.6293 | 0.7807 | 0.5271 | 0.1549 |

- **95% Bootstrap CIs (`n=1,000`) for Selected Logistic Regression (`t = 0.325`):** ROC-AUC `[0.8261, 0.8685]`, PR-AUC `[0.6078, 0.7083]`, Recall `[0.6948, 0.7825]`, Precision `[0.4948, 0.5807]`, F1 `[0.5860, 0.6588]`, Brier `[0.1239, 0.1444]`.
- **Why Logistic Regression Won:** Highest 5-fold CV ROC-AUC (`0.8505`), highest CV PR-AUC (`0.6714`), lowest Brier score (`0.1330` OOF, `0.1349` test), and full linear interpretability without requiring `xgboost` or `shap` in production.
- **Imbalance & Thresholding:** Evaluating `class_weight`, `RandomOverSampler`, `RandomUnderSampler`, and `SMOTENC` strictly inside CV folds showed weighting/resampling worsened probability calibration (`Brier 0.1330 -> 0.1621`) and `SMOTENC` lowered ROC-AUC (`0.8402`). Pairing uncalibrated Logistic Regression with OOF cost-sensitive threshold `0.325` cut OOF expected FN/FP cost by **32.4%** (`$259,550 -> $175,500`) within the `35%` contact budget.

![ROC Curves](reports/roc_curves.png)
![Threshold Optimization](reports/threshold_optimization.png)

---

## Explainable AI, Customer Segmentation & Business Simulation

- **Exact Production Linear SHAP:** Because the selected model is Logistic Regression, `src/predict.py` computes mathematically exact `LinearExplainer` attributions ($w_j (x_j - \mu_j^{\text{train}})$, verified `0.0` max discrepancy vs. `shap.LinearExplainer`) using `models/explainer_baseline.json` (`3.5 KB`) without importing `shap`.
- **Global Drivers (`src/shap_explain.py`):** Top SHAP features are `MonthlyCharges`, `InternetService_Fiber optic`, `num_services`, `InternetService_DSL`, and `Contract_Month-to-month`; dropping `Contract` caused the largest CV ablation drop (`-0.0062`).
- **Customer Segmentation (`src/segmentation.py`, `k=3`, Silhouette `0.2621` without `Churn` input):**
  - **Budget Steady Loyalists** (`1,939`, `12.33%` churn, `$6,611/mo` at risk)
  - **High-Spend At-Risk Newcomers** (`2,890`, `44.33%` churn, **`$98,356/mo` at risk**)
  - **High-Value Loyalists** (`2,214`, `15.76%` churn, `$34,164/mo` at risk)
- **Business Simulation (`notebooks/business_impact.ipynb`):** Hypothetical simulation (100k base, `$64.76` ARPU, 75% margin, 12m horizon, `$50` offer cost, 30% save rate) projects **5,898 saved customers** and **`$1,617,123` net 12M benefit** at `t = 0.325`. Proposed 50/50 A/B test requires **777 users/arm (`1,554` total)** for 80% power on a 7pp MDE.

![SHAP Summary](reports/shap_summary.png)
![PCA Customer Segments](reports/pca_clusters.png)

---

## Low-Memory Production Performance Benchmarks

Measured locally on a **single Uvicorn worker** (`--workers 1`, `PORT=10000`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`):

| Metric | Measured Result | Render Free Limit |
|---|---|---|
| Startup Time to `/health` 200 OK | **4.98 s** | — |
| Idle RSS Memory | **162.3 MB** | 512 MB |
| Peak RSS Memory (Dashboard + Analytics + Batch 50) | **164.0 MB** | 512 MB (~348 MB headroom) |
| `GET /` (HTML5 Dashboard) | **2.71 ms** median (`131.34 ms` first hit) | — |
| `GET /health` | **4.64 ms** median (`5.11 ms` max) | — |
| `GET /model-info` | **2.67 ms** median (`4.05 ms` max) | — |
| `GET /api/analytics` (226.8 KB bundle) | **31.69 ms** median (`38.40 ms` max) | — |
| `POST /predict` (with Linear SHAP) | **40.58 ms** median (`59.08 ms` max) | — |
| `POST /predict/batch` (50 rows + Linear SHAP) | **40.77 ms** median (`44.35 ms` max) | — |

> *Note:* Container image size and `docker stats` under `--memory=512m --cpus=0.1` are executed automatically in `.github/workflows/test.yml` on `ubuntu-latest` (Docker Desktop daemon was not running locally).

---

## API Endpoints & Production Web Dashboard

- `GET /` — Responsive 10-tab **HTML5 + CSS3 + Plotly.js** dashboard (Overview, Churn Stats, EDA, Statistical Tests, Model Comparison, Live Prediction Form, Explainability, Segmentation, Business ROI Calculator, Methodology)
- `GET /docs` — Interactive FastAPI Swagger UI
- `GET /health` — Lightweight readiness check
- `GET /model-info` — Selected model metadata, calibrated status, thresholds, CV & holdout metrics
- `GET /api/analytics` & `GET /api/analytics/{section}` — Precomputed read-only analytics JSON
- `POST /predict` — Single raw customer prediction + exact Linear SHAP drivers + retention action
- `POST /predict/batch` — Up to `100` raw customers per request

---

## Local Installation, Training, Inference & Docker Commands

### Separated Dependency Files
- **Production inference only:** `pip install -r requirements-prod.txt`
- **Offline training & notebooks:** `pip install -r requirements-train.txt`
- **Development, linting, tests & optional local Streamlit:** `pip install -r requirements-dev.txt`

### Local Training & Analytics Generation
```bash
pip install -r requirements-train.txt
python -m src.train
python -m src.shap_explain
python -m src.segmentation
python -m src.drift
python -m src.build_analytics
```

### Local Production Inference Server
```bash
pip install -r requirements-prod.txt
uvicorn api.main:app --host 0.0.0.0 --port 10000 --workers 1
# Open http://127.0.0.1:10000/ (Dashboard) or http://127.0.0.1:10000/docs (Swagger)
```

### Optional Local Streamlit & PostgreSQL Analytics
```bash
streamlit run dashboard/app.py
# PostgreSQL setup instructions: see sql/README.md
```

### Docker Build & Render-Equivalent Local Run
```bash
docker build -t churn-prod .
docker run --rm -p 10000:10000 --memory=512m --cpus=0.1 -e PORT=10000 churn-prod
```

### Linting & Tests
```bash
ruff check src api dashboard tests sql/load_data.py
pytest tests/ -v
```

---

## CI/CD, GHCR & Render Free Deployment

- **CI/CD (`.github/workflows/test.yml`):** On push/PR, runs Ruff lint, Pytest (`13` tests), required artifact checks, `linux/amd64` Docker build, and container smoke tests under `--memory=512m --cpus=0.1`. On `main` push only, publishes `:latest` and `:sha-<commit>` to `ghcr.io/hariom9951/end-to-end-customer-churn-prediction` via `GITHUB_TOKEN`, and triggers `RENDER_DEPLOY_HOOK_URL` (with verified image digest) if configured.
- **Manual Retraining (`.github/workflows/train.yml`):** Triggered via `workflow_dispatch` to refresh model and analytics artifacts on demand.
- **Full Deployment Walkthrough (GHCR Public visibility, Render Existing Image / `render.yaml`, GitHub Secrets, Cold Starts & Troubleshooting):** See **[DEPLOYMENT.md](DEPLOYMENT.md)**.
- **Live Deployment:** Deployed at [https://end-to-end-customer-churn-prediction-kwzu.onrender.com](https://end-to-end-customer-churn-prediction-kwzu.onrender.com) (see [Live Deployment](#live-deployment) for API, health-check, and Swagger links).

---

## Troubleshooting

- **Render fails to pull GHCR image:** Ensure the GHCR package visibility is set to **Public** under GitHub Packages settings (see `DEPLOYMENT.md`).
- **Initial request after idle takes 20–40s:** Normal Render Free Tier cold start after ~15 minutes of inactivity; the UI shows a friendly cold-start loading indicator automatically.
- **HTTP 422 on `/predict`:** Ensure categorical strings match exact Telco categories (e.g., `"Month-to-month"`, `"Fiber optic"`, `"Electronic check"`). `TotalCharges` may be omitted or `null` for `tenure = 0`.
- **Docker build missing artifacts:** Run `python -m src.train`, `python -m src.shap_explain`, and `python -m src.build_analytics` before building, and verify `.dockerignore` does not exclude `models/churn_pipeline.joblib` or `reports/analytics_bundle.json`.

---

## Author & License

Built and maintained by **Hariom Yadav** ([@Hariom9951](https://github.com/Hariom9951)) under the [MIT License](LICENSE).
