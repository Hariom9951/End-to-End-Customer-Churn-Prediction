# End-to-End Customer Churn Prediction

[![Run Tests](https://github.com/Hariom9951/End-to-End-Customer-Churn-Prediction/actions/workflows/test.yml/badge.svg)](https://github.com/Hariom9951/End-to-End-Customer-Churn-Prediction/actions/workflows/test.yml)
![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.103.0-009688.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

An end-to-end machine learning pipeline to predict telecom customer churn on the IBM Telco Customer Churn dataset — covering data ingestion, domain-driven feature engineering, hyperparameter optimization with Optuna, experiment tracking via MLflow, SHAP-based model explainability, automated testing, and containerized REST API serving with FastAPI and Docker.

---

## Model Results

| Model | ROC-AUC | F1 Score |
|---|---|---|
| Dummy Baseline (`most_frequent`) | 0.50 | 0.00 |
| XGBoost Default | 0.81 | 0.55 |
| **XGBoost + Optuna (50 trials, 5-fold CV)** | **0.85** | **0.56** |

---

## Business Impact

A telecom provider with 100,000 customers and a ~26% churn rate loses roughly 26,000 customers per month.

Using this model (ROC-AUC 0.85):
- Flagging 70% of at-risk churners proactively before they leave
- Retaining 30% of those flagged customers through targeted retention campaigns
- Translates to **~5,400 customers retained per month**

At an average revenue of \$65/month per subscriber, that represents **~\$350,000 in monthly recurring revenue protected**.

---

## Architecture & Project Structure

```text
End-to-End-Customer-Churn-Prediction/
├── .github/
│   └── workflows/
│       └── test.yml             # GitHub Actions CI pipeline (pytest on push/PR)
├── api/
│   └── main.py                  # FastAPI inference service with per-prediction SHAP explanations
├── data/
│   └── raw/
│       └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   └── eda.ipynb                # Exploratory data analysis and distribution plots
├── reports/
│   ├── numeric_distributions.png
│   ├── shap_summary.png         # Global feature importance summary
│   └── shap_waterfall.png       # Single-customer SHAP explanation chart
├── src/
│   ├── ingest.py                # Data loading, cleaning, and schema validation
│   ├── features.py              # Feature engineering & categorical encoding
│   ├── train.py                 # Stratified splitting, baseline & XGBoost training
│   ├── tune.py                  # Optuna 5-fold CV hyperparameter optimization
│   ├── evaluate.py              # MLflow experiment tracking & model logging
│   └── shap_explain.py          # Global & local SHAP plot generation
├── tests/
│   └── test_pipeline.py         # Unit & pipeline validation tests
├── Dockerfile                   # Container image for FastAPI serving
├── LICENSE                      # MIT License
├── requirements.txt             # Pinned Python dependencies
└── README.md
```

---

## Key Highlights

- **Data Validation (`src/ingest.py`)**: Cleans whitespace-encoded `TotalCharges`, converts `Churn` to binary (`0`/`1`), removes `customerID`, and asserts zero unexpected nulls across 7,032 records.
- **Feature Engineering (`src/features.py`)**: Adds 5 behavioral & risk features on top of the raw attributes:
  - `charges_per_month` — normalized spend across customer tenure (`TotalCharges / (tenure + 1)`)
  - `is_long_tenure` — loyalty indicator (`tenure > 24`)
  - `is_new_customer` — early-lifecycle risk flag (`tenure <= 6`)
  - `num_services` — count of active telecom/streaming/security add-ons
  - `high_risk` — flag for high monthly charges (`MonthlyCharges > 65`) combined with a `Month-to-month` contract
- **Imbalance-Aware Optimization (`src/train.py`, `src/tune.py`)**: Uses stratified train/test splitting and tunes `XGBClassifier` (including `scale_pos_weight`) over 50 Optuna trials with 5-fold stratified ROC-AUC cross-validation.
- **Experiment Tracking (`src/evaluate.py`)**: Logs parameters, test AUC, test F1, and serialized XGBoost artifacts to MLflow under the `telco-churn` experiment.
- **Explainable Predictions (`src/shap_explain.py`, `api/main.py`)**: Returns not only a churn probability and binary prediction, but also the `top_reason` driver and full per-feature SHAP contributions for every API request.

---

## Tech Stack

- **Data & Modeling:** pandas, NumPy, scikit-learn, XGBoost, LightGBM
- **Hyperparameter Tuning:** Optuna (50 trials, 5-fold CV)
- **Explainability:** SHAP (`TreeExplainer`)
- **Experiment Tracking:** MLflow
- **API Serving:** FastAPI, Uvicorn, Pydantic
- **Testing & CI:** pytest, GitHub Actions
- **Containerization:** Docker

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Hariom9951/End-to-End-Customer-Churn-Prediction.git
cd End-to-End-Customer-Churn-Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Pipeline Scripts

```bash
# Train baseline and default XGBoost models
python src/train.py

# Run Optuna hyperparameter tuning
python src/tune.py

# Log default vs. tuned experiments to MLflow
python src/evaluate.py

# Generate SHAP explainability charts in reports/
python src/shap_explain.py
```

### 4. Run Tests

```bash
pytest tests/ -v
```

---

## Serving the Prediction API

### Run Locally

```bash
uvicorn api.main:app --reload
```

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### Run with Docker

```bash
docker build -t churn-prediction-api .
docker run -p 8000:8000 churn-prediction-api
```

### API Endpoints

- `GET /` — Service status check
- `GET /health` — Health probe (`{"status": "ok"}`)
- `POST /predict` — Accepts encoded customer attributes and engineered features, returning:
  - `churn_probability`
  - `churn_prediction` (`0` or `1`)
  - `top_reason` (feature with highest absolute SHAP impact)
  - `shap_values` (per-feature SHAP attribution dictionary)

---

## SHAP Explainability

### Global Feature Importance

![SHAP Summary](reports/shap_summary.png)

### Single-Customer Waterfall Explanation

![SHAP Waterfall](reports/shap_waterfall.png)

---

## Author

Built and maintained by **Hariom Yadav** ([@Hariom9951](https://github.com/Hariom9951)).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
