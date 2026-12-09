"""Comprehensive unit and integration tests for data, leakage, modeling, thresholds, and API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import load_config, resolve_path
from src.evaluate import compute_classification_metrics, optimize_thresholds
from src.features import FeatureEngineer, build_preprocessing_pipeline
from src.ingest import clean_raw_dataframe, load_data
from src.predict import load_inference_bundle, predict_customers
from src.train import split_data
from src.tune import build_model_pipeline

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 89.5,
    "TotalCharges": 268.5,
}


# ---------------------------------------------------------------------------
# 1. Data Ingestion & Schema Validation Tests
# ---------------------------------------------------------------------------
def test_load_data_shape_and_target():
    df = load_data()
    assert len(df) == 7043
    assert df.shape[1] == 20
    assert set(df["Churn"].unique()) == {0, 1}
    assert 0.20 < df["Churn"].mean() < 0.35


def test_clean_raw_dataframe_dedup_and_whitespace():
    raw = pd.read_csv(resolve_path(load_config()["paths"]["raw_data"])).head(5)
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    cleaned = clean_raw_dataframe(dup, drop_customer_id=True, require_target=True)
    assert len(cleaned) == 5
    assert "customerID" not in cleaned.columns
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])


# ---------------------------------------------------------------------------
# 2. Feature Engineering & Preprocessing Tests
# ---------------------------------------------------------------------------
def test_feature_engineering_outputs_and_types():
    df = load_data().head(50)
    feat = FeatureEngineer().transform(df.drop(columns=["Churn"]))
    expected_new = [
        "charges_per_month",
        "charge_ratio_to_monthly",
        "is_long_tenure",
        "is_new_customer",
        "num_services",
        "high_risk",
        "has_auto_payment",
        "has_protection_bundle",
    ]
    for col in expected_new:
        assert col in feat.columns, f"Missing engineered feature: {col}"
    assert feat["is_long_tenure"].isin([0, 1]).all()
    assert feat["is_new_customer"].isin([0, 1]).all()
    assert feat["high_risk"].isin([0, 1]).all()
    assert feat["has_auto_payment"].isin([0, 1]).all()
    assert feat["has_protection_bundle"].isin([0, 1]).all()


def test_preprocessing_pipeline_handles_missing_total_charges():
    df = load_data()
    X_train, X_test, y_train, _ = split_data(df)
    prep = build_preprocessing_pipeline(scale_numeric=True)
    X_tr_arr = prep.fit_transform(X_train, y_train)
    X_te_arr = prep.transform(X_test)
    assert not np.isnan(X_tr_arr).any()
    assert not np.isnan(X_te_arr).any()
    assert X_tr_arr.shape[1] == X_te_arr.shape[1]


# ---------------------------------------------------------------------------
# 3. Data Leakage Prevention & Stratified Split Tests
# ---------------------------------------------------------------------------
def test_split_stratified_and_disjoint():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, seed=42)
    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_scaler_fits_only_on_train_split():
    df = load_data()
    X_train, _, _, _ = split_data(df, test_size=0.2, seed=42)
    prep_train = build_preprocessing_pipeline(scale_numeric=True)
    prep_train.fit(X_train)

    prep_full = build_preprocessing_pipeline(scale_numeric=True)
    prep_full.fit(df.drop(columns=["Churn"]))

    train_means = prep_train.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].mean_
    full_means = prep_full.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"].mean_
    assert not np.allclose(train_means, full_means)


# ---------------------------------------------------------------------------
# 4. Model Training & Threshold Optimization Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_name", ["logistic_regression", "random_forest", "xgboost"])
def test_supported_models_fit_and_predict(model_name: str):
    df = load_data().head(300)
    X_train, X_test, y_train, _ = split_data(df, test_size=0.2, seed=42)
    params = (
        {"C": 1.0, "max_iter": 500}
        if model_name == "logistic_regression"
        else {"n_estimators": 20, "max_depth": 3}
    )
    pipe = build_model_pipeline(model_name, params, random_state=42)
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    assert probs.shape == (len(X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_threshold_optimization_and_metrics():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=400)
    y_proba = np.clip(0.2 + 0.55 * y_true + rng.normal(0, 0.15, size=400), 0.01, 0.99)
    summary, sweep_df = optimize_thresholds(
        y_true, y_proba, fp_cost=50.0, fn_cost=350.0, max_contact_rate=0.45
    )
    assert 0.05 <= summary["selected_threshold"] <= 0.95
    assert 0.05 <= summary["f1_optimal_threshold"] <= 0.95
    assert len(sweep_df) > 50

    m = compute_classification_metrics(y_true, y_proba, threshold=summary["selected_threshold"])
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "specificity", "balanced_accuracy", "brier_score"]:
        assert key in m


# ---------------------------------------------------------------------------
# 5. Saved Artifacts, Consistency, and FastAPI Endpoint Tests
# ---------------------------------------------------------------------------
def test_saved_artifacts_and_prediction_consistency():
    cfg = load_config()
    if not resolve_path(cfg["paths"]["pipeline_artifact"]).exists():
        pytest.skip("Trained artifacts not generated yet.")

    pipeline, threshold_cfg, metadata = load_inference_bundle()
    assert "selected_threshold" in threshold_cfg
    assert metadata["model_name"] in {"Logistic Regression", "Random Forest", "XGBoost"}

    df_sample = pd.DataFrame([SAMPLE_CUSTOMER])
    direct_prob = float(pipeline.predict_proba(df_sample)[0, 1])
    shared_res = predict_customers([SAMPLE_CUSTOMER], include_explanations=True)[0]
    assert abs(direct_prob - shared_res["churn_probability"]) < 1e-3
    assert shared_res["churn_prediction"] == int(
        shared_res["churn_probability"] >= threshold_cfg["selected_threshold"]
    )


def test_api_endpoints_and_validation():
    cfg = load_config()
    if not resolve_path(cfg["paths"]["pipeline_artifact"]).exists():
        pytest.skip("Trained artifacts not generated yet.")

    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Telco Churn Intelligence" in r_root.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_info = client.get("/model-info")
    assert r_info.status_code == 200
    assert "selected_threshold" in r_info.json()

    r_analytics = client.get("/api/analytics")
    assert r_analytics.status_code == 200
    assert "eda" in r_analytics.json() and "modeling" in r_analytics.json()

    r_sec = client.get("/api/analytics/segmentation")
    assert r_sec.status_code == 200
    assert "profiles" in r_sec.json()

    r_pred = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert r_pred.status_code == 200
    body = r_pred.json()
    shared_res = predict_customers([SAMPLE_CUSTOMER])[0]
    assert body["churn_probability"] == shared_res["churn_probability"]
    assert body["churn_prediction"] == shared_res["churn_prediction"]
    assert body["explanation_method"] == "exact_linear_shap"
    assert len(body["top_contributing_features"]) > 0

    # Blank / missing TotalCharges for new tenure=0 customer should succeed cleanly
    new_cust = {**SAMPLE_CUSTOMER, "tenure": 0, "TotalCharges": None}
    r_new = client.post("/predict", json=new_cust)
    assert r_new.status_code == 200

    # Batch prediction
    r_batch = client.post("/predict/batch", json={"customers": [SAMPLE_CUSTOMER, new_cust]})
    assert r_batch.status_code == 200
    assert r_batch.json()["count"] == 2

    # Invalid categorical value -> 422 validation error
    invalid_cat = {**SAMPLE_CUSTOMER, "Contract": "Lifetime"}
    assert client.post("/predict", json=invalid_cat).status_code == 422

    # Negative tenure -> 422 validation error
    invalid_num = {**SAMPLE_CUSTOMER, "tenure": -5}
    assert client.post("/predict", json=invalid_num).status_code == 422

    # Missing required field -> 422 validation error
    missing_field = {k: v for k, v in SAMPLE_CUSTOMER.items() if k != "MonthlyCharges"}
    assert client.post("/predict", json=missing_field).status_code == 422


def test_production_inference_avoids_heavy_training_imports():
    import subprocess
    import sys

    code = (
        "import sys, api.main; "
        "heavy = [m for m in ['shap','xgboost','optuna','mlflow','streamlit','matplotlib','statsmodels','pandera'] if m in sys.modules]; "
        "assert not heavy, f'Unexpected heavy imports in prod: {heavy}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
