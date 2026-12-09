"""Lightweight production inference utilities (zero heavy training/SHAP/Pandera imports)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, load_json, resolve_path, setup_logger
from src.schema_constants import RAW_FEATURE_COLUMNS

logger = setup_logger("churn_pipeline.predict")


@lru_cache(maxsize=1)
def load_inference_bundle() -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load ONLY the saved final pipeline, threshold config, and metadata once."""
    cfg = load_config()
    pipeline = joblib.load(resolve_path(cfg["paths"]["pipeline_artifact"]))
    threshold_cfg = load_json(cfg["paths"]["threshold_artifact"])
    metadata = load_json(cfg["paths"]["metadata_artifact"])
    return pipeline, threshold_cfg, metadata


@lru_cache(maxsize=1)
def load_explainer_baseline() -> dict[str, Any] | None:
    """Load precomputed Linear SHAP training-mean baseline if available."""
    cfg = load_config()
    path = resolve_path(
        cfg["paths"].get("explainer_baseline_artifact", "models/explainer_baseline.json")
    )
    if path.exists():
        return load_json(path)
    return None


@lru_cache(maxsize=1)
def load_analytics_bundle() -> dict[str, Any]:
    """Load precomputed read-only analytics bundle for dashboard & API endpoints."""
    cfg = load_config()
    path = resolve_path(
        cfg["paths"].get("analytics_bundle_artifact", "reports/analytics_bundle.json")
    )
    if not path.exists():
        raise FileNotFoundError(f"Precomputed analytics bundle missing at {path}")
    return load_json(path)


def classify_risk_tier(probability: float, threshold: float) -> str:
    """Map predicted probability to business risk tier relative to validated threshold."""
    if probability >= max(threshold + 0.15, 0.70):
        return "Critical"
    if probability >= threshold:
        return "High"
    if probability >= threshold * 0.65:
        return "Medium"
    return "Low"


def recommend_retention_action(customer_row: dict[str, Any], risk_tier: str) -> str:
    """Generate actionable retention guidance tailored to customer profile and risk."""
    if risk_tier == "Low":
        return "No immediate intervention required; maintain standard engagement."

    actions = []
    if customer_row.get("Contract") == "Month-to-month":
        actions.append("Offer 12-month contract upgrade with loyalty discount")
    if customer_row.get("InternetService") == "Fiber optic" and (
        customer_row.get("OnlineSecurity") == "No" or customer_row.get("TechSupport") == "No"
    ):
        actions.append("Bundle complimentary Online Security / Tech Support trial")
    if customer_row.get("PaymentMethod") == "Electronic check":
        actions.append("Incentivize switch to automatic bank/card billing")
    if int(customer_row.get("tenure", 0)) <= 6:
        actions.append("Trigger proactive 90-day onboarding check-in")

    if not actions:
        actions.append("Schedule proactive retention outreach with personalized plan review")

    return "; ".join(actions) + "."


def _compute_lightweight_linear_shap(
    pipeline: Any,
    df_batch: pd.DataFrame,
    baseline: dict[str, Any] | None,
    top_n: int = 5,
) -> list[list[dict[str, Any]]]:
    """Compute exact Linear SHAP log-odds contributions without importing `shap`.

    For LogisticRegression, exact interventional Linear SHAP relative to the full
    training background mean mu is: phi_j(x) = w_j * (x_j - mu_j).
    """
    if baseline is None or baseline.get("explainer_type") != "linear_exact":
        return [[] for _ in range(len(df_batch))]

    base_pipe = pipeline
    if hasattr(pipeline, "calibrated_classifiers_"):
        base_pipe = pipeline.calibrated_classifiers_[0].estimator

    X_feat = base_pipe.named_steps["feature_engineer"].transform(df_batch)
    X_arr = np.asarray(base_pipe.named_steps["preprocessor"].transform(X_feat), dtype=float)
    feat_names = baseline["feature_names"]
    bg_mean = np.asarray(baseline["background_mean"], dtype=float)
    coef = np.asarray(baseline["coef"], dtype=float)

    if X_arr.shape[1] != len(coef):
        return [[] for _ in range(len(df_batch))]

    shap_matrix = (X_arr - bg_mean) * coef
    explanations: list[list[dict[str, Any]]] = []
    for row_vals in shap_matrix:
        ranked_idx = np.argsort(-np.abs(row_vals))[:top_n]
        explanations.append(
            [
                {
                    "feature": str(feat_names[i]),
                    "shap_value": round(float(row_vals[i]), 4),
                    "impact": (
                        "increases_churn_risk" if row_vals[i] > 0 else "decreases_churn_risk"
                    ),
                }
                for i in ranked_idx
            ]
        )
    return explanations


def predict_customers(
    records: list[dict[str, Any]],
    include_explanations: bool = True,
) -> list[dict[str, Any]]:
    """Score one or more raw customer records using the saved pipeline and threshold."""
    pipeline, threshold_cfg, _ = load_inference_bundle()
    threshold = float(threshold_cfg["selected_threshold"])

    df = pd.DataFrame(records)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df[RAW_FEATURE_COLUMNS]

    probas = pipeline.predict_proba(df)[:, 1]
    baseline = load_explainer_baseline() if include_explanations else None
    per_row_drivers = (
        _compute_lightweight_linear_shap(pipeline, df, baseline, top_n=5)
        if include_explanations
        else [[] for _ in range(len(records))]
    )
    explanation_method = (
        "exact_linear_shap"
        if (include_explanations and baseline and baseline.get("explainer_type") == "linear_exact")
        else ("unavailable_for_model" if include_explanations else "disabled")
    )

    results: list[dict[str, Any]] = []
    for idx, proba in enumerate(probas):
        p = float(proba)
        pred = int(p >= threshold)
        risk_tier = classify_risk_tier(p, threshold)
        results.append(
            {
                "churn_probability": round(p, 4),
                "churn_prediction": pred,
                "threshold_used": round(threshold, 4),
                "risk_tier": risk_tier,
                "explanation_method": explanation_method,
                "top_contributing_features": per_row_drivers[idx],
                "recommended_action": recommend_retention_action(records[idx], risk_tier),
            }
        )
    return results
