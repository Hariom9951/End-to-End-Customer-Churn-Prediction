"""Lightweight FastAPI inference & dashboard server optimized for Render free tier."""

from __future__ import annotations

import os

# Limit BLAS/OpenMP thread pools before importing NumPy/scikit-learn for 512MB RAM / 0.1 CPU
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.config import setup_logger
from src.predict import (
    load_analytics_bundle,
    load_explainer_baseline,
    load_inference_bundle,
    predict_customers,
)

logger = setup_logger("churn_pipeline.api")
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload saved final model, threshold, and read-only analytics once at startup."""
    try:
        _, threshold_cfg, metadata = load_inference_bundle()
        load_explainer_baseline()
        load_analytics_bundle()
        logger.info(
            "Startup preload complete | model=%s | threshold=%.3f | calibrated=%s",
            metadata.get("model_name"),
            float(threshold_cfg.get("selected_threshold", 0.5)),
            metadata.get("calibrated"),
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.warning("Startup preload skipped or incomplete: %s", exc)
    yield


app = FastAPI(
    title="Telco Customer Churn Prediction API & Dashboard",
    description=(
        "Low-memory FastAPI service serving the pre-trained churn pipeline, "
        "validated cost-sensitive thresholding, exact Linear SHAP drivers, and "
        "precomputed analytics dashboard."
    ),
    version="3.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class CustomerInput(BaseModel):
    """Raw Telco customer attributes (no manual encoding or scaling required)."""

    gender: Literal["Female", "Male"] = Field(..., examples=["Female"])
    SeniorCitizen: Literal[0, 1] = Field(..., examples=[0])
    Partner: Literal["Yes", "No"] = Field(..., examples=["No"])
    Dependents: Literal["Yes", "No"] = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=120, examples=[3])
    PhoneService: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., examples=["No"])
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., examples=["Yes"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(
        ..., examples=["Month-to-month"]
    )
    PaperlessBilling: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0, examples=[89.5])
    TotalCharges: float | None = Field(default=None, ge=0.0, examples=[268.5])

    @field_validator("TotalCharges", mode="before")
    @classmethod
    def coerce_empty_total_charges(cls, v):
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return None
        return v


class FeatureContribution(BaseModel):
    feature: str
    shap_value: float
    impact: Literal["increases_churn_risk", "decreases_churn_risk"]


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    threshold_used: float
    risk_tier: str
    explanation_method: str
    top_contributing_features: list[FeatureContribution]
    recommended_action: str


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerInput] = Field(..., min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: list[PredictionResponse]


@app.get("/", include_in_schema=False)
def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "Telco Customer Churn Prediction API",
        "version": "3.0.0",
        "docs": "/docs",
    }


@app.get("/health", tags=["Status"])
def health():
    try:
        pipeline, threshold_cfg, metadata = load_inference_bundle()
        return {
            "status": "ok",
            "model_loaded": pipeline is not None,
            "model_name": metadata.get("model_name"),
            "selected_threshold": threshold_cfg.get("selected_threshold"),
        }
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail="Model artifacts unavailable") from exc


@app.get("/model-info", tags=["Model"])
def model_info():
    try:
        _, threshold_cfg, metadata = load_inference_bundle()
        return {
            "model_name": metadata.get("model_name"),
            "calibrated": metadata.get("calibrated"),
            "selected_threshold": threshold_cfg.get("selected_threshold"),
            "f1_optimal_threshold": threshold_cfg.get("f1_optimal_threshold"),
            "cost_optimal_threshold": threshold_cfg.get("cost_optimal_threshold"),
            "cv_metrics": metadata.get("cv_metrics"),
            "test_metrics_at_selected_threshold": metadata.get(
                "test_metrics_at_selected_threshold"
            ),
            "raw_features": metadata.get("raw_features"),
            "engineered_features": metadata.get("engineered_features"),
            "trained_at_utc": metadata.get("trained_at_utc"),
        }
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.exception("Failed to read model info")
        raise HTTPException(status_code=500, detail="Could not load model metadata") from exc


@app.get("/api/analytics", tags=["Analytics"])
def get_analytics():
    try:
        return load_analytics_bundle()
    except (FileNotFoundError, OSError, ValueError) as exc:
        logger.exception("Precomputed analytics bundle unavailable")
        raise HTTPException(status_code=503, detail="Precomputed analytics unavailable") from exc


@app.get("/api/analytics/{section}", tags=["Analytics"])
def get_analytics_section(
    section: Literal[
        "project",
        "eda",
        "statistics",
        "modeling",
        "explainability",
        "segmentation",
        "business",
        "monitoring",
    ],
):
    try:
        bundle = load_analytics_bundle()
        return bundle[section]
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        logger.exception("Failed to serve analytics section %s", section)
        raise HTTPException(status_code=503, detail="Analytics section unavailable") from exc


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(customer: CustomerInput):
    try:
        result = predict_customers([customer.model_dump()], include_explanations=True)[0]
        logger.info(
            "Single prediction | prob=%.4f | pred=%d | tier=%s",
            result["churn_probability"],
            result["churn_prediction"],
            result["risk_tier"],
        )
        return result
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction error") from exc


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(payload: BatchPredictionRequest):
    try:
        records = [c.model_dump() for c in payload.customers]
        preds = predict_customers(records, include_explanations=True)
        logger.info("Batch prediction completed for %d customers.", len(preds))
        return {"count": len(preds), "predictions": preds}
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction error") from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "10000"))
    uvicorn.run("api.main:app", host="0.0.0.0", port=port, workers=1)
