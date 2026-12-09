"""Data ingestion, type cleaning, deduplication, and Pandera schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from src.config import load_config, resolve_path, setup_logger

logger = setup_logger("churn_pipeline.ingest")


def get_telco_schema(require_target: bool = True) -> DataFrameSchema:
    """Build Pandera validation schema for cleaned Telco customer records."""
    columns: dict[str, Column] = {
        "gender": Column(str, Check.isin(["Female", "Male"]), nullable=False),
        "SeniorCitizen": Column(int, Check.isin([0, 1]), coerce=True, nullable=False),
        "Partner": Column(str, Check.isin(["Yes", "No"]), nullable=False),
        "Dependents": Column(str, Check.isin(["Yes", "No"]), nullable=False),
        "tenure": Column(int, Check.ge(0), coerce=True, nullable=False),
        "PhoneService": Column(str, Check.isin(["Yes", "No"]), nullable=False),
        "MultipleLines": Column(
            str, Check.isin(["Yes", "No", "No phone service"]), nullable=False
        ),
        "InternetService": Column(
            str, Check.isin(["DSL", "Fiber optic", "No"]), nullable=False
        ),
        "OnlineSecurity": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "OnlineBackup": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "DeviceProtection": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "TechSupport": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "StreamingTV": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "StreamingMovies": Column(
            str, Check.isin(["Yes", "No", "No internet service"]), nullable=False
        ),
        "Contract": Column(
            str, Check.isin(["Month-to-month", "One year", "Two year"]), nullable=False
        ),
        "PaperlessBilling": Column(str, Check.isin(["Yes", "No"]), nullable=False),
        "PaymentMethod": Column(
            str,
            Check.isin(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
            ),
            nullable=False,
        ),
        "MonthlyCharges": Column(float, Check.ge(0.0), coerce=True, nullable=False),
        "TotalCharges": Column(float, Check.ge(0.0), coerce=True, nullable=True),
    }

    if require_target:
        columns["Churn"] = Column(int, Check.isin([0, 1]), coerce=True, nullable=False)

    return DataFrameSchema(columns, strict=False, coerce=True)


def clean_raw_dataframe(
    df: pd.DataFrame,
    drop_customer_id: bool = True,
    require_target: bool = True,
) -> pd.DataFrame:
    """Clean raw Telco data without performing dataset-wide statistical fitting.

    Missing TotalCharges values are coerced to NaN (not imputed globally) so
    that imputation happens strictly inside training folds to prevent leakage.
    """
    cleaned = df.copy()

    # Strip whitespace on object/string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # Remove exact duplicate rows and duplicate customer IDs if present
    before_dups = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["customerID"])
        if drop_customer_id:
            cleaned = cleaned.drop(columns=["customerID"])
    removed_dups = before_dups - len(cleaned)
    if removed_dups > 0:
        logger.info("Removed %d duplicate rows during ingestion.", removed_dups)

    # Fix TotalCharges whitespace/string encoding -> float64 with NaN for missing
    if "TotalCharges" in cleaned.columns:
        cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")

    # Convert Churn target to binary 0/1 if present as Yes/No
    if "Churn" in cleaned.columns:
        if cleaned["Churn"].dtype == object or str(cleaned["Churn"].dtype) == "string":
            cleaned["Churn"] = (cleaned["Churn"] == "Yes").astype(int)
        else:
            cleaned["Churn"] = cleaned["Churn"].astype(int)

    schema = get_telco_schema(require_target=require_target)
    cleaned = schema.validate(cleaned)
    return cleaned


def load_data(
    path: str | Path | None = None,
    drop_customer_id: bool = True,
    drop_na: bool = False,
) -> pd.DataFrame:
    """Load, clean, and validate the Telco customer churn dataset."""
    cfg = load_config()
    data_path = resolve_path(path or cfg["paths"]["raw_data"])
    raw_df = pd.read_csv(data_path)
    df = clean_raw_dataframe(raw_df, drop_customer_id=drop_customer_id, require_target=True)

    if drop_na:
        df = df.dropna().reset_index(drop=True)

    logger.info(
        "Loaded %d rows, %d columns | Churn rate: %.2f%% | Missing TotalCharges: %d",
        len(df),
        df.shape[1],
        df["Churn"].mean() * 100.0,
        int(df["TotalCharges"].isna().sum()),
    )
    return df


if __name__ == "__main__":
    data = load_data()
    print(data.head())
