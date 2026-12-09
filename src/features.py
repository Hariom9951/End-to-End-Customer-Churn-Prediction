"""Leakage-free feature engineering and Scikit-learn preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.schema_constants import RAW_FEATURE_COLUMNS

ENGINEERED_NUMERIC_FEATURES = [
    "charges_per_month",
    "charge_ratio_to_monthly",
    "num_services",
]

ENGINEERED_BINARY_FEATURES = [
    "is_long_tenure",
    "is_new_customer",
    "high_risk",
    "has_auto_payment",
    "has_protection_bundle",
]

RAW_NUMERIC_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

RAW_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise domain features without fitting any dataset statistics.

    All transformations depend solely on values within each customer row so this
    function is safe from data leakage and identical across training & inference.
    """
    feat = df.copy()

    if "TotalCharges" in feat.columns:
        feat["TotalCharges"] = pd.to_numeric(feat["TotalCharges"], errors="coerce")

    # Effective average monthly charge over tenure (safe for tenure=0 or NaN TotalCharges)
    feat["charges_per_month"] = np.where(
        feat["TotalCharges"].notna(),
        feat["TotalCharges"] / (feat["tenure"] + 1.0),
        np.nan,
    )

    # Ratio of historical effective charge to current monthly bill (>1 or <1 highlights rate changes)
    feat["charge_ratio_to_monthly"] = np.where(
        feat["charges_per_month"].notna() & (feat["MonthlyCharges"] > 0),
        feat["charges_per_month"] / feat["MonthlyCharges"],
        np.nan,
    )

    # Tenure lifecycle indicators informed by domain & EDA
    feat["is_long_tenure"] = (feat["tenure"] > 24).astype(int)
    feat["is_new_customer"] = (feat["tenure"] <= 6).astype(int)

    # Service adoption breadth (higher service stickiness reduces churn risk)
    feat["num_services"] = (
        (feat["PhoneService"] == "Yes").astype(int)
        + (feat["InternetService"] != "No").astype(int)
        + (feat["StreamingTV"] == "Yes").astype(int)
        + (feat["StreamingMovies"] == "Yes").astype(int)
        + (feat["OnlineBackup"] == "Yes").astype(int)
        + (feat["OnlineSecurity"] == "Yes").astype(int)
    )

    # High-risk pricing + flexible contract interaction
    feat["high_risk"] = (
        (feat["MonthlyCharges"] > 65.0) & (feat["Contract"] == "Month-to-month")
    ).astype(int)

    # Automatic vs manual payment friction indicator
    feat["has_auto_payment"] = (
        feat["PaymentMethod"]
        .isin(["Bank transfer (automatic)", "Credit card (automatic)"])
        .astype(int)
    )

    # Protection/support bundle indicator
    feat["has_protection_bundle"] = (
        (feat["OnlineSecurity"] == "Yes")
        | (feat["TechSupport"] == "Yes")
        | (feat["DeviceProtection"] == "Yes")
    ).astype(int)

    return feat


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer applying leakage-free domain features."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> FeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)
        return engineer_features(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        cols = (
            RAW_FEATURE_COLUMNS
            + ENGINEERED_NUMERIC_FEATURES
            + ENGINEERED_BINARY_FEATURES
        )
        return np.asarray(cols, dtype=object)


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Build ColumnTransformer for numeric imputation/scaling and categorical encoding.

    All statistics (medians, means/stds, category vocabularies) are learned ONLY
    during .fit() on training folds, preventing any train-test or CV leakage.
    """
    numeric_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "charges_per_month",
        "charge_ratio_to_monthly",
        "num_services",
    ]
    binary_cols = [
        "SeniorCitizen",
        "is_long_tenure",
        "is_new_customer",
        "high_risk",
        "has_auto_payment",
        "has_protection_bundle",
    ]

    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipe = Pipeline(steps=numeric_steps)
    binary_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("bin", binary_pipe, binary_cols),
            ("cat", categorical_pipe, RAW_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_preprocessing_pipeline(scale_numeric: bool = True) -> Pipeline:
    """Return full FeatureEngineer + ColumnTransformer preprocessing Pipeline."""
    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
        ]
    )
