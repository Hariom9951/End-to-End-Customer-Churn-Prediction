"""Data and model prediction drift analysis (PSI, KS test, Chi-square)."""

from __future__ import annotations

from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import load_config, resolve_path, save_json, setup_logger
from src.features import RAW_CATEGORICAL_FEATURES, RAW_NUMERIC_FEATURES
from src.ingest import load_data
from src.train import split_data

logger = setup_logger("churn_pipeline.drift")


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) for numeric distributions."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.unique(np.percentile(exp, quantiles))
    if len(bin_edges) < 3:
        return 0.0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=bin_edges)
    act_counts, _ = np.histogram(act, bins=bin_edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return psi


def compute_categorical_psi(expected: pd.Series, actual: pd.Series) -> tuple[float, float]:
    """Compute PSI and Chi-square p-value for categorical features."""
    categories = sorted(set(expected.dropna().unique()).union(set(actual.dropna().unique())))
    exp_counts = expected.value_counts().reindex(categories, fill_value=0).values
    act_counts = actual.value_counts().reindex(categories, fill_value=0).values

    eps = 1e-6
    exp_pct = np.clip(exp_counts / max(len(expected), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), eps, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    contingency = np.vstack([exp_counts, act_counts])
    if contingency.shape[1] >= 2 and (contingency.sum(axis=0) > 0).all():
        _, p_val, _, _ = stats.chi2_contingency(contingency)
    else:
        p_val = 1.0
    return psi, float(p_val)


def _psi_status(psi: float) -> str:
    if psi < 0.10:
        return "No Drift (Stable)"
    if psi < 0.25:
        return "Moderate Shift (Monitor)"
    return "Significant Drift (Action Required)"


def run_drift_analysis() -> pd.DataFrame:
    """Compare reference (train) vs evaluation (holdout test) feature and score distributions."""
    cfg = load_config()
    seed = int(cfg["project"]["random_state"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(cfg["paths"]["raw_data"])
    X_train, X_test, _, _ = split_data(
        df,
        target=cfg["project"]["target_col"],
        test_size=float(cfg["project"]["test_size"]),
        seed=seed,
    )

    pipeline = joblib.load(resolve_path(cfg["paths"]["pipeline_artifact"]))
    train_scores = pipeline.predict_proba(X_train)[:, 1]
    test_scores = pipeline.predict_proba(X_test)[:, 1]

    records: list[dict[str, Any]] = []

    for col in RAW_NUMERIC_FEATURES:
        psi = compute_psi(X_train[col].values, X_test[col].values)
        ks_stat, p_val = stats.ks_2samp(X_train[col].dropna(), X_test[col].dropna())
        records.append(
            {
                "feature": col,
                "feature_type": "numeric",
                "psi": round(psi, 5),
                "test_name": "KS Two-Sample",
                "statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 4),
                "drift_status": _psi_status(psi),
            }
        )

    for col in RAW_CATEGORICAL_FEATURES:
        psi, p_val = compute_categorical_psi(X_train[col], X_test[col])
        records.append(
            {
                "feature": col,
                "feature_type": "categorical",
                "psi": round(psi, 5),
                "test_name": "Chi-Square",
                "statistic": None,
                "p_value": round(float(p_val), 4),
                "drift_status": _psi_status(psi),
            }
        )

    # Prediction score drift
    score_psi = compute_psi(train_scores, test_scores)
    score_ks, score_p = stats.ks_2samp(train_scores, test_scores)
    records.append(
        {
            "feature": "predicted_churn_probability",
            "feature_type": "model_output",
            "psi": round(score_psi, 5),
            "test_name": "KS Two-Sample",
            "statistic": round(float(score_ks), 4),
            "p_value": round(float(score_p), 4),
            "drift_status": _psi_status(score_psi),
        }
    )

    drift_df = pd.DataFrame(records).sort_values("psi", ascending=False).reset_index(drop=True)
    drift_df.to_csv(reports_dir / "drift_report.csv", index=False)
    save_json(drift_df.to_dict(orient="records"), reports_dir / "drift_report.json")

    fig, ax = plt.subplots(figsize=(9, 6))
    plot_df = drift_df.sort_values("psi", ascending=True)
    colors = [
        "#2ca02c" if v < 0.1 else ("#ff7f0e" if v < 0.25 else "#d62728")
        for v in plot_df["psi"]
    ]
    ax.barh(plot_df["feature"], plot_df["psi"], color=colors)
    ax.axvline(0.10, color="orange", linestyle="--", label="Monitor Threshold (0.10)")
    ax.axvline(0.25, color="red", linestyle="--", label="Alert Threshold (0.25)")
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("Data & Prediction Drift Analysis (Train Reference vs. Holdout Test)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "drift_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Drift analysis complete | Max PSI=%.5f", float(drift_df["psi"].max()))
    return drift_df


if __name__ == "__main__":
    run_drift_analysis()
