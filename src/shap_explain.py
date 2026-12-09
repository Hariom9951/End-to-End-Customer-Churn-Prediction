"""Explainable AI: model-appropriate SHAP, permutation importance, and feature ablation."""

from __future__ import annotations

from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.config import load_config, resolve_path, save_json, setup_logger
from src.ingest import load_data
from src.train import split_data

logger = setup_logger("churn_pipeline.explain")


def unwrap_fitted_pipeline(fitted_estimator: Any):
    """Extract the underlying sklearn Pipeline even if wrapped in CalibratedClassifierCV."""
    if isinstance(fitted_estimator, CalibratedClassifierCV):
        return fitted_estimator.calibrated_classifiers_[0].estimator
    return fitted_estimator


def _transform_to_df(base_pipe: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering and preprocessor steps, returning a named DataFrame."""
    X_feat = base_pipe.named_steps["feature_engineer"].transform(X)
    X_arr = base_pipe.named_steps["preprocessor"].transform(X_feat)
    feat_names = base_pipe.named_steps["preprocessor"].get_feature_names_out()
    return pd.DataFrame(X_arr, columns=feat_names, index=X.index)


def _compute_shap_values(
    base_pipe: Any,
    X_bg_df: pd.DataFrame,
    X_eval_df: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Compute positive-class SHAP values using a model-appropriate explainer."""
    clf = base_pipe.named_steps["classifier"]
    clf_name = clf.__class__.__name__

    if clf_name == "LogisticRegression":
        masker = shap.maskers.Independent(X_bg_df, max_samples=len(X_bg_df))
        explainer = shap.LinearExplainer(clf, masker)
        raw_vals = explainer.shap_values(X_eval_df)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])
        vals = np.asarray(raw_vals)
    elif clf_name in {"RandomForestClassifier", "XGBClassifier"}:
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_eval_df)
        if isinstance(raw_vals, list):
            vals = np.asarray(raw_vals[1])
            exp = explainer.expected_value
            base_val = float(exp[1] if isinstance(exp, (list, np.ndarray)) else exp)
        elif np.asarray(raw_vals).ndim == 3:
            vals = np.asarray(raw_vals)[:, :, 1]
            exp = np.atleast_1d(explainer.expected_value)
            base_val = float(exp[1] if len(exp) > 1 else exp[0])
        else:
            vals = np.asarray(raw_vals)
            exp = np.atleast_1d(explainer.expected_value)
            base_val = float(exp[0])
    else:
        explainer = shap.Explainer(clf.predict_proba, X_bg_df)
        exp_obj = explainer(X_eval_df)
        vals = exp_obj.values[:, :, 1] if exp_obj.values.ndim == 3 else exp_obj.values
        base_val = float(np.atleast_1d(exp_obj.base_values)[0])

    return vals, base_val


def explain_single_customer(
    fitted_pipeline: Any,
    customer_df: pd.DataFrame,
    background_df: pd.DataFrame | None = None,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Return top contributing features for a single customer prediction."""
    base_pipe = unwrap_fitted_pipeline(fitted_pipeline)
    X_eval = _transform_to_df(base_pipe, customer_df)

    if background_df is not None:
        X_bg = _transform_to_df(base_pipe, background_df)
    else:
        X_bg = X_eval

    clf = base_pipe.named_steps["classifier"]
    if clf.__class__.__name__ == "LogisticRegression":
        # Exact linear log-odds contributions when background is unavailable: coef * (x - 0)
        # Note: numeric features are StandardScaled (mean=0 on training set)
        if background_df is None:
            coefs = clf.coef_[0]
            vals = (X_eval.iloc[0].values * coefs).reshape(1, -1)
        else:
            vals, _ = _compute_shap_values(base_pipe, X_bg, X_eval)
    else:
        vals, _ = _compute_shap_values(base_pipe, X_bg, X_eval)

    row_vals = vals[0]
    feat_names = X_eval.columns.tolist()
    ranked_idx = np.argsort(-np.abs(row_vals))[:top_n]
    return [
        {
            "feature": str(feat_names[i]),
            "shap_value": round(float(row_vals[i]), 4),
            "impact": "increases_churn_risk" if row_vals[i] > 0 else "decreases_churn_risk",
        }
        for i in ranked_idx
    ]


def run_feature_ablation(
    fitted_pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Measure CV ROC-AUC impact of removing feature groups (ablation study)."""
    base_pipe = unwrap_fitted_pipeline(fitted_pipeline)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    full_scores = cross_val_score(base_pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
    full_auc = float(full_scores.mean())

    ablation_groups = {
        "Full Feature Set": [],
        "Drop Contract": ["Contract"],
        "Drop Tenure & Lifecycle": ["tenure"],
        "Drop Charges (Monthly & Total)": ["MonthlyCharges", "TotalCharges"],
        "Drop Internet & Add-on Services": [
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ],
        "Drop Payment & Billing": ["PaymentMethod", "PaperlessBilling"],
        "Drop Demographics": ["gender", "SeniorCitizen", "Partner", "Dependents"],
    }

    rows = []
    for group_name, drop_cols in ablation_groups.items():
        if not drop_cols:
            mean_auc = full_auc
            std_auc = float(full_scores.std(ddof=1))
        else:
            # Neutralize dropped raw columns with constant mode/median inside training data
            X_abl = X_train.copy()
            for c in drop_cols:
                if pd.api.types.is_numeric_dtype(X_abl[c]):
                    X_abl[c] = 0
                else:
                    X_abl[c] = "No" if "No" in X_abl[c].unique() else X_abl[c].mode()[0]
            scores = cross_val_score(clone(base_pipe), X_abl, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
            mean_auc = float(scores.mean())
            std_auc = float(scores.std(ddof=1))

        rows.append(
            {
                "ablation_experiment": group_name,
                "cv_roc_auc_mean": round(mean_auc, 4),
                "cv_roc_auc_std": round(std_auc, 4),
                "auc_drop_vs_full": round(full_auc - mean_auc, 4),
            }
        )

    return pd.DataFrame(rows).sort_values("auc_drop_vs_full", ascending=False).reset_index(drop=True)


def run_explainability() -> dict[str, Any]:
    """Generate SHAP plots, permutation importance, and feature ablation reports."""
    cfg = load_config()
    seed = int(cfg["project"]["random_state"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    fitted_pipeline = joblib.load(resolve_path(cfg["paths"]["pipeline_artifact"]))
    base_pipe = unwrap_fitted_pipeline(fitted_pipeline)

    df = load_data(cfg["paths"]["raw_data"])
    X_train, X_test, y_train, y_test = split_data(
        df,
        target=cfg["project"]["target_col"],
        test_size=float(cfg["project"]["test_size"]),
        seed=seed,
    )

    X_train_t = _transform_to_df(base_pipe, X_train)
    X_test_t = _transform_to_df(base_pipe, X_test)

    shap_vals, base_val = _compute_shap_values(base_pipe, X_train_t, X_test_t)

    # 1. Global SHAP bar summary
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_test_t, plot_type="bar", max_display=15, show=False)
    plt.title("Global Feature Importance (Mean |SHAP Value|)")
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. SHAP beeswarm summary
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_test_t, max_display=15, show=False)
    plt.title("SHAP Beeswarm Plot (Feature Value vs. Churn Impact)")
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. SHAP waterfall for highest-risk customer in test set
    test_probas = fitted_pipeline.predict_proba(X_test)[:, 1]
    high_risk_pos = int(np.argmax(test_probas))
    plt.figure(figsize=(10, 6))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_vals[high_risk_pos],
            base_values=base_val,
            data=X_test_t.iloc[high_risk_pos],
            feature_names=X_test_t.columns.tolist(),
        ),
        max_display=12,
        show=False,
    )
    plt.title(f"Individual Customer SHAP Explanation (Predicted Prob = {test_probas[high_risk_pos]:.2%})")
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Save global SHAP table
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame(
        {
            "feature": X_test_t.columns,
            "mean_abs_shap": np.round(mean_abs_shap, 5),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df.to_csv(reports_dir / "shap_importance.csv", index=False)

    # 4. Permutation feature importance on raw input columns
    perm = permutation_importance(
        fitted_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=seed,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False)
    perm_df.to_csv(reports_dir / "permutation_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    top_perm = perm_df.head(15).iloc[::-1]
    ax.barh(top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"], color="#2b7bba")
    ax.set_xlabel("Mean ROC-AUC Drop When Permuted")
    ax.set_title("Permutation Feature Importance (Holdout Test Set)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "permutation_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Feature ablation study
    ablation_df = run_feature_ablation(
        fitted_pipeline, X_train, y_train, cv_folds=int(cfg["project"]["cv_folds"]), random_state=seed
    )
    ablation_df.to_csv(reports_dir / "ablation_results.csv", index=False)

    # 6. Persist lightweight production explainer baseline & example explanations
    clf = base_pipe.named_steps["classifier"]
    if clf.__class__.__name__ == "LogisticRegression":
        baseline_payload = {
            "explainer_type": "linear_exact",
            "feature_names": X_train_t.columns.tolist(),
            "background_mean": [round(float(v), 8) for v in X_train_t.mean(axis=0).values],
            "coef": [round(float(v), 8) for v in clf.coef_[0]],
            "intercept": float(clf.intercept_[0]),
            "base_value": round(float(base_val), 6),
        }
    else:
        baseline_payload = {
            "explainer_type": "global_only",
            "model_class": clf.__class__.__name__,
        }
    save_json(
        baseline_payload,
        cfg["paths"].get("explainer_baseline_artifact", "models/explainer_baseline.json"),
    )

    low_risk_pos = int(np.argmin(test_probas))
    example_cases = []
    for label, pos in [("High-Risk Example", high_risk_pos), ("Low-Risk Example", low_risk_pos)]:
        row_vals = shap_vals[pos]
        top_idx = np.argsort(-np.abs(row_vals))[:6]
        example_cases.append(
            {
                "label": label,
                "predicted_probability": round(float(test_probas[pos]), 4),
                "actual_churn": int(y_test.iloc[pos]),
                "profile": {
                    "Contract": str(X_test.iloc[pos]["Contract"]),
                    "tenure": int(X_test.iloc[pos]["tenure"]),
                    "InternetService": str(X_test.iloc[pos]["InternetService"]),
                    "PaymentMethod": str(X_test.iloc[pos]["PaymentMethod"]),
                    "MonthlyCharges": float(X_test.iloc[pos]["MonthlyCharges"]),
                },
                "top_drivers": [
                    {
                        "feature": str(X_test_t.columns[i]),
                        "shap_value": round(float(row_vals[i]), 4),
                        "impact": "increases_churn_risk" if row_vals[i] > 0 else "decreases_churn_risk",
                    }
                    for i in top_idx
                ],
            }
        )

    summary = {
        "explainer_model": clf.__class__.__name__,
        "top_shap_features": shap_df.head(15).to_dict(orient="records"),
        "top_permutation_features": perm_df.head(15).to_dict(orient="records"),
        "ablation_results": ablation_df.to_dict(orient="records"),
        "example_explanations": example_cases,
    }
    save_json(summary, reports_dir / "explainability_summary.json")
    logger.info("Explainability analysis complete. Outputs saved to %s", reports_dir)
    return summary


if __name__ == "__main__":
    run_explainability()
