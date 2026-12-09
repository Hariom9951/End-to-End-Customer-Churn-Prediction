"""End-to-end training, CV comparison, imbalance evaluation, calibration, and MLflow logging."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTENC, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path, save_json, setup_logger
from src.evaluate import (
    bootstrap_metric_cis,
    compute_classification_metrics,
    optimize_thresholds,
    plot_calibration_curves,
    plot_confusion_matrices,
    plot_lift_and_gains,
    plot_model_comparison,
    plot_pr_curves,
    plot_roc_curves,
    plot_threshold_tradeoff,
)
from src.features import (
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    FeatureEngineer,
    build_preprocessor,
)
from src.ingest import load_data
from src.tune import build_model_pipeline, tune_all_models

logger = setup_logger("churn_pipeline.train")


def split_data(
    df: pd.DataFrame,
    target: str = "Churn",
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split keeping test set isolated from preprocessing."""
    X = df.drop(columns=[target])
    y = df[target].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def _oof_cv_summary(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
    threshold: float = 0.5,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute fold-level CV metric mean/std and out-of-fold probabilities."""
    oof_proba = np.zeros(len(X_train), dtype=float)
    fold_metrics: list[dict[str, float]] = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        est = clone(estimator)
        est.fit(X_tr, y_tr)
        val_proba = est.predict_proba(X_val)[:, 1]
        oof_proba[val_idx] = val_proba
        fold_metrics.append(compute_classification_metrics(y_val, val_proba, threshold))

    fold_df = pd.DataFrame(fold_metrics)
    summary: dict[str, float] = {}
    for col in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "balanced_accuracy",
        "brier_score",
    ]:
        summary[f"cv_{col}_mean"] = round(float(fold_df[col].mean()), 4)
        summary[f"cv_{col}_std"] = round(float(fold_df[col].std(ddof=1)), 4)

    return summary, oof_proba


def _build_smotenc_pipeline(
    model_name: str,
    base_params: dict[str, Any],
    random_state: int = 42,
) -> ImbPipeline:
    """Build leakage-free SMOTENC pipeline (impute -> SMOTENC -> scale/encode -> clf).

    SMOTENC operates on mixed numeric + nominal string categorical features inside
    training folds only, before OneHotEncoder and StandardScaler.
    """
    num_cols = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "charges_per_month",
        "charge_ratio_to_monthly",
        "num_services",
    ]
    bin_cols = [
        "SeniorCitizen",
        "is_long_tenure",
        "is_new_customer",
        "high_risk",
        "has_auto_payment",
        "has_protection_bundle",
    ]
    cat_cols = list(RAW_CATEGORICAL_FEATURES)
    ordered_cols = num_cols + bin_cols + cat_cols
    cat_indices = list(range(len(num_cols), len(ordered_cols)))

    pre_imputer = ColumnTransformer(
        transformers=[
            ("num_imp", SimpleImputer(strategy="median"), num_cols),
            ("bin_imp", SimpleImputer(strategy="most_frequent"), bin_cols),
            ("cat_imp", SimpleImputer(strategy="most_frequent"), cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    num_idx = list(range(len(num_cols)))
    bin_idx = list(range(len(num_cols), len(num_cols) + len(bin_cols)))
    cat_idx = list(range(len(num_cols) + len(bin_cols), len(ordered_cols)))

    num_steps = [("scaler", StandardScaler())] if model_name == "logistic_regression" else []
    post_encoder = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps) if num_steps else "passthrough", num_idx),
            ("bin", "passthrough", bin_idx),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_idx,
            ),
        ],
        remainder="drop",
    )

    clean_params = {
        k: v
        for k, v in base_params.items()
        if k not in {"class_weight", "scale_pos_weight"}
    }
    if model_name == "logistic_regression":
        clf = LogisticRegression(random_state=random_state, **clean_params)
    else:
        clf = xgb.XGBClassifier(
            random_state=random_state, eval_metric="auc", n_jobs=-1, **clean_params
        )

    return ImbPipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("pre_imputer", pre_imputer),
            ("sampler", SMOTENC(categorical_features=cat_indices, random_state=random_state)),
            ("post_encoder", post_encoder),
            ("classifier", clf),
        ]
    )


def evaluate_imbalance_strategies(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_params_map: dict[str, Any],
    cv: StratifiedKFold,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare imbalance handling methods strictly inside CV training folds."""
    pos_ratio = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    records: list[dict[str, Any]] = []

    for model_name in ["logistic_regression", "xgboost"]:
        base_params = dict(best_params_map[model_name]["best_params"])
        scale_numeric = model_name == "logistic_regression"

        for strategy in [
            "baseline",
            "class_weight",
            "random_oversample",
            "random_undersample",
            "smotenc",
        ]:
            params_copy = dict(base_params)
            if strategy == "baseline":
                params_copy.pop("class_weight", None)
                params_copy.pop("scale_pos_weight", None)
                pipe = build_model_pipeline(model_name, params_copy, random_state)
            elif strategy == "class_weight":
                if model_name == "logistic_regression":
                    params_copy["class_weight"] = "balanced"
                else:
                    params_copy["scale_pos_weight"] = pos_ratio
                pipe = build_model_pipeline(model_name, params_copy, random_state)
            elif strategy in {"random_oversample", "random_undersample"}:
                params_copy.pop("class_weight", None)
                params_copy.pop("scale_pos_weight", None)
                sampler = (
                    RandomOverSampler(random_state=random_state)
                    if strategy == "random_oversample"
                    else RandomUnderSampler(random_state=random_state)
                )
                clf = (
                    LogisticRegression(random_state=random_state, **params_copy)
                    if model_name == "logistic_regression"
                    else xgb.XGBClassifier(
                        random_state=random_state, eval_metric="auc", n_jobs=-1, **params_copy
                    )
                )
                pipe = ImbPipeline(
                    steps=[
                        ("feature_engineer", FeatureEngineer()),
                        ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
                        ("sampler", sampler),
                        ("classifier", clf),
                    ]
                )
            else:
                pipe = _build_smotenc_pipeline(model_name, params_copy, random_state)

            cv_sum, _ = _oof_cv_summary(pipe, X_train, y_train, cv, threshold=0.5)
            records.append(
                {
                    "model": model_name,
                    "strategy": strategy,
                    "cv_roc_auc": cv_sum["cv_roc_auc_mean"],
                    "cv_pr_auc": cv_sum["cv_pr_auc_mean"],
                    "cv_f1": cv_sum["cv_f1_mean"],
                    "cv_recall": cv_sum["cv_recall_mean"],
                    "cv_precision": cv_sum["cv_precision_mean"],
                    "cv_balanced_accuracy": cv_sum["cv_balanced_accuracy_mean"],
                    "cv_brier_score": cv_sum["cv_brier_score_mean"],
                }
            )
            logger.info(
                "Imbalance eval | %s | %s -> ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f, Recall=%.4f, Brier=%.4f",
                model_name,
                strategy,
                cv_sum["cv_roc_auc_mean"],
                cv_sum["cv_pr_auc_mean"],
                cv_sum["cv_f1_mean"],
                cv_sum["cv_recall_mean"],
                cv_sum["cv_brier_score_mean"],
            )

    imb_df = pd.DataFrame(records)
    reports_dir = resolve_path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    imb_df.to_csv(reports_dir / "imbalance_comparison.csv", index=False)
    save_json(imb_df.to_dict(orient="records"), reports_dir / "imbalance_comparison.json")
    return imb_df


def run_training_pipeline(run_tuning: bool = True) -> dict[str, Any]:
    """Execute end-to-end training, CV comparison, calibration, threshold tuning, and test eval."""
    cfg = load_config()
    seed = int(cfg["project"]["random_state"])
    cv_folds = int(cfg["project"]["cv_folds"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["paths"]["mlflow_experiment"])

    # 1. Load & validate raw data, then split immediately (preventing all data leakage)
    df = load_data(cfg["paths"]["raw_data"])
    X_train, X_test, y_train, y_test = split_data(
        df,
        target=cfg["project"]["target_col"],
        test_size=float(cfg["project"]["test_size"]),
        seed=seed,
    )
    logger.info(
        "Split complete | Train=%d (%.2f%% churn) | Test=%d (%.2f%% churn)",
        len(X_train),
        y_train.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # 2. Tune models on training data only
    best_params_path = resolve_path(cfg["paths"]["best_params_artifact"])
    if run_tuning or not best_params_path.exists():
        best_params_map = tune_all_models(
            X_train,
            y_train,
            n_trials=int(cfg["tuning"]["n_trials"]),
            cv_folds=cv_folds,
            random_state=seed,
            save_artifact=True,
        )
    else:
        from src.config import load_json

        best_params_map = load_json(best_params_path)

    # 3. Evaluate reference baseline + 3 ML models using identical 5-fold CV on X_train
    candidate_pipelines: dict[str, Pipeline] = {
        "Dummy Baseline": Pipeline(
            steps=[
                ("feature_engineer", FeatureEngineer()),
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic Regression": build_model_pipeline(
            "logistic_regression", best_params_map["logistic_regression"]["best_params"], seed
        ),
        "Random Forest": build_model_pipeline(
            "random_forest", best_params_map["random_forest"]["best_params"], seed
        ),
        "XGBoost": build_model_pipeline(
            "xgboost", best_params_map["xgboost"]["best_params"], seed
        ),
    }

    cv_summaries: dict[str, dict[str, float]] = {}
    oof_probas: dict[str, np.ndarray] = {}

    for display_name, pipe in candidate_pipelines.items():
        cv_sum, oof_p = _oof_cv_summary(pipe, X_train, y_train, cv, threshold=0.5)
        cv_summaries[display_name] = cv_sum
        oof_probas[display_name] = oof_p
        logger.info(
            "5-Fold CV | %-20s | ROC-AUC=%.4f±%.4f | PR-AUC=%.4f±%.4f | F1=%.4f±%.4f | Brier=%.4f",
            display_name,
            cv_sum["cv_roc_auc_mean"],
            cv_sum["cv_roc_auc_std"],
            cv_sum["cv_pr_auc_mean"],
            cv_sum["cv_pr_auc_std"],
            cv_sum["cv_f1_mean"],
            cv_sum["cv_f1_std"],
            cv_sum["cv_brier_score_mean"],
        )

    # 4. Evaluate class imbalance strategies strictly within training folds
    imb_df = evaluate_imbalance_strategies(X_train, y_train, best_params_map, cv, seed)

    # 5. Select final model strictly from CV/OOF metrics (never using X_test!)
    predictive_models = ["Logistic Regression", "Random Forest", "XGBoost"]
    # Rank by primary validation ROC-AUC and PR-AUC (with Brier tie-breaker)
    best_model_name = max(
        predictive_models,
        key=lambda m: (
            cv_summaries[m]["cv_roc_auc_mean"],
            cv_summaries[m]["cv_pr_auc_mean"],
            -cv_summaries[m]["cv_brier_score_mean"],
        ),
    )
    selected_pipeline = clone(candidate_pipelines[best_model_name])
    selected_oof_proba = oof_probas[best_model_name]
    uncal_brier = float(brier_score_loss(y_train, selected_oof_proba))

    # 6. Check probability calibration on OOF predictions
    calibrated_est = CalibratedClassifierCV(
        estimator=clone(candidate_pipelines[best_model_name]),
        method="sigmoid",
        cv=cv,
    )
    cal_oof_proba = cross_val_predict(
        calibrated_est, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    cal_brier = float(brier_score_loss(y_train, cal_oof_proba))
    cal_roc = float(roc_auc_score(y_train, cal_oof_proba))
    uncal_roc = float(roc_auc_score(y_train, selected_oof_proba))

    use_calibration = cal_brier < (uncal_brier - 0.002) and cal_roc >= (uncal_roc - 0.002)
    if use_calibration:
        logger.info(
            "Calibration (Platt sigmoid) improved OOF Brier %.4f -> %.4f; adopting calibrated pipeline.",
            uncal_brier,
            cal_brier,
        )
        final_estimator: Pipeline | CalibratedClassifierCV = calibrated_est
        final_oof_proba = cal_oof_proba
    else:
        logger.info(
            "Uncalibrated %s retained (OOF Brier=%.4f vs calibrated=%.4f).",
            best_model_name,
            uncal_brier,
            cal_brier,
        )
        final_estimator = selected_pipeline
        final_oof_proba = selected_oof_proba

    # 7. Threshold optimization on OOF predictions (zero test leakage)
    threshold_summary, sweep_df = optimize_thresholds(
        y_train,
        final_oof_proba,
        fp_cost=float(cfg["business"]["false_positive_cost"]),
        fn_cost=float(cfg["business"]["false_negative_cost"]),
        max_contact_rate=float(cfg["business"]["max_campaign_contact_rate"]),
    )
    threshold_summary["model_name"] = best_model_name
    threshold_summary["calibrated"] = use_calibration
    threshold_summary["uncalibrated_oof_brier"] = round(uncal_brier, 4)
    threshold_summary["calibrated_oof_brier"] = round(cal_brier, 4)

    save_json(threshold_summary, cfg["paths"]["threshold_artifact"])
    sweep_df.to_csv(reports_dir / "threshold_sweep.csv", index=False)
    plot_threshold_tradeoff(sweep_df, threshold_summary, reports_dir / "threshold_optimization.png")

    selected_threshold = float(threshold_summary["selected_threshold"])
    logger.info(
        "Selected model=%s | Calibrated=%s | F1-optimal threshold=%.2f | Selected cost-budget threshold=%.2f",
        best_model_name,
        use_calibration,
        threshold_summary["f1_optimal_threshold"],
        selected_threshold,
    )

    # 8. Fit all comparison models + final pipeline on full X_train, then evaluate ONCE on untouched X_test
    fitted_models: dict[str, Any] = {}
    test_probas: dict[str, np.ndarray] = {}
    comparison_rows: list[dict[str, Any]] = []
    thresholds_for_cm: dict[str, float] = {}

    for display_name, pipe in candidate_pipelines.items():
        with mlflow.start_run(run_name=display_name.lower().replace(" ", "_")):
            fitted = clone(pipe)
            fitted.fit(X_train, y_train)
            fitted_models[display_name] = fitted

            proba_test = fitted.predict_proba(X_test)[:, 1]
            test_probas[display_name] = proba_test

            eval_thresh = selected_threshold if display_name == best_model_name else 0.50
            thresholds_for_cm[display_name] = eval_thresh
            t_metrics = compute_classification_metrics(y_test, proba_test, threshold=eval_thresh)
            cv_sum = cv_summaries[display_name]

            mlflow.log_param("model_family", display_name)
            mlflow.log_param("threshold_used", eval_thresh)
            if display_name != "Dummy Baseline":
                key_map = {
                    "Logistic Regression": "logistic_regression",
                    "Random Forest": "random_forest",
                    "XGBoost": "xgboost",
                }
                mlflow.log_params(best_params_map[key_map[display_name]]["best_params"])

            for k, v in cv_sum.items():
                mlflow.log_metric(k, v)
            for k, v in t_metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"test_{k}", float(v))

            mlflow.sklearn.log_model(fitted, name="model")

            row = {
                "model": display_name,
                "threshold": eval_thresh,
                **cv_sum,
                **{f"test_{k}": round(float(v), 4) if isinstance(v, float) else v for k, v in t_metrics.items()},
            }
            comparison_rows.append(row)

    # Fit final pipeline (with calibration if selected)
    final_fitted = clone(final_estimator)
    final_fitted.fit(X_train, y_train)
    final_test_proba = final_fitted.predict_proba(X_test)[:, 1]
    final_test_metrics_opt = compute_classification_metrics(
        y_test, final_test_proba, threshold=selected_threshold
    )
    final_test_metrics_05 = compute_classification_metrics(
        y_test, final_test_proba, threshold=0.50
    )

    # Bootstrap confidence intervals on holdout test set
    bootstrap_df = bootstrap_metric_cis(
        y_test,
        final_test_proba,
        threshold=selected_threshold,
        n_bootstrap=int(cfg["evaluation"]["bootstrap_iterations"]),
        confidence=float(cfg["evaluation"]["confidence_level"]),
        seed=seed,
    )
    bootstrap_df.to_csv(reports_dir / "test_metrics_bootstrap.csv", index=False)

    # Save comparison tables & plots
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    save_json(comparison_rows, reports_dir / "model_comparison.json")

    plot_roc_curves(y_test, test_probas, reports_dir / "roc_curves.png")
    plot_pr_curves(y_test, test_probas, reports_dir / "pr_curves.png")
    plot_calibration_curves(y_test, test_probas, reports_dir / "calibration_curves.png")
    plot_confusion_matrices(
        y_test, test_probas, thresholds_for_cm, reports_dir / "confusion_matrices.png"
    )
    plot_model_comparison(comparison_df, reports_dir / "model_comparison.png")
    plot_lift_and_gains(y_test, test_probas, reports_dir / "lift_gains_curves.png")

    # Log final winning run to MLflow with artifacts
    with mlflow.start_run(run_name="final_selected_pipeline"):
        mlflow.log_param("selected_model", best_model_name)
        mlflow.log_param("calibrated", use_calibration)
        mlflow.log_param("selected_threshold", selected_threshold)
        mlflow.log_param("f1_optimal_threshold", threshold_summary["f1_optimal_threshold"])
        for k, v in final_test_metrics_opt.items():
            mlflow.log_metric(f"final_test_{k}", float(v))
        for chart in [
            "roc_curves.png",
            "pr_curves.png",
            "calibration_curves.png",
            "confusion_matrices.png",
            "model_comparison.png",
            "lift_gains_curves.png",
            "threshold_optimization.png",
        ]:
            mlflow.log_artifact(str(reports_dir / chart))
        mlflow.sklearn.log_model(final_fitted, name="final_churn_pipeline")

    # Persist final model pipeline & metadata
    pipeline_path = resolve_path(cfg["paths"]["pipeline_artifact"])
    joblib.dump(final_fitted, pipeline_path)

    # Extract actual feature names after preprocessing
    if isinstance(final_fitted, CalibratedClassifierCV):
        base_pipe = final_fitted.calibrated_classifiers_[0].estimator
    else:
        base_pipe = final_fitted
    transformed_feature_names = base_pipe.named_steps["preprocessor"].get_feature_names_out().tolist()

    metadata = {
        "model_name": best_model_name,
        "calibrated": use_calibration,
        "selected_threshold": selected_threshold,
        "f1_optimal_threshold": threshold_summary["f1_optimal_threshold"],
        "cost_optimal_threshold": threshold_summary["cost_optimal_threshold"],
        "cv_folds": cv_folds,
        "random_state": seed,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "raw_features": RAW_NUMERIC_FEATURES + RAW_CATEGORICAL_FEATURES,
        "engineered_features": ENGINEERED_NUMERIC_FEATURES + ENGINEERED_BINARY_FEATURES,
        "transformed_feature_count": len(transformed_feature_names),
        "transformed_feature_names": transformed_feature_names,
        "cv_metrics": cv_summaries[best_model_name],
        "test_metrics_at_selected_threshold": {
            k: round(float(v), 4) if isinstance(v, float) else v
            for k, v in final_test_metrics_opt.items()
        },
        "test_metrics_at_default_0_50": {
            k: round(float(v), 4) if isinstance(v, float) else v
            for k, v in final_test_metrics_05.items()
        },
        "trained_at_utc": datetime.now(UTC).isoformat(),
    }
    save_json(metadata, cfg["paths"]["metadata_artifact"])
    save_json(metadata, reports_dir / "final_test_metrics.json")

    logger.info("Training pipeline complete. Saved pipeline to %s", pipeline_path)
    return {
        "metadata": metadata,
        "comparison_df": comparison_df,
        "imbalance_df": imb_df,
        "bootstrap_df": bootstrap_df,
        "threshold_summary": threshold_summary,
    }


if __name__ == "__main__":
    run_training_pipeline(run_tuning=True)
