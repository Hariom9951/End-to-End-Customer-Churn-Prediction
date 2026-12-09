"""Optuna hyperparameter tuning for Logistic Regression, Random Forest, and XGBoost."""

from __future__ import annotations

from typing import Any

import optuna
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.config import load_config, save_json, setup_logger
from src.features import FeatureEngineer, build_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = setup_logger("churn_pipeline.tune")


def build_model_pipeline(
    model_name: str,
    params: dict[str, Any],
    random_state: int = 42,
) -> Pipeline:
    """Construct a full leakage-free sklearn Pipeline for a given model family."""
    scale_numeric = model_name == "logistic_regression"

    if model_name == "logistic_regression":
        clf = LogisticRegression(random_state=random_state, **params)
    elif model_name == "random_forest":
        clf = RandomForestClassifier(random_state=random_state, n_jobs=-1, **params)
    elif model_name == "xgboost":
        clf = xgb.XGBClassifier(
            random_state=random_state,
            eval_metric="auc",
            n_jobs=-1,
            **params,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return Pipeline(
        steps=[
            ("feature_engineer", FeatureEngineer()),
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", clf),
        ]
    )


def tune_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 25,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run Optuna hyperparameter optimization using Stratified K-Fold ROC-AUC."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    sampler = optuna.samplers.TPESampler(seed=random_state)

    def objective(trial: optuna.Trial) -> float:
        if model_name == "logistic_regression":
            params: dict[str, Any] = {
                "C": trial.suggest_float("C", 1e-3, 20.0, log=True),
                "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
                "solver": "liblinear",
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
                "max_iter": 1000,
            }
        elif model_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 450, step=50),
                "max_depth": trial.suggest_int("max_depth", 4, 16),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
                "class_weight": trial.suggest_categorical(
                    "class_weight", [None, "balanced", "balanced_subsample"]
                ),
            }
        elif model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
                "max_depth": trial.suggest_int("max_depth", 2, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 4.0),
            }
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        pipe = build_model_pipeline(model_name, params, random_state=random_state)
        scores = cross_val_score(
            pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1
        )
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    if model_name == "logistic_regression":
        best_params["solver"] = "liblinear"
        best_params["max_iter"] = 1000

    logger.info(
        "Optuna finished for %s | Best CV ROC-AUC: %.4f | Params: %s",
        model_name,
        study.best_value,
        best_params,
    )
    return {
        "best_cv_roc_auc": round(float(study.best_value), 6),
        "n_trials": n_trials,
        "best_params": best_params,
    }


def tune_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int | None = None,
    cv_folds: int | None = None,
    random_state: int | None = None,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Tune Logistic Regression, Random Forest, and XGBoost and persist best params."""
    cfg = load_config()
    n_trials = n_trials or int(cfg["tuning"]["n_trials"])
    cv_folds = cv_folds or int(cfg["project"]["cv_folds"])
    random_state = random_state or int(cfg["project"]["random_state"])

    results: dict[str, Any] = {}
    for model_name in ["logistic_regression", "random_forest", "xgboost"]:
        results[model_name] = tune_model(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            n_trials=n_trials,
            cv_folds=cv_folds,
            random_state=random_state,
        )

    if save_artifact:
        save_json(results, cfg["paths"]["best_params_artifact"])
        logger.info("Saved best hyperparameters to %s", cfg["paths"]["best_params_artifact"])

    return results


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    from src.ingest import load_data

    cfg = load_config()
    df = load_data()
    X = df.drop(columns=[cfg["project"]["target_col"]])
    y = df[cfg["project"]["target_col"]]
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=cfg["project"]["test_size"],
        stratify=y,
        random_state=cfg["project"]["random_state"],
    )
    tune_all_models(X_train, y_train)
