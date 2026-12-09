"""Generate precomputed read-only analytics bundle for lightweight production serving."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from src.config import load_config, load_json, resolve_path, save_json, setup_logger
from src.ingest import load_data
from src.train import split_data
from src.tune import build_model_pipeline

logger = setup_logger("churn_pipeline.analytics")


def _build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Precompute dataset KPIs, categorical churn breakdowns, cohorts, and correlations."""
    total_mrr = float(df["MonthlyCharges"].sum())
    churned_mrr = float(df.loc[df["Churn"] == 1, "MonthlyCharges"].sum())

    overview = {
        "total_customers": len(df),
        "churned_customers": int(df["Churn"].sum()),
        "retained_customers": int((df["Churn"] == 0).sum()),
        "churn_rate": round(float(df["Churn"].mean()), 4),
        "total_mrr": round(total_mrr, 2),
        "churned_mrr": round(churned_mrr, 2),
        "pct_mrr_lost": round(churned_mrr / total_mrr, 4),
        "avg_arpu": round(float(df["MonthlyCharges"].mean()), 2),
        "avg_arpu_churned": round(float(df.loc[df["Churn"] == 1, "MonthlyCharges"].mean()), 2),
        "avg_arpu_retained": round(float(df.loc[df["Churn"] == 0, "MonthlyCharges"].mean()), 2),
        "median_tenure_churned": round(float(df.loc[df["Churn"] == 1, "tenure"].median()), 1),
        "median_tenure_retained": round(float(df.loc[df["Churn"] == 0, "tenure"].median()), 1),
        "missing_total_charges": int(df["TotalCharges"].isna().sum()),
    }

    categorical_breakdowns: dict[str, list[dict[str, Any]]] = {}
    for col in [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "PaperlessBilling",
    ]:
        grp = (
            df.groupby(col, as_index=False)
            .agg(
                customers=("Churn", "count"),
                churners=("Churn", "sum"),
                churn_rate=("Churn", "mean"),
                avg_monthly_charges=("MonthlyCharges", "mean"),
                churned_mrr=("MonthlyCharges", lambda s: s[df.loc[s.index, "Churn"] == 1].sum()),
            )
            .sort_values("churn_rate", ascending=False)
        )
        grp["churn_rate_pct"] = (grp["churn_rate"] * 100).round(2)
        grp["avg_monthly_charges"] = grp["avg_monthly_charges"].round(2)
        grp["churned_mrr"] = grp["churned_mrr"].round(2)
        categorical_breakdowns[col] = grp.to_dict(orient="records")

    # Tenure cohort x Contract churn heatmap
    cohort_df = df.copy()
    cohort_df["tenure_cohort"] = pd.cut(
        cohort_df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
    )
    piv = (
        cohort_df.pivot_table(
            index="tenure_cohort",
            columns="Contract",
            values="Churn",
            aggfunc="mean",
            observed=False,
        )
        * 100
    ).round(1)
    cohort_heatmap = {
        "cohorts": [str(x) for x in piv.index.tolist()],
        "contracts": piv.columns.tolist(),
        "churn_pct_matrix": piv.values.tolist(),
    }

    # Tenure & MonthlyCharges histogram bins split by Churn
    histograms: dict[str, dict[str, Any]] = {}
    for col, nbins in [("tenure", 18), ("MonthlyCharges", 18)]:
        vals = df[col].dropna().values
        _, edges = np.histogram(vals, bins=nbins)
        centers = [round(float((edges[i] + edges[i + 1]) / 2), 1) for i in range(len(edges) - 1)]
        c0, _ = np.histogram(df.loc[df["Churn"] == 0, col].dropna().values, bins=edges)
        c1, _ = np.histogram(df.loc[df["Churn"] == 1, col].dropna().values, bins=edges)
        histograms[col] = {
            "bin_centers": centers,
            "retained_counts": c0.tolist(),
            "churned_counts": c1.tolist(),
        }

    # Correlation matrix
    corr_src = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()
    corr_src["MonthToMonth"] = (df["Contract"] == "Month-to-month").astype(int)
    corr_src["FiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    corr_src["ElectronicCheck"] = (df["PaymentMethod"] == "Electronic check").astype(int)
    corr_mat = corr_src.corr(numeric_only=True).round(3)
    correlation_matrix = {
        "labels": corr_mat.columns.tolist(),
        "values": corr_mat.values.tolist(),
    }

    return {
        "overview": overview,
        "categorical_breakdowns": categorical_breakdowns,
        "cohort_heatmap": cohort_heatmap,
        "histograms": histograms,
        "correlation_matrix": correlation_matrix,
    }


def _build_roc_pr_curves(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute compact ROC & PR curve coordinates on holdout test set for Plotly.js."""
    seed = int(cfg["project"]["random_state"])
    X_train, X_test, y_train, y_test = split_data(
        df,
        target=cfg["project"]["target_col"],
        test_size=float(cfg["project"]["test_size"]),
        seed=seed,
    )
    best_params = load_json(cfg["paths"]["best_params_artifact"])
    final_pipe = joblib.load(resolve_path(cfg["paths"]["pipeline_artifact"]))

    model_probas = {
        "Logistic Regression": final_pipe.predict_proba(X_test)[:, 1],
    }
    for key, label in [("random_forest", "Random Forest"), ("xgboost", "XGBoost")]:
        pipe = build_model_pipeline(key, best_params[key]["best_params"], random_state=seed)
        pipe.fit(X_train, y_train)
        model_probas[label] = pipe.predict_proba(X_test)[:, 1]

    roc_data = {}
    pr_data = {}
    for name, proba in model_probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        step_r = max(1, len(fpr) // 60)
        roc_data[name] = {
            "fpr": [round(float(x), 4) for x in fpr[::step_r]] + [1.0],
            "tpr": [round(float(x), 4) for x in tpr[::step_r]] + [1.0],
        }
        prec, rec, _ = precision_recall_curve(y_test, proba)
        step_p = max(1, len(rec) // 60)
        pr_data[name] = {
            "recall": [round(float(x), 4) for x in rec[::step_p]],
            "precision": [round(float(x), 4) for x in prec[::step_p]],
        }

    return {"roc_curves": roc_data, "pr_curves": pr_data}


def _build_segmentation_sample(df: pd.DataFrame, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Create a 600-customer stratified PCA sample for lightweight Plotly.js cluster plot."""
    seg_art = joblib.load(resolve_path(cfg["paths"]["segmentation_artifact"]))
    feat_df = df.drop(columns=[cfg["project"]["target_col"]])
    X_seg = seg_art["preprocessor"].transform(feat_df)
    clusters = seg_art["kmeans"].predict(X_seg)
    X_pca = seg_art["pca"].transform(X_seg)

    sample_df = pd.DataFrame(
        {
            "pca_1": np.round(X_pca[:, 0], 3),
            "pca_2": np.round(X_pca[:, 1], 3),
            "cluster": clusters.astype(int),
            "segment_name": [seg_art["cluster_names"].get(int(c), f"Cluster {c}") for c in clusters],
            "churn": df["Churn"].astype(int).values,
            "monthly_charges": df["MonthlyCharges"].round(2).values,
            "tenure": df["tenure"].astype(int).values,
        }
    )
    sampled = sample_df.sample(n=min(600, len(sample_df)), random_state=int(cfg["project"]["random_state"]))
    return sampled.to_dict(orient="records")


def build_analytics_bundle() -> dict[str, Any]:
    """Assemble and save reports/analytics_bundle.json."""
    cfg = load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    df = load_data(cfg["paths"]["raw_data"])

    eda = _build_eda_summary(df)
    curves = _build_roc_pr_curves(df, cfg)

    stats_tests = pd.read_csv(
        reports_dir / "statistical_tests_summary.csv", keep_default_na=False
    ).to_dict(orient="records")
    vif_table = pd.read_csv(reports_dir / "vif_analysis.csv").to_dict(orient="records")
    model_comparison = load_json(reports_dir / "model_comparison.json")
    imbalance_comparison = load_json(reports_dir / "imbalance_comparison.json")
    bootstrap_cis = pd.read_csv(reports_dir / "test_metrics_bootstrap.csv").to_dict(orient="records")
    threshold_cfg = load_json(cfg["paths"]["threshold_artifact"])
    sweep_df = pd.read_csv(reports_dir / "threshold_sweep.csv")
    sweep_compact = sweep_df.iloc[::2].round(4).to_dict(orient="records")

    explainability = load_json(reports_dir / "explainability_summary.json")
    cluster_profiles = load_json(reports_dir / "cluster_profiles.json")
    kmeans_k = pd.read_csv(reports_dir / "kmeans_k_selection.csv").to_dict(orient="records")
    pca_sample = _build_segmentation_sample(df, cfg)
    seg_art = joblib.load(resolve_path(cfg["paths"]["segmentation_artifact"]))

    drift_report = load_json(reports_dir / "drift_report.json")
    metadata = load_json(cfg["paths"]["metadata_artifact"])
    sim_summary = pd.read_csv(reports_dir / "business_simulation_summary.csv").to_dict(orient="records")

    # A/B power design summary
    eff_h = abs(float(proportion_effectsize(0.45, 0.38)))
    n_per_arm = int(np.ceil(NormalIndPower().solve_power(effect_size=eff_h, power=0.80, alpha=0.05)))

    bundle = {
        "project": {
            "name": cfg["project"]["name"],
            "model_name": metadata["model_name"],
            "selected_threshold": metadata["selected_threshold"],
            "trained_at_utc": metadata["trained_at_utc"],
        },
        "eda": eda,
        "statistics": {
            "tests": stats_tests,
            "vif": vif_table,
        },
        "modeling": {
            "comparison": model_comparison,
            "imbalance_comparison": imbalance_comparison,
            "bootstrap_cis": bootstrap_cis,
            "threshold_config": threshold_cfg,
            "threshold_sweep": sweep_compact,
            **curves,
        },
        "explainability": explainability,
        "segmentation": {
            "chosen_k": int(seg_art["chosen_k"]),
            "silhouette_score": float(seg_art["silhouette_score"]),
            "pca_explained_variance": seg_art["pca_explained_variance"],
            "k_selection": kmeans_k,
            "profiles": cluster_profiles,
            "pca_sample": pca_sample,
        },
        "business": {
            "defaults": cfg["business"],
            "measured_arpu": eda["overview"]["avg_arpu"],
            "measured_churn_rate": eda["overview"]["churn_rate"],
            "simulation_comparison": sim_summary,
            "ab_test_design": {
                "control_churn_rate": 0.45,
                "target_treatment_churn_rate": 0.38,
                "power": 0.80,
                "alpha": 0.05,
                "cohens_h": round(eff_h, 4),
                "sample_size_per_arm": n_per_arm,
                "total_sample_size": n_per_arm * 2,
            },
        },
        "monitoring": {
            "drift": drift_report,
        },
    }

    out_path = save_json(
        bundle, cfg["paths"].get("analytics_bundle_artifact", "reports/analytics_bundle.json")
    )
    logger.info("Saved precomputed analytics bundle to %s (%.1f KB)", out_path, out_path.stat().st_size / 1024)
    return bundle


if __name__ == "__main__":
    build_analytics_bundle()
