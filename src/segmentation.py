"""Unsupervised customer segmentation using K-Means (excluding target Churn label)."""

from __future__ import annotations

from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import load_config, resolve_path, save_json, setup_logger
from src.features import FeatureEngineer
from src.ingest import load_data

logger = setup_logger("churn_pipeline.segmentation")

CLUSTER_NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "charges_per_month",
    "num_services",
]

CLUSTER_BINARY_FEATURES = [
    "SeniorCitizen",
    "has_auto_payment",
    "has_protection_bundle",
]

CLUSTER_CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaperlessBilling",
    "Partner",
    "Dependents",
]


def _build_segmentation_preprocessor() -> Pipeline:
    """Create leakage-free clustering preprocessor (does NOT include Churn target)."""
    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                CLUSTER_NUMERIC_FEATURES,
            ),
            (
                "bin",
                SimpleImputer(strategy="most_frequent"),
                CLUSTER_BINARY_FEATURES,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CLUSTER_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("feature_engineer", FeatureEngineer()), ("preprocessor", pre)])


def _assign_segment_names_and_actions(profiles_df: pd.DataFrame) -> pd.DataFrame:
    """Assign meaningful segment labels and retention actions based on cluster centroids."""
    df = profiles_df.copy()
    names = {}
    actions = {}

    # Rank clusters by tenure & monthly charges to label deterministically from real metrics
    med_tenure = df["avg_tenure"].median()
    med_spend = df["avg_monthly_charges"].median()

    used_names: set[str] = set()
    for idx, row in df.sort_values(["avg_tenure", "avg_monthly_charges"], ascending=[False, False]).iterrows():
        high_ten = row["avg_tenure"] >= med_tenure
        high_spend = row["avg_monthly_charges"] >= med_spend
        mtm = row["month_to_month_pct"]

        if high_ten and high_spend:
            base_name = "High-Value Loyalists"
            action = (
                "Protect VIP revenue with proactive loyalty perks, multi-year renewal incentives, "
                "and dedicated priority support."
            )
        elif not high_ten and high_spend:
            base_name = "High-Spend At-Risk Newcomers" if mtm > 0.5 else "Growing Premium Subscribers"
            action = (
                "Target immediately with 1-year contract upgrade discounts, onboarding check-ins, "
                "and security/tech-support bundle trials."
            )
        elif high_ten and not high_spend:
            base_name = "Budget Steady Loyalists"
            action = (
                "Low-touch automated retention; focus on gentle cross-sell of value-added services "
                "and autopay enrollment."
            )
        else:
            base_name = "New & Low-Engagement Starters"
            action = (
                "Improve 90-day onboarding engagement, promote autopay billing, and offer starter "
                "service bundles to increase stickiness."
            )

        candidate = base_name
        suffix = 2
        while candidate in used_names:
            candidate = f"{base_name} ({suffix})"
            suffix += 1
        used_names.add(candidate)
        names[idx] = candidate
        actions[idx] = action

    df["segment_name"] = df.index.map(names)
    df["retention_recommendation"] = df.index.map(actions)
    return df


def run_segmentation(chosen_k: int | None = None) -> dict[str, Any]:
    """Run K-Means clustering (Elbow, Silhouette, PCA, and segment churn/revenue profiling)."""
    cfg = load_config()
    seed = int(cfg["segmentation"]["random_state"])
    k_min = int(cfg["segmentation"]["k_min"])
    k_max = int(cfg["segmentation"]["k_max"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_data(cfg["paths"]["raw_data"])
    # Exclude target label Churn strictly from clustering features
    X_features = df.drop(columns=[cfg["project"]["target_col"]])

    seg_prep = _build_segmentation_preprocessor()
    X_scaled = seg_prep.fit_transform(X_features)

    # Evaluate k across [k_min, k_max]
    k_records = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=15, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_records.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )
    k_df = pd.DataFrame(k_records)
    k_df.to_csv(reports_dir / "kmeans_k_selection.csv", index=False)

    # Plot Elbow & Silhouette
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(k_df["k"], k_df["inertia"], marker="o", lw=2, color="#1f77b4")
    ax1.set_title("Elbow Method (Inertia vs. k)")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Within-Cluster Sum of Squares (Inertia)")
    ax1.grid(alpha=0.25)

    ax2.plot(k_df["k"], k_df["silhouette_score"], marker="s", lw=2, color="#2ca02c")
    ax2.set_title("Silhouette Score vs. k")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Mean Silhouette Score")
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "kmeans_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Select k=4 if competitive for business granularity, or peak silhouette if k is None
    if chosen_k is None:
        # Prefer k in [3, 5] with highest silhouette score for actionable business segments
        business_range = k_df[(k_df["k"] >= 3) & (k_df["k"] <= 5)]
        chosen_k = int(business_range.loc[business_range["silhouette_score"].idxmax(), "k"])

    final_kmeans = KMeans(n_clusters=chosen_k, n_init=20, random_state=seed)
    cluster_labels = final_kmeans.fit_predict(X_scaled)

    # Fit PCA for 2D cluster visualization
    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)

    # Profile clusters (evaluate churn_rate & revenue AFTER clustering)
    profile_src = df.copy()
    profile_src = FeatureEngineer().transform(profile_src)
    profile_src["cluster"] = cluster_labels
    profile_src["pca_1"] = X_pca[:, 0]
    profile_src["pca_2"] = X_pca[:, 1]

    grouped = profile_src.groupby("cluster").agg(
        customer_count=("Churn", "count"),
        churn_rate=("Churn", "mean"),
        avg_tenure=("tenure", "mean"),
        avg_monthly_charges=("MonthlyCharges", "mean"),
        avg_total_charges=("TotalCharges", "mean"),
        total_monthly_revenue=("MonthlyCharges", "sum"),
        at_risk_monthly_revenue=("MonthlyCharges", lambda s: s[profile_src.loc[s.index, "Churn"] == 1].sum()),
        avg_services=("num_services", "mean"),
        month_to_month_pct=("Contract", lambda s: (s == "Month-to-month").mean()),
        fiber_pct=("InternetService", lambda s: (s == "Fiber optic").mean()),
        autopay_pct=("has_auto_payment", "mean"),
    )
    grouped["customer_share"] = grouped["customer_count"] / len(profile_src)
    grouped = _assign_segment_names_and_actions(grouped).reset_index()

    # Round cleanly
    for col in [
        "churn_rate",
        "avg_tenure",
        "avg_monthly_charges",
        "avg_total_charges",
        "total_monthly_revenue",
        "at_risk_monthly_revenue",
        "avg_services",
        "month_to_month_pct",
        "fiber_pct",
        "autopay_pct",
        "customer_share",
    ]:
        grouped[col] = grouped[col].round(4)

    grouped.to_csv(reports_dir / "cluster_profiles.csv", index=False)
    save_json(grouped.to_dict(orient="records"), reports_dir / "cluster_profiles.json")

    # Save PCA scatter plot with named segments
    cluster_to_name = dict(zip(grouped["cluster"], grouped["segment_name"]))
    fig, ax = plt.subplots(figsize=(9, 6))
    for c_id, seg_name in cluster_to_name.items():
        mask = profile_src["cluster"] == c_id
        ax.scatter(
            profile_src.loc[mask, "pca_1"],
            profile_src.loc[mask, "pca_2"],
            s=14,
            alpha=0.55,
            label=f"C{c_id}: {seg_name}",
        )
    centroids_pca = pca.transform(final_kmeans.cluster_centers_)
    ax.scatter(
        centroids_pca[:, 0],
        centroids_pca[:, 1],
        marker="X",
        s=180,
        c="black",
        label="Centroids",
    )
    var_exp = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var_exp[0]:.1%} Variance)")
    ax.set_ylabel(f"PC2 ({var_exp[1]:.1%} Variance)")
    ax.set_title(f"Customer Segments via K-Means (k={chosen_k}) & PCA Projection")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "pca_clusters.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Persist clustering pipeline artifact
    seg_artifact = {
        "preprocessor": seg_prep,
        "kmeans": final_kmeans,
        "pca": pca,
        "chosen_k": chosen_k,
        "cluster_names": cluster_to_name,
        "silhouette_score": float(
            k_df.loc[k_df["k"] == chosen_k, "silhouette_score"].iloc[0]
        ),
        "pca_explained_variance": [round(float(v), 4) for v in var_exp],
    }
    joblib.dump(seg_artifact, resolve_path(cfg["paths"]["segmentation_artifact"]))

    logger.info(
        "Segmentation complete | chosen_k=%d | silhouette=%.4f",
        chosen_k,
        seg_artifact["silhouette_score"],
    )
    return {
        "chosen_k": chosen_k,
        "k_selection": k_df,
        "cluster_profiles": grouped,
        "pca_explained_variance": seg_artifact["pca_explained_variance"],
    }


if __name__ == "__main__":
    run_segmentation()
