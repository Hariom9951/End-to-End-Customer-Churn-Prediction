"""Interactive Multi-Page Streamlit Portfolio Dashboard for Customer Churn Analytics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.ingest import load_data
from src.predict import load_inference_bundle, predict_customers

st.set_page_config(
    page_title="Telco Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_clean_dataset() -> pd.DataFrame:
    cfg = load_config()
    return load_data(cfg["paths"]["raw_data"])


@st.cache_resource
def get_model_bundle():
    return load_inference_bundle()


def load_report_csv(filename: str) -> pd.DataFrame | None:
    path = resolve_path(f"reports/{filename}")
    if path.exists():
        return pd.read_csv(path)
    return None


def show_image_if_exists(filename: str, caption: str) -> None:
    path = resolve_path(f"reports/{filename}")
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chart `{filename}` not generated yet. Run the pipeline to generate it.")


def render_executive_overview(df: pd.DataFrame, metadata: dict, threshold_cfg: dict) -> None:
    st.title("Executive Overview: Customer Churn Intelligence")
    st.caption(
        "End-to-end churn prediction, explainable AI, unsupervised customer segmentation, "
        "and retention ROI simulation on the IBM Telco Customer Churn dataset."
    )

    total_customers = len(df)
    churn_rate = df["Churn"].mean()
    total_mrr = df["MonthlyCharges"].sum()
    at_risk_mrr = df.loc[df["Churn"] == 1, "MonthlyCharges"].sum()
    test_m = metadata.get("test_metrics_at_selected_threshold", {})

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Observed Churn Rate", f"{churn_rate:.2%}")
    c3.metric("Monthly Revenue at Risk", f"${at_risk_mrr:,.0f}", f"{at_risk_mrr / total_mrr:.1%} of MRR")
    c4.metric(
        f"Selected Model ({metadata.get('model_name', 'N/A')})",
        f"AUC {test_m.get('roc_auc', 0):.3f}",
        f"PR-AUC {test_m.get('pr_auc', 0):.3f}",
    )
    c5.metric(
        "Validated Threshold",
        f"{threshold_cfg.get('selected_threshold', 0.5):.2f}",
        f"Recall {test_m.get('recall', 0):.1%} | F1 {test_m.get('f1', 0):.3f}",
    )

    st.markdown("---")
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("Churn Rate by Contract Type")
        contract_df = (
            df.groupby("Contract", as_index=False)
            .agg(customers=("Churn", "count"), churn_rate=("Churn", "mean"), mrr=("MonthlyCharges", "sum"))
        )
        contract_df["churn_pct"] = contract_df["churn_rate"] * 100
        fig = px.bar(
            contract_df,
            x="Contract",
            y="churn_pct",
            color="Contract",
            text=contract_df["churn_pct"].map(lambda v: f"{v:.1f}%"),
            labels={"churn_pct": "Churn Rate (%)"},
        )
        fig.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig, width="stretch")

    with col_r:
        st.subheader("Customer Segments Snapshot")
        seg_df = load_report_csv("cluster_profiles.csv")
        if seg_df is not None:
            fig_seg = px.scatter(
                seg_df,
                x="avg_tenure",
                y="avg_monthly_charges",
                size="customer_count",
                color="segment_name",
                hover_data=["churn_rate", "at_risk_monthly_revenue"],
                labels={
                    "avg_tenure": "Avg Tenure (Months)",
                    "avg_monthly_charges": "Avg Monthly Charges ($)",
                    "segment_name": "Segment",
                },
            )
            fig_seg.update_layout(height=360)
            st.plotly_chart(fig_seg, width="stretch")
        else:
            st.info("Run `python -m src.segmentation` to populate segment overview.")

    st.download_button(
        label="Download Final Model Metadata (JSON)",
        data=json.dumps(metadata, indent=2),
        file_name="model_metadata.json",
        mime="application/json",
    )


def render_eda(df: pd.DataFrame) -> None:
    st.title("Exploratory Data Analysis")
    with st.sidebar:
        st.subheader("EDA Filters")
        contracts = st.multiselect(
            "Contract Type", df["Contract"].unique().tolist(), default=df["Contract"].unique().tolist()
        )
        internets = st.multiselect(
            "Internet Service",
            df["InternetService"].unique().tolist(),
            default=df["InternetService"].unique().tolist(),
        )
        tenure_range = st.slider(
            "Tenure (Months)",
            int(df["tenure"].min()),
            int(df["tenure"].max()),
            (int(df["tenure"].min()), int(df["tenure"].max())),
        )

    filtered = df[
        df["Contract"].isin(contracts)
        & df["InternetService"].isin(internets)
        & df["tenure"].between(tenure_range[0], tenure_range[1])
    ].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Customers", f"{len(filtered):,}")
    k2.metric("Churn Rate", f"{filtered['Churn'].mean():.2%}" if len(filtered) else "N/A")
    k3.metric("Median Tenure", f"{filtered['tenure'].median():.0f} mo" if len(filtered) else "N/A")
    k4.metric("Median Monthly Charge", f"${filtered['MonthlyCharges'].median():.2f}" if len(filtered) else "N/A")

    if filtered.empty:
        st.warning("No rows match the selected filters.")
        return

    filtered["ChurnLabel"] = filtered["Churn"].map({0: "Retained", 1: "Churned"})

    c1, c2 = st.columns(2)
    with c1:
        fig_ten = px.histogram(
            filtered,
            x="tenure",
            color="ChurnLabel",
            barmode="overlay",
            nbins=30,
            title="Tenure Distribution by Churn Status",
            opacity=0.72,
        )
        st.plotly_chart(fig_ten, width="stretch")

    with c2:
        fig_mc = px.box(
            filtered,
            x="Contract",
            y="MonthlyCharges",
            color="ChurnLabel",
            title="Monthly Charges by Contract & Churn Status",
        )
        st.plotly_chart(fig_mc, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        pay_df = (
            filtered.groupby("PaymentMethod", as_index=False)["Churn"]
            .agg(["count", "mean"])
            .reset_index()
        )
        pay_df["churn_pct"] = pay_df["mean"] * 100
        fig_pay = px.bar(
            pay_df.sort_values("churn_pct", ascending=True),
            x="churn_pct",
            y="PaymentMethod",
            orientation="h",
            title="Churn Rate by Payment Method (%)",
            text=pay_df.sort_values("churn_pct", ascending=True)["churn_pct"].map(lambda v: f"{v:.1f}%"),
        )
        st.plotly_chart(fig_pay, width="stretch")

    with c4:
        num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
        corr = filtered[num_cols].corr(numeric_only=True).round(3)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Numeric Correlation Matrix",
        )
        st.plotly_chart(fig_corr, width="stretch")

    st.download_button(
        "Download Filtered Data (CSV)",
        data=filtered.to_csv(index=False),
        file_name="filtered_telco_eda.csv",
        mime="text/csv",
    )


def render_statistical_analysis() -> None:
    st.title("Statistical Analysis & Hypothesis Testing")
    st.markdown(
        "Formal parametric & non-parametric hypothesis tests with effect sizes, confidence intervals, "
        "VIF multicollinearity diagnostics, and Holm-Bonferroni multiple-testing correction. "
        "**Note:** Statistical association does not establish causal effect."
    )

    stats_df = load_report_csv("statistical_tests_summary.csv")
    vif_df = load_report_csv("vif_analysis.csv")

    if stats_df is not None:
        st.subheader("Hypothesis Test Results (Multiple-Testing Corrected)")
        st.dataframe(stats_df, width="stretch")
        st.download_button(
            "Download Hypothesis Test Results (CSV)",
            data=stats_df.to_csv(index=False),
            file_name="statistical_tests_summary.csv",
            mime="text/csv",
        )
    else:
        st.info("Run `notebooks/statistical_analysis.ipynb` to generate `reports/statistical_tests_summary.csv`.")

    if vif_df is not None:
        st.subheader("Multicollinearity Check (Variance Inflation Factor)")
        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.dataframe(vif_df, width="stretch")
        with col2:
            fig_vif = px.bar(
                vif_df,
                x="feature",
                y="vif",
                title="VIF Across Numeric Predictors",
                text=vif_df["vif"].map(lambda v: f"{v:.2f}"),
            )
            fig_vif.add_hline(y=5.0, line_dash="dash", line_color="orange", annotation_text="VIF = 5")
            fig_vif.add_hline(y=10.0, line_dash="dash", line_color="red", annotation_text="VIF = 10")
            st.plotly_chart(fig_vif, width="stretch")


def render_model_comparison(metadata: dict, threshold_cfg: dict) -> None:
    st.title("Model Performance Comparison & Imbalance Handling")
    comp_df = load_report_csv("model_comparison.csv")
    imb_df = load_report_csv("imbalance_comparison.csv")
    boot_df = load_report_csv("test_metrics_bootstrap.csv")

    if comp_df is not None:
        st.subheader("5-Fold Cross-Validation & Holdout Test Comparison")
        st.dataframe(comp_df, width="stretch")

        fig = px.bar(
            comp_df,
            x="model",
            y=["cv_roc_auc_mean", "test_roc_auc", "test_pr_auc", "test_f1"],
            barmode="group",
            title="Model Comparison Across Key Metrics",
        )
        st.plotly_chart(fig, width="stretch")
        st.download_button(
            "Download Model Comparison (CSV)",
            data=comp_df.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv",
        )

    col1, col2 = st.columns(2)
    with col1:
        show_image_if_exists("roc_curves.png", "ROC Curves (Holdout Test Set)")
        show_image_if_exists("calibration_curves.png", "Probability Calibration Curves")
        show_image_if_exists("lift_gains_curves.png", "Cumulative Gains & Decile Lift")
    with col2:
        show_image_if_exists("pr_curves.png", "Precision-Recall Curves (Holdout Test Set)")
        show_image_if_exists("confusion_matrices.png", "Confusion Matrices")
        show_image_if_exists("threshold_optimization.png", "Threshold Trade-Off & Cost Optimization")

    if imb_df is not None:
        st.subheader("Class Imbalance Strategy Comparison (5-Fold CV Training Folds Only)")
        st.dataframe(imb_df, width="stretch")

    if boot_df is not None:
        st.subheader(
            f"Final Selected Model ({metadata.get('model_name')}) — 95% Bootstrap Confidence Intervals"
        )
        st.dataframe(boot_df, width="stretch")


def render_prediction_page(df: pd.DataFrame) -> None:
    st.title("Customer Churn Prediction (Live Inference)")
    st.markdown(
        "Enter raw customer attributes below. Preprocessing, feature engineering, scaling, "
        "and cost-sensitive thresholding run via the exact same saved pipeline as the FastAPI service."
    )

    tab_single, tab_batch = st.tabs(["Single Customer Prediction", "Batch CSV Prediction"])

    with tab_single:
        with st.form("churn_prediction_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=3)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            with c2:
                phone = st.selectbox("Phone Service", ["Yes", "No"])
                multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
                sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
                backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
                protect = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            with c3:
                tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
                tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly = st.number_input("Monthly Charges ($)", min_value=0.0, max_value=300.0, value=89.5)
                total = st.number_input(
                    "Total Charges ($)", min_value=0.0, max_value=20000.0, value=float(max(tenure, 1) * monthly)
                )

            submitted = st.form_submit_button("Predict Churn Risk", type="primary")

        if submitted:
            payload = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": int(tenure),
                "PhoneService": phone,
                "MultipleLines": multi,
                "InternetService": internet,
                "OnlineSecurity": sec,
                "OnlineBackup": backup,
                "DeviceProtection": protect,
                "TechSupport": tech,
                "StreamingTV": tv,
                "StreamingMovies": movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": float(monthly),
                "TotalCharges": float(total),
            }
            res = predict_customers([payload], include_explanations=True)[0]

            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Churn Probability", f"{res['churn_probability']:.2%}")
            r2.metric(
                "Decision (Threshold = {:.2f})".format(res["threshold_used"]),
                "Likely to Churn" if res["churn_prediction"] == 1 else "Likely to Stay",
            )
            r3.metric("Risk Classification", res["risk_tier"])

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=res["churn_probability"] * 100,
                    title={"text": "Churn Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#d62728" if res["churn_prediction"] == 1 else "#2ca02c"},
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "value": res["threshold_used"] * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=270)
            st.plotly_chart(fig_gauge, width="stretch")

            st.success(f"**Recommended Retention Action:** {res['recommended_action']}")

            drivers_df = pd.DataFrame(res["top_contributing_features"])
            if not drivers_df.empty:
                st.subheader("Top Contributing Features (SHAP)")
                fig_drv = px.bar(
                    drivers_df.iloc[::-1],
                    x="shap_value",
                    y="feature",
                    orientation="h",
                    color="impact",
                    color_discrete_map={
                        "increases_churn_risk": "#d62728",
                        "decreases_churn_risk": "#2ca02c",
                    },
                )
                st.plotly_chart(fig_drv, width="stretch")

    with tab_batch:
        st.markdown("Upload a CSV with raw customer columns to score a batch of customers.")
        sample_csv = df.drop(columns=["Churn"]).head(20).to_csv(index=False)
        st.download_button(
            "Download Sample Input CSV (20 Rows)",
            data=sample_csv,
            file_name="sample_customers_batch.csv",
            mime="text/csv",
        )
        uploaded = st.file_uploader("Upload Customer CSV", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            records = batch_df.to_dict(orient="records")
            preds = predict_customers(records, include_explanations=False)
            out_df = pd.concat([batch_df.reset_index(drop=True), pd.DataFrame(preds)], axis=1)
            st.dataframe(out_df.head(50), width="stretch")
            st.download_button(
                "Download Scored Predictions (CSV)",
                data=out_df.to_csv(index=False),
                file_name="batch_churn_predictions.csv",
                mime="text/csv",
            )


def render_explainable_ai() -> None:
    st.title("Explainable AI (SHAP, Permutation & Feature Ablation)")
    st.markdown(
        "Model-appropriate SHAP explanations, permutation importance on the holdout test set, "
        "and group ablation experiments. **Note:** Explanations reflect predictive associations, not causal proof."
    )

    c1, c2 = st.columns(2)
    with c1:
        show_image_if_exists("shap_summary.png", "Global Feature Importance (Mean |SHAP|)")
        show_image_if_exists("permutation_importance.png", "Permutation Feature Importance (Test ROC-AUC Drop)")
    with c2:
        show_image_if_exists("shap_beeswarm.png", "SHAP Beeswarm Plot")
        show_image_if_exists("shap_waterfall.png", "Single High-Risk Customer Waterfall Explanation")

    ablation_df = load_report_csv("ablation_results.csv")
    if ablation_df is not None:
        st.subheader("Feature Group Ablation Analysis (5-Fold CV ROC-AUC)")
        st.dataframe(ablation_df, width="stretch")


def render_segmentation() -> None:
    st.title("Customer Segmentation (Unsupervised K-Means)")
    st.markdown(
        "Customers are clustered strictly on behavioral, tenure, billing, and service attributes "
        "**without using the Churn target label**. Churn rates and revenue exposure are evaluated post-hoc."
    )
    seg_df = load_report_csv("cluster_profiles.csv")
    if seg_df is not None:
        st.dataframe(seg_df, width="stretch")
        fig = px.bar(
            seg_df,
            x="segment_name",
            y="churn_rate",
            color="segment_name",
            text=seg_df["churn_rate"].map(lambda v: f"{v:.1%}"),
            title="Observed Churn Rate by Unsupervised Segment",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.download_button(
            "Download Segment Profiles (CSV)",
            data=seg_df.to_csv(index=False),
            file_name="cluster_profiles.csv",
            mime="text/csv",
        )

    c1, c2 = st.columns(2)
    with c1:
        show_image_if_exists("kmeans_elbow_silhouette.png", "Elbow Method & Silhouette Score")
    with c2:
        show_image_if_exists("pca_clusters.png", "2D PCA Cluster Projection")


def render_business_roi(df: pd.DataFrame, metadata: dict) -> None:
    st.title("Business Impact & Retention ROI Simulator")
    st.warning(
        "Hypothetical Scenario Simulation: Financial projections below are based on user-configured "
        "business assumptions combined with holdout model recall/precision—not measured production A/B results."
    )

    test_m = metadata.get("test_metrics_at_selected_threshold", {})
    default_recall = float(test_m.get("recall", 0.72))
    default_precision = float(test_m.get("precision", 0.52))
    base_churn_rate = float(df["Churn"].mean())

    c1, c2, c3 = st.columns(3)
    with c1:
        customer_base = st.number_input("Active Customer Base", 1000, 500000, 100000, step=5000)
        avg_mrr = st.slider("Avg Monthly Revenue / Customer ($)", 20, 150, 65)
        gross_margin = st.slider("Gross Margin (%)", 30, 95, 75) / 100.0
    with c2:
        horizon_months = st.slider("Retention Value Horizon (Months)", 3, 36, 12)
        offer_cost = st.slider("Retention Offer + Outreach Cost / Flagged ($)", 10, 200, 50)
        save_rate = st.slider("Campaign Save Rate Among Contacted Churners (%)", 5, 60, 30) / 100.0
    with c3:
        recall = st.slider("Model Recall (Sensitivity)", 0.20, 0.95, round(default_recall, 2))
        precision = st.slider("Model Precision", 0.20, 0.95, round(default_precision, 2))

    expected_churners = customer_base * base_churn_rate
    true_positives = expected_churners * recall
    total_flagged = true_positives / max(precision, 1e-6)
    customers_saved = true_positives * save_rate
    clv_saved_per_customer = avg_mrr * gross_margin * horizon_months
    gross_revenue_protected = customers_saved * avg_mrr * horizon_months
    gross_margin_protected = customers_saved * clv_saved_per_customer
    campaign_cost = total_flagged * offer_cost
    net_benefit = gross_margin_protected - campaign_cost
    roi_pct = (net_benefit / max(campaign_cost, 1.0)) * 100.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers Flagged", f"{total_flagged:,.0f}", f"{total_flagged / customer_base:.1%} of base")
    m2.metric("Customers Retained (Simulated)", f"{customers_saved:,.0f}")
    m3.metric("Gross Revenue Protected", f"${gross_revenue_protected:,.0f}")
    m4.metric("Net Margin Benefit & ROI", f"${net_benefit:,.0f}", f"ROI {roi_pct:.1f}%")

    # Sensitivity curve across save rates
    save_grid = np.linspace(0.05, 0.55, 11)
    net_grid = [
        (true_positives * s * clv_saved_per_customer) - campaign_cost for s in save_grid
    ]
    sens_df = pd.DataFrame(
        {"save_rate_pct": save_grid * 100, "net_benefit_usd": net_grid}
    )
    fig_sens = px.line(
        sens_df,
        x="save_rate_pct",
        y="net_benefit_usd",
        markers=True,
        title="Net Financial Benefit Sensitivity to Retention Campaign Save Rate",
        labels={"save_rate_pct": "Save Rate (%)", "net_benefit_usd": "Net Benefit ($)"},
    )
    fig_sens.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig_sens, width="stretch")


def main() -> None:
    df = get_clean_dataset()
    _, threshold_cfg, metadata = get_model_bundle()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Executive Overview",
            "Exploratory Data Analysis",
            "Statistical Analysis",
            "Model Performance Comparison",
            "Customer Churn Prediction",
            "Explainable AI",
            "Customer Segmentation",
            "Business Impact & ROI",
        ],
    )

    if page == "Executive Overview":
        render_executive_overview(df, metadata, threshold_cfg)
    elif page == "Exploratory Data Analysis":
        render_eda(df)
    elif page == "Statistical Analysis":
        render_statistical_analysis()
    elif page == "Model Performance Comparison":
        render_model_comparison(metadata, threshold_cfg)
    elif page == "Customer Churn Prediction":
        render_prediction_page(df)
    elif page == "Explainable AI":
        render_explainable_ai()
    elif page == "Customer Segmentation":
        render_segmentation()
    elif page == "Business Impact & ROI":
        render_business_roi(df, metadata)


if __name__ == "__main__":
    main()
