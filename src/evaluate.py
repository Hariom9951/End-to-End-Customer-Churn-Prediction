"""Comprehensive model evaluation, threshold optimization, bootstrap CIs, and diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import resolve_path


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute full suite of binary classification and calibration metrics."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)
    y_pred = (y_proba_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_proba_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_proba_arr)),
        "specificity": specificity,
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
        "brier_score": float(brier_score_loss(y_true_arr, y_proba_arr)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged_rate": float(y_pred.mean()),
    }


def bootstrap_metric_cis(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate non-parametric bootstrap confidence intervals for test metrics."""
    rng = np.random.default_rng(seed)
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)
    n_samples = len(y_true_arr)

    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "balanced_accuracy",
        "brier_score",
    ]
    point_estimates = compute_classification_metrics(y_true_arr, y_proba_arr, threshold)
    boot_records: dict[str, list[float]] = {k: [] for k in metric_keys}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_samples, size=n_samples)
        y_b = y_true_arr[idx]
        if len(np.unique(y_b)) < 2:
            continue
        p_b = y_proba_arr[idx]
        m = compute_classification_metrics(y_b, p_b, threshold)
        for k in metric_keys:
            boot_records[k].append(m[k])

    alpha = (1.0 - confidence) / 2.0
    rows = []
    for k in metric_keys:
        vals = np.asarray(boot_records[k])
        rows.append(
            {
                "metric": k,
                "estimate": round(point_estimates[k], 4),
                "ci_lower": round(float(np.quantile(vals, alpha)), 4),
                "ci_upper": round(float(np.quantile(vals, 1.0 - alpha)), 4),
                "std": round(float(np.std(vals)), 4),
            }
        )
    return pd.DataFrame(rows)


def optimize_thresholds(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    fp_cost: float = 50.0,
    fn_cost: float = 350.0,
    max_contact_rate: float = 0.35,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Find F1-optimal and cost-sensitive thresholds using validation/OOF probabilities."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)

    thresholds = np.round(np.linspace(0.05, 0.95, 181), 4)
    records = []

    for t in thresholds:
        m = compute_classification_metrics(y_true_arr, y_proba_arr, float(t))
        expected_cost = m["fp"] * fp_cost + m["fn"] * fn_cost
        avg_cost_per_customer = expected_cost / len(y_true_arr)
        records.append(
            {
                "threshold": float(t),
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "specificity": m["specificity"],
                "balanced_accuracy": m["balanced_accuracy"],
                "flagged_rate": m["flagged_rate"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tp": m["tp"],
                "tn": m["tn"],
                "total_error_cost": float(expected_cost),
                "cost_per_customer": float(avg_cost_per_customer),
            }
        )

    sweep_df = pd.DataFrame(records)

    # F1-optimal threshold
    f1_idx = int(sweep_df["f1"].idxmax())
    f1_row = sweep_df.iloc[f1_idx]

    # Cost-sensitive threshold (unconstrained)
    cost_idx = int(sweep_df["total_error_cost"].idxmin())
    cost_row = sweep_df.iloc[cost_idx]

    # Budget-constrained cost-sensitive threshold
    within_budget = sweep_df[sweep_df["flagged_rate"] <= max_contact_rate]
    if not within_budget.empty:
        budget_idx = int(within_budget["total_error_cost"].idxmin())
        budget_row = sweep_df.loc[budget_idx]
    else:
        budget_row = cost_row

    # Baseline 0.50 threshold for direct comparison
    default_metrics = compute_classification_metrics(y_true_arr, y_proba_arr, 0.50)
    default_cost = default_metrics["fp"] * fp_cost + default_metrics["fn"] * fn_cost

    summary = {
        "default_threshold": 0.50,
        "default_f1": round(default_metrics["f1"], 4),
        "default_error_cost": round(float(default_cost), 2),
        "f1_optimal_threshold": float(f1_row["threshold"]),
        "f1_optimal_score": round(float(f1_row["f1"]), 4),
        "cost_optimal_threshold": float(cost_row["threshold"]),
        "cost_optimal_error_cost": round(float(cost_row["total_error_cost"]), 2),
        "cost_optimal_flagged_rate": round(float(cost_row["flagged_rate"]), 4),
        "budget_constrained_threshold": float(budget_row["threshold"]),
        "budget_constrained_error_cost": round(float(budget_row["total_error_cost"]), 2),
        "budget_constrained_flagged_rate": round(float(budget_row["flagged_rate"]), 4),
        "fp_cost": fp_cost,
        "fn_cost": fn_cost,
        "max_contact_rate": max_contact_rate,
        "selected_threshold": float(budget_row["threshold"]),
        "selection_rationale": (
            f"Cost-sensitive threshold ({float(budget_row['threshold']):.2f}) minimizes expected "
            f"FN/FP cost (${fn_cost:.0f}/${fp_cost:.0f}) while keeping outreach within the "
            f"{max_contact_rate:.0%} retention campaign capacity budget."
        ),
    }
    return summary, sweep_df


def _ensure_parent(path: str | Path) -> Path:
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def plot_roc_curves(
    y_true: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    output_path: str | Path = "reports/roc_curves.png",
) -> Path:
    """Plot ROC curves for all evaluated models."""
    out = _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, proba in model_probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc_val = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve Comparison (Holdout Test Set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pr_curves(
    y_true: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    output_path: str | Path = "reports/pr_curves.png",
) -> Path:
    """Plot Precision-Recall curves for all evaluated models."""
    out = _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    baseline_rate = float(np.mean(y_true))
    for name, proba in model_probas.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        ax.plot(recall, precision, lw=2, label=f"{name} (PR-AUC = {ap:.4f})")

    ax.axhline(
        baseline_rate,
        color="gray",
        linestyle="--",
        lw=1.2,
        label=f"No-Skill Baseline (Prevalence = {baseline_rate:.2%})",
    )
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve Comparison (Holdout Test Set)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_calibration_curves(
    y_true: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    output_path: str | Path = "reports/calibration_curves.png",
) -> Path:
    """Plot reliability diagrams and Brier scores across models."""
    out = _ensure_parent(output_path)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfectly Calibrated")

    for name, proba in model_probas.items():
        if name == "Dummy Baseline":
            continue
        prob_true, prob_pred = calibration_curve(y_true, proba, n_bins=10, strategy="uniform")
        brier = brier_score_loss(y_true, proba)
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=2,
            label=f"{name} (Brier = {brier:.4f})",
        )

    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title("Probability Calibration Curves (Reliability Diagram)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices(
    y_true: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    thresholds: dict[str, float],
    output_path: str | Path = "reports/confusion_matrices.png",
) -> Path:
    """Plot side-by-side confusion matrices for evaluated models."""
    out = _ensure_parent(output_path)
    n_models = len(model_probas)
    fig, axes = plt.subplots(1, n_models, figsize=(4.5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, proba) in zip(axes, model_probas.items()):
        thresh = thresholds.get(name, 0.5)
        y_pred = (proba >= thresh).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name}\n(t = {thresh:.2f})", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["No Churn", "Churn"])
        ax.set_yticklabels(["No Churn", "Churn"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        max_val = cm.max() if cm.max() > 0 else 1
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > max_val * 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", color=color, fontsize=11)

    fig.suptitle("Confusion Matrices (Holdout Test Set)", fontsize=12, y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    output_path: str | Path = "reports/model_comparison.png",
) -> Path:
    """Plot grouped bar chart comparing CV and test metrics across models."""
    out = _ensure_parent(output_path)
    metrics = ["test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"]
    labels = ["ROC-AUC", "PR-AUC", "F1 Score", "Balanced Acc"]

    plot_df = comparison_df.set_index("model")[metrics]
    ax = plot_df.plot(kind="bar", figsize=(10, 5.5), width=0.72)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Holdout Test Set)")
    ax.legend(labels, loc="lower right")
    ax.set_xticklabels(plot_df.index, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out


def plot_lift_and_gains(
    y_true: np.ndarray | pd.Series,
    model_probas: dict[str, np.ndarray],
    output_path: str | Path = "reports/lift_gains_curves.png",
) -> Path:
    """Plot cumulative gains and decile lift charts for churn targeting."""
    out = _ensure_parent(output_path)
    y_arr = np.asarray(y_true).astype(int)
    total_positives = max(int(y_arr.sum()), 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Targeting")

    for name, proba in model_probas.items():
        if name == "Dummy Baseline":
            continue
        order = np.argsort(-proba)
        y_sorted = y_arr[order]
        pct_population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)
        cum_gains = np.cumsum(y_sorted) / total_positives
        ax1.plot(pct_population, cum_gains, lw=2, label=name)

        # Decile lift
        deciles = np.array_split(y_sorted, 10)
        base_rate = y_arr.mean()
        lifts = [d.mean() / base_rate if base_rate > 0 else 1.0 for d in deciles]
        ax2.plot(range(1, 11), lifts, marker="o", lw=2, label=name)

    ax1.set_title("Cumulative Gains Curve")
    ax1.set_xlabel("Proportion of Customers Targeted (Ranked by Risk)")
    ax1.set_ylabel("Proportion of Churners Captured")
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.25)

    ax2.axhline(1.0, color="black", linestyle="--", lw=1.2, label="Random Baseline (Lift = 1.0)")
    ax2.set_title("Decile Lift Chart")
    ax2.set_xlabel("Risk Decile (1 = Highest Risk)")
    ax2.set_ylabel("Lift over Random")
    ax2.set_xticks(range(1, 11))
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_threshold_tradeoff(
    sweep_df: pd.DataFrame,
    threshold_summary: dict[str, Any],
    output_path: str | Path = "reports/threshold_optimization.png",
) -> Path:
    """Plot Precision/Recall/F1 and cost-sensitive trade-off across thresholds."""
    out = _ensure_parent(output_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", lw=2)
    ax1.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", lw=2)
    ax1.plot(sweep_df["threshold"], sweep_df["f1"], label="F1 Score", lw=2)
    ax1.axvline(
        threshold_summary["f1_optimal_threshold"],
        color="purple",
        linestyle="--",
        label=f"F1 Optimal ({threshold_summary['f1_optimal_threshold']:.2f})",
    )
    ax1.axvline(
        threshold_summary["selected_threshold"],
        color="crimson",
        linestyle="-.",
        label=f"Selected Cost-Budget ({threshold_summary['selected_threshold']:.2f})",
    )
    ax1.set_title("Precision / Recall / F1 Trade-Off (OOF Validation)")
    ax1.set_xlabel("Classification Threshold")
    ax1.set_ylabel("Score")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.plot(
        sweep_df["threshold"],
        sweep_df["cost_per_customer"],
        color="darkorange",
        lw=2,
        label="Expected Cost / Customer ($)",
    )
    ax2.axvline(
        threshold_summary["cost_optimal_threshold"],
        color="teal",
        linestyle="--",
        label=f"Min Cost ({threshold_summary['cost_optimal_threshold']:.2f})",
    )
    ax2.axvline(
        threshold_summary["selected_threshold"],
        color="crimson",
        linestyle="-.",
        label=f"Selected Budget-Safe ({threshold_summary['selected_threshold']:.2f})",
    )
    ax2.set_title("Cost-Sensitive Threshold Optimization (OOF Validation)")
    ax2.set_xlabel("Classification Threshold")
    ax2.set_ylabel("Expected Error Cost per Customer ($)")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
