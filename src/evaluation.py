"""
evaluation.py - Model evaluation, comparison, and clinical metrics.

Provides functions for computing classification metrics, plotting ROC/PR
curves, confusion matrices, calibration curves, and multi-model comparison
tables and bar charts.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, brier_score_loss
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.utils import resample

from . import config


# ============================================================
# Core metrics
# ============================================================

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict:
    """Compute a comprehensive set of classification metrics.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for the positive class (optional).

    Returns:
        dict with: accuracy, precision, recall, f1, specificity, npv, ppv,
        mcc, auc_roc, auc_pr.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),       # = sensitivity
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "ppv": tp / (tp + fp) if (tp + fp) > 0 else 0.0,              # positive predictive value
        "npv": tn / (tn + fn) if (tn + fn) > 0 else 0.0,              # negative predictive value
        "mcc": matthews_corrcoef(y_true, y_pred),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }

    if y_prob is not None:
        metrics["auc_roc"] = roc_auc_score(y_true, y_prob)
        metrics["auc_pr"] = average_precision_score(y_true, y_prob)
        metrics["brier_score"] = brier_score_loss(y_true, y_prob)

        # Expected Calibration Error (ECE)
        n_bins = 10
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        binids = np.digitize(y_prob, bins) - 1
        ece = 0.0
        for i in range(n_bins):
            mask = binids == i
            if np.sum(mask) > 0:
                prob_mean = np.mean(y_prob[mask])
                acc_mean = np.mean(y_true[mask])
                ece += (np.abs(prob_mean - acc_mean) * np.sum(mask)) / len(y_prob)
        metrics["ece"] = ece

    return metrics

def compute_bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_iterations: int = 1000,
    threshold: float = 0.5,
    random_state: int = 42
) -> dict:
    """Compute 95% Confidence Intervals using bootstrapping.
    
    Required for clinical ML publications to prove statistical significance.
    """
    metrics_dist = {
        "auc_roc": [], "f1": [], "sensitivity": [], "specificity": []
    }
    
    for i in range(n_iterations):
        indices = resample(np.arange(len(y_true)), random_state=random_state + i)
        y_true_b = y_true.iloc[indices] if isinstance(y_true, pd.Series) else y_true[indices]
        y_prob_b = y_prob[indices]
        y_pred_b = (y_prob_b >= threshold).astype(int)
        
        if len(np.unique(y_true_b)) < 2:
            continue
        
        metrics_dist["auc_roc"].append(roc_auc_score(y_true_b, y_prob_b))
        metrics_dist["f1"].append(f1_score(y_true_b, y_pred_b, zero_division=0))
        
        tn, fp, fn, tp = confusion_matrix(y_true_b, y_pred_b).ravel()
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        metrics_dist["sensitivity"].append(sens)
        metrics_dist["specificity"].append(spec)
        
    results = {}
    for k, v in metrics_dist.items():
        if len(v) > 0:
            results[k] = {
                "mean": np.mean(v),
                "lower_ci": np.percentile(v, 2.5),
                "upper_ci": np.percentile(v, 97.5)
            }
    return results


# ============================================================
# Cross-validation
# ============================================================

def compute_cross_validation_scores(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cv: int | None = None,
    scoring: list[str] | None = None,
) -> dict:
    """Run stratified k-fold cross-validation and return mean ± std for each metric.

    Returns:
        dict of {'metric_name': {'mean': float, 'std': float, 'scores': list}}
    """
    cv = cv or config.CV_FOLDS
    scoring = scoring or ["accuracy", "precision", "recall", "f1", "roc_auc"]

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=config.RANDOM_SEED)
    cv_results = cross_validate(
        model, X, y,
        cv=skf,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    results = {}
    for metric in scoring:
        key = f"test_{metric}"
        scores = cv_results[key]
        results[metric] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "scores": scores.tolist(),
        }
        print(f"  {metric}: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    return results


# ============================================================
# ROC Curve
# ============================================================

def plot_roc_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str | None = None,
    figsize: tuple = None,
) -> plt.Figure:
    """Plot ROC curves for multiple models on the same axes.

    Args:
        models_dict: {"Model Name": fitted_model, ...}
    """
    figsize = figsize or config.FIGURE_SIZE_SMALL
    fig, ax = plt.subplots(figsize=figsize)

    for i, (name, model) in enumerate(models_dict.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{name} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.5, label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[evaluation] Saved ROC curve to {save_path}")
    return fig


# ============================================================
# Precision-Recall Curve
# ============================================================

def plot_precision_recall_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str | None = None,
    figsize: tuple = None,
) -> plt.Figure:
    """Plot Precision-Recall curves for multiple models."""
    figsize = figsize or config.FIGURE_SIZE_SMALL
    fig, ax = plt.subplots(figsize=figsize)

    baseline = np.mean(y_test)

    for i, (name, model) in enumerate(models_dict.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(recall, precision, lw=2.5, color=color, label=f"{name} (AP = {ap:.3f})")

    ax.axhline(y=baseline, color="k", linestyle="--", lw=1.5, alpha=0.5,
               label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Confusion Matrix
# ============================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    ax: plt.Axes | None = None,
    save_path: str | None = None,
) -> plt.Figure | None:
    """Plot a styled confusion matrix for a single model."""
    cm = confusion_matrix(y_true, y_pred)

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
    else:
        fig = None

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=list(config.CLASS_LABELS.values()),
        yticklabels=list(config.CLASS_LABELS.values()),
        ax=ax, cbar=False,
        annot_kws={"size": 16, "fontweight": "bold"},
    )
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(f"{model_name}", fontsize=12, fontweight="bold")

    if save_path and fig is not None:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_confusion_matrices_grid(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot confusion matrices for all models in a grid layout."""
    n = len(models_dict)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))

    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (name, model) in enumerate(models_dict.items()):
        y_pred = model.predict(X_test)
        plot_confusion_matrix(y_test, y_pred, model_name=name, ax=axes[i])

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Confusion Matrices — All Models", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Calibration Curve
# ============================================================

def plot_calibration_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_bins: int = 10,
    save_path: str | None = None,
) -> plt.Figure:
    """Plot calibration (reliability) curves for multiple models."""
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE_SMALL)

    for i, (name, model) in enumerate(models_dict.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        fraction_pos, mean_pred = calibration_curve(y_test, y_prob, n_bins=n_bins)
        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(mean_pred, fraction_pos, "s-", color=color, lw=2, label=name)

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.5, label="Perfectly calibrated")
    ax.set_xlabel("Mean Predicted Probability", fontsize=12)
    ax.set_ylabel("Fraction of Positives", fontsize=12)
    ax.set_title("Calibration Curves", fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Decision Curve Analysis
# ============================================================

def plot_dca_curve(
    models_dict: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str | None = None,
    figsize: tuple = None,
) -> plt.Figure:
    """Plot Decision Curve Analysis (Net Benefit).
    
    Essential for proving clinical utility in top-tier medical journals.
    It shows the net benefit of model-guided intervention vs. treating all/none.
    """
    figsize = figsize or config.FIGURE_SIZE_SMALL
    fig, ax = plt.subplots(figsize=figsize)
    
    thresholds = np.linspace(0.01, 0.99, 99)
    n_samples = len(y_test)
    prevalence = np.mean(y_test)
    
    # Treat All
    net_benefit_all = prevalence - (1 - prevalence) * thresholds / (1 - thresholds)
    ax.plot(thresholds, net_benefit_all, color='gray', lw=2, linestyle='--', label='Treat All')
    
    # Treat None
    ax.plot(thresholds, np.zeros_like(thresholds), color='black', lw=2, label='Treat None')

    for i, (name, model) in enumerate(models_dict.items()):
        y_prob = model.predict_proba(X_test)[:, 1]
        net_benefits = []
        for thresh in thresholds:
            y_pred = (y_prob >= thresh).astype(int)
            # labels=[0, 1] ensures 2x2 matrix even if pred has 1 class
            tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
            nb = (tp / n_samples) - (fp / n_samples) * (thresh / (1 - thresh))
            net_benefits.append(nb)
            
        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(thresholds, net_benefits, lw=2.5, color=color, label=name)

    ax.set_xlabel("Threshold Probability (%)", fontsize=12)
    ax.set_ylabel("Net Benefit", fontsize=12)
    ax.set_title("Decision Curve Analysis (Clinical Utility)", fontsize=14, fontweight="bold")
    ax.set_ylim([-0.05, 0.4])
    ax.set_xlim([0, 1.0])
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Model comparison
# ============================================================

def compare_models(results_dict: dict) -> pd.DataFrame:
    """Create a comparison DataFrame from multiple model results.

    Args:
        results_dict: {"Model Name": metrics_dict, ...}

    Returns:
        DataFrame with models as rows, metrics as columns, sorted by AUC-ROC.
    """
    rows = []
    for name, metrics in results_dict.items():
        row = {"Model": name}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Model")

    # Keep only the main metrics including the new clinical ones
    display_cols = [
        "accuracy", "precision", "recall", "f1",
        "specificity", "sensitivity", "mcc", "auc_roc", "auc_pr",
        "brier_score", "ece"
    ]
    display_cols = [c for c in display_cols if c in df.columns]

    df = df[display_cols].sort_values("auc_roc", ascending=False)
    return df


def plot_model_comparison_bar(
    comparison_df: pd.DataFrame,
    metrics: list[str] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing key metrics across all models."""
    metrics = metrics or ["accuracy", "precision", "recall", "f1", "auc_roc"]
    metrics = [m for m in metrics if m in comparison_df.columns]

    plot_df = comparison_df[metrics].copy()
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)

    x = np.arange(len(plot_df.index))
    width = 0.8 / len(metrics)

    for i, metric in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, plot_df[metric], width,
            label=metric.replace("_", " ").title(),
            color=config.MODEL_COLORS[i % len(config.MODEL_COLORS)],
            edgecolor="white", linewidth=0.5,
        )
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2., height + 0.005,
                f"{height:.3f}", ha="center", va="bottom", fontsize=7,
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Classification report
# ============================================================

def generate_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
) -> str:
    """Generate a formatted classification report string."""
    header = f"\n{'='*60}\n Classification Report: {model_name}\n{'='*60}\n"
    report = classification_report(
        y_true, y_pred,
        target_names=list(config.CLASS_LABELS.values()),
    )
    return header + report
