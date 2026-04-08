"""
fairness.py - Fairness metrics and bias analysis.

Implements demographic parity, equalized odds, equal opportunity,
predictive parity, and visualization helpers for auditing model
fairness across sensitive attributes (gender, age group, ethnicity).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix,
)

from . import config


# ============================================================
# Per-group classification metrics
# ============================================================

def compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    sensitive_feature: np.ndarray,
) -> pd.DataFrame:
    """Compute classification metrics for each group in a sensitive feature.

    Returns:
        DataFrame with one row per group and columns for each metric.
    """
    groups = np.unique(sensitive_feature)
    rows = []

    for group in groups:
        mask = sensitive_feature == group
        n_samples = int(mask.sum())
        if n_samples < 5:
            continue

        yt, yp, ypr = y_true[mask], y_pred[mask], y_prob[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()

        row = {
            "group": group,
            "n_samples": n_samples,
            "prevalence": float(np.mean(yt)),
            "accuracy": accuracy_score(yt, yp),
            "precision": precision_score(yt, yp, zero_division=0),
            "recall": recall_score(yt, yp, zero_division=0),
            "f1": f1_score(yt, yp, zero_division=0),
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
            "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0.0,
            "tpr": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
            "positive_rate": float(np.mean(yp)),
        }

        try:
            row["auc_roc"] = roc_auc_score(yt, ypr)
        except ValueError:
            row["auc_roc"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# Fairness metrics
# ============================================================

def compute_demographic_parity(
    y_pred: np.ndarray,
    sensitive_feature: np.ndarray,
) -> dict:
    """Compute demographic parity: P(ŷ=1) should be similar across groups.

    Returns:
        dict with:
            'positive_rates': {group: rate},
            'max_difference': float,
            'ratio': float (min_rate / max_rate),
            'pass': bool (ratio >= 0.8 is typically the threshold)
    """
    groups = np.unique(sensitive_feature)
    rates = {}
    for g in groups:
        mask = sensitive_feature == g
        if mask.sum() >= 5:
            rates[str(g)] = float(np.mean(y_pred[mask]))

    values = list(rates.values())
    max_diff = max(values) - min(values) if values else 0
    ratio = min(values) / max(values) if max(values) > 0 else 0

    return {
        "positive_rates": rates,
        "max_difference": max_diff,
        "ratio": ratio,
        "pass": ratio >= 0.8,
    }


def compute_equalized_odds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: np.ndarray,
) -> dict:
    """Compute equalized odds: TPR and FPR should be similar across groups.

    Returns:
        dict with 'tpr_by_group', 'fpr_by_group', 'tpr_max_diff',
        'fpr_max_diff', 'pass'.
    """
    groups = np.unique(sensitive_feature)
    tprs, fprs = {}, {}

    for g in groups:
        mask = sensitive_feature == g
        if mask.sum() < 5:
            continue
        yt, yp = y_true[mask], y_pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        tprs[str(g)] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fprs[str(g)] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    tpr_vals = list(tprs.values())
    fpr_vals = list(fprs.values())

    tpr_diff = max(tpr_vals) - min(tpr_vals) if tpr_vals else 0
    fpr_diff = max(fpr_vals) - min(fpr_vals) if fpr_vals else 0

    return {
        "tpr_by_group": tprs,
        "fpr_by_group": fprs,
        "tpr_max_diff": tpr_diff,
        "fpr_max_diff": fpr_diff,
        "pass": tpr_diff < 0.1 and fpr_diff < 0.1,
    }


def compute_equal_opportunity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: np.ndarray,
) -> dict:
    """Compute equal opportunity: TPR should be similar across groups.

    This is a relaxed version of equalized odds that only checks TPR.
    """
    eo = compute_equalized_odds(y_true, y_pred, sensitive_feature)
    return {
        "tpr_by_group": eo["tpr_by_group"],
        "tpr_max_diff": eo["tpr_max_diff"],
        "pass": eo["tpr_max_diff"] < 0.1,
    }


def compute_predictive_parity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_feature: np.ndarray,
) -> dict:
    """Compute predictive parity: PPV should be similar across groups."""
    groups = np.unique(sensitive_feature)
    ppvs = {}

    for g in groups:
        mask = sensitive_feature == g
        if mask.sum() < 5:
            continue
        ppvs[str(g)] = float(precision_score(y_true[mask], y_pred[mask], zero_division=0))

    vals = list(ppvs.values())
    max_diff = max(vals) - min(vals) if vals else 0

    return {
        "ppv_by_group": ppvs,
        "ppv_max_diff": max_diff,
        "pass": max_diff < 0.1,
    }


def compute_all_fairness_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    sensitive_feature: np.ndarray,
) -> dict:
    """Run all fairness checks and return comprehensive results.

    Returns:
        dict with keys: 'group_metrics', 'demographic_parity',
        'equalized_odds', 'equal_opportunity', 'predictive_parity'.
    """
    return {
        "group_metrics": compute_group_metrics(y_true, y_pred, y_prob, sensitive_feature),
        "demographic_parity": compute_demographic_parity(y_pred, sensitive_feature),
        "equalized_odds": compute_equalized_odds(y_true, y_pred, sensitive_feature),
        "equal_opportunity": compute_equal_opportunity(y_true, y_pred, sensitive_feature),
        "predictive_parity": compute_predictive_parity(y_true, y_pred, sensitive_feature),
    }


# ============================================================
# Visualization
# ============================================================

def plot_fairness_metrics_comparison(
    group_metrics_df: pd.DataFrame,
    sensitive_name: str = "Group",
    metrics: list[str] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Grouped bar chart comparing metrics across demographic groups."""
    metrics = metrics or ["accuracy", "precision", "recall", "f1", "auc_roc"]
    metrics = [m for m in metrics if m in group_metrics_df.columns]

    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    x = np.arange(len(group_metrics_df))
    width = 0.8 / len(metrics)

    for i, metric in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, group_metrics_df[metric], width,
            label=metric.replace("_", " ").title(),
            color=config.MODEL_COLORS[i % len(config.MODEL_COLORS)],
            edgecolor="white", linewidth=0.5,
        )
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2., height + 0.005,
                f"{height:.3f}", ha="center", va="bottom", fontsize=7,
            )

    ax.set_xlabel(sensitive_name, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Fairness Analysis by {sensitive_name}", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(group_metrics_df["group"], rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_fairness_radar(
    group_metrics_df: pd.DataFrame,
    metrics: list[str] | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Radar / spider chart showing fairness across multiple dimensions."""
    metrics = metrics or ["accuracy", "precision", "recall", "f1", "specificity"]
    metrics = [m for m in metrics if m in group_metrics_df.columns]

    n_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, (_, row) in enumerate(group_metrics_df.iterrows()):
        values = [row[m] for m in metrics]
        values += values[:1]
        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(angles, values, "o-", lw=2, color=color, label=row["group"])
        ax.fill(angles, values, alpha=0.15, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Fairness Radar Chart", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


def plot_roc_by_group(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sensitive_feature: np.ndarray,
    sensitive_name: str = "Group",
    save_path: str | None = None,
) -> plt.Figure:
    """Plot ROC curves separated by demographic group."""
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE_SMALL)
    groups = np.unique(sensitive_feature)

    for i, g in enumerate(groups):
        mask = sensitive_feature == g
        if mask.sum() < 10:
            continue

        y_prob = model.predict_proba(X_test[mask])[:, 1]
        fpr, tpr, _ = roc_curve(y_test[mask], y_prob)

        try:
            auc = roc_auc_score(y_test[mask], y_prob)
        except ValueError:
            auc = 0.0

        color = config.MODEL_COLORS[i % len(config.MODEL_COLORS)]
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{g} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves by {sensitive_name}", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


def generate_fairness_report(fairness_results: dict) -> str:
    """Generate a text summary of fairness findings."""
    lines = [
        "=" * 60,
        "  FAIRNESS ANALYSIS REPORT",
        "=" * 60,
        "",
    ]

    # Demographic Parity
    dp = fairness_results["demographic_parity"]
    lines.append("1. DEMOGRAPHIC PARITY")
    lines.append(f"   Positive rates by group: {dp['positive_rates']}")
    lines.append(f"   Max difference: {dp['max_difference']:.4f}")
    lines.append(f"   Ratio (min/max): {dp['ratio']:.4f}")
    lines.append(f"   Pass (ratio ≥ 0.8): {'✅ YES' if dp['pass'] else '❌ NO'}")
    lines.append("")

    # Equalized Odds
    eo = fairness_results["equalized_odds"]
    lines.append("2. EQUALIZED ODDS")
    lines.append(f"   TPR by group: {eo['tpr_by_group']}")
    lines.append(f"   FPR by group: {eo['fpr_by_group']}")
    lines.append(f"   TPR max diff: {eo['tpr_max_diff']:.4f}")
    lines.append(f"   FPR max diff: {eo['fpr_max_diff']:.4f}")
    lines.append(f"   Pass (diffs < 0.1): {'✅ YES' if eo['pass'] else '❌ NO'}")
    lines.append("")

    # Equal Opportunity
    eop = fairness_results["equal_opportunity"]
    lines.append("3. EQUAL OPPORTUNITY")
    lines.append(f"   TPR max diff: {eop['tpr_max_diff']:.4f}")
    lines.append(f"   Pass (diff < 0.1): {'✅ YES' if eop['pass'] else '❌ NO'}")
    lines.append("")

    # Predictive Parity
    pp = fairness_results["predictive_parity"]
    lines.append("4. PREDICTIVE PARITY")
    lines.append(f"   PPV by group: {pp['ppv_by_group']}")
    lines.append(f"   Max diff: {pp['ppv_max_diff']:.4f}")
    lines.append(f"   Pass (diff < 0.1): {'✅ YES' if pp['pass'] else '❌ NO'}")
    lines.append("")

    # Overall
    all_pass = all([dp["pass"], eo["pass"], eop["pass"], pp["pass"]])
    lines.append("=" * 60)
    lines.append(f"  OVERALL: {'✅ MODEL IS FAIR' if all_pass else '⚠️ FAIRNESS CONCERNS DETECTED'}")
    lines.append("=" * 60)

    report = "\n".join(lines)
    print(report)
    return report
