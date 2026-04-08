"""
explainability.py - SHAP-based model interpretability.

Wraps the `shap` library to provide consistent, high-quality explainability
plots and per-patient explanation utilities for tree-based and other models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from . import config


# ============================================================
# SHAP value computation
# ============================================================

def compute_shap_values(
    model,
    X: pd.DataFrame | np.ndarray,
    model_type: str = "tree",
    max_samples: int = 500,
) -> shap.Explanation:
    """Compute SHAP values for a model.

    Args:
        model: A fitted model (XGBoost, LightGBM, RF, or any sklearn model).
        X: Feature matrix.
        model_type: 'tree' for tree-based models (fast), 'kernel' for others.
        max_samples: Max background samples for KernelExplainer.

    Returns:
        shap.Explanation object.
    """
    if model_type == "tree":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
    elif model_type == "kernel":
        # Subsample background for speed
        if len(X) > max_samples:
            bg = shap.sample(X, max_samples)
        else:
            bg = X
        explainer = shap.KernelExplainer(model.predict_proba, bg)
        raw = explainer.shap_values(X)
        # For binary classification, take the positive class
        if isinstance(raw, list):
            raw = raw[1]
        shap_values = shap.Explanation(
            values=raw,
            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
            data=X.values if hasattr(X, "values") else X,
            feature_names=X.columns.tolist() if hasattr(X, "columns") else None,
        )
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose 'tree' or 'kernel'.")

    print(f"[explainability] Computed SHAP values ({model_type} explainer)")
    return shap_values


# ============================================================
# Summary plots
# ============================================================

def plot_shap_summary(
    shap_values: shap.Explanation,
    X: pd.DataFrame | None = None,
    title: str | None = None,
    max_display: int = 20,
    save_path: str | None = None,
) -> plt.Figure:
    """SHAP beeswarm summary plot."""
    fig, ax = plt.subplots(figsize=(10, max(6, max_display * 0.4)))
    plt.sca(ax)

    shap.summary_plot(
        shap_values, X,
        max_display=max_display,
        show=False,
        plot_size=None,
    )

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"[explainability] Saved SHAP summary → {save_path}")
    return fig


def plot_shap_bar(
    shap_values: shap.Explanation,
    X: pd.DataFrame | None = None,
    top_n: int = 20,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """SHAP bar plot of mean absolute SHAP values."""
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    plt.sca(ax)

    shap.plots.bar(
        shap_values,
        max_display=top_n,
        show=False,
    )

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Individual patient explanations
# ============================================================

def plot_shap_waterfall(
    shap_values: shap.Explanation,
    idx: int = 0,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Waterfall plot for a single patient's prediction."""
    fig, ax = plt.subplots(figsize=(10, 8))
    plt.sca(ax)

    shap.plots.waterfall(shap_values[idx], show=False)

    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Dependence plots
# ============================================================

def plot_shap_dependence(
    shap_values: shap.Explanation,
    X: pd.DataFrame,
    feature: str,
    interaction: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """SHAP dependence plot for a specific feature."""
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE_SMALL)
    plt.sca(ax)

    shap.dependence_plot(
        feature, shap_values.values, X,
        interaction_index=interaction,
        show=False, ax=ax,
    )

    ax.set_title(f"SHAP Dependence: {feature}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Patient-level explanation
# ============================================================

def explain_patient(
    shap_values: shap.Explanation,
    patient_idx: int,
    feature_names: list[str] | None = None,
    top_n: int = 10,
) -> dict:
    """Generate a full explanation for a single patient.

    Returns:
        dict with:
            'patient_idx': int,
            'base_value': float,
            'prediction': float,
            'top_positive': list of (feature, shap_value) pushing toward positive,
            'top_negative': list of (feature, shap_value) pushing toward negative,
    """
    sv = shap_values[patient_idx]
    values = sv.values
    if feature_names is None:
        feature_names = sv.feature_names if hasattr(sv, "feature_names") else [f"f{i}" for i in range(len(values))]

    # Sort by absolute SHAP value
    sorted_idx = np.argsort(np.abs(values))[::-1]

    top_positive = [
        (feature_names[i], float(values[i]))
        for i in sorted_idx if values[i] > 0
    ][:top_n]

    top_negative = [
        (feature_names[i], float(values[i]))
        for i in sorted_idx if values[i] < 0
    ][:top_n]

    result = {
        "patient_idx": patient_idx,
        "base_value": float(sv.base_values) if hasattr(sv.base_values, "__float__") else float(sv.base_values[0]),
        "prediction": float(sv.base_values + np.sum(values)) if hasattr(sv.base_values, "__float__") else float(sv.base_values[0] + np.sum(values)),
        "top_positive_contributors": top_positive,
        "top_negative_contributors": top_negative,
    }

    print(f"\n[explainability] Patient #{patient_idx} Explanation:")
    print(f"  Base value: {result['base_value']:.4f}")
    print(f"  Prediction: {result['prediction']:.4f}")
    print(f"  Top risk factors (pushing toward deterioration):")
    for feat, val in top_positive[:5]:
        print(f"    {feat}: +{val:.4f}")
    print(f"  Top protective factors (pushing toward stable):")
    for feat, val in top_negative[:5]:
        print(f"    {feat}: {val:.4f}")

    return result


# ============================================================
# Multi-model comparison
# ============================================================

def compare_shap_across_models(
    models_dict: dict,
    X: pd.DataFrame,
    top_n: int = 15,
    save_path: str | None = None,
) -> plt.Figure:
    """Compare global feature importance across models using SHAP.

    Args:
        models_dict: {"Model Name": (fitted_model, model_type), ...}
        X: Feature matrix.
        top_n: Number of top features to show.
    """
    n_models = len(models_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, max(6, top_n * 0.35)))
    if n_models == 1:
        axes = [axes]

    for ax, (name, (model, model_type)) in zip(axes, models_dict.items()):
        sv = compute_shap_values(model, X, model_type=model_type)
        mean_abs = np.abs(sv.values).mean(axis=0)

        # Get feature names
        if hasattr(X, "columns"):
            feat_names = X.columns.tolist()
        else:
            feat_names = [f"f{i}" for i in range(len(mean_abs))]

        # Sort and take top_n
        top_idx = np.argsort(mean_abs)[::-1][:top_n]

        plt.sca(ax)
        ax.barh(
            [feat_names[i] for i in top_idx][::-1],
            mean_abs[top_idx][::-1],
            color=config.COLOR_PALETTE["primary"],
            edgecolor="white",
        )
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean |SHAP|", fontsize=10)

    fig.suptitle("Feature Importance Comparison (SHAP)", fontsize=16, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig
