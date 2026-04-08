"""
visualization.py - Shared plotting theme and reusable chart functions.

Call `set_plot_style()` at the top of every notebook to ensure consistent
aesthetics across the entire project.
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from . import config


# ============================================================
# Global style
# ============================================================

def set_plot_style() -> None:
    """Set the global matplotlib / seaborn style for all notebooks.

    Call this once at the top of every notebook.
    """
    plt.style.use(config.PLOT_STYLE)
    sns.set_palette(list(config.COLOR_PALETTE.values())[:6])
    plt.rcParams.update({
        "figure.figsize": config.FIGURE_SIZE,
        "figure.dpi": config.FIGURE_DPI,
        "savefig.dpi": config.FIGURE_DPI,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    print("[visualization] Plot style configured ✓")


# ============================================================
# Distribution plots
# ============================================================

def plot_distribution(
    data: pd.DataFrame,
    column: str,
    hue: str | None = None,
    title: str | None = None,
    bins: int = 40,
    save_path: str | None = None,
) -> plt.Figure:
    """Histogram + KDE for a single feature, optionally colored by target."""
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE_SMALL)

    if hue is not None:
        for val in sorted(data[hue].unique()):
            subset = data[data[hue] == val][column].dropna()
            color = config.CLASS_COLORS.get(val, None)
            label = config.CLASS_LABELS.get(val, str(val))
            ax.hist(subset, bins=bins, alpha=0.5, color=color, label=label, density=True)
            subset.plot.kde(ax=ax, color=color, lw=2)
    else:
        ax.hist(data[column].dropna(), bins=bins, alpha=0.6,
                color=config.COLOR_PALETTE["primary"], density=True)
        data[column].dropna().plot.kde(ax=ax, color=config.COLOR_PALETTE["secondary"], lw=2)

    title = title or f"Distribution of {column}"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(column, fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    if hue is not None:
        ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Correlation heatmap
# ============================================================

def plot_correlation_heatmap(
    df: pd.DataFrame,
    title: str | None = None,
    figsize: tuple = (16, 14),
    top_n: int | None = None,
    target_col: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Triangular correlation heatmap.

    If top_n and target_col are provided, shows only the top_n features
    most correlated with the target.
    """
    if top_n is not None and target_col is not None and target_col in df.columns:
        corr_with_target = df.corr()[target_col].abs().sort_values(ascending=False)
        top_features = corr_with_target.head(top_n + 1).index.tolist()
        df = df[top_features]

    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=figsize)
    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    sns.heatmap(
        corr, mask=mask, cmap=cmap, center=0,
        vmin=-1, vmax=1,
        square=True, linewidths=0.5,
        annot=corr.shape[0] <= 25,
        fmt=".2f" if corr.shape[0] <= 25 else "",
        annot_kws={"size": 7},
        ax=ax,
    )

    title = title or "Feature Correlation Heatmap"
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Missing values heatmap
# ============================================================

def plot_missing_values_heatmap(
    df: pd.DataFrame,
    save_path: str | None = None,
) -> plt.Figure:
    """Heatmap showing the pattern of missing values."""
    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    missing = df.isnull()

    if missing.sum().sum() == 0:
        ax.text(0.5, 0.5, "No missing values! ✓",
                ha="center", va="center", fontsize=20,
                color=config.COLOR_PALETTE["success"],
                transform=ax.transAxes)
        ax.set_title("Missing Values Analysis", fontsize=14, fontweight="bold")
    else:
        sns.heatmap(
            missing.astype(int),
            cbar=False, cmap=["#e0e0e0", config.COLOR_PALETTE["danger"]],
            ax=ax, yticklabels=False,
        )
        ax.set_title("Missing Values Heatmap", fontsize=14, fontweight="bold")
        ax.set_xlabel("Features", fontsize=12)
        ax.set_ylabel("Samples", fontsize=12)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Class distribution
# ============================================================

def plot_class_distribution(
    y: pd.Series | np.ndarray,
    labels: dict | None = None,
    title: str | None = None,
    save_path: str | None = None,
) -> plt.Figure:
    """Donut chart showing class balance."""
    labels = labels or config.CLASS_LABELS
    counts = pd.Series(y).value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 7))
    colors = [config.CLASS_COLORS.get(k, "#999") for k in counts.index]
    display_labels = [f"{labels.get(k, k)}\n({v:,} | {v/len(y)*100:.1f}%)"
                      for k, v in counts.items()]

    wedges, texts, autotexts = ax.pie(
        counts, labels=display_labels, colors=colors,
        autopct="%1.1f%%", startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.4, edgecolor="white", linewidth=2),
        textprops={"fontsize": 12},
    )
    for autotext in autotexts:
        autotext.set_fontsize(11)
        autotext.set_fontweight("bold")

    title = title or "Target Class Distribution"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Feature importance
# ============================================================

def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    title: str | None = None,
    top_n: int = 20,
    save_path: str | None = None,
) -> plt.Figure:
    """Horizontal bar chart of top N feature importances."""
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.nlargest(top_n, "importance")

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    colors = sns.color_palette("viridis", n_colors=len(df))

    ax.barh(
        df["feature"], df["importance"],
        color=colors, edgecolor="white", linewidth=0.5,
    )
    ax.set_xlabel("Importance", fontsize=12)
    title = title or f"Top {top_n} Feature Importances"
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Boxplot grid
# ============================================================

def plot_boxplot_grid(
    df: pd.DataFrame,
    columns: list[str],
    hue: str | None = None,
    ncols: int = 3,
    save_path: str | None = None,
) -> plt.Figure:
    """Grid of boxplots for multiple features."""
    n = len(columns)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten() if n > 1 else [axes]

    # Build palette that handles both int and string keys
    if hue is not None:
        palette = {}
        for k, v in config.CLASS_COLORS.items():
            palette[k] = v
            palette[str(k)] = v
    else:
        palette = None

    for i, col in enumerate(columns):
        if hue and hue in df.columns:
            sns.boxplot(data=df, x=hue, y=col, ax=axes[i], palette=palette, width=0.5)
            axes[i].set_xticklabels([config.CLASS_LABELS.get(int(float(t.get_text())), t.get_text())
                                      for t in axes[i].get_xticklabels() if t.get_text()])
        else:
            sns.boxplot(data=df, y=col, ax=axes[i],
                        color=config.COLOR_PALETTE["primary"], width=0.4)
        axes[i].set_title(col, fontsize=10, fontweight="bold")
        axes[i].set_xlabel("")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
    return fig


# ============================================================
# Styled table
# ============================================================

def create_styled_table(df: pd.DataFrame, precision: int = 4):
    """Return a styled pandas DataFrame for notebook display.

    Applies gradient coloring to numeric columns for easy scanning.
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    styler = (
        df.style
        .format(precision=precision, subset=numeric_cols)
        .background_gradient(cmap="YlOrRd", subset=numeric_cols)
        .set_properties(**{
            "text-align": "center",
            "border": "1px solid #ddd",
            "padding": "6px",
        })
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", config.COLOR_PALETTE["primary"]),
                ("color", "white"),
                ("font-weight", "bold"),
                ("text-align", "center"),
                ("padding", "8px"),
            ]},
        ])
    )
    return styler


# ============================================================
# Save helper
# ============================================================

def save_fig(fig: plt.Figure, name: str, subfolder: str = "", dpi: int | None = None) -> str:
    """Save figure to FIGURES_DIR with consistent naming.

    Args:
        fig: matplotlib Figure.
        name: Filename (without extension).
        subfolder: Optional subfolder within FIGURES_DIR (e.g., 'eda').
        dpi: Resolution.  Defaults to config.FIGURE_DPI.

    Returns:
        Full path to the saved file.
    """
    dpi = dpi or config.FIGURE_DPI
    save_dir = os.path.join(config.FIGURES_DIR, subfolder) if subfolder else config.FIGURES_DIR
    os.makedirs(save_dir, exist_ok=True)

    filepath = os.path.join(save_dir, f"{name}.png")
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"[visualization] Saved → {filepath}")
    return filepath
