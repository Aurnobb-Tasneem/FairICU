"""
preprocessing.py - Data transformation pipeline.

Includes missing-value analysis, imputation, scaling, class balancing
(SMOTE variants), feature selection, and correlation-based pruning.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, f_classif
)
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

from . import config


# ============================================================
# Missing-value analysis
# ============================================================

def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of missing values per column.

    Returns:
        DataFrame with columns: ['column', 'missing_count', 'missing_pct']
        sorted by missing_pct descending (only rows with missing > 0).
    """
    total = len(df)
    missing = df.isnull().sum()
    pct = (missing / total) * 100

    summary = pd.DataFrame({
        "column": missing.index,
        "missing_count": missing.values,
        "missing_pct": pct.values,
    })
    summary = summary[summary["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    ).reset_index(drop=True)

    if summary.empty:
        print("[preprocessing] No missing values found.")
    else:
        print(f"[preprocessing] {len(summary)} columns have missing values.")
    return summary


# ============================================================
# Imputation
# ============================================================

def impute_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    knn_neighbors: int = 5,
) -> tuple[pd.DataFrame, object]:
    """Impute missing values in a DataFrame.

    Args:
        df: Input DataFrame (numeric columns only).
        strategy: One of 'mean', 'median', 'knn'.
        knn_neighbors: Number of neighbors for KNN imputation.

    Returns:
        (imputed_df, imputer) — the fitted imputer is returned for
        applying the same transform to the test set.
    """
    if df.isnull().sum().sum() == 0:
        print("[preprocessing] No missing values — skipping imputation.")
        return df, None

    if strategy == "knn":
        imputer = KNNImputer(n_neighbors=knn_neighbors)
    else:
        imputer = SimpleImputer(strategy=strategy)

    imputed = pd.DataFrame(
        imputer.fit_transform(df),
        columns=df.columns,
        index=df.index,
    )
    remaining = imputed.isnull().sum().sum()
    print(f"[preprocessing] Imputed with '{strategy}'. Remaining NaN: {remaining}")
    return imputed, imputer


# ============================================================
# Scaling
# ============================================================

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """Scale features — fit on train, transform both.

    Args:
        X_train, X_test: Feature DataFrames.
        method: One of 'standard', 'minmax', 'robust'.

    Returns:
        (X_train_scaled, X_test_scaled, scaler)
    """
    scaler_map = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
    }
    if method not in scaler_map:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(scaler_map)}")

    scaler = scaler_map[method]()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    print(f"[preprocessing] Scaled features with '{method}'.")
    return X_train_scaled, X_test_scaled, scaler


# ============================================================
# Class balancing
# ============================================================

def balance_classes(
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    method: str = "smote_tomek",
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Resample training data to balance class distribution.

    Args:
        X_train: Training features.
        y_train: Training labels.
        method: One of 'smote', 'smote_tomek', 'adasyn'.
        random_state: Random seed.  Defaults to config.RANDOM_SEED.

    Returns:
        (X_resampled, y_resampled)
    """
    random_state = random_state or config.RANDOM_SEED
    col_names = X_train.columns if hasattr(X_train, "columns") else None

    sampler_map = {
        "smote": SMOTE(random_state=random_state),
        "smote_tomek": SMOTETomek(random_state=random_state),
        "adasyn": ADASYN(random_state=random_state),
    }
    if method not in sampler_map:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(sampler_map)}")

    sampler = sampler_map[method]
    X_res, y_res = sampler.fit_resample(X_train, y_train)

    if col_names is not None:
        X_res = pd.DataFrame(X_res, columns=col_names)
    y_res = pd.Series(y_res, name=config.TARGET_COL)

    print(f"[preprocessing] Balanced with '{method}'.")
    print(f"  Before: {dict(pd.Series(y_train).value_counts())}")
    print(f"  After : {dict(y_res.value_counts())}")
    return X_res, y_res


# ============================================================
# Feature selection
# ============================================================

def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "mutual_info",
    k: int = 50,
) -> tuple[pd.DataFrame, list[str], object]:
    """Select top-k features using a scoring function.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        method: 'mutual_info' or 'f_classif'.
        k: Number of features to select.

    Returns:
        (X_selected, selected_feature_names, selector)
    """
    score_funcs = {
        "mutual_info": mutual_info_classif,
        "f_classif": f_classif,
    }
    if method not in score_funcs:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(score_funcs)}")

    k = min(k, X.shape[1])
    selector = SelectKBest(score_func=score_funcs[method], k=k)
    X_selected = selector.fit_transform(X, y)

    mask = selector.get_support()
    selected_names = list(X.columns[mask])

    X_selected = pd.DataFrame(X_selected, columns=selected_names, index=X.index)
    print(f"[preprocessing] Selected {k} features via '{method}'.")
    return X_selected, selected_names, selector


def get_feature_scores(
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "mutual_info",
) -> pd.DataFrame:
    """Score all features and return a ranked DataFrame.

    Returns:
        DataFrame with columns ['feature', 'score'] sorted descending.
    """
    score_funcs = {
        "mutual_info": mutual_info_classif,
        "f_classif": f_classif,
    }
    func = score_funcs[method]

    if method == "mutual_info":
        scores = func(X, y, random_state=config.RANDOM_SEED)
    else:
        scores, _ = func(X, y)

    result = pd.DataFrame({
        "feature": X.columns,
        "score": scores,
    }).sort_values("score", ascending=False).reset_index(drop=True)

    return result


# ============================================================
# Correlation-based pruning
# ============================================================

def remove_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove one of each pair of features with |correlation| > threshold.

    Args:
        df: Feature DataFrame.
        threshold: Absolute Pearson correlation cutoff.

    Returns:
        (df_reduced, list_of_dropped_columns)
    """
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]

    df_reduced = df.drop(columns=to_drop)
    print(f"[preprocessing] Removed {len(to_drop)} correlated features (threshold={threshold}).")
    if to_drop:
        print(f"  Dropped: {to_drop[:10]}{'...' if len(to_drop) > 10 else ''}")
    return df_reduced, to_drop


# ============================================================
# Full pipeline helper
# ============================================================

def create_preprocessing_pipeline(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    impute: str = "median",
    scale: str = "standard",
    balance: str = "smote_tomek",
    remove_corr: bool = True,
    corr_threshold: float = 0.95,
    select_k: int | None = None,
) -> dict:
    """Run the full preprocessing pipeline and return all artifacts.

    Returns:
        dict with keys:
            'X_train', 'X_test', 'y_train' - transformed data
            'imputer', 'scaler', 'selector' - fitted transformers
            'dropped_corr_cols' - columns removed by correlation pruning
            'feature_names' - final feature list
    """
    result = {}

    # 1. Imputation
    X_train, imputer = impute_missing_values(X_train, strategy=impute)
    if imputer is not None:
        X_test = pd.DataFrame(
            imputer.transform(X_test),
            columns=X_test.columns,
            index=X_test.index,
        )
    result["imputer"] = imputer

    # 2. Remove correlated features
    if remove_corr:
        X_train, dropped = remove_correlated_features(X_train, threshold=corr_threshold)
        X_test = X_test.drop(columns=dropped)
        result["dropped_corr_cols"] = dropped
    else:
        result["dropped_corr_cols"] = []

    # 3. Feature selection
    if select_k is not None:
        X_train, feature_names, selector = select_features(X_train, y_train, k=select_k)
        X_test = pd.DataFrame(
            selector.transform(X_test),
            columns=feature_names,
            index=X_test.index,
        )
        result["selector"] = selector
    else:
        feature_names = list(X_train.columns)
        result["selector"] = None

    # 4. Scaling
    X_train, X_test, scaler = scale_features(X_train, X_test, method=scale)
    result["scaler"] = scaler

    # 5. Balancing (training set only)
    X_train, y_train = balance_classes(X_train, y_train, method=balance)

    result["X_train"] = X_train
    result["X_test"] = X_test
    result["y_train"] = y_train
    result["feature_names"] = feature_names

    print(f"\n[preprocessing] Pipeline complete.")
    print(f"  Final X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    return result
