"""
preprocessing.py - Data transformation pipeline.

Includes missing-value analysis, imputation, scaling, class balancing
(SMOTE variants), correlation-based pruning, and feature engineering.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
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
# Feature engineering
# ============================================================

_LAB_NORMAL_RANGES = {
    "lab_potassium_mean": (3.5, 5.0),
    "lab_sodium_mean": (135, 145),
    "lab_glucose_mean": (70, 180),
    "lab_creatinine_mean": (0.6, 1.2),
    "lab_bun_mean": (7, 20),
    "lab_hgb_mean": (7.0, 17.0),
    "lab_wbc_x_1000_mean": (4.5, 11.0),
    "lab_platelets_x_1000_mean": (150, 400),
    "lab_lactate_mean": (0.5, 2.0),
    "lab_ph_mean": (7.35, 7.45),
    "lab_bicarbonate_mean": (22, 28),
}


def engineer_features(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create clinically meaningful derived features.

    Returns:
        (X_engineered, new_feature_names)
    """
    X_eng = X.copy()
    new_cols: list[str] = []

    def _safe_div(num: pd.Series, denom: pd.Series) -> pd.Series:
        result = num / denom.replace(0, np.nan)
        return result.fillna(result.median())

    # Shock index = HR / SBP  (normal 0.5-0.7, >1.0 = shock)
    if {"heartrate_mean", "systemicsystolic_mean"} <= set(X_eng.columns):
        X_eng["shock_index"] = _safe_div(X_eng["heartrate_mean"], X_eng["systemicsystolic_mean"])
        new_cols.append("shock_index")

    # Modified shock index = HR / MAP
    if {"heartrate_mean", "systemicmean_mean"} <= set(X_eng.columns):
        X_eng["modified_shock_index"] = _safe_div(X_eng["heartrate_mean"], X_eng["systemicmean_mean"])
        new_cols.append("modified_shock_index")

    # Pulse pressure = SBP - DBP
    if {"systemicsystolic_mean", "systemicdiastolic_mean"} <= set(X_eng.columns):
        X_eng["pulse_pressure"] = X_eng["systemicsystolic_mean"] - X_eng["systemicdiastolic_mean"]
        new_cols.append("pulse_pressure")

    # Vital instability score: sum of normalized vital-sign std columns
    std_cols = [c for c in X_eng.columns if c.endswith("_std") and not c.startswith("lab_")]
    if std_cols:
        std_data = X_eng[std_cols]
        std_norm = (std_data - std_data.min()) / (std_data.max() - std_data.min() + 1e-8)
        X_eng["vital_instability_score"] = std_norm.sum(axis=1)
        new_cols.append("vital_instability_score")

    # Trend instability score: sum of absolute vital trends
    trend_cols = [c for c in X_eng.columns if c.endswith("_trend") and not c.startswith("lab_")]
    if trend_cols:
        X_eng["trend_instability_score"] = X_eng[trend_cols].abs().sum(axis=1)
        new_cols.append("trend_instability_score")

    # Lab abnormality count
    abnormal_count = pd.Series(0, index=X_eng.index)
    for lab, (low, high) in _LAB_NORMAL_RANGES.items():
        if lab in X_eng.columns:
            abnormal_count += ((X_eng[lab] < low) | (X_eng[lab] > high)).astype(int)
    X_eng["lab_abnormality_count"] = abnormal_count
    new_cols.append("lab_abnormality_count")

    # BUN / Creatinine ratio
    if {"lab_bun_mean", "lab_creatinine_mean"} <= set(X_eng.columns):
        X_eng["bun_creatinine_ratio"] = _safe_div(X_eng["lab_bun_mean"], X_eng["lab_creatinine_mean"])
        new_cols.append("bun_creatinine_ratio")

    # PaO2/FiO2 ratio (P/F ratio) — respiratory function
    if {"lab_pao2_mean", "lab_fio2_mean"} <= set(X_eng.columns):
        X_eng["pf_ratio"] = _safe_div(X_eng["lab_pao2_mean"], X_eng["lab_fio2_mean"] / 100)
        X_eng["pf_ratio"] = X_eng["pf_ratio"].clip(0, 700)
        new_cols.append("pf_ratio")

    # Heart rate coefficient of variation
    if {"heartrate_std", "heartrate_mean"} <= set(X_eng.columns):
        X_eng["hr_coefficient_of_variation"] = _safe_div(X_eng["heartrate_std"], X_eng["heartrate_mean"])
        new_cols.append("hr_coefficient_of_variation")

    # MAP coefficient of variation
    if {"systemicmean_std", "systemicmean_mean"} <= set(X_eng.columns):
        X_eng["map_coefficient_of_variation"] = _safe_div(X_eng["systemicmean_std"], X_eng["systemicmean_mean"])
        new_cols.append("map_coefficient_of_variation")

    # Clean up inf/NaN
    X_eng = X_eng.replace([np.inf, -np.inf], np.nan)
    X_eng = X_eng.fillna(X_eng.median())

    print(f"[preprocessing] Engineered {len(new_cols)} features: {new_cols}")
    return X_eng, new_cols


