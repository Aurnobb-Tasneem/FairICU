"""
data_loader.py - Centralized data loading, splitting, and merging.

All notebooks should use these functions instead of calling pd.read_csv
directly.  This guarantees consistent splits, column ordering, and
reproducibility across the entire project.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


# ============================================================
# Core loaders
# ============================================================

def load_raw_data() -> pd.DataFrame:
    """Load the full eICU deterioration dataset (with all original columns).

    Returns:
        pd.DataFrame with 1 536 rows × 133+ columns.
    """
    df = pd.read_csv(config.RAW_DATA_PATH)
    print(f"[data_loader] Loaded raw data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def load_ml_data() -> pd.DataFrame:
    """Load the ML-ready dataset (numeric features + target only).

    Returns:
        pd.DataFrame with 1 536 rows × 133 columns.
    """
    df = pd.read_csv(config.ML_READY_PATH)
    print(f"[data_loader] Loaded ML data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def load_fairness_data() -> pd.DataFrame:
    """Load the fairness / demographics dataset.

    Returns:
        pd.DataFrame with patientunitstayid, gender, age_group, ethnicity, etc.
    """
    df = pd.read_csv(config.FAIRNESS_DATA_PATH)
    print(f"[data_loader] Loaded fairness data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ============================================================
# Feature / target splitting
# ============================================================

def get_feature_target_split(
    df: pd.DataFrame,
    target_col: str | None = None,
    drop_meta: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features (X) and target (y).

    Args:
        df: Input DataFrame containing features and the target column.
        target_col: Name of the target column.  Defaults to config.TARGET_COL.
        drop_meta: If True, also drop META_FEATURES (hospitalid, unittype_encoded)
                   from X because they are identifiers, not predictive features.

    Returns:
        (X, y) tuple.
    """
    target_col = target_col or config.TARGET_COL

    y = df[target_col].copy()
    X = df.drop(columns=[target_col])

    if drop_meta:
        meta_cols = [c for c in config.META_FEATURES if c in X.columns]
        if meta_cols:
            X = X.drop(columns=meta_cols)
            print(f"[data_loader] Dropped meta features: {meta_cols}")

    print(f"[data_loader] X shape: {X.shape}, y shape: {y.shape}")
    print(f"[data_loader] Target distribution: {dict(y.value_counts())}")
    return X, y


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split.

    Args:
        X: Feature matrix.
        y: Target vector.
        test_size: Fraction for the test set.  Defaults to config.TEST_SIZE.
        random_state: Random seed.  Defaults to config.RANDOM_SEED.

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    test_size = test_size or config.TEST_SIZE
    random_state = random_state or config.RANDOM_SEED

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    print(f"[data_loader] Train: {X_train.shape[0]:,} samples  |  Test: {X_test.shape[0]:,} samples")
    print(f"[data_loader] Train target dist: {dict(y_train.value_counts())}")
    print(f"[data_loader] Test  target dist: {dict(y_test.value_counts())}")
    return X_train, X_test, y_train, y_test


# ============================================================
# Feature grouping helper
# ============================================================

def get_feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return a dict of feature groups that actually exist in *df*.

    Keys:  'vital', 'lab', 'count', 'demographic', 'clinical', 'meta'
    Values: list of column names present in df.
    """
    groups = {
        "vital": [c for c in config.VITAL_FEATURES if c in df.columns],
        "lab": [c for c in config.LAB_FEATURES if c in df.columns],
        "count": [c for c in config.COUNT_FEATURES if c in df.columns],
        "demographic": [c for c in config.DEMOGRAPHIC_FEATURES if c in df.columns],
        "clinical": [c for c in config.CLINICAL_FEATURES if c in df.columns],
        "meta": [c for c in config.META_FEATURES if c in df.columns],
    }
    for name, cols in groups.items():
        print(f"[data_loader] Feature group '{name}': {len(cols)} features")
    return groups


# ============================================================
# Merging helpers
# ============================================================

def merge_fairness_data(
    ml_df: pd.DataFrame,
    fairness_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Merge ML data with fairness demographics on shared index.

    Since both CSVs have the same row ordering (same patients), we
    align by index position.  The fairness DataFrame provides human-
    readable gender, age_group, and ethnicity columns.

    Args:
        ml_df: ML-ready DataFrame.
        fairness_df: Fairness DataFrame.  If None, loads automatically.

    Returns:
        Merged DataFrame with both ML features and demographic labels.
    """
    if fairness_df is None:
        fairness_df = load_fairness_data()

    # Keep only the demographic label columns from fairness data
    demo_cols = ["gender", "age_group", "ethnicity"]
    available = [c for c in demo_cols if c in fairness_df.columns]
    merged = ml_df.copy()
    for col in available:
        merged[col] = fairness_df[col].values

    print(f"[data_loader] Merged fairness columns: {available}")
    return merged


# ============================================================
# Saving / loading preprocessed splits
# ============================================================

def save_preprocessed_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: list[str] | None = None,
) -> None:
    """Save preprocessed train/test splits to the results directory."""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    X_train.to_csv(os.path.join(config.RESULTS_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(config.RESULTS_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(config.RESULTS_DIR, "y_train.csv"), index=False, header=True)
    y_test.to_csv(os.path.join(config.RESULTS_DIR, "y_test.csv"), index=False, header=True)

    if feature_names is None:
        feature_names = list(X_train.columns)
    with open(os.path.join(config.RESULTS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f, indent=2)

    print(f"[data_loader] Saved preprocessed splits to {config.RESULTS_DIR}")


def load_preprocessed_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[str]]:
    """Load preprocessed train/test splits from the results directory.

    Returns:
        (X_train, X_test, y_train, y_test, feature_names)
    """
    X_train = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(config.RESULTS_DIR, "y_train.csv")).squeeze()
    y_test = pd.read_csv(os.path.join(config.RESULTS_DIR, "y_test.csv")).squeeze()

    with open(os.path.join(config.RESULTS_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)

    print(f"[data_loader] Loaded preprocessed splits — train: {X_train.shape}, test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, feature_names
