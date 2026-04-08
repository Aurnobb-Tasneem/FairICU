"""
config.py - Single source of truth for all project constants.

All paths, seeds, feature groupings, color palettes, and hyperparameter
grids are defined here so every notebook and module stays consistent.
"""

import os

# ============================================================
# Reproducibility
# ============================================================
RANDOM_SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ============================================================
# Paths (relative to project root: e:\Projects\CSE445\ICU)
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

RAW_DATA_PATH = os.path.join(DATA_DIR, "eicu_deterioration_final.csv")
ML_READY_PATH = os.path.join(DATA_DIR, "eicu_deterioration_ml_ready.csv")
FAIRNESS_DATA_PATH = os.path.join(DATA_DIR, "eicu_fairness_data.csv")

# ============================================================
# Target
# ============================================================
TARGET_COL = "deterioration_label"
TARGET_LABELS = {0: "Stable", 1: "Deteriorated"}

# ============================================================
# Feature Groups
# ============================================================

# --- Vital sign statistics (first 24h of ICU stay) ---
VITAL_PREFIXES = [
    "heartrate", "systemicsystolic", "systemicdiastolic",
    "systemicmean", "sao2", "respiration", "temperature",
    "cvp", "etco2",
]
VITAL_SUFFIXES = ["_mean", "_std", "_min", "_max", "_last", "_range", "_trend"]
VITAL_FEATURES = [
    f"{prefix}{suffix}"
    for prefix in VITAL_PREFIXES
    for suffix in VITAL_SUFFIXES
]

# --- Lab test values ---
LAB_PREFIXES = [
    "lab_potassium", "lab_sodium", "lab_glucose", "lab_bun",
    "lab_creatinine", "lab_hgb", "lab_hct", "lab_wbc_x_1000",
    "lab_platelets_x_1000", "lab_lactate", "lab_bicarbonate",
    "lab_ph", "lab_pao2", "lab_paco2", "lab_fio2",
]
LAB_SUFFIXES = ["_mean", "_last", "_min", "_max"]
LAB_FEATURES = [
    f"{prefix}{suffix}"
    for prefix in LAB_PREFIXES
    for suffix in LAB_SUFFIXES
]

# --- Counts ---
COUNT_FEATURES = ["n_vital_measurements", "n_lab_tests"]

# --- Demographics ---
DEMOGRAPHIC_FEATURES = ["age_numeric", "gender_numeric", "ethnicity_encoded"]

# --- Clinical scores ---
CLINICAL_FEATURES = ["apachescore", "predictedhospitalmortality"]

# --- Meta / identifiers (may be excluded from modeling) ---
META_FEATURES = ["hospitalid", "unittype_encoded"]

# --- All modeling features (everything except target) ---
ALL_FEATURES = (
    VITAL_FEATURES
    + LAB_FEATURES
    + COUNT_FEATURES
    + DEMOGRAPHIC_FEATURES
    + CLINICAL_FEATURES
    + META_FEATURES
)

# ============================================================
# Visualization Theme
# ============================================================
COLOR_PALETTE = {
    "primary": "#4361ee",
    "secondary": "#3a0ca3",
    "positive": "#f72585",       # deteriorated class
    "negative": "#4cc9f0",       # stable class
    "accent": "#7209b7",
    "success": "#06d6a0",
    "warning": "#ffd166",
    "danger": "#ef476f",
    "background": "#1a1a2e",
    "surface": "#16213e",
    "text": "#e0e0e0",
}

# Ordered list for multi-model comparison charts
MODEL_COLORS = [
    "#4361ee",  # Logistic Regression
    "#f72585",  # Random Forest
    "#4cc9f0",  # XGBoost
    "#7209b7",  # LightGBM
    "#3a0ca3",  # SVM
    "#06d6a0",  # Ensemble (Voting)
    "#ffd166",  # Ensemble (Stacking)
]

# Target class colors
CLASS_COLORS = {0: "#4cc9f0", 1: "#f72585"}
CLASS_LABELS = {0: "Stable", 1: "Deteriorated"}

PLOT_STYLE = "seaborn-v0_8-darkgrid"
FIGURE_DPI = 150
FIGURE_SIZE = (12, 8)
FIGURE_SIZE_SMALL = (8, 6)
FIGURE_SIZE_WIDE = (16, 6)

# ============================================================
# Model Hyperparameter Grids (for GridSearchCV / RandomizedSearchCV)
# ============================================================
PARAM_GRIDS = {
    "logistic_regression": {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "penalty": ["l1", "l2"],
        "solver": ["saga"],
        "max_iter": [5000],
    },
    "random_forest": {
        "n_estimators": [100, 200, 500],
        "max_depth": [5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": ["balanced", None],
    },
    "xgboost": {
        "n_estimators": [100, 200, 500],
        "max_depth": [3, 5, 7, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    },
    "lightgbm": {
        "n_estimators": [100, 200, 500],
        "max_depth": [3, 5, 7, -1],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "num_leaves": [15, 31, 63, 127],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    },
    "svm": {
        "C": [0.1, 1, 10],
        "kernel": ["rbf"],
        "gamma": ["scale", "auto"],
        "probability": [True],
    },
}
