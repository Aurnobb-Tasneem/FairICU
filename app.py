import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score,
)
from src import config

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FairICU -- Clinical Decision Support",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark-teal theme (comprehensive)
# ---------------------------------------------------------------------------
_CSS = """
<style>
/* ---- Base / background ---- */
.stApp, [data-testid="stAppViewContainer"] {
    background: linear-gradient(170deg, #091e22 0%, #0c2a30 40%, #0a2328 100%) !important;
}
header[data-testid="stHeader"] { background: transparent !important; }

/* ---- Sidebar ---- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07181c, #0b2429) !important;
    border-right: 1px solid #14444c !important;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 { color: #5ce0d6 !important; }
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] span { color: #a3d4d0 !important; }
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #00b3b3 !important;
}

/* ---- Typography ---- */
h1 { color: #5ce0d6 !important; font-weight: 700 !important; letter-spacing: -0.5px; }
h2, h3, h4 { color: #b8ece8 !important; }
p, li, span, label { color: #9ec5c1; }
a { color: #5ce0d6 !important; }
hr { border-color: #14444c !important; }

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 0; background: #0b2228; border-radius: 10px; padding: 4px;
    border: 1px solid #14444c;
}
.stTabs [data-baseweb="tab"] {
    color: #78b0ab !important; background: transparent !important;
    border-radius: 8px; padding: 10px 18px; font-weight: 600;
    border: none !important;
}
.stTabs [data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #0e3a40, #115550) !important;
    color: #5ce0d6 !important;
    box-shadow: 0 2px 8px rgba(0,179,179,.2);
}
.stTabs [data-baseweb="tab-highlight"] { background: transparent !important; }
.stTabs [data-baseweb="tab-border"] { display: none; }

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #0e6e6e, #0a5252) !important;
    color: #e0fffc !important; border: 1px solid #1a8a8a !important;
    border-radius: 8px; font-weight: 600; padding: 8px 24px;
    transition: all .25s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #12908f, #0d7070) !important;
    box-shadow: 0 4px 16px rgba(0,179,179,.25);
    transform: translateY(-1px);
}

/* ---- Sliders ---- */
[data-testid="stSlider"] [role="slider"] { background: #00b3b3 !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSlider"] [data-testid="stTickBarMax"] { color: #78b0ab !important; }

/* ---- Selectbox / Inputs ---- */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
.stTextInput > div > div,
.stSelectbox > div > div {
    background: #0c2a30 !important; border-color: #1a5c5c !important;
    color: #c8e8e4 !important;
}
[data-baseweb="select"] [data-testid="stMarkdownContainer"] p { color: #c8e8e4 !important; }

/* ---- Expander ---- */
[data-testid="stExpander"] {
    background: #0b2228 !important; border: 1px solid #14444c !important;
    border-radius: 10px;
}
[data-testid="stExpander"] summary span { color: #5ce0d6 !important; }

/* ---- Dataframes ---- */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* ---- Metric cards ---- */
[data-testid="stMetric"] {
    background: #0d2e34; border-radius: 10px; padding: 16px;
    border: 1px solid #14444c;
}
[data-testid="stMetric"] label { color: #78b0ab !important; text-transform: uppercase;
    font-size: .75rem; letter-spacing: 1px; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #5ce0d6 !important; font-weight: 700; }

/* ---- Alerts ---- */
.stAlert [data-testid="stMarkdownContainer"] p { color: #1a2e30 !important; }

/* ---- File uploader ---- */
[data-testid="stFileUploader"] {
    background: #0b2228 !important; border: 2px dashed #1a5c5c !important;
    border-radius: 10px; padding: 20px;
}
[data-testid="stFileUploader"] label { color: #78b0ab !important; }

/* ---- Custom card classes ---- */
.mc {
    background: linear-gradient(135deg, #0d2e34, #0b2228);
    border-radius: 12px; padding: 22px; text-align: center;
    border-top: 4px solid #00b3b3;
    box-shadow: 0 4px 20px rgba(0,0,0,.3);
    transition: transform .2s ease;
}
.mc:hover { transform: translateY(-2px); }
.mc h2 { color: #e6ffff !important; font-size: 1.5rem !important; margin-top: 8px !important; }
.mc h3 { color: #5ce0d6 !important; font-size: .8rem !important; text-transform: uppercase;
         letter-spacing: 1.5px; margin-bottom: 4px !important; }
.mc p  { color: #78b0ab !important; }
.mc-warn  { border-top-color: #f59e0b !important; }
.mc-danger { border-top-color: #ef4444 !important; }
.mc-green  { border-top-color: #10b981 !important; }

/* ---- Scenario box (sidebar) ---- */
.sbox {
    background: linear-gradient(135deg, #0b2228, #0e3339); border-radius: 8px;
    padding: 12px 16px; margin-bottom: 10px; border-left: 3px solid #00b3b3;
}
.sbox p { color: #78b0ab !important; margin: 0; font-size: .82rem; line-height: 1.4; }

/* ---- Pipeline steps ---- */
.pstep {
    background: linear-gradient(135deg, #0d2e34, #0b2228); border-radius: 10px;
    padding: 16px 20px; border-left: 4px solid #00b3b3; margin-bottom: 12px;
    box-shadow: 0 2px 10px rgba(0,0,0,.15);
}
.pstep h4 { color: #5ce0d6 !important; margin: 0 0 6px 0 !important; font-size: 1rem; }
.pstep p  { color: #89bfba !important; margin: 0; font-size: .85rem; line-height: 1.5; }

/* ---- Risk display card ---- */
.risk-card {
    border-radius: 16px; text-align: center; padding: 32px 20px;
    box-shadow: 0 8px 32px rgba(0,0,0,.3);
}
.risk-card h1 { color: white !important; font-size: 3.5rem !important; margin: 0 !important;
                font-weight: 800 !important; text-shadow: 0 2px 8px rgba(0,0,0,.3); }
.risk-card h3 { color: rgba(255,255,255,.9) !important; margin: 4px 0 0 0 !important;
                font-weight: 600 !important; letter-spacing: 2px; font-size: .9rem !important; }

.pred-label {
    background: #0d2e34; padding: 14px; border-radius: 10px;
    text-align: center; margin-top: 16px;
}
.pred-label p { color: #e6ffff !important; font-size: 1rem; margin: 0; }

/* ---- Clinical flag ---- */
.flag { padding: 6px 12px; border-radius: 6px; margin: 4px 0; background: #12282e; }
.flag b { color: #f59e0b; }
.flag span { color: #89bfba; }
.flag-ok { color: #10b981 !important; }

/* ---- Scrollbar ---- */
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: #091e22; }
::-webkit-scrollbar-thumb { background: #1a5c5c; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #00b3b3; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Display name -> (pkl filename, name used in thresholds/comparison CSVs)
MODEL_REGISTRY = {
    "Random Forest":              ("random_forest.pkl",              "Random Forest"),
    "XGBoost":                    ("xgboost.pkl",                    "XGBoost"),
    "LightGBM":                   ("lightgbm.pkl",                   "LightGBM"),
    "Gradient Boosting":          ("gradient_boosting.pkl",          "GradientBoosting"),
    "Logistic Regression":        ("logistic_regression.pkl",        "Logistic Regression"),
    "Stacking Ensemble":          ("stacking_ensemble.pkl",          "Stacking Ensemble"),
    "Voting Ensemble":            ("voting_ensemble.pkl",            "Voting Ensemble"),
    "XGBoost (Calibrated)":       ("xgboost_calibrated.pkl",         "XGBoost"),
    "LightGBM (Calibrated)":      ("lightgbm_calibrated.pkl",        "LightGBM"),
    "Random Forest (Calibrated)": ("random_forest_calibrated.pkl",   "Random Forest"),
}

CLINICAL_SCENARIOS = {
    "Custom (Manual)": {
        "age": 65, "hr": 85.0, "sbp": 115.0, "dbp": 65.0,
        "temp": 37.0, "spo2": 96.0, "lactate": 1.2, "wbc": 8.0,
        "desc": "Adjust sliders manually to simulate any patient.",
    },
    "Healthy Baseline": {
        "age": 45, "hr": 72.0, "sbp": 120.0, "dbp": 75.0,
        "temp": 36.8, "spo2": 98.0, "lactate": 0.8, "wbc": 7.0,
        "desc": "Stable patient with normal vitals, low risk of deterioration.",
    },
    "Early Sepsis": {
        "age": 68, "hr": 115.0, "sbp": 90.0, "dbp": 55.0,
        "temp": 38.9, "spo2": 93.0, "lactate": 4.5, "wbc": 18.0,
        "desc": "Tachycardia, hypotension, fever, elevated lactate and WBC.",
    },
    "Septic Shock": {
        "age": 72, "hr": 135.0, "sbp": 75.0, "dbp": 40.0,
        "temp": 39.5, "spo2": 88.0, "lactate": 8.0, "wbc": 25.0,
        "desc": "Severe hemodynamic instability, very high lactate.",
    },
    "Cardiac Distress": {
        "age": 78, "hr": 110.0, "sbp": 95.0, "dbp": 70.0,
        "temp": 36.5, "spo2": 89.0, "lactate": 3.2, "wbc": 9.0,
        "desc": "Low SpO2, borderline hypotension, elevated heart rate.",
    },
    "Post-Operative (Stable)": {
        "age": 55, "hr": 80.0, "sbp": 130.0, "dbp": 78.0,
        "temp": 37.2, "spo2": 97.0, "lactate": 1.5, "wbc": 10.0,
        "desc": "Mildly elevated WBC and lactate from surgery, hemodynamically stable.",
    },
}


# ---------------------------------------------------------------------------
# Loaders (cached)
# ---------------------------------------------------------------------------
@st.cache_resource
def _load_resources():
    scaler = joblib.load(os.path.join(config.MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(config.RESULTS_DIR, "feature_names.json")) as f:
        feature_names = json.load(f)
    X_train = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_train.csv"))
    median_vals = X_train.median(axis=0)
    X_test = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(config.RESULTS_DIR, "y_test.csv")).squeeze()
    return scaler, feature_names, median_vals, X_test, y_test


@st.cache_resource
def _load_model(filename: str):
    return joblib.load(os.path.join(config.MODELS_DIR, filename))


@st.cache_data
def _load_csv(filename: str):
    path = os.path.join(config.RESULTS_DIR, filename)
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data
def _load_thresholds():
    df = _load_csv("optimal_thresholds.csv")
    if df is None:
        return {}
    out = {}
    for _, r in df.iterrows():
        out[(r["model"], r["method"])] = r["threshold"]
    return out


# ---------------------------------------------------------------------------
# Patient vector builder
# ---------------------------------------------------------------------------
def _s(patient, key, val):
    """Set value in patient Series if key exists."""
    if key in patient.index:
        patient[key] = val


def build_patient_vector(median, features, age, hr, sbp, dbp, temp, spo2, lactate, wbc):
    """Build a 1-row DataFrame matching the model's 50-feature input.

    Derives all stat columns (min, max, range, std, trend, last) from the
    8 slider inputs. Values not derivable from sliders keep the training
    median (a safe neutral value).
    """
    p = median.copy()

    # Heart rate
    hr_spread = max(3.0, abs(hr - 80) * 0.15)
    _s(p, "heartrate_mean", hr)
    _s(p, "heartrate_min", hr - hr_spread)
    _s(p, "heartrate_max", hr + hr_spread)
    _s(p, "heartrate_last", hr)
    _s(p, "heartrate_range", 2 * hr_spread)
    _s(p, "heartrate_trend", 0.0)
    _s(p, "hr_coefficient_of_variation", hr_spread / max(hr, 1))

    # SpO2
    spo2_spread = max(0.5, (100 - spo2) * 0.2)
    _s(p, "sao2_mean", spo2)
    _s(p, "sao2_min", max(60, spo2 - spo2_spread * 2))
    _s(p, "sao2_last", spo2)
    _s(p, "sao2_std", spo2_spread)
    _s(p, "sao2_trend", 0.0)

    # Respiration: infer from SpO2 (lower SpO2 -> compensatory tachypnea)
    resp = 14.0 + max(0, (96 - spo2)) * 1.5
    r_sp = max(1.0, resp * 0.1)
    _s(p, "respiration_mean", resp)
    _s(p, "respiration_min", max(8, resp - r_sp * 2))
    _s(p, "respiration_max", resp + r_sp * 2)
    _s(p, "respiration_last", resp)
    _s(p, "respiration_range", r_sp * 4)
    _s(p, "respiration_std", r_sp)
    _s(p, "respiration_trend", 0.0)

    # Blood pressure
    _s(p, "systemicsystolic_mean", sbp)
    _s(p, "systemicdiastolic_mean", dbp)
    _s(p, "systemicdiastolic_range", max(5, abs(dbp - 70) * 0.3))
    _s(p, "systemicdiastolic_trend", 0.0)
    _s(p, "cvp_last", 8.0 if sbp > 100 else 4.0)

    # Temperature
    _s(p, "temperature_mean", temp)
    _s(p, "temperature_min", temp - 0.3)

    # Demographics
    _s(p, "age_numeric", float(age))

    # Labs from sliders
    _s(p, "lab_wbc_x_1000_mean", wbc)
    _s(p, "lab_wbc_x_1000_last", wbc)

    # Set labs to normal values when vitals look healthy
    healthy = lactate < 2.0 and wbc < 12.0 and spo2 > 94
    _s(p, "lab_glucose_mean", 110.0 if healthy else 160.0)
    _s(p, "lab_glucose_max", 140.0 if healthy else 250.0)
    _s(p, "lab_glucose_min", 85.0 if healthy else 70.0)
    _s(p, "lab_glucose_last", 105.0 if healthy else 155.0)
    _s(p, "lab_sodium_mean", 140.0 if healthy else 137.0)
    _s(p, "lab_potassium_min", 3.8 if healthy else 3.3)
    _s(p, "lab_potassium_max", 4.5 if healthy else 5.5)
    _s(p, "lab_bicarbonate_mean", 24.0 if healthy else 19.0)
    _s(p, "lab_creatinine_mean", 0.9 if healthy else 1.8)
    _s(p, "lab_bun_mean", 14.0 if healthy else 28.0)
    _s(p, "lab_hgb_mean", 12.5 if healthy else 9.5)
    _s(p, "lab_platelets_x_1000_mean", 250.0 if healthy else 180.0)
    _s(p, "lab_ph_max", 7.42 if healthy else 7.32)
    _s(p, "lab_paco2_max", 42.0 if healthy else 52.0)
    _s(p, "lab_fio2_mean", 21.0 if healthy else 45.0)
    _s(p, "lab_lactate_mean", lactate)
    _s(p, "lab_lactate_last", lactate)

    # Derived features
    _s(p, "shock_index", hr / max(sbp, 1))
    map_val = (sbp + 2 * dbp) / 3
    _s(p, "modified_shock_index", hr / max(map_val, 1))
    _s(p, "pf_ratio", 400.0 if spo2 > 94 else max(100, spo2 * 3.5))

    # Instability scores
    vi = 0.0
    if hr > 100 or hr < 50:
        vi += 1.0
    if spo2 < 93:
        vi += 1.5
    if sbp < 90:
        vi += 1.0
    if temp > 38.5:
        vi += 0.5
    _s(p, "vital_instability_score", vi)
    _s(p, "trend_instability_score", 0.0)

    # Lab abnormality count
    lab_abn = 0
    if lactate > 2.0:
        lab_abn += 1
    if wbc > 11.0 or wbc < 4.5:
        lab_abn += 1
    _s(p, "lab_abnormality_count", float(lab_abn))

    # Clinical severity scores
    acuity = vi + lab_abn * 0.5
    if acuity < 1.0:
        _s(p, "apachescore", 8.0)
        _s(p, "predictedhospitalmortality", 0.02)
    elif acuity < 3.0:
        _s(p, "apachescore", 45.0)
        _s(p, "predictedhospitalmortality", 0.15)
    else:
        _s(p, "apachescore", 75.0)
        _s(p, "predictedhospitalmortality", 0.40)

    _s(p, "n_vital_measurements", 48.0)
    _s(p, "n_lab_tests", 12.0)

    row = {c: p.get(c, 0.0) for c in features}
    return pd.DataFrame([row])[features]


# ---------------------------------------------------------------------------
# SHAP helper
# ---------------------------------------------------------------------------
def _get_shap_explainer(model_obj):
    """Return a SHAP explainer, unwrapping calibrated/ensemble wrappers."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import VotingClassifier, StackingClassifier
    from sklearn.linear_model import LogisticRegression

    inner = model_obj
    if isinstance(model_obj, CalibratedClassifierCV):
        if hasattr(model_obj, "calibrated_classifiers_") and model_obj.calibrated_classifiers_:
            inner = model_obj.calibrated_classifiers_[0].estimator
        elif hasattr(model_obj, "estimator"):
            inner = model_obj.estimator

    if isinstance(inner, (VotingClassifier, StackingClassifier)):
        return None  # no single-model SHAP for meta-ensembles
    if isinstance(inner, LogisticRegression):
        return shap.LinearExplainer(inner, st.session_state.get("X_test_arr"))
    return shap.TreeExplainer(inner)


def _extract_shap_values(explainer, X_scaled):
    """Get SHAP values for class-1, handling various output shapes."""
    raw = explainer.shap_values(X_scaled)
    if isinstance(raw, list):
        sv = raw[1][0]
        bv = explainer.expected_value
        bv = bv[1] if isinstance(bv, (list, np.ndarray)) else bv
    elif raw.ndim == 3:
        sv = raw[0, :, 1]
        bv = explainer.expected_value
        bv = bv[1] if isinstance(bv, (list, np.ndarray)) else bv
    else:
        sv = raw[0]
        bv = explainer.expected_value
        if isinstance(bv, (list, np.ndarray)):
            bv = bv[0]
    return sv, float(bv)


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------
_FIG_BG = "#091e22"
_AX_BG = "#0b2228"

def _dark_fig(figsize=(8, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(_FIG_BG)
    ax.set_facecolor(_AX_BG)
    return fig, ax


def _style_ax(ax):
    ax.tick_params(colors="#89bfba")
    ax.xaxis.label.set_color("#89bfba")
    ax.yaxis.label.set_color("#89bfba")
    ax.title.set_color("#d4f0ed")
    for s in ax.spines.values():
        s.set_color("#14444c")


# ---------------------------------------------------------------------------
# Init
# ---------------------------------------------------------------------------
try:
    scaler, feature_names, median_patient, X_test_df, y_test = _load_resources()
except Exception as e:
    st.error(f"Failed to load resources: {e}")
    st.stop()

# Store test array in session state for LinearExplainer
if "X_test_arr" not in st.session_state:
    st.session_state["X_test_arr"] = X_test_df.values

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    "<h2 style='text-align:center; border-bottom:1px solid #14444c; padding-bottom:12px;'>"
    "Patient Vitals</h2>",
    unsafe_allow_html=True,
)

model_choice = st.sidebar.selectbox("Model", list(MODEL_REGISTRY.keys()))
pkl_file, csv_name = MODEL_REGISTRY[model_choice]
model = _load_model(pkl_file)

scenario = st.sidebar.selectbox("Clinical Scenario", list(CLINICAL_SCENARIOS.keys()))
preset = CLINICAL_SCENARIOS[scenario]
st.sidebar.markdown(f"<div class='sbox'><p>{preset['desc']}</p></div>", unsafe_allow_html=True)

age     = st.sidebar.slider("Age",                 18,   90,    preset["age"])
hr      = st.sidebar.slider("Heart Rate (bpm)",    40.0, 160.0, preset["hr"])
sbp     = st.sidebar.slider("Systolic BP (mmHg)",  60.0, 200.0, preset["sbp"])
dbp     = st.sidebar.slider("Diastolic BP (mmHg)", 40.0, 120.0, preset["dbp"])
temp    = st.sidebar.slider("Temperature (C)",     35.0, 40.0,  preset["temp"])
spo2    = st.sidebar.slider("SpO2 (%)",            80.0, 100.0, preset["spo2"])
lactate = st.sidebar.slider("Lactate (mmol/L)",    0.5,  15.0,  preset["lactate"])
wbc     = st.sidebar.slider("WBC x1000",           1.0,  30.0,  preset["wbc"])

X_patient = build_patient_vector(
    median_patient, feature_names, age, hr, sbp, dbp, temp, spo2, lactate, wbc,
)
X_scaled = scaler.transform(X_patient)
prob = model.predict_proba(X_scaled)[0, 1]

# Threshold default from precomputed CSV
_thresholds = _load_thresholds()
_default = _thresholds.get((csv_name, "f1_optimal"),
                           _thresholds.get((csv_name, "youden"), 0.50))
_default = round(min(max(_default, 0.05), 0.95), 2)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown(
    "<h1 style='margin-bottom:2px;'>FairICU: ICU Early Warning System</h1>"
    "<p style='color:#5ce0d6; font-size:1.05rem; margin-top:0;'>"
    "Real-time 6-hour deterioration risk prediction with explainable AI "
    "and fairness-aware evaluation.</p>",
    unsafe_allow_html=True,
)

tab_sim, tab_thresh, tab_compare, tab_valid, tab_fair, tab_batch, tab_pipe = st.tabs([
    "Patient Simulator",
    "Threshold Analysis",
    "Model Comparison",
    "Clinical Validation",
    "Fairness Analysis",
    "Batch Scoring",
    "Pipeline Overview",
])

# ===================================================================
# TAB 1 -- Patient Simulator
# ===================================================================
with tab_sim:
    map_est = (sbp + 2 * dbp) / 3
    si = hr / max(sbp, 1)

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='mc'><h3>MAP (est.)</h3><h2>{map_est:.1f} mmHg</h2></div>",
                unsafe_allow_html=True)
    c2.markdown(f"<div class='mc'><h3>Shock Index</h3><h2>{si:.2f}</h2></div>",
                unsafe_allow_html=True)
    c3.markdown(f"<div class='mc'><h3>Model</h3><h2>{model_choice}</h2></div>",
                unsafe_allow_html=True)

    st.markdown("---")

    threshold = st.slider(
        "Classification Threshold", 0.05, 0.95, _default, 0.01,
        help="Decision boundary. Default is the F1-optimal threshold from training.",
    )

    if prob > 0.7:
        color, status = "#ef4444", "CRITICAL RISK"
    elif prob > 0.5:
        color, status = "#f59e0b", "ELEVATED RISK"
    else:
        color, status = "#10b981", "STABLE"

    pred_label = "DETERIORATION PREDICTED" if prob >= threshold else "NO DETERIORATION"

    left, right = st.columns([1, 2])

    with left:
        st.markdown("### Deterioration Risk")
        st.markdown(
            f"<div class='risk-card' style='background:linear-gradient(135deg,{color},{color}dd);'>"
            f"<h1>{prob*100:.1f}%</h1><h3>{status}</h3></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='pred-label' style='border-left:4px solid {color};'>"
            f"<p><b>Threshold {threshold:.2f}:</b> {pred_label}</p></div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Clinical Indicators")
        flags = []
        if si > 1.0:
            flags.append(("Shock Index > 1.0", "Circulatory shock"))
        elif si > 0.7:
            flags.append(("Shock Index > 0.7", "Borderline hemodynamic compromise"))
        if lactate > 2.0:
            flags.append((f"Lactate {lactate:.1f}", "Tissue hypoperfusion"))
        if spo2 < 92:
            flags.append((f"SpO2 {spo2:.0f}%", "Hypoxemia"))
        if temp > 38.3:
            flags.append((f"Temp {temp:.1f}C", "Febrile"))
        if wbc > 12:
            flags.append((f"WBC {wbc:.0f}k", "Leukocytosis"))
        if map_est < 65:
            flags.append((f"MAP {map_est:.0f}", "Below autoregulatory threshold"))

        if not flags:
            st.markdown("<p class='flag-ok'>No clinical red flags detected.</p>",
                        unsafe_allow_html=True)
        for name, detail in flags:
            st.markdown(
                f"<div class='flag'><b>{name}</b> <span>-- {detail}</span></div>",
                unsafe_allow_html=True,
            )

    with right:
        st.markdown("### SHAP Explanation (Local)")
        st.markdown("Red features push risk higher; blue pull it lower.")

        explainer = _get_shap_explainer(model)
        if explainer is None:
            st.info("SHAP not available for meta-ensemble models. Select a base model.")
        else:
            try:
                sv, bv = _extract_shap_values(explainer, X_scaled)
                fig_s, _ = plt.subplots(figsize=(8, 5))
                shap.plots.waterfall(
                    shap.Explanation(values=sv, base_values=bv,
                                    data=X_patient.iloc[0].values,
                                    feature_names=feature_names),
                    max_display=12, show=False,
                )
                st.pyplot(fig_s)
                plt.close(fig_s)
            except Exception as e:
                st.warning(f"SHAP error: {e}")

# ===================================================================
# TAB 2 -- Threshold Sensitivity Analysis
# ===================================================================
with tab_thresh:
    st.markdown("### Threshold Sensitivity Analysis")
    st.markdown(
        "How do precision, recall, F1, and specificity vary as the threshold changes?"
    )

    @st.cache_data
    def _threshold_curves(_probs, _ytrue):
        records = []
        for t in np.arange(0.05, 0.96, 0.01):
            yp = (_probs >= t).astype(int)
            if yp.sum() == 0 or yp.sum() == len(yp):
                continue
            tn, fp, fn, tp = confusion_matrix(_ytrue, yp, labels=[0, 1]).ravel()
            prec = tp / (tp + fp) if (tp + fp) else 0
            rec  = tp / (tp + fn) if (tp + fn) else 0
            spec = tn / (tn + fp) if (tn + fp) else 0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
            records.append(dict(threshold=t, precision=prec, recall=rec, f1=f1, specificity=spec))
        return pd.DataFrame(records)

    y_prob_test = model.predict_proba(X_test_df.values)[:, 1]
    curve_df = _threshold_curves(tuple(y_prob_test.round(6)), tuple(y_test.values))

    if not curve_df.empty:
        fig_tc, ax_tc = _dark_fig((10, 5))
        ax_tc.plot(curve_df["threshold"], curve_df["recall"], lw=2.5, color="#ef4444", label="Sensitivity")
        ax_tc.plot(curve_df["threshold"], curve_df["specificity"], lw=2.5, color="#4cc9f0", label="Specificity")
        ax_tc.plot(curve_df["threshold"], curve_df["precision"], lw=2.5, color="#f59e0b", label="Precision")
        ax_tc.plot(curve_df["threshold"], curve_df["f1"], lw=2.5, color="#10b981", label="F1")
        ax_tc.axvline(x=threshold, color="#5ce0d6", ls="--", lw=1.5, alpha=.8,
                      label=f"Current ({threshold:.2f})")
        ax_tc.set_xlabel("Threshold", fontsize=12)
        ax_tc.set_ylabel("Metric Value", fontsize=12)
        ax_tc.set_title(f"Threshold Sensitivity -- {model_choice}",
                        fontsize=14, fontweight="bold")
        ax_tc.legend(fontsize=9, facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
        _style_ax(ax_tc)
        ax_tc.set_xlim(0.05, 0.95)
        ax_tc.set_ylim(0, 1.05)
        st.pyplot(fig_tc)
        plt.close(fig_tc)

    thresh_df = _load_csv("optimal_thresholds.csv")
    if thresh_df is not None:
        st.markdown("#### Precomputed Optimal Thresholds")
        sel = thresh_df[thresh_df["model"] == csv_name]
        if not sel.empty:
            cols = [c for c in ["method", "threshold", "sensitivity", "specificity"] if c in sel.columns]
            st.dataframe(sel[cols].style.format({c: "{:.4f}" for c in cols if c != "method"}),
                         use_container_width=True, hide_index=True)

    with st.expander("Interpretation Guide"):
        st.markdown(
            "- **Low threshold** (< 0.3): High sensitivity, more false alarms.  \n"
            "- **High threshold** (> 0.6): High specificity, may miss deteriorations.  \n"
            "- **Youden**: Balances sensitivity and specificity.  \n"
            "- **F1-optimal**: Balances precision and recall (default)."
        )

# ===================================================================
# TAB 3 -- Model Comparison
# ===================================================================
with tab_compare:
    st.markdown("### Model Comparison")
    st.markdown("All models evaluated on the held-out test set with optimized thresholds.")

    comp_df = _load_csv("advanced_model_comparison.csv")
    if comp_df is None:
        comp_df = _load_csv("model_comparison.csv")

    if comp_df is not None:
        show = [c for c in ["Model", "auc_roc", "f1", "sensitivity", "specificity",
                             "accuracy", "mcc", "brier_score", "ece"] if c in comp_df.columns]
        ddf = comp_df[show].copy()
        if "auc_roc" in ddf.columns:
            ddf = ddf.sort_values("auc_roc", ascending=False).reset_index(drop=True)

        st.dataframe(
            ddf.style.format({c: "{:.4f}" for c in show if c != "Model"})
               .highlight_max(subset=[c for c in show if c != "Model"], color="#0e3a40"),
            use_container_width=True, hide_index=True,
        )

        st.markdown("---")

        # Radar chart
        st.markdown("#### Radar Chart -- Top 3 Models")
        rm = [c for c in ["auc_roc", "f1", "sensitivity", "specificity", "accuracy"] if c in ddf.columns]
        top3 = ddf.head(3)
        if len(rm) >= 3 and len(top3) >= 2:
            angles = np.linspace(0, 2 * np.pi, len(rm), endpoint=False).tolist() + \
                     [np.linspace(0, 2 * np.pi, len(rm), endpoint=False)[0]]
            fig_r, ax_r = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
            ax_r.set_facecolor(_AX_BG)
            fig_r.patch.set_facecolor(_FIG_BG)
            colors = ["#5ce0d6", "#f59e0b", "#ef4444"]
            for i, (_, row) in enumerate(top3.iterrows()):
                vals = [row[m] for m in rm] + [row[rm[0]]]
                ax_r.plot(angles, vals, "o-", lw=2.5, color=colors[i % 3], label=row["Model"])
                ax_r.fill(angles, vals, alpha=0.12, color=colors[i % 3])
            ax_r.set_xticks(angles[:-1])
            ax_r.set_xticklabels(rm, color="#89bfba", fontsize=10)
            ax_r.set_ylim(0, 1)
            ax_r.tick_params(axis="y", labelcolor="#4a7a76", labelsize=8)
            ax_r.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9,
                        facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
            ax_r.grid(color="#14444c")
            st.pyplot(fig_r)
            plt.close(fig_r)

        ranking_df = _load_csv("model_ranking.csv")
        if ranking_df is not None:
            st.markdown("#### Weighted Composite Ranking")
            rc = [c for c in ranking_df.columns if c in
                  ["Model", "composite_score", "auc_roc", "f1", "sensitivity", "specificity"]]
            if rc:
                st.dataframe(ranking_df[rc].style.format({c: "{:.4f}" for c in rc if c != "Model"}),
                             use_container_width=True, hide_index=True)
    else:
        st.warning("No model comparison CSV found. Run notebook 03 first.")

# ===================================================================
# TAB 4 -- Clinical Validation
# ===================================================================
with tab_valid:
    st.markdown("### Clinical Validation")
    st.markdown(
        "Bootstrap 95% confidence intervals, calibration, and decision curve analysis."
    )

    @st.cache_data
    def _get_probs(model_name, _X):
        """Cached per model name (string key). _X is not hashed."""
        m = _load_model(MODEL_REGISTRY[model_name][0])
        return m.predict_proba(_X)[:, 1]

    @st.cache_data
    def _bootstrap(model_name, thresh):
        from src.evaluation import compute_classification_metrics, compute_bootstrap_metrics
        y_prob = _get_probs(model_name, X_test_df.values)
        y_pred = (y_prob >= thresh).astype(int)
        met = compute_classification_metrics(y_test.values, y_pred, y_prob)
        bs = compute_bootstrap_metrics(pd.Series(y_test.values), y_prob,
                                       n_iterations=200, threshold=thresh)
        return met, bs, y_prob

    with st.spinner("Computing validation metrics..."):
        try:
            metrics, bs, y_prob_val = _bootstrap(model_choice, round(threshold, 3))

            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(
                f"<div class='mc mc-green'><h3>AUC-ROC (95% CI)</h3>"
                f"<h2>{bs['auc_roc']['mean']:.3f}</h2>"
                f"<p>[{bs['auc_roc']['lower_ci']:.3f} - {bs['auc_roc']['upper_ci']:.3f}]</p></div>",
                unsafe_allow_html=True)
            c2.markdown(
                f"<div class='mc'><h3>Sensitivity (95% CI)</h3>"
                f"<h2>{bs['sensitivity']['mean']:.3f}</h2>"
                f"<p>[{bs['sensitivity']['lower_ci']:.3f} - {bs['sensitivity']['upper_ci']:.3f}]</p></div>",
                unsafe_allow_html=True)
            c3.markdown(f"<div class='mc'><h3>Brier Score</h3><h2>{metrics['brier_score']:.4f}</h2></div>",
                        unsafe_allow_html=True)
            c4.markdown(f"<div class='mc'><h3>ECE</h3><h2>{metrics['ece']:.4f}</h2></div>",
                        unsafe_allow_html=True)

            st.markdown("---")
            lv, rv = st.columns(2)

            with lv:
                st.markdown("#### ROC Curve")
                fpr, tpr, _ = roc_curve(y_test, y_prob_val)
                auc_v = roc_auc_score(y_test, y_prob_val)
                fig_roc, ax_roc = _dark_fig((6, 5))
                ax_roc.fill_between(fpr, tpr, alpha=0.08, color="#5ce0d6")
                ax_roc.plot(fpr, tpr, lw=2.5, color="#5ce0d6",
                            label=f"{model_choice} (AUC={auc_v:.3f})")
                ax_roc.plot([0, 1], [0, 1], ls="--", lw=1, alpha=.4, color="#4a7a76")
                ax_roc.set_xlabel("FPR")
                ax_roc.set_ylabel("TPR")
                ax_roc.set_title("ROC Curve", fontweight="bold")
                ax_roc.legend(facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
                _style_ax(ax_roc)
                st.pyplot(fig_roc)
                plt.close(fig_roc)

            with rv:
                st.markdown("#### Precision-Recall Curve")
                pv, rv2, _ = precision_recall_curve(y_test, y_prob_val)
                ap = average_precision_score(y_test, y_prob_val)
                fig_pr, ax_pr = _dark_fig((6, 5))
                ax_pr.fill_between(rv2, pv, alpha=0.08, color="#f59e0b")
                ax_pr.plot(rv2, pv, lw=2.5, color="#f59e0b",
                           label=f"{model_choice} (AP={ap:.3f})")
                ax_pr.set_xlabel("Recall")
                ax_pr.set_ylabel("Precision")
                ax_pr.set_title("Precision-Recall Curve", fontweight="bold")
                ax_pr.legend(facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
                _style_ax(ax_pr)
                st.pyplot(fig_pr)
                plt.close(fig_pr)

            st.markdown("#### Decision Curve Analysis")
            st.markdown("Net clinical benefit vs treat-all and treat-none strategies.")
            from src.evaluation import plot_dca_curve
            fig_dca = plot_dca_curve({model_choice: model}, X_test_df.values, y_test.values)
            st.pyplot(fig_dca)
            plt.close(fig_dca)

        except Exception as e:
            st.error(f"Validation error: {e}")

# ===================================================================
# TAB 5 -- Fairness Analysis
# ===================================================================
with tab_fair:
    st.markdown("### Fairness Analysis")
    st.markdown(
        "Evaluating equitable performance across gender, age, and ethnicity."
    )

    fairness_df = _load_csv("fairness_metrics.csv")
    summary_df = _load_csv("fairness_summary.csv")

    if fairness_df is not None:
        for attr in fairness_df["sensitive_attribute"].unique():
            st.markdown(f"#### {attr}")
            sub = fairness_df[fairness_df["sensitive_attribute"] == attr].copy()

            cols = st.columns(len(sub))
            for i, (_, row) in enumerate(sub.iterrows()):
                auc = row.get("auc_roc", 0)
                cls = "mc-danger" if auc < 0.65 else ("mc-warn" if auc < 0.72 else "mc-green")
                with cols[i]:
                    st.markdown(
                        f"<div class='mc {cls}'><h3>{row['group']}</h3>"
                        f"<h2>AUC {auc:.3f}</h2>"
                        f"<p style='color:#99cccc; font-size:.8rem; margin:4px 0 0 0;'>"
                        f"n={int(row['n_samples'])} | Recall={row.get('recall',0):.2f}</p></div>",
                        unsafe_allow_html=True)

            fig_f, ax_f = _dark_fig((8, max(2.5, len(sub) * 0.6)))
            bars = ax_f.barh(sub["group"], sub["auc_roc"], color="#0e6e6e",
                             edgecolor="#1a8a8a", height=0.5)
            ax_f.axvline(x=0.7, color="#f59e0b", ls="--", lw=1.5, label="Acceptable (0.70)")
            ax_f.set_xlim(0.45, 0.90)
            ax_f.set_xlabel("AUC-ROC")
            ax_f.legend(fontsize=8, facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
            ax_f.spines["top"].set_visible(False)
            ax_f.spines["right"].set_visible(False)
            _style_ax(ax_f)
            for bar, val in zip(bars, sub["auc_roc"]):
                ax_f.text(val + 0.005, bar.get_y() + bar.get_height() / 2,
                          f"{val:.3f}", va="center", color="#d4f0ed", fontsize=9)
            st.pyplot(fig_f)
            plt.close(fig_f)
            st.markdown("---")

        if summary_df is not None:
            st.markdown("#### Fairness Criteria Summary")
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.markdown("#### Disparity Gaps")
        for attr in fairness_df["sensitive_attribute"].unique():
            sub = fairness_df[fairness_df["sensitive_attribute"] == attr]
            gap = sub["auc_roc"].max() - sub["auc_roc"].min()
            best = sub.loc[sub["auc_roc"].idxmax(), "group"]
            worst = sub.loc[sub["auc_roc"].idxmin(), "group"]
            if gap > 0.1:
                st.warning(f"**{attr}**: Gap = {gap:.3f} (Best: {best}, Worst: {worst}). "
                           f"Bias mitigation may be warranted.")
            else:
                st.success(f"**{attr}**: Gap = {gap:.3f} -- within acceptable range.")
    else:
        st.warning("No fairness_metrics.csv found. Run notebook 05 first.")

# ===================================================================
# TAB 6 -- Batch Scoring
# ===================================================================
with tab_batch:
    st.markdown("### Batch Patient Scoring")
    st.markdown("Upload a CSV with patient features to score multiple patients at once.")

    with st.expander("Expected features"):
        st.code("\n".join(feature_names))

    uploaded = st.file_uploader("Upload patient CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            st.write(f"Uploaded {len(batch_df)} patients x {batch_df.shape[1]} columns")

            missing = [f for f in feature_names if f not in batch_df.columns]
            if missing:
                st.warning(f"{len(missing)} features not in CSV, filled with training medians.")

            aligned = pd.DataFrame()
            for f in feature_names:
                aligned[f] = batch_df[f].fillna(median_patient.get(f, 0.0)) \
                    if f in batch_df.columns else median_patient.get(f, 0.0)

            probs = model.predict_proba(scaler.transform(aligned))[:, 1]
            preds = (probs >= threshold).astype(int)

            results = batch_df.copy()
            results["risk_probability"] = probs
            results["prediction"] = np.where(preds == 1, "Deterioration", "Stable")
            results["threshold_used"] = threshold

            n_flag = preds.sum()
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Patients", len(results))
            c2.metric("Flagged at Risk", int(n_flag))
            c3.metric("Flag Rate", f"{n_flag / len(results) * 100:.1f}%")

            fig_h, ax_h = _dark_fig((8, 3))
            ax_h.hist(probs, bins=30, color="#0e6e6e", edgecolor="#1a8a8a", alpha=0.85)
            ax_h.axvline(x=threshold, color="#ef4444", ls="--", lw=2,
                         label=f"Threshold ({threshold:.2f})")
            ax_h.set_xlabel("Risk Probability")
            ax_h.set_ylabel("Count")
            ax_h.set_title("Risk Score Distribution", fontweight="bold")
            ax_h.legend(facecolor=_AX_BG, edgecolor="#1a5c5c", labelcolor="#d4f0ed")
            _style_ax(ax_h)
            st.pyplot(fig_h)
            plt.close(fig_h)

            st.markdown("#### Patient-Level Results")
            st.dataframe(results.sort_values("risk_probability", ascending=False),
                         use_container_width=True, hide_index=True)

            st.download_button("Download Scored Results (CSV)",
                               results.to_csv(index=False),
                               file_name="fairicu_batch_scores.csv", mime="text/csv")
        except Exception as e:
            st.error(f"Batch scoring error: {e}")
    else:
        st.info("Upload a CSV file to begin batch scoring.")

# ===================================================================
# TAB 7 -- Pipeline Overview
# ===================================================================
with tab_pipe:
    st.markdown("### ML Pipeline Architecture")
    st.markdown("End-to-end overview of the FairICU clinical prediction pipeline.")

    steps = [
        ("01 -- Exploratory Data Analysis",
         "1,536 ICU stays from eICU-CRD. Mann-Whitney U and Chi-squared tests. "
         "Vital sign, lab value, and class balance visualizations."),
        ("02 -- Preprocessing",
         "Median imputation. Correlation pruning (r > 0.95). Feature engineering: "
         "shock index, PF ratio, vital instability score, lab abnormality count. "
         "SHAP-based feature selection (top 50). StandardScaler on train. "
         "SMOTE-Tomek balancing on train only."),
        ("03 -- Model Training",
         "Optuna Bayesian optimization (50 trials/model). XGBoost, LightGBM, "
         "Random Forest, Logistic Regression, Gradient Boosting. Threshold "
         "optimization (Youden, F1, clinical). Platt calibration. "
         "Stacking and Soft Voting ensembles."),
        ("04 -- Evaluation",
         "Held-out test evaluation. Bootstrap 95% CIs. ROC, PR, calibration "
         "curves. Decision Curve Analysis. Weighted composite ranking."),
        ("05 -- Fairness Analysis",
         "Demographic parity, equalized odds, equal opportunity, predictive parity "
         "across gender, age, ethnicity. Intersectional analysis. Radar charts."),
        ("06 -- Explainability",
         "Global SHAP beeswarm and bar plots. Feature group analysis. "
         "Dependence plots. Patient case studies (TP, TN, FP)."),
    ]
    for title, desc in steps:
        st.markdown(f"<div class='pstep'><h4>{title}</h4><p>{desc}</p></div>",
                    unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("#### Dataset Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Patients", "1,536")
    c2.metric("Selected Features", str(len(feature_names)))
    c3.metric("Train Size (balanced)", "1,400")
    c4.metric("Test Size", str(len(X_test_df)))

    optuna_df = _load_csv("optuna_summary.csv")
    if optuna_df is not None:
        st.markdown("#### Hyperparameter Optimization (Optuna)")
        st.dataframe(optuna_df, use_container_width=True, hide_index=True)

    params_path = os.path.join(config.RESULTS_DIR, "best_params.json")
    if os.path.exists(params_path):
        with open(params_path) as f:
            best_params = json.load(f)
        st.markdown("#### Best Hyperparameters")
        for mname, params in best_params.items():
            with st.expander(mname):
                st.json(params)

    shap_df = _load_csv("shap_feature_importance.csv")
    if shap_df is not None:
        st.markdown("#### SHAP Feature Importance (Top 20)")
        top20 = shap_df.head(20)
        name_col = "feature" if "feature" in top20.columns else top20.columns[0]
        imp_col = [c for c in top20.columns if c != name_col]
        if imp_col:
            imp_col = imp_col[0]
            fig_imp, ax_imp = _dark_fig((8, 6))
            ax_imp.barh(top20[name_col][::-1], top20[imp_col][::-1],
                        color="#0e6e6e", edgecolor="#1a8a8a")
            ax_imp.set_xlabel("Mean |SHAP Value|")
            ax_imp.set_title("SHAP Feature Importance", fontweight="bold")
            _style_ax(ax_imp)
            st.pyplot(fig_imp)
            plt.close(fig_imp)
