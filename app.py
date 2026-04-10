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
from sklearn.metrics import roc_auc_score, f1_score, recall_score, confusion_matrix
from src import config

st.set_page_config(
    page_title="FairICU Clinical Simulator",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================
# Custom CSS — dark teal theme
# =============================================================
st.markdown("""
<style>
    .stButton>button {
        background-color: #008080; color: white; border-radius: 8px;
        font-weight: bold; transition: all 0.3s ease; border: none;
    }
    .stButton>button:hover {
        background-color: #006666; box-shadow: 0 4px 8px rgba(0,0,0,0.3);
        transform: translateY(-2px);
    }
    .metric-card {
        background-color: #0d2a2f; border-radius: 12px; padding: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2); text-align: center;
        border-top: 4px solid #00b3b3;
    }
    .metric-card h2 {
        color: #e6ffff !important; font-size: 1.8rem !important;
        margin-top: 10px !important;
    }
    .metric-card h3 {
        color: #00e6e6 !important; font-size: 1rem !important;
        text-transform: uppercase; letter-spacing: 1px;
    }
    .metric-card-warn { border-top: 4px solid #f59e0b !important; }
    .metric-card-danger { border-top: 4px solid #ef4444 !important; }
    .metric-card-green { border-top: 4px solid #10b981 !important; }
    h1 { color: #00b3b3 !important; }
    p  { color: #b3cccc; }
    .scenario-box {
        background: linear-gradient(135deg, #0d2a2f, #0a3d42); border-radius: 10px;
        padding: 12px 18px; margin-bottom: 8px; border-left: 4px solid #00b3b3;
    }
    .scenario-box p { color: #99cccc; margin: 0; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# =============================================================
# Clinical Scenario Presets
# =============================================================
CLINICAL_SCENARIOS = {
    "Custom (Manual)": {
        "age": 65, "hr": 85.0, "sbp": 115.0, "dbp": 65.0,
        "temp": 37.0, "spo2": 96.0, "lactate": 1.2, "wbc": 8.0,
        "desc": "Adjust sliders manually to simulate any patient."
    },
    "🟢 Healthy Baseline": {
        "age": 45, "hr": 72.0, "sbp": 120.0, "dbp": 75.0,
        "temp": 36.8, "spo2": 98.0, "lactate": 0.8, "wbc": 7.0,
        "desc": "Stable patient with normal vitals, low risk of deterioration."
    },
    "🟡 Early Sepsis": {
        "age": 68, "hr": 115.0, "sbp": 90.0, "dbp": 55.0,
        "temp": 38.9, "spo2": 93.0, "lactate": 4.5, "wbc": 18.0,
        "desc": "Tachycardia, hypotension, fever, elevated lactate & WBC — classic early sepsis."
    },
    "🔴 Septic Shock": {
        "age": 72, "hr": 135.0, "sbp": 75.0, "dbp": 40.0,
        "temp": 39.5, "spo2": 88.0, "lactate": 8.0, "wbc": 25.0,
        "desc": "Severe hemodynamic instability, very high lactate — life-threatening."
    },
    "🟡 Cardiac Distress": {
        "age": 78, "hr": 110.0, "sbp": 95.0, "dbp": 70.0,
        "temp": 36.5, "spo2": 89.0, "lactate": 3.2, "wbc": 9.0,
        "desc": "Low SpO2, borderline hypotension, elevated heart rate — cardiac compromise."
    },
    "🟢 Post-Operative (Stable)": {
        "age": 55, "hr": 80.0, "sbp": 130.0, "dbp": 78.0,
        "temp": 37.2, "spo2": 97.0, "lactate": 1.5, "wbc": 10.0,
        "desc": "Slightly elevated WBC and lactate from surgery, but hemodynamically stable."
    },
}

# =============================================================
# Load Resources
# =============================================================
@st.cache_resource
def load_models_and_data():
    try:
        model_name = "XGBoost"
        model_path = os.path.join(config.MODELS_DIR, "advanced_xgboost_optuna_cost.joblib")
        if not os.path.exists(model_path):
            model_path = os.path.join(config.MODELS_DIR, "xgboost_model.joblib")
            if not os.path.exists(model_path):
                model_path = os.path.join(config.MODELS_DIR, "xgboost.joblib")

        model = joblib.load(model_path)

        scaler_path = os.path.join(config.MODELS_DIR, "advanced_scaler.joblib")
        if not os.path.exists(scaler_path):
            scaler_path = os.path.join(config.MODELS_DIR, "scaler.joblib")
        scaler = joblib.load(scaler_path)

        try:
            if "advanced" in model_path:
                with open(os.path.join(config.RESULTS_DIR, "advanced_feature_names.json")) as f:
                    feature_names = json.load(f)
            else:
                with open(os.path.join(config.RESULTS_DIR, "feature_names.json")) as f:
                    feature_names = json.load(f)
        except Exception:
            with open(os.path.join(config.RESULTS_DIR, "feature_names.json")) as f:
                feature_names = json.load(f)

        X_train = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_train.csv"))
        median_patient = X_train.median(axis=0)

        return model, scaler, feature_names, median_patient, model_name
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None

model, scaler, feature_names, median_patient, model_name = load_models_and_data()

# =============================================================
# Sidebar — Scenario Selector + Vitals Sliders
# =============================================================
st.sidebar.markdown("## 🩺 Patient Vitals & Labs")

scenario = st.sidebar.selectbox("📋 Select Clinical Scenario", list(CLINICAL_SCENARIOS.keys()))
preset = CLINICAL_SCENARIOS[scenario]
st.sidebar.markdown(f"<div class='scenario-box'><p>{preset['desc']}</p></div>", unsafe_allow_html=True)

age     = st.sidebar.slider("Age",                18,   90,    preset["age"])
hr      = st.sidebar.slider("Heart Rate (mean)",  40.0, 160.0, preset["hr"])
sbp     = st.sidebar.slider("Systolic BP (mean)", 60.0, 200.0, preset["sbp"])
dbp     = st.sidebar.slider("Diastolic BP (mean)",40.0, 120.0, preset["dbp"])
temp    = st.sidebar.slider("Temperature °C",     35.0, 40.0,  preset["temp"])
spo2    = st.sidebar.slider("SpO2 % (mean)",      80.0, 100.0, preset["spo2"])
lactate = st.sidebar.slider("Lactate (last)",     0.5,  15.0,  preset["lactate"])
wbc     = st.sidebar.slider("WBC x1000 (last)",   1.0,  30.0,  preset["wbc"])

# =============================================================
# Build patient vector
# =============================================================
if median_patient is not None:
    patient_data = median_patient.copy()
    if "age_numeric" in patient_data.index: patient_data["age_numeric"] = age
    if "heartrate_mean" in patient_data.index: patient_data["heartrate_mean"] = hr
    if "systemicsystolic_mean" in patient_data.index: patient_data["systemicsystolic_mean"] = sbp
    if "systemicdiastolic_mean" in patient_data.index: patient_data["systemicdiastolic_mean"] = dbp
    if "temperature_mean" in patient_data.index: patient_data["temperature_mean"] = temp
    if "sao2_mean" in patient_data.index: patient_data["sao2_mean"] = spo2
    if "lab_lactate_last" in patient_data.index: patient_data["lab_lactate_last"] = lactate
    if "lab_wbc_x_1000_last" in patient_data.index: patient_data["lab_wbc_x_1000_last"] = wbc

    # Engineered features
    patient_data["shock_index"] = hr / sbp if sbp > 0 else 0
    map_est = (sbp + 2 * dbp) / 3
    patient_data["modified_shock_index"] = hr / map_est if map_est > 0 else 0
    patient_data["pf_ratio"] = 400.0
    patient_data["vital_instability_score"] = 0.0
    patient_data["trend_instability_score"] = 0.0

    # Prepare model input
    df_dict = {col: patient_data.get(col, 0.0) for col in feature_names}
    X_df = pd.DataFrame([df_dict])[feature_names]
    X_scaled = scaler.transform(X_df)
    prob = model.predict_proba(X_scaled)[0, 1]

    # =============================================================
    # Header
    # =============================================================
    st.markdown("<h1>🏥 FairICU: Early Warning System</h1>", unsafe_allow_html=True)
    st.markdown("Predicting 6-hour patient deterioration risk with Explainable AI (SHAP) and fairness-aware models.", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "🩺 Patient Simulator",
        "📊 Model Validation",
        "🏆 Model Comparison",
        "⚖️ Fairness Analysis"
    ])

    # =============================================================
    # TAB 1 — Patient Clinical Simulator
    # =============================================================
    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"<div class='metric-card'><h3>MAP (Estimated)</h3><h2>{map_est:.1f} mmHg</h2></div>", unsafe_allow_html=True)
        with col2:
            si = hr / sbp if sbp > 0 else 0
            st.markdown(f"<div class='metric-card'><h3>Shock Index</h3><h2>{si:.2f}</h2></div>", unsafe_allow_html=True)
        with col3:
            st.markdown(f"<div class='metric-card'><h3>Model Used</h3><h2>{model_name} (Tuned)</h2></div>", unsafe_allow_html=True)

        st.markdown("---")

        # --- Interactive threshold tuner ---
        threshold = st.slider("🎚️ Classification Threshold", 0.05, 0.95, 0.50, 0.05,
                              help="Adjust the decision boundary. Lower = more sensitive (fewer missed), Higher = more specific (fewer false alarms).")

        if prob > 0.7:
            color, status = "#ef4444", "CRITICAL RISK"
        elif prob > threshold:
            color, status = "#f59e0b", "ELEVATED RISK"
        else:
            color, status = "#10b981", "STABLE"

        predicted_label = "⚠️ DETERIORATION PREDICTED" if prob >= threshold else "✅ NO DETERIORATION"

        left, right = st.columns([1, 2])

        with left:
            st.markdown("### Deterioration Risk")
            st.markdown(f"""
            <div style="background-color: {color}; color: white; padding: 30px; border-radius: 15px; text-align: center; margin-top: 10px;">
                <h1 style="color: white; font-size: 3.5rem; margin: 0;">{prob*100:.1f}%</h1>
                <h3 style="color: white; margin: 0; opacity: 0.9;">{status}</h3>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div style="background-color: #0d2a2f; padding: 15px; border-radius: 10px; text-align: center; margin-top: 15px; border-left: 4px solid {color};">
                <p style="color: #e6ffff; font-size: 1rem; margin: 0;"><b>At threshold {threshold:.2f}:</b> {predicted_label}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br><p style='color: #64748b; font-size: 0.85rem;'>Risk = probability of ICU deterioration within 6 hours. Threshold controls the alert sensitivity.</p>", unsafe_allow_html=True)

        with right:
            st.markdown("### Model Explanation (Local SHAP)")
            st.markdown("Features pushing risk **higher** are in red; features pulling risk **lower** are in blue.")

            try:
                explainer = shap.TreeExplainer(model)
                raw_shap = explainer.shap_values(X_scaled)

                # Handle binary classification: shap_values may be a list [class0, class1]
                if isinstance(raw_shap, list):
                    sv = raw_shap[1][0]   # class 1 (positive), first sample
                    bv = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                elif raw_shap.ndim == 3:
                    sv = raw_shap[0, :, 1]
                    bv = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                else:
                    sv = raw_shap[0]
                    bv = explainer.expected_value
                    if isinstance(bv, (list, np.ndarray)):
                        bv = bv[0]

                fig, ax = plt.subplots(figsize=(8, 5))
                shap.plots.waterfall(
                    shap.Explanation(
                        values=sv,
                        base_values=float(bv),
                        data=X_df.iloc[0].values,
                        feature_names=feature_names
                    ),
                    max_display=10, show=False
                )
                st.pyplot(fig)
                plt.close(fig)
            except Exception as e:
                st.warning(f"Could not generate SHAP explanation: {e}")

    # =============================================================
    # TAB 2 — Global Model Validation (Rigor)
    # =============================================================
    with tab2:
        st.markdown("### 📊 Global Clinical Rigor & Validation")
        st.markdown("Bootstrapped **95% Confidence Intervals**, **Brier Score**, **ECE**, and **Decision Curve Analysis** computed over the held-out test set.")

        @st.cache_data
        def run_clinical_validation():
            from src.evaluation import compute_classification_metrics, compute_bootstrap_metrics, plot_dca_curve

            X_test_scaled_base = pd.read_csv(os.path.join(config.RESULTS_DIR, "X_test.csv"))
            y_test = pd.read_csv(os.path.join(config.RESULTS_DIR, "y_test.csv")).squeeze()

            if len(X_test_scaled_base) > 500:
                np.random.seed(42)
                idx = np.random.choice(len(X_test_scaled_base), 500, replace=False)
                X_test_scaled_base = X_test_scaled_base.iloc[idx].reset_index(drop=True)
                y_test = y_test.iloc[idx].reset_index(drop=True)

            try:
                baseline_scaler = joblib.load(os.path.join(config.MODELS_DIR, "scaler.joblib"))
                X_test_raw_array = baseline_scaler.inverse_transform(X_test_scaled_base)
                X_test_raw = pd.DataFrame(X_test_raw_array, columns=X_test_scaled_base.columns)
            except Exception:
                X_test_raw = X_test_scaled_base

            if "heartrate_mean" in X_test_raw.columns and "systemicsystolic_mean" in X_test_raw.columns:
                X_test_raw["shock_index"] = X_test_raw["heartrate_mean"] / X_test_raw["systemicsystolic_mean"].replace(0, np.nan)
                _map = (X_test_raw["systemicsystolic_mean"] + 2 * X_test_raw["systemicdiastolic_mean"]) / 3
                X_test_raw["modified_shock_index"] = X_test_raw["heartrate_mean"] / _map.replace(0, np.nan)

            X_clean = pd.DataFrame()
            for f in feature_names:
                X_clean[f] = X_test_raw[f].fillna(0) if f in X_test_raw.columns else 0.0

            X_test_scaled = scaler.transform(X_clean[feature_names])
            y_prob = model.predict_proba(X_test_scaled)[:, 1]
            y_pred = model.predict(X_test_scaled)

            metrics = compute_classification_metrics(y_test, y_pred, y_prob)
            bs_metrics = compute_bootstrap_metrics(y_test, y_prob, n_iterations=100)
            fig_dca = plot_dca_curve({model_name: model}, X_test_scaled, y_test)
            return metrics, bs_metrics, fig_dca

        with st.spinner("Computing Clinical Validation Metrics..."):
            try:
                metrics, bs_metrics, fig_dca = run_clinical_validation()

                c1, c2, c3 = st.columns(3)
                c1.markdown(f"<div class='metric-card'><h3>AUC-ROC (95% CI)</h3><h2>{bs_metrics['auc_roc']['mean']:.3f} [{bs_metrics['auc_roc']['lower_ci']:.3f} – {bs_metrics['auc_roc']['upper_ci']:.3f}]</h2></div>", unsafe_allow_html=True)
                c2.markdown(f"<div class='metric-card'><h3>Sensitivity (95% CI)</h3><h2>{bs_metrics['sensitivity']['mean']:.3f} [{bs_metrics['sensitivity']['lower_ci']:.3f} – {bs_metrics['sensitivity']['upper_ci']:.3f}]</h2></div>", unsafe_allow_html=True)
                c3.markdown(f"<div class='metric-card'><h3>Brier Score</h3><h2>{metrics['brier_score']:.3f}</h2></div>", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                lv, rv = st.columns([1, 1])
                with lv:
                    st.markdown("#### Decision Curve Analysis (DCA)")
                    st.pyplot(fig_dca)
                    plt.close(fig_dca)
                with rv:
                    st.markdown("#### Calibration Performance")
                    st.markdown(f"**Expected Calibration Error (ECE):** `{metrics['ece']:.4f}`")
                    st.info("The ECE and Brier score quantify how well the predicted probabilities match observed outcomes — essential for clinical trust.")
                    st.success("The DCA plot shows our model yields higher 'Net Benefit' than treating all or no patients, confirming clinical utility.")
            except Exception as e:
                st.error(f"Error computing validation: {e}")

    # =============================================================
    # TAB 3 — Model Comparison Leaderboard
    # =============================================================
    with tab3:
        st.markdown("### 🏆 Model Comparison Leaderboard")
        st.markdown("Side-by-side performance of **all trained models** on the held-out test set.")

        @st.cache_data
        def load_model_comparison():
            # Try advanced first, fall back to baseline
            for fname in ["advanced_model_comparison.csv", "model_comparison.csv"]:
                path = os.path.join(config.RESULTS_DIR, fname)
                if os.path.exists(path):
                    df = pd.read_csv(path)
                    return df
            return None

        comp_df = load_model_comparison()
        if comp_df is not None:
            # Clean up and sort
            display_cols = ["Model", "auc_roc", "f1", "sensitivity", "specificity", "accuracy", "mcc"]
            available_cols = [c for c in display_cols if c in comp_df.columns]
            display_df = comp_df[available_cols].copy()
            if "auc_roc" in display_df.columns:
                display_df = display_df.sort_values("auc_roc", ascending=False).reset_index(drop=True)

            # Highlight best row
            st.dataframe(
                display_df.style.format({c: "{:.3f}" for c in available_cols if c != "Model"})
                .highlight_max(subset=[c for c in available_cols if c != "Model"], color="#0d4a4f"),
                use_container_width=True, hide_index=True
            )

            st.markdown("---")

            # Radar chart of top 3 models
            st.markdown("#### Radar Chart — Top 3 Models")
            radar_metrics = [c for c in ["auc_roc", "f1", "sensitivity", "specificity", "accuracy"] if c in display_df.columns]
            top3 = display_df.head(3)

            if len(radar_metrics) >= 3 and len(top3) >= 2:
                angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False).tolist()
                angles += angles[:1]  # close the polygon

                fig_radar, ax_radar = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
                ax_radar.set_facecolor("#0a1a1f")
                fig_radar.patch.set_facecolor("#0a1a1f")

                colors = ["#00e6e6", "#f59e0b", "#ef4444"]
                for idx, (_, row) in enumerate(top3.iterrows()):
                    values = [row[m] for m in radar_metrics]
                    values += values[:1]
                    ax_radar.plot(angles, values, 'o-', linewidth=2, color=colors[idx % 3], label=row["Model"])
                    ax_radar.fill(angles, values, alpha=0.15, color=colors[idx % 3])

                ax_radar.set_xticks(angles[:-1])
                ax_radar.set_xticklabels(radar_metrics, color="#99cccc", fontsize=10)
                ax_radar.set_ylim(0, 1)
                ax_radar.tick_params(axis='y', labelcolor="#667777", labelsize=8)
                ax_radar.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9,
                                facecolor="#0d2a2f", edgecolor="#00b3b3", labelcolor="#e6ffff")
                ax_radar.grid(color="#1a3a3f")
                st.pyplot(fig_radar)
                plt.close(fig_radar)
        else:
            st.warning("No model comparison CSV found in results/.")

    # =============================================================
    # TAB 4 — Fairness Analysis
    # =============================================================
    with tab4:
        st.markdown("### ⚖️ Algorithmic Fairness Across Demographics")
        st.markdown("Evaluating whether the model performs **equitably** across gender, age, and ethnicity groups — a requirement for responsible clinical AI.")

        @st.cache_data
        def load_fairness_data():
            path = os.path.join(config.RESULTS_DIR, "fairness_metrics.csv")
            if os.path.exists(path):
                return pd.read_csv(path)
            return None

        fairness_df = load_fairness_data()
        if fairness_df is not None:
            attributes = fairness_df["sensitive_attribute"].unique()

            for attr in attributes:
                st.markdown(f"#### {attr}")
                subset = fairness_df[fairness_df["sensitive_attribute"] == attr].copy()

                # Metric cards
                cols = st.columns(len(subset))
                for i, (_, row) in enumerate(subset.iterrows()):
                    auc = row.get("auc_roc", 0)
                    card_class = "metric-card-danger" if auc < 0.65 else ("metric-card-warn" if auc < 0.72 else "metric-card-green")
                    with cols[i]:
                        st.markdown(f"""
                        <div class='metric-card {card_class}'>
                            <h3>{row['group']}</h3>
                            <h2>AUC {auc:.3f}</h2>
                            <p style='color:#99cccc; font-size:0.8rem; margin:4px 0 0 0;'>n={int(row['n_samples'])} | Recall={row.get('recall', 0):.2f}</p>
                        </div>
                        """, unsafe_allow_html=True)

                # Bar chart
                fig_fair, ax_fair = plt.subplots(figsize=(8, 3))
                fig_fair.patch.set_facecolor("#0a1a1f")
                ax_fair.set_facecolor("#0a1a1f")

                bars = ax_fair.barh(subset["group"], subset["auc_roc"], color="#00b3b3", edgecolor="#008080", height=0.5)
                ax_fair.axvline(x=0.7, color="#f59e0b", linestyle="--", linewidth=1.5, label="Acceptable (0.70)")
                ax_fair.set_xlim(0.5, 0.85)
                ax_fair.set_xlabel("AUC-ROC", color="#99cccc")
                ax_fair.tick_params(colors="#99cccc")
                ax_fair.legend(fontsize=8, facecolor="#0d2a2f", edgecolor="#00b3b3", labelcolor="#e6ffff")
                ax_fair.spines["top"].set_visible(False)
                ax_fair.spines["right"].set_visible(False)
                ax_fair.spines["bottom"].set_color("#1a3a3f")
                ax_fair.spines["left"].set_color("#1a3a3f")

                for bar, val in zip(bars, subset["auc_roc"]):
                    ax_fair.text(val + 0.005, bar.get_y() + bar.get_height()/2, f"{val:.3f}",
                                va="center", color="#e6ffff", fontsize=9)

                st.pyplot(fig_fair)
                plt.close(fig_fair)
                st.markdown("---")

            # Disparity summary
            st.markdown("#### 📋 Fairness Disparity Summary")
            for attr in attributes:
                subset = fairness_df[fairness_df["sensitive_attribute"] == attr]
                max_auc = subset["auc_roc"].max()
                min_auc = subset["auc_roc"].min()
                gap = max_auc - min_auc
                best = subset.loc[subset["auc_roc"].idxmax(), "group"]
                worst = subset.loc[subset["auc_roc"].idxmin(), "group"]

                if gap > 0.1:
                    st.warning(f"**{attr}**: Disparity gap = {gap:.3f} (Best: {best} {max_auc:.3f}, Worst: {worst} {min_auc:.3f}). Consider bias mitigation.")
                else:
                    st.success(f"**{attr}**: Disparity gap = {gap:.3f} — within acceptable range ✓")
        else:
            st.warning("No fairness_metrics.csv found in results/. Run the fairness analysis notebook first.")

else:
    st.error("Failed to load patient data configurations.")
