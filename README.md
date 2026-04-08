# FairICU — Fairness-Aware Explainable Early Warning System for ICU Patient Deterioration

## Overview

This project predicts **ICU patient deterioration within 6 hours** using machine learning on the eICU Collaborative Research Database. Beyond standard classification, we incorporate **fairness analysis**, **explainability (SHAP)**, **cost-sensitive learning**, and **Bayesian hyperparameter optimization**.

## Key Results

| Metric | Baseline Best | Advanced Best |
|--------|:---:|:---:|
| **AUC-ROC** | 0.743 | 0.735 |
| **F1 Score** | 0.760 | **0.787** |
| **Sensitivity** | 79.1% | **96.2%** |

> Advanced models deliberately trade some AUC for dramatically higher sensitivity — the clinically correct choice for an early warning system.

## Project Structure

```
ICU/
├── dataset/                          # eICU data files
│   ├── eicu_deterioration_final.csv
│   ├── eicu_deterioration_ml_ready.csv
│   └── eicu_fairness_data.csv
│
├── src/                              # Shared Python utilities
│   ├── config.py                     # Constants, paths, color palettes
│   ├── data_loader.py                # Data loading & splitting
│   ├── preprocessing.py              # Imputation, scaling, SMOTE
│   ├── evaluation.py                 # Metrics & comparison plots
│   ├── fairness.py                   # Fairness metrics & bias analysis
│   ├── visualization.py              # Plot theme & reusable charts
│   └── explainability.py             # SHAP wrapper functions
│
├── notebooks/                        # Jupyter notebooks
│   ├── 01_eda.ipynb                  # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb        # Data Preprocessing
│   ├── 03_model_training.ipynb       # Baseline Model Training
│   ├── 03b_advanced_training.ipynb   # Advanced Techniques
│   ├── 04_evaluation.ipynb           # Model Evaluation
│   ├── 05_fairness_analysis.ipynb    # Fairness Analysis
│   ├── 06_explainability.ipynb       # SHAP Explainability
│   └── 07_final_report.ipynb        # Final Summary Report
│
├── models/                           # Saved trained models (.joblib)
├── results/                          # CSV outputs & metrics
├── figures/                          # Generated plots
│   ├── eda/                          # 16 plots
│   ├── preprocessing/                # 9 plots
│   ├── evaluation/                   # 5 plots
│   ├── fairness/                     # 11 plots
│   ├── explainability/               # 11 plots
│   └── advanced/                     # 9 plots
└── README.md
```

## Techniques Applied

### Baseline (Notebook 03)
- Logistic Regression, Random Forest, XGBoost, LightGBM, SVM
- Voting & Stacking Ensembles
- 5-fold Stratified Cross-Validation
- SMOTE-Tomek class balancing

### Advanced (Notebook 03b)
- **Feature Engineering**: Shock Index, Vital Instability Score, Lab Abnormality Count, PF Ratio, BUN/Creatinine Ratio
- **SHAP-based Feature Selection**: 144 → 50 features
- **Cost-Sensitive Learning**: 3x penalty for missed deterioration
- **Optuna Bayesian Optimization**: 50 trials per model
- **Threshold Optimization**: Youden's J, F1-optimal, Clinical (sensitivity ≥ 85%)
- **Probability Calibration**: Platt scaling

### Fairness Analysis (Notebook 05)
- Demographic Parity, Equalized Odds, Equal Opportunity, Predictive Parity
- Analysis across gender, age group, and ethnicity
- Intersectional analysis (gender × age)

### Explainability (Notebook 06)
- SHAP beeswarm and bar plots
- Individual patient waterfall explanations
- Feature group importance analysis

## Dataset

**Source**: eICU Collaborative Research Database (Demo v2.0.1) — [PhysioNet](https://physionet.org)

| Property | Value |
|----------|-------|
| ICU Stays | 1,536 |
| Features | 133 original + 11 engineered |
| Target | Deterioration within 6 hours |
| Class Split | 59.2% deteriorated / 40.8% stable |

## Requirements

```
python >= 3.10
pandas, numpy, scikit-learn, matplotlib, seaborn
xgboost, lightgbm, shap, imbalanced-learn, optuna, joblib
```

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm shap imbalanced-learn optuna
   ```

2. Launch Jupyter:
   ```bash
   cd ICU
   jupyter notebook
   ```

3. Run notebooks in order: `01` → `02` → `03` → `03b` → `04` → `05` → `06` → `07`

## License

This project uses the eICU-CRD Demo dataset, which is freely available on PhysioNet under the PhysioNet Credentialed Health Data License.
