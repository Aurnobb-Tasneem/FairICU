# Standard Libraries
import sys
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Suppress non-critical warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Project modules
sys.path.insert(0, '..')
from src import config, data_loader, visualization

# Apply project-wide plot style
visualization.set_plot_style()

# Create output directory for EDA figures
EDA_FIG_DIR = os.path.join(config.FIGURES_DIR, 'eda')
os.makedirs(EDA_FIG_DIR, exist_ok=True)

print(f"Project root:  {config.PROJECT_ROOT}")
print(f"Figures dir:   {EDA_FIG_DIR}")
print(f"Random seed:   {config.RANDOM_SEED}")
print("\n✅ Setup complete!")

# --- NEW CELL ---

# Load the ML-ready dataset
df = data_loader.load_ml_data()

print(f"\n{'='*60}")
print(f"  DATASET DIMENSIONS")
print(f"{'='*60}")
print(f"  Rows (patients):     {df.shape[0]:,}")
print(f"  Columns (features):  {df.shape[1]:,}")
print(f"  Target column:       {config.TARGET_COL}")
print(f"{'='*60}")

# --- NEW CELL ---

# Data types breakdown
print("\n📋 Data Types Summary:")
print("-" * 40)
dtype_counts = df.dtypes.value_counts()
for dtype, count in dtype_counts.items():
    print(f"  {str(dtype):20s} → {count:3d} columns")
print(f"  {'TOTAL':20s} → {df.shape[1]:3d} columns")

# --- NEW CELL ---

# First few rows
print("\n🔍 First 5 Rows:")
df.head()

# --- NEW CELL ---

# Descriptive statistics
print("\n📈 Descriptive Statistics:")
df.describe().round(2)

# --- NEW CELL ---

# Memory usage
print("\n💾 Memory Usage:")
print("-" * 40)
mem_usage = df.memory_usage(deep=True)
total_mb = mem_usage.sum() / (1024 ** 2)
print(f"  Total memory: {total_mb:.2f} MB")
print(f"  Avg per column: {total_mb / df.shape[1] * 1024:.1f} KB")
print(f"  Avg per row: {mem_usage.sum() / df.shape[0]:.0f} bytes")

# Feature groups breakdown
print("\n🗂️  Feature Groups:")
print("-" * 40)
groups = data_loader.get_feature_groups(df)

# --- NEW CELL ---

# Missing values summary
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct
}).sort_values('Missing Count', ascending=False)

# Show features with missing values (if any)
has_missing = missing_df[missing_df['Missing Count'] > 0]
if len(has_missing) > 0:
    print(f"\n⚠️  {len(has_missing)} features have missing values:\n")
    display(has_missing)
else:
    print("\n✅ No missing values in the dataset!")

print(f"\nTotal cells: {df.shape[0] * df.shape[1]:,}")
print(f"Missing cells: {missing.sum():,}")
print(f"Completeness: {(1 - missing.sum() / (df.shape[0] * df.shape[1])) * 100:.2f}%")

# --- NEW CELL ---

# Missing values heatmap
fig = visualization.plot_missing_values_heatmap(
    df,
    save_path=os.path.join(EDA_FIG_DIR, 'missing_values_heatmap.png')
)
plt.show()

# --- NEW CELL ---

# Target distribution statistics
target = df[config.TARGET_COL]
print("\n🎯 Target Variable Analysis:")
print("=" * 50)
for val, label in config.CLASS_LABELS.items():
    count = (target == val).sum()
    pct = count / len(target) * 100
    print(f"  {label:15s} (class {val}):  {count:,} patients  ({pct:.1f}%)")

# Imbalance ratio
majority = target.value_counts().max()
minority = target.value_counts().min()
print(f"\n  Imbalance ratio: {majority/minority:.2f}:1")
print(f"  Majority class: {config.CLASS_LABELS[target.value_counts().idxmax()]}")

# --- NEW CELL ---

# Donut chart of class distribution
fig = visualization.plot_class_distribution(
    target,
    title='Target Class Distribution — ICU Patient Deterioration',
    save_path=os.path.join(EDA_FIG_DIR, 'target_distribution.png')
)
plt.show()

# --- NEW CELL ---

vital_cols = ['heartrate_mean', 'systemicsystolic_mean', 'sao2_mean', 
              'respiration_mean', 'temperature_mean']

# Summary statistics by class
print("\n💓 Vital Signs — Mean Values by Outcome:")
print("=" * 70)
vital_summary = df.groupby(config.TARGET_COL)[vital_cols].agg(['mean', 'std']).round(2)
vital_summary.index = vital_summary.index.map(config.CLASS_LABELS)
display(vital_summary)

# --- NEW CELL ---

# Distribution plots for each vital sign
for col in vital_cols:
    # Create a clean display name
    display_name = col.replace('_', ' ').title()
    
    fig = visualization.plot_distribution(
        df, column=col,
        hue=config.TARGET_COL,
        title=f'Distribution of {display_name} by Deterioration Status',
        save_path=os.path.join(EDA_FIG_DIR, f'vital_{col}.png')
    )
    plt.show()
    plt.close(fig)

# --- NEW CELL ---

lab_cols = ['lab_potassium_mean', 'lab_sodium_mean', 'lab_glucose_mean',
            'lab_creatinine_mean', 'lab_lactate_mean']

# Summary statistics by class
print("\n🧪 Lab Values — Mean Values by Outcome:")
print("=" * 70)
lab_summary = df.groupby(config.TARGET_COL)[lab_cols].agg(['mean', 'std']).round(2)
lab_summary.index = lab_summary.index.map(config.CLASS_LABELS)
display(lab_summary)

# --- NEW CELL ---

# Distribution plots for each lab value
for col in lab_cols:
    display_name = col.replace('lab_', '').replace('_', ' ').title()
    
    fig = visualization.plot_distribution(
        df, column=col,
        hue=config.TARGET_COL,
        title=f'Distribution of {display_name} by Deterioration Status',
        save_path=os.path.join(EDA_FIG_DIR, f'lab_{col}.png')
    )
    plt.show()
    plt.close(fig)

# --- NEW CELL ---

# Top features correlated with the target
corr_with_target = df.corr()[config.TARGET_COL].drop(config.TARGET_COL).abs().sort_values(ascending=False)

print("\n🔗 Top 25 Features Most Correlated with Target:")
print("=" * 55)
for i, (feat, corr) in enumerate(corr_with_target.head(25).items(), 1):
    # Get the actual (signed) correlation
    signed_corr = df.corr()[config.TARGET_COL][feat]
    direction = '↑' if signed_corr > 0 else '↓'
    bar = '█' * int(abs(corr) * 40)
    print(f"  {i:2d}. {feat:35s} {direction} {signed_corr:+.4f}  {bar}")

# --- NEW CELL ---

# Correlation heatmap — top 25 features + target
fig = visualization.plot_correlation_heatmap(
    df,
    title='Correlation Heatmap — Top 25 Features by Target Correlation',
    top_n=25,
    target_col=config.TARGET_COL,
    save_path=os.path.join(EDA_FIG_DIR, 'correlation_heatmap_top25.png')
)
plt.show()

# --- NEW CELL ---

# === Gender vs. Deterioration Rate ===
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Gender
gender_labels = {0: 'Female', 1: 'Male'}
gender_detr = df.groupby('gender_numeric')[config.TARGET_COL].mean() * 100
gender_counts = df.groupby('gender_numeric')[config.TARGET_COL].count()

bars = axes[0].bar(
    [gender_labels.get(g, str(g)) for g in gender_detr.index],
    gender_detr.values,
    color=[config.COLOR_PALETTE['negative'], config.COLOR_PALETTE['primary']],
    edgecolor='white', linewidth=1.5, width=0.5
)
for bar, count in zip(bars, gender_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'n={count:,}', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes[0].set_title('Deterioration Rate by Gender', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Deterioration Rate (%)', fontsize=12)
axes[0].set_ylim(0, 100)

# Age bins
age_bins = [0, 30, 45, 60, 75, 100]
age_labels_list = ['18-30', '31-45', '46-60', '61-75', '76+']  
df['age_bin'] = pd.cut(df['age_numeric'], bins=age_bins, labels=age_labels_list, right=True)

age_detr = df.groupby('age_bin', observed=True)[config.TARGET_COL].mean() * 100
age_counts = df.groupby('age_bin', observed=True)[config.TARGET_COL].count()

bars = axes[1].bar(
    age_detr.index.astype(str), age_detr.values,
    color=sns.color_palette('viridis', n_colors=len(age_detr)),
    edgecolor='white', linewidth=1.5, width=0.6
)
for bar, count in zip(bars, age_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'n={count:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[1].set_title('Deterioration Rate by Age Group', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Deterioration Rate (%)', fontsize=12)
axes[1].set_xlabel('Age Group', fontsize=12)
axes[1].set_ylim(0, 100)

# Ethnicity
eth_detr = df.groupby('ethnicity_encoded')[config.TARGET_COL].mean() * 100
eth_counts = df.groupby('ethnicity_encoded')[config.TARGET_COL].count()
eth_order = eth_detr.sort_values(ascending=False)

bars = axes[2].bar(
    [f'Group {int(e)}' for e in eth_order.index], eth_order.values,
    color=sns.color_palette('magma', n_colors=len(eth_order)),
    edgecolor='white', linewidth=1.5, width=0.6
)
for bar, e_idx in zip(bars, eth_order.index):
    count = eth_counts[e_idx]
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'n={count:,}', ha='center', va='bottom', fontsize=9, fontweight='bold')
axes[2].set_title('Deterioration Rate by Ethnicity Group', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Deterioration Rate (%)', fontsize=12)
axes[2].set_xlabel('Ethnicity (Encoded)', fontsize=12)
axes[2].set_ylim(0, 100)
axes[2].tick_params(axis='x', rotation=45)

plt.suptitle('Demographics & Deterioration Rates', fontsize=18, fontweight='bold', y=1.03)
plt.tight_layout()

fig.savefig(os.path.join(EDA_FIG_DIR, 'demographics_breakdown.png'),
            dpi=config.FIGURE_DPI, bbox_inches='tight')
plt.show()

# Clean up temporary column
df.drop(columns=['age_bin'], inplace=True)

# --- NEW CELL ---

# Detailed demographics table
print("\n👥 Demographics Summary:")
print("=" * 60)

print(f"\n  Gender Distribution:")
for g, label in gender_labels.items():
    n = (df['gender_numeric'] == g).sum()
    detr = df[df['gender_numeric'] == g][config.TARGET_COL].mean() * 100
    print(f"    {label:10s}:  {n:5,} patients  |  Deterioration rate: {detr:.1f}%")

print(f"\n  Age: mean = {df['age_numeric'].mean():.1f}, "
      f"std = {df['age_numeric'].std():.1f}, "
      f"range = [{df['age_numeric'].min():.0f}, {df['age_numeric'].max():.0f}]")

print(f"\n  Ethnicity Groups: {df['ethnicity_encoded'].nunique()} unique encoded values")

# --- NEW CELL ---

# Select top 12 features by absolute correlation with target
top12_features = corr_with_target.head(12).index.tolist()

print("\n📦 Top 12 Features for Boxplot Analysis:")
for i, feat in enumerate(top12_features, 1):
    print(f"  {i:2d}. {feat}")

# --- NEW CELL ---

# Boxplot grid — top 12 features by target class
fig = visualization.plot_boxplot_grid(
    df, columns=top12_features,
    hue=config.TARGET_COL,
    ncols=3,
    save_path=os.path.join(EDA_FIG_DIR, 'boxplot_top12_features.png')
)
plt.show()

# --- NEW CELL ---

# Perform Mann-Whitney U tests on top features
stable = df[df[config.TARGET_COL] == 0]
deteriorated = df[df[config.TARGET_COL] == 1]

# Test on top 20 features by correlation
test_features = corr_with_target.head(20).index.tolist()
n_tests = len(test_features)
alpha = 0.05
alpha_corrected = alpha / n_tests  # Bonferroni correction

print(f"\n📐 Mann-Whitney U Tests (α = {alpha}, Bonferroni-corrected α = {alpha_corrected:.4f})")
print(f"   Testing {n_tests} features | Stable: n={len(stable):,} | Deteriorated: n={len(deteriorated):,}")
print("=" * 90)

results = []
for feat in test_features:
    s = stable[feat].dropna()
    d = deteriorated[feat].dropna()
    
    if len(s) > 0 and len(d) > 0:
        stat, pval = stats.mannwhitneyu(s, d, alternative='two-sided')
        # Effect size: rank-biserial correlation
        n1, n2 = len(s), len(d)
        effect_size = 1 - (2 * stat) / (n1 * n2)
        
        results.append({
            'Feature': feat,
            'U-Statistic': stat,
            'p-value': pval,
            'Effect Size (r)': abs(effect_size),
            'Significant (Bonferroni)': '✅ Yes' if pval < alpha_corrected else '❌ No',
            'Direction': '↑ Higher in Deteriorated' if d.mean() > s.mean() else '↓ Lower in Deteriorated'
        })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('p-value')

# Display
display(results_df.style.format({
    'U-Statistic': '{:,.0f}',
    'p-value': '{:.2e}',
    'Effect Size (r)': '{:.4f}'
}).set_properties(**{'text-align': 'center'}))

# --- NEW CELL ---

# Visualization of statistical test results
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Left: -log10(p-values)
plot_df = results_df.head(20).copy()
plot_df['-log10(p)'] = -np.log10(plot_df['p-value'].clip(lower=1e-300))
plot_df = plot_df.sort_values('-log10(p)', ascending=True)

colors = [config.COLOR_PALETTE['positive'] if p < alpha_corrected 
          else config.COLOR_PALETTE['warning'] if p < alpha
          else config.COLOR_PALETTE['text']
          for p in plot_df['p-value']]

axes[0].barh(plot_df['Feature'], plot_df['-log10(p)'], color=colors, 
             edgecolor='white', linewidth=0.5)
axes[0].axvline(-np.log10(alpha_corrected), color=config.COLOR_PALETTE['danger'], 
                ls='--', lw=2, label=f'Bonferroni α={alpha_corrected:.4f}')
axes[0].axvline(-np.log10(alpha), color=config.COLOR_PALETTE['warning'],
                ls='--', lw=2, label=f'α={alpha}')
axes[0].set_xlabel('-log₁₀(p-value)', fontsize=12)
axes[0].set_title('Statistical Significance of Features', fontsize=14, fontweight='bold')
axes[0].legend(loc='lower right', fontsize=10)

# Right: Effect sizes
plot_df2 = plot_df.sort_values('Effect Size (r)', ascending=True)
effect_colors = [config.COLOR_PALETTE['positive'] if r > 0.3
                 else config.COLOR_PALETTE['primary'] if r > 0.1
                 else config.COLOR_PALETTE['text']
                 for r in plot_df2['Effect Size (r)']]

axes[1].barh(plot_df2['Feature'], plot_df2['Effect Size (r)'], color=effect_colors,
             edgecolor='white', linewidth=0.5)
axes[1].axvline(0.1, color=config.COLOR_PALETTE['warning'], ls='--', lw=2, label='Small (r=0.1)')
axes[1].axvline(0.3, color=config.COLOR_PALETTE['danger'], ls='--', lw=2, label='Medium (r=0.3)')
axes[1].set_xlabel('Effect Size (rank-biserial r)', fontsize=12)
axes[1].set_title('Effect Size of Feature Differences', fontsize=14, fontweight='bold')
axes[1].legend(loc='lower right', fontsize=10)

plt.suptitle('Mann-Whitney U Test Results — Top 20 Features',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()

fig.savefig(os.path.join(EDA_FIG_DIR, 'statistical_tests.png'),
            dpi=config.FIGURE_DPI, bbox_inches='tight')
plt.show()

# --- NEW CELL ---

# Summary of statistically significant features
sig_features = results_df[results_df['Significant (Bonferroni)'] == '✅ Yes']
print(f"\n🔬 Summary of Statistical Tests:")
print(f"   Total features tested: {n_tests}")
print(f"   Significant (Bonferroni): {len(sig_features)} / {n_tests}")
print(f"   Largest effect size: {results_df['Effect Size (r)'].max():.4f} "
      f"({results_df.iloc[results_df['Effect Size (r)'].argmax()]['Feature']})")

# Save results to CSV
results_df.to_csv(os.path.join(config.RESULTS_DIR, 'eda_statistical_tests.csv'), index=False)
print(f"\n   Results saved to: {os.path.join(config.RESULTS_DIR, 'eda_statistical_tests.csv')}")

# --- NEW CELL ---

# Final summary output
print("\n" + "="*60)
print("  📊 EDA COMPLETE")
print("="*60)

# Count saved figures
saved_figs = [f for f in os.listdir(EDA_FIG_DIR) if f.endswith('.png')]
print(f"\n  📁 Figures saved: {len(saved_figs)} files")
print(f"     Location: {EDA_FIG_DIR}")
for f in sorted(saved_figs):
    print(f"     • {f}")

print(f"\n  📋 Statistical test results saved to:")
print(f"     {os.path.join(config.RESULTS_DIR, 'eda_statistical_tests.csv')}")
print(f"\n  ✅ Ready to proceed to Notebook 02: Preprocessing")