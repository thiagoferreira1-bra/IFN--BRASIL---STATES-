# IFN--BRASIL---STATES-
# --- 1. INSTALLATION AND IMPORT ---
!pip install -q esda libpysal pingouin openpyxl statsmodels

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pingouin as pg
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from scipy.stats import linregress
import esda
import libpysal

# --- 2. CONFIGURATION & DATA LOADING ---
CONFIG = {
    'target_species': 'Astronium urundeuva (M.Allemão) Engl.',
    'files': ['/content/ifn_dap10_paraiba_disp-set2025.xlsx', '/content/ifn_dap5_paraiba_disp-set2025.xlsx'],
    'strata_col': 'bioma' 
}

df_list = [pd.read_excel(f) for f in CONFIG['files']]
raw_data = pd.concat(df_list, ignore_index=True)
data = raw_data[raw_data['scientificName'] == CONFIG['target_species']].dropna(
    subset=['DAP', 'HT', 'lon_pc', 'lat_pc', CONFIG['strata_col']]).copy()

# --- 3. INTEGRATED ANALYSIS PIPELINE ---

def run_all_analyses(df):
    # 1. ANOVA & Tukey Table
    print("\n--- Table 1: ANOVA and Tukey HSD Summary ---")
    for var in ['DAP', 'HT']:
        print(f"\nANOVA Results for {var}:")
        # Added check to prevent division by zero if only 1 group exists
        if df[CONFIG['strata_col']].nunique() > 1:
            print(pg.anova(data=df, dv=var, between=CONFIG['strata_col']))
            print(pairwise_tukeyhsd(endog=df[var], groups=df[CONFIG['strata_col']]))
        else:
            print("ANOVA/Tukey skipped: Only one phytophysiognomy group present.")

    # 2, 3, 4: Histograms and Boxplots (Split by Phytophysiognomy)
    print("\n--- Figures 1-4: Biometric Distribution ---")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.boxplot(x=CONFIG['strata_col'], y='DAP', data=df, ax=axes[0, 0]).set_title('Figure 1: DAP Boxplot')
    sns.boxplot(x=CONFIG['strata_col'], y='HT', data=df, ax=axes[1, 0]).set_title('Figure 3: Height Boxplot')
    sns.histplot(data=df, x='DAP', hue=CONFIG['strata_col'], kde=True, ax=axes[0, 1]).set_title('Figure 2: DAP Frequency')
    sns.histplot(data=df, x='HT', hue=CONFIG['strata_col'], kde=True, ax=axes[1, 1]).set_title('Figure 4: Height Frequency')
    plt.tight_layout(); plt.show()

    # 5 & 6: Correlation & Regression
    print("\n--- Figure 5: Pearson Correlation Matrix ---")
    plt.figure(figsize=(8,6))
    sns.heatmap(df[['DAP', 'HT', 'lat_pc', 'lon_pc']].corr(), annot=True, cmap='coolwarm')
    plt.show()
    
    print("\n--- Figure 6: Linear Regression ---")
    slope, intercept, r_value, _, _ = linregress(df['DAP'], df['HT'])
    print(f"Regression Equation: HT = {slope:.2f}*DAP + {intercept:.2f} | R² = {r_value**2:.3f}")
    sns.lmplot(x='DAP', y='HT', data=df)
    plt.show()

    # 7 & 8: PCA, Moran and Random Forest
    print("\n--- Figure 7: PCA and Moran's I Matrix ---")
    X = StandardScaler().fit_transform(df[['DAP', 'HT', 'lat_pc', 'lon_pc']])
    pca = PCA(n_components=2)
    pca_res = pca.fit_transform(X)
    print(f"Explained Variance (PC1, PC2): {pca.explained_variance_ratio_}")
    
    w = libpysal.weights.KNN.from_array(df[['lon_pc', 'lat_pc']].values, k=5)
    moran = esda.moran.Moran(df['DAP'], w)
    print(f"Moran's I: {moran.I:.4f} | p-value: {moran.p_sim:.4f}")
    lag = libpysal.weights.spatial_lag.lag_spatial(w, df['DAP'])
    sns.scatterplot(x=df['DAP'], y=lag)
    plt.show()

    # Random Forest Table
    if df[CONFIG['strata_col']].nunique() > 1:
        rf = RandomForestClassifier(random_state=42).fit(X, df[CONFIG['strata_col']])
        feat_imp = pd.DataFrame({'Importance': rf.feature_importances_}, index=['DAP', 'HT', 'lat_pc', 'lon_pc']).sort_values(by='Importance', ascending=False)
        feat_imp['Rank'] = range(1, len(feat_imp)+1)
        print("\n--- Table 2: Random Forest Performance ---")
        print(feat_imp)

    # Ecotypes Table (K-Means)
    print("\n--- Table 3: Ecotype Biometric Characterization ---")
    scaled = StandardScaler().fit_transform(df[['DAP', 'HT']])
    df['Ecotype'] = KMeans(n_clusters=3, n_init=10, random_state=42).fit_predict(scaled)
    summary = df.groupby('Ecotype')[['DAP', 'HT']].agg(['mean', 'std'])
    summary['Biological_Interp'] = ['Competitive', 'Transitional', 'Climax']
    print(summary)
    
    print("\n--- Figure 8: Ecotype Occurrence Curves ---")
    sns.lineplot(data=df, x='DAP', y='HT', hue='Ecotype', style='Ecotype', markers=True)
    plt.show()

# --- EXECUTION ---
run_all_analyses(data)
