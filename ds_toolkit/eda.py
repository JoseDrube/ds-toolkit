"""
eda.py — Exploratory Data Analysis functions
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def full_eda(df, target_col):
    """
    Prints a complete dataset overview:
    - Shape, dtypes, missing values with recommendations,
      numeric summary, target stats, cardinality of categoricals,
      and correlation with target.

    Returns a DataFrame with missing value summary.
    """
    print('=' * 60)
    print(f'DATASET SHAPE: {df.shape[0]} rows x {df.shape[1]} columns')
    print('=' * 60)

    print('\n📋 COLUMN TYPES:')
    print(df.dtypes.to_string())

    missing     = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df  = pd.DataFrame({
        'missing_count': missing,
        'missing_%':     missing_pct
    }).query('missing_count > 0').sort_values('missing_%', ascending=False)

    print('\n🔍 MISSING VALUES:')
    if missing_df.empty:
        print('  No missing values found!')
    else:
        print(missing_df.to_string())
        high_missing = missing_df[missing_df['missing_%'] > 40].index.tolist()
        if high_missing:
            print(f'\n⚠️  Consider dropping (>40% missing): {high_missing}')

    print('\n📈 NUMERIC SUMMARY:')
    print(df.describe().round(2).to_string())

    print(f'\n🎯 TARGET: {target_col}')
    print(f'  Mean:     {df[target_col].mean():.2f}')
    print(f'  Median:   {df[target_col].median():.2f}')
    print(f'  Std:      {df[target_col].std():.2f}')
    print(f'  Skewness: {df[target_col].skew():.2f}')
    if abs(df[target_col].skew()) > 1:
        print('  ⚠️  High skew — consider log1p transform')

    obj_cols = df.select_dtypes(include='object').columns.tolist()
    if obj_cols:
        print('\n🔤 CATEGORICAL CARDINALITY:')
        for col in obj_cols:
            n_unique = df[col].nunique()
            strategy = 'OHE' if n_unique <= 15 else 'Target Encoding'
            print(f'  {col}: {n_unique} unique → {strategy}')

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if target_col in numeric_cols:
        corr = (df[numeric_cols].corr()[target_col]
                .drop(target_col)
                .sort_values(key=abs, ascending=False))
        print(f'\n🔗 CORRELATION WITH TARGET ({target_col}):')
        print(corr.round(3).to_string())

    return missing_df


def plot_eda(df, target_col):
    """
    Visual EDA:
    - Target distribution with mean/median lines
    - Top feature correlations with target
    - Missing values heatmap (if any)
    """
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    df[target_col].hist(ax=axes[0], bins=30, color='steelblue', edgecolor='white')
    axes[0].axvline(df[target_col].mean(),   color='red',    linestyle='--', label='Mean')
    axes[0].axvline(df[target_col].median(), color='orange', linestyle='--', label='Median')
    axes[0].set_title(f'Target Distribution: {target_col}')
    axes[0].legend()

    corr   = (df[numeric_cols].corr()[target_col]
              .drop(target_col)
              .sort_values(key=abs, ascending=False)
              .head(10))
    colors = ['steelblue' if v > 0 else 'tomato' for v in corr.values]
    axes[1].barh(corr.index, corr.values, color=colors)
    axes[1].set_title(f'Top Correlations with {target_col}')
    axes[1].axvline(0, color='black', linewidth=0.8)

    plt.tight_layout()
    plt.show()

    if df.isnull().sum().sum() > 0:
        plt.figure(figsize=(12, 3))
        sns.heatmap(df.isnull().T, cbar=False, cmap='viridis', yticklabels=True)
        plt.title('Missing Values Map (yellow = missing)')
        plt.tight_layout()
        plt.show()
