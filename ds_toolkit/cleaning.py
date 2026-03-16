"""
cleaning.py — Data cleaning and imputation functions
"""
import pandas as pd
import numpy as np
from scipy.stats import mstats


def clean_binary(df, binary_cols):
    """
    Converts binary columns to clean 0/1 integers.
    Handles: True/False, 'Yes'/'No', 1.0/0.0, NaN (imputed with mode).
    """
    df = df.copy()
    for col in binary_cols:
        df[col] = df[col].map({
            True: 1, False: 0,
            'Yes': 1, 'No': 0,
            'yes': 1, 'no': 0,
            1: 1, 0: 0,
            1.0: 1, 0.0: 0
        })
        mode_val = df[col].mode()[0] if not df[col].mode().empty else 0
        df[col]  = df[col].fillna(mode_val).astype(int)
        print(f'  ✅ {col}: {df[col].value_counts().to_dict()}')
    return df


def impute_numeric(df_train, df_test, numeric_cols,
                   winsorize=True, limits=(0.01, 0.01)):
    """
    Imputes missing numeric values with median and optionally winsorizes outliers.

    - Median is more robust than mean when outliers are present.
    - Winsorizing clips extremes instead of dropping them.
    - Fit on train only — no data leakage.

    Returns df_train, df_test, medians dict.
    """
    df_train = df_train.copy()
    df_test  = df_test.copy()
    medians  = {}

    for col in numeric_cols:
        median_val    = df_train[col].median()
        medians[col]  = median_val

        df_train[col] = df_train[col].fillna(median_val)
        df_test[col]  = df_test[col].fillna(median_val)

        if winsorize:
            df_train[col] = mstats.winsorize(df_train[col], limits=limits)
            lo = np.percentile(df_train[col], limits[0] * 100)
            hi = np.percentile(df_train[col], (1 - limits[1]) * 100)
            df_test[col]  = df_test[col].clip(lo, hi)

        print(f'  ✅ {col}: imputed with median={median_val:.2f}')

    return df_train, df_test, medians
