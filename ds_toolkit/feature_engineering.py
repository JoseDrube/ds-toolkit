"""
feature_engineering.py — Encoding and feature engineering functions
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer


def encode_categorical(df_train, df_test, cat_cols, target_col,
                        ohe_threshold=15, smoothing=10):
    """
    Encodes categorical columns:
    - Low cardinality (<=threshold): One Hot Encoding
    - High cardinality (>threshold): Target Encoding with smoothing

    Smoothing formula: (count * cat_mean + smoothing * global_mean) / (count + smoothing)
    Rare categories get pulled toward the global mean — avoids noisy extreme values.

    Fit on train only — no leakage. Unseen test categories get global mean.
    """
    df_train = df_train.copy()
    df_test  = df_test.copy()

    for col in cat_cols:
        df_train[col] = df_train[col].fillna('Unknown')
        df_test[col]  = df_test[col].fillna('Unknown')

    ohe_cols    = [c for c in cat_cols if df_train[c].nunique() <= ohe_threshold]
    target_cols = [c for c in cat_cols if df_train[c].nunique() >  ohe_threshold]

    print(f'  OHE ({len(ohe_cols)}):            {ohe_cols}')
    print(f'  Target Encoding ({len(target_cols)}): {target_cols}')

    if ohe_cols:
        df_train = pd.get_dummies(df_train, columns=ohe_cols, drop_first=True)
        df_test  = pd.get_dummies(df_test,  columns=ohe_cols, drop_first=True)
        df_test  = df_test.reindex(columns=df_train.columns, fill_value=0)

    global_mean = df_train[target_col].mean()
    te_mappings = {}

    for col in target_cols:
        stats_df = df_train.groupby(col)[target_col].agg(['mean', 'count'])
        stats_df['encoded'] = (
            (stats_df['count'] * stats_df['mean'] + smoothing * global_mean)
            / (stats_df['count'] + smoothing)
        )
        mapping        = stats_df['encoded'].to_dict()
        te_mappings[col] = mapping
        df_train[col]  = df_train[col].map(mapping)
        df_test[col]   = df_test[col].map(mapping).fillna(global_mean)

    return df_train, df_test, te_mappings


def encode_lists(df_train, df_test, list_col, prefix=None):
    """
    Encodes a string-list column into binary indicator columns + count feature.

    Input:  "['Oncology', 'Hematology']"
    Output: specialty_Oncology=1, specialty_Hematology=1, n_specialty=2

    Fit MultiLabelBinarizer on train only — unseen test labels get column of 0s.
    NaN → treated as empty list.
    """
    prefix      = prefix or list_col
    df_train    = df_train.copy()
    df_test     = df_test.copy()

    def safe_eval(x):
        if pd.isna(x):
            return []
        try:
            return eval(x) if isinstance(x, str) else x
        except Exception:
            return []

    train_lists = df_train[list_col].apply(safe_eval)
    test_lists  = df_test[list_col].apply(safe_eval)

    df_train[f'n_{prefix}'] = train_lists.apply(len)
    df_test[f'n_{prefix}']  = test_lists.apply(len)

    mlb           = MultiLabelBinarizer()
    train_encoded = pd.DataFrame(
        mlb.fit_transform(train_lists),
        columns=[f'{prefix}_{c}' for c in mlb.classes_],
        index=df_train.index
    )
    test_encoded  = pd.DataFrame(
        mlb.transform(test_lists),
        columns=[f'{prefix}_{c}' for c in mlb.classes_],
        index=df_test.index
    )

    df_train = pd.concat([df_train.drop(list_col, axis=1), train_encoded], axis=1)
    df_test  = pd.concat([df_test.drop(list_col, axis=1),  test_encoded],  axis=1)

    print(f'  ✅ {list_col}: {len(mlb.classes_)} indicator columns + count')
    return df_train, df_test


def encode_text_list(df_train, df_test, text_col,
                      max_features=50, prefix=None):
    """
    Encodes a list-of-strings column using TF-IDF + count feature.

    Input:  "['lung cancer', 'hypertension', 'diabetes']"
    Output: condition_tfidf_cancer=0.57, ..., n_condition=3

    TF-IDF score = TF (word frequency in row) x IDF (rarity across all rows).
    High score = word appears often in this row AND is rare overall.

    Fit TfidfVectorizer on train only — no leakage.
    NaN → treated as empty string (all-zero TF-IDF row).
    """
    prefix   = prefix or text_col
    df_train = df_train.copy()
    df_test  = df_test.copy()

    def safe_join(x):
        if pd.isna(x):
            return ''
        try:
            lst = eval(x) if isinstance(x, str) else x
            return ' '.join(lst)
        except Exception:
            return ''

    train_text = df_train[text_col].apply(safe_join)
    test_text  = df_test[text_col].apply(safe_join)

    df_train[f'n_{prefix}'] = df_train[text_col].apply(
        lambda x: len(eval(x)) if pd.notna(x) and isinstance(x, str) else 0
    )
    df_test[f'n_{prefix}'] = df_test[text_col].apply(
        lambda x: len(eval(x)) if pd.notna(x) and isinstance(x, str) else 0
    )

    tfidf         = TfidfVectorizer(max_features=max_features)
    train_tfidf   = pd.DataFrame(
        tfidf.fit_transform(train_text).toarray(),
        columns=[f'{prefix}_tfidf_{w}' for w in tfidf.get_feature_names_out()],
        index=df_train.index
    )
    test_tfidf    = pd.DataFrame(
        tfidf.transform(test_text).toarray(),
        columns=[f'{prefix}_tfidf_{w}' for w in tfidf.get_feature_names_out()],
        index=df_test.index
    )

    df_train = pd.concat([df_train.drop(text_col, axis=1), train_tfidf], axis=1)
    df_test  = pd.concat([df_test.drop(text_col, axis=1),  test_tfidf],  axis=1)

    print(f'  ✅ {text_col}: {max_features} TF-IDF columns + count')
    return df_train, df_test
