# 🧰 DS Toolkit

End-to-end Data Science toolkit for **regression**, **binary classification**, **multiclass classification**, and **clustering** — built for pharma/healthcare contexts.

## Installation

```bash
# Install directly from GitHub
pip install git+https://github.com/YOUR_USERNAME/ds-toolkit.git

# Or clone and install locally
git clone https://github.com/YOUR_USERNAME/ds-toolkit.git
cd ds-toolkit
pip install -e .

# Full install with all optional dependencies
pip install -e ".[full]"
```

## Usage

```python
# Import everything
from ds_toolkit.eda import full_eda, plot_eda
from ds_toolkit.cleaning import clean_binary, impute_numeric
from ds_toolkit.feature_engineering import encode_categorical, encode_lists, encode_text_list
from ds_toolkit.regression import select_features, train_and_compare, plot_actual_vs_predicted
from ds_toolkit.classification import train_binary, evaluate_binary, tune_threshold
from ds_toolkit.clustering import find_optimal_k, fit_and_profile_clusters
from ds_toolkit.utils import save_artifacts, load_artifacts

# Or import all at once
import ds_toolkit as dst
```

## Modules

### `eda`
| Function | Description |
|---|---|
| `full_eda(df, target_col)` | Prints shape, dtypes, missing values, correlations, cardinality |
| `plot_eda(df, target_col)` | Target distribution + correlation bar chart + missing heatmap |

### `cleaning`
| Function | Description |
|---|---|
| `clean_binary(df, cols)` | Normalizes True/False/Yes/No → 0/1, imputes with mode |
| `impute_numeric(train, test, cols)` | Median imputation + winsorizing, fit on train only |

### `feature_engineering`
| Function | Description |
|---|---|
| `encode_categorical(train, test, cols, target)` | OHE for low cardinality, Target Encoding for high |
| `encode_lists(train, test, col)` | `"['A','B']"` → binary indicators + count |
| `encode_text_list(train, test, col)` | `"['lung cancer','diabetes']"` → TF-IDF + count |

### `regression`
| Function | Description |
|---|---|
| `select_features(X_train, y_train, X_test)` | RF feature importance selection, fit on train |
| `train_and_compare(X_train, y_train, X_test, y_test)` | Ridge, Lasso, GBM, XGBoost with CV |
| `plot_actual_vs_predicted(model, X_test, y_test)` | Actual vs predicted + residuals |
| `plot_shap_regression(model, X_test)` | SHAP summary + waterfall plots |

### `classification`
| Function | Description |
|---|---|
| `check_imbalance(y)` | Diagnoses class distribution, recommends strategy |
| `handle_imbalance(X_train, y_train)` | SMOTE / undersample / combined |
| `train_binary(...)` | Logistic, RF, GBM, XGBoost with StratifiedKFold |
| `evaluate_binary(model, X_test, y_test)` | Confusion matrix + ROC + PR curve |
| `tune_threshold(model, X_test, y_test)` | Finds optimal decision threshold |
| `plot_probability_distribution(...)` | Predicted probability by class |
| `plot_cumulative_gains(y_test, preds_prob)` | Gains curve for sales targeting |
| `train_multiclass(...)` | Same as binary + OvR AUC |
| `evaluate_multiclass(...)` | Normalized confusion + per-class ROC |
| `check_and_calibrate(...)` | Reliability diagram + Platt/isotonic calibration |

### `clustering`
| Function | Description |
|---|---|
| `find_optimal_k(X)` | Elbow + Silhouette to choose K |
| `fit_and_profile_clusters(X, X_sc, k)` | KMeans + cluster profiles + radar chart + PCA plot |

### `utils`
| Function | Description |
|---|---|
| `save_artifacts(...)` | Saves model, scaler, selector, encodings, test data |
| `load_artifacts(dir)` | Reloads everything from saved directory |

## Key Design Principles

- **No data leakage** — every fitting step (imputation, encoding, scaling, feature selection) uses train data only
- **Leak-safe pattern** — all functions that fit take both `df_train` and `df_test`, fit on train, transform both
- **Graceful fallbacks** — SHAP, XGBoost, imbalanced-learn are optional; functions fall back gracefully
- **Pharma context** — built for ZS Associates-style assessments with doctor/patient/prescription datasets

## Example Pipeline

```python
import pandas as pd
from ds_toolkit.eda import full_eda, plot_eda
from ds_toolkit.cleaning import clean_binary, impute_numeric
from ds_toolkit.feature_engineering import encode_categorical, encode_lists, encode_text_list
from ds_toolkit.regression import select_features, train_and_compare, plot_actual_vs_predicted
from ds_toolkit.utils import save_artifacts
from sklearn.model_selection import train_test_split
import numpy as np

df = pd.read_csv('doctors.csv')

# EDA
full_eda(df, 'prescriptions')
plot_eda(df, 'prescriptions')

# Split first
X = df.drop('prescriptions', axis=1)
y = df['prescriptions']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Clean
X_train = clean_binary(X_train, ['is_primary_care', 'attended_conference'])
X_test  = clean_binary(X_test,  ['is_primary_care', 'attended_conference'])
X_train, X_test, medians = impute_numeric(X_train, X_test, ['years_experience', 'avg_patient_age'])

# Feature engineering
X_train, X_test, te_maps = encode_categorical(X_train, X_test, ['region', 'insurance_type'], 'prescriptions')
X_train, X_test = encode_lists(X_train, X_test, 'specialties', prefix='specialty')
X_train, X_test = encode_text_list(X_train, X_test, 'patient_conditions', prefix='condition')

# Feature selection + modeling
X_train_sel, X_test_sel, features, selector = select_features(X_train, y_train, X_test)
trained, results, best_name, scaler = train_and_compare(X_train_sel, y_train, X_test_sel, y_test)

# Evaluate
plot_actual_vs_predicted(trained[best_name], X_test_sel, y_test, scaler=scaler)

# Save
save_artifacts(trained[best_name], scaler, selector, features,
               X_test_sel, y_test, te_maps, medians, output_dir='artifacts/')
```
