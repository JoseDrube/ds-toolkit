# ds_toolkit/__init__.py
# Exposes all functions so you can import directly from ds_toolkit

from .eda import full_eda, plot_eda
from .cleaning import clean_binary, impute_numeric
from .feature_engineering import encode_categorical, encode_lists, encode_text_list
from .regression import (
    select_features, train_and_compare,
    plot_actual_vs_predicted, plot_shap_regression
)
from .classification import (
    check_imbalance, handle_imbalance,
    train_binary, evaluate_binary,
    tune_threshold, plot_probability_distribution, plot_cumulative_gains,
    train_multiclass, evaluate_multiclass,
    check_and_calibrate
)
from .clustering import find_optimal_k, fit_and_profile_clusters
from .utils import save_artifacts, load_artifacts

__version__ = '1.0.0'
__author__  = 'Your Name'
