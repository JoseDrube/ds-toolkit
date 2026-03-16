"""
regression.py — Regression modeling and evaluation functions
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


def select_features(X_train, y_train, X_test, threshold='median', n_estimators=100):
    """
    Selects features using Random Forest importance.
    threshold='median' keeps the top 50% most important features.

    No scaling needed — Random Forest is tree-based (scale-invariant).
    Fit on train only — no leakage.

    Returns X_train_sel, X_test_sel, selected_feature_names, selector.
    """
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    selector      = SelectFromModel(rf, threshold=threshold, prefit=True)
    X_train_sel   = selector.transform(X_train)
    X_test_sel    = selector.transform(X_test)
    selected_feat = np.array(X_train.columns)[selector.get_support()]

    print(f'  ✅ Selected {len(selected_feat)} / {X_train.shape[1]} features')

    importances = pd.Series(rf.feature_importances_, index=X_train.columns)
    importances.sort_values(ascending=False).head(15).plot(
        kind='bar', figsize=(12, 4), color='steelblue',
        title='Top 15 Feature Importances'
    )
    plt.tight_layout()
    plt.show()

    return X_train_sel, X_test_sel, selected_feat, selector


def train_and_compare(X_train, y_train, X_test, y_test,
                       scale=True, cv_folds=5, log_target=False):
    """
    Trains Ridge, Lasso, GBM, and XGBoost (if available).
    Reports CV R², Test R², RMSE, MAE for each model.

    scale=True: applies StandardScaler (needed for Ridge/Lasso).
    log_target=True: if you applied log1p to target, inverts predictions
                     back to original scale before computing metrics.

    Returns trained_models dict, results_df, best_model_name, scaler.
    """
    if scale:
        scaler        = StandardScaler()
        X_train_sc    = scaler.fit_transform(X_train)
        X_test_sc     = scaler.transform(X_test)
    else:
        X_train_sc, X_test_sc = X_train, X_test
        scaler = None

    models = {
        'Ridge': Ridge(alpha=1.0),
        'Lasso': Lasso(alpha=0.1),
        'GBM':   GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                            max_depth=4, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBRegressor(n_estimators=200, learning_rate=0.05,
                                          max_depth=4, random_state=42, verbosity=0)

    results = {}
    trained = {}

    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train_sc, y_train, cv=cv_folds, scoring='r2')
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)

        if log_target:
            preds  = np.expm1(preds)
            y_eval = np.expm1(y_test)
        else:
            y_eval = y_test

        results[name] = {
            'CV R² (mean)': round(cv_scores.mean(), 3),
            'CV R² (std)':  round(cv_scores.std(),  3),
            'Test R²':      round(r2_score(y_eval, preds), 3),
            'RMSE':         round(np.sqrt(mean_squared_error(y_eval, preds)), 3),
            'MAE':          round(mean_absolute_error(y_eval, preds), 3),
        }
        trained[name] = model

    results_df = pd.DataFrame(results).T.sort_values('Test R²', ascending=False)
    print('\n📊 MODEL COMPARISON:')
    print(results_df.to_string())
    best_name = results_df.index[0]
    print(f'\n🏆 Best: {best_name} (Test R²={results_df.loc[best_name, "Test R²"]})')

    return trained, results_df, best_name, scaler


def plot_actual_vs_predicted(model, X_test, y_test, scaler=None,
                              log_target=False, model_name='Model'):
    """
    Two-panel evaluation plot:
    Left:  Actual vs Predicted scatter with perfect-prediction diagonal and ±10% band.
    Right: Residuals vs Predicted with large residuals (>2σ) highlighted.

    Interpretation guide:
    - Points scattered randomly around diagonal → good fit
    - Fan shape (spread grows with prediction) → heteroscedasticity
    - Systematic curve → missing non-linear relationship
    - Residuals mean far from 0 → model is biased

    log_target=True: inverts log1p so plot is in original scale.
    """
    X_sc  = scaler.transform(X_test) if scaler else X_test
    preds = model.predict(X_sc)

    if log_target:
        preds  = np.expm1(preds)
        y_plot = np.expm1(np.array(y_test))
    else:
        y_plot = np.array(y_test)

    r2   = r2_score(y_plot, preds)
    rmse = np.sqrt(mean_squared_error(y_plot, preds))
    mae  = mean_absolute_error(y_plot, preds)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Actual vs Predicted
    axes[0].scatter(y_plot, preds, alpha=0.4, color='steelblue', s=20)
    min_val, max_val = min(y_plot.min(), preds.min()), max(y_plot.max(), preds.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect prediction')
    axes[0].fill_between([min_val, max_val],
                          [min_val * 0.9, max_val * 0.9],
                          [min_val * 1.1, max_val * 1.1],
                          alpha=0.1, color='red', label='±10% band')
    axes[0].text(0.05, 0.95, f'R² = {r2:.3f}\nRMSE = {rmse:.2f}\nMAE = {mae:.2f}',
                 transform=axes[0].transAxes, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    axes[0].set_xlabel('Actual')
    axes[0].set_ylabel('Predicted')
    axes[0].set_title(f'Actual vs Predicted — {model_name}')
    axes[0].legend()

    # Residuals vs Predicted
    residuals  = y_plot - preds
    std_res    = residuals.std()
    large_mask = np.abs(residuals) > 2 * std_res
    axes[1].scatter(preds, residuals, alpha=0.4, color='steelblue', s=20)
    axes[1].axhline(0, color='red', linestyle='--', lw=2)
    axes[1].scatter(preds[large_mask], residuals[large_mask],
                    color='tomato', s=40, alpha=0.8,
                    label=f'Large residuals (>2σ): {large_mask.sum()}')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Residual (Actual − Predicted)')
    axes[1].set_title('Residuals vs Predicted\n(random scatter around 0 = good)')
    axes[1].legend()

    plt.suptitle(f'Model Evaluation — {model_name}', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()

    print(f'R²:   {r2:.3f}  — {"good" if r2 > 0.7 else "moderate" if r2 > 0.5 else "weak"} fit')
    print(f'RMSE: {rmse:.2f} — average error in original units')
    print(f'MAE:  {mae:.2f}  — median-like average error')
    if large_mask.sum() > len(y_plot) * 0.05:
        print(f'⚠️  {large_mask.sum()} large residuals — check for outliers')


def plot_shap_regression(model, X_test, feature_names=None, n_waterfall=2):
    """
    SHAP summary plot (global feature importance + direction) and
    waterfall plots for individual predictions.

    Summary plot:
    - Y axis: features ranked by importance
    - Color: red = high feature value, blue = low feature value
    - X axis: SHAP value (positive = pushes prediction up)

    Waterfall plot:
    - Shows how each feature contributed to one specific prediction
    - base_value + sum(SHAP values) = final prediction

    Falls back to RF feature importance if SHAP is not installed.
    """
    if not SHAP_AVAILABLE:
        print('SHAP not installed. Run: pip install shap')
        if hasattr(model, 'feature_importances_'):
            feat_names = feature_names or [f'f{i}' for i in range(X_test.shape[1])]
            imp = pd.Series(model.feature_importances_, index=feat_names)
            imp.sort_values(ascending=False).head(15).plot(
                kind='bar', figsize=(12, 4), color='steelblue',
                title='Feature Importance (SHAP unavailable)'
            )
            plt.tight_layout()
            plt.show()
        return None

    try:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=True)

        for i in range(min(n_waterfall, len(X_test) if hasattr(X_test, '__len__') else 1)):
            print(f'\n--- Waterfall: prediction #{i} ---')
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[i],
                    base_values=explainer.expected_value,
                    data=X_test[i] if isinstance(X_test, np.ndarray) else X_test.iloc[i].values,
                    feature_names=feature_names
                )
            )
        return shap_values

    except Exception as e:
        print(f'TreeExplainer failed: {e}')
        explainer   = shap.Explainer(model, X_test)
        shap_values = explainer(X_test)
        shap.summary_plot(shap_values, X_test, feature_names=feature_names)
        return shap_values
