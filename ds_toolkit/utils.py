"""
utils.py — Artifact saving and loading
"""
import json
import joblib
import pandas as pd


def save_artifacts(champion_model, scaler, selector, selected_features,
                    X_test_sel, y_test, te_maps=None, medians=None,
                    output_dir='.'):
    """
    Saves all pipeline artifacts needed to reproduce predictions on new data.

    Three layers:
    1. Data artifacts    — medians, te_maps, selected_features
    2. Transform artifacts — scaler, selector
    3. Model artifact    — champion_model

    Losing any layer means you can't reliably score new data.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    joblib.dump(champion_model, f'{output_dir}/champion_model.joblib')
    print('✅ champion_model.joblib')

    if scaler is not None:
        joblib.dump(scaler, f'{output_dir}/scaler.joblib')
        print('✅ scaler.joblib')

    if selector is not None:
        joblib.dump(selector, f'{output_dir}/feature_selector.joblib')
        print('✅ feature_selector.joblib')

    with open(f'{output_dir}/selected_features.json', 'w') as f:
        json.dump(list(selected_features), f)
    print('✅ selected_features.json')

    pd.DataFrame(X_test_sel, columns=selected_features).to_parquet(
        f'{output_dir}/X_test_sel.parquet')
    pd.Series(y_test).to_frame('target').to_parquet(
        f'{output_dir}/y_test.parquet')
    print('✅ X_test_sel.parquet + y_test.parquet')

    if te_maps is not None:
        joblib.dump(te_maps, f'{output_dir}/target_encoding_maps.joblib')
        print('✅ target_encoding_maps.joblib')

    if medians is not None:
        joblib.dump(medians, f'{output_dir}/imputation_medians.joblib')
        print('✅ imputation_medians.joblib')

    print(f'\n✅ All artifacts saved to: {output_dir}/')


def load_artifacts(output_dir='.'):
    """
    Reloads all saved pipeline artifacts.
    Use this if the kernel crashes or to score new data later.

    Returns a dict with all artifacts.
    """
    import os
    artifacts = {}

    artifacts['champion_model'] = joblib.load(f'{output_dir}/champion_model.joblib')
    print('✅ champion_model loaded')

    scaler_path = f'{output_dir}/scaler.joblib'
    if os.path.exists(scaler_path):
        artifacts['scaler'] = joblib.load(scaler_path)
        print('✅ scaler loaded')

    selector_path = f'{output_dir}/feature_selector.joblib'
    if os.path.exists(selector_path):
        artifacts['selector'] = joblib.load(selector_path)
        print('✅ feature_selector loaded')

    with open(f'{output_dir}/selected_features.json') as f:
        artifacts['selected_features'] = json.load(f)
    print('✅ selected_features loaded')

    artifacts['X_test_sel'] = pd.read_parquet(f'{output_dir}/X_test_sel.parquet').values
    artifacts['y_test']     = pd.read_parquet(f'{output_dir}/y_test.parquet')['target'].values
    print('✅ X_test_sel + y_test loaded')

    te_path = f'{output_dir}/target_encoding_maps.joblib'
    if os.path.exists(te_path):
        artifacts['te_maps'] = joblib.load(te_path)
        print('✅ target_encoding_maps loaded')

    medians_path = f'{output_dir}/imputation_medians.joblib'
    if os.path.exists(medians_path):
        artifacts['medians'] = joblib.load(medians_path)
        print('✅ imputation_medians loaded')

    print(f'\n✅ All artifacts loaded from: {output_dir}/')
    return artifacts
