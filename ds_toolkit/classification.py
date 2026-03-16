"""
classification.py — Binary and multiclass classification functions
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    f1_score, accuracy_score, log_loss,
    matthews_corrcoef, balanced_accuracy_score
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False


# ── Imbalance ──────────────────────────────────────────────────────────────────

def check_imbalance(y, plot=True):
    """
    Diagnoses class distribution and recommends a handling strategy.
    <10% minority  → SMOTE + class_weight='balanced'
    10-30% minority → class_weight='balanced' usually enough
    >30% minority  → no special handling needed
    """
    counts      = pd.Series(y).value_counts()
    pcts        = pd.Series(y).value_counts(normalize=True) * 100
    print('CLASS DISTRIBUTION:')
    for cls in counts.index:
        print(f'  Class {cls}: {counts[cls]} ({pcts[cls]:.1f}%)')

    minority_pct = pcts.min()
    if minority_pct < 10:
        print(f'\n⚠️  Severe imbalance ({minority_pct:.1f}%) → SMOTE + class_weight')
        print('   Metric: AUC-ROC and PR-AUC, NOT accuracy')
    elif minority_pct < 30:
        print(f'\n⚠️  Moderate imbalance ({minority_pct:.1f}%) → class_weight="balanced"')
        print('   Metric: F1 and AUC-ROC')
    else:
        print(f'\n✅ Balanced ({minority_pct:.1f}%) — no special handling needed')

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        counts.plot(kind='bar', ax=axes[0], color='steelblue', title='Class Counts')
        pcts.plot(kind='pie', ax=axes[1], autopct='%1.1f%%',
                  title='Class %', ylabel='')
        plt.tight_layout()
        plt.show()

    return minority_pct


def handle_imbalance(X_train, y_train, strategy='smote'):
    """
    Resamples training data to address class imbalance.
    NEVER apply to test data — would evaluate on fake samples.

    strategy: 'smote' | 'undersample' | 'combined' | 'none'
    """
    if strategy == 'none' or not IMBLEARN_AVAILABLE:
        print('  Using class_weight="balanced" in model instead')
        return X_train, y_train

    print(f'  Before: {pd.Series(y_train).value_counts().to_dict()}')

    if strategy == 'smote':
        sampler = SMOTE(random_state=42)
    elif strategy == 'undersample':
        sampler = RandomUnderSampler(random_state=42)
    elif strategy == 'combined':
        from imblearn.combine import SMOTETomek
        sampler = SMOTETomek(random_state=42)

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    print(f'  After:  {pd.Series(y_res).value_counts().to_dict()}')
    return X_res, y_res


# ── Binary ─────────────────────────────────────────────────────────────────────

def train_binary(X_train, y_train, X_test, y_test,
                  scale=True, imbalance_strategy='class_weight', cv_folds=5):
    """
    Trains Logistic Regression, Random Forest, GBM, XGBoost for binary classification.
    Uses StratifiedKFold to preserve class ratio in each CV fold.
    Primary metric: AUC-ROC (robust to class imbalance).

    Returns trained_models, results_df, best_model_name, scaler.
    """
    if scale:
        scaler     = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)
    else:
        X_train_sc, X_test_sc = X_train, X_test
        scaler = None

    if imbalance_strategy == 'smote':
        X_train_sc, y_train = handle_imbalance(X_train_sc, y_train, 'smote')
        cw = None
    else:
        cw = 'balanced'

    models = {
        'Logistic Regression': LogisticRegression(class_weight=cw, max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(class_weight=cw, n_estimators=100, random_state=42),
        'GBM':                 GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        neg, pos = np.bincount(y_train)
        spw = neg / pos if cw == 'balanced' else 1
        models['XGBoost'] = XGBClassifier(scale_pos_weight=spw, random_state=42,
                                           verbosity=0, eval_metric='logloss')

    skf     = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}
    trained = {}

    for name, model in models.items():
        cv_auc = cross_val_score(model, X_train_sc, y_train, cv=skf, scoring='roc_auc')
        cv_f1  = cross_val_score(model, X_train_sc, y_train, cv=skf, scoring='f1')
        model.fit(X_train_sc, y_train)
        preds      = model.predict(X_test_sc)
        preds_prob = model.predict_proba(X_test_sc)[:, 1]

        results[name] = {
            'CV AUC (mean)': round(cv_auc.mean(), 3),
            'CV AUC (std)':  round(cv_auc.std(),  3),
            'CV F1 (mean)':  round(cv_f1.mean(),  3),
            'Test AUC':      round(roc_auc_score(y_test, preds_prob), 3),
            'Test F1':       round(f1_score(y_test, preds), 3),
            'Test MCC':      round(matthews_corrcoef(y_test, preds), 3),
            'Test Accuracy': round(accuracy_score(y_test, preds), 3),
        }
        trained[name] = model

    results_df = pd.DataFrame(results).T.sort_values('Test AUC', ascending=False)
    print('\n📊 BINARY MODEL COMPARISON:')
    print(results_df.to_string())
    best_name = results_df.index[0]
    print(f'\n🏆 Best: {best_name} (AUC={results_df.loc[best_name, "Test AUC"]})')

    return trained, results_df, best_name, scaler


def evaluate_binary(model, X_test, y_test, scaler=None,
                     threshold=0.5, class_names=None):
    """
    Full binary evaluation:
    1. Classification report (precision, recall, F1 per class)
    2. Confusion matrix
    3. ROC curve — tradeoff between TPR and FPR
    4. Precision-Recall curve — better for severe imbalance
    """
    X_sc       = scaler.transform(X_test) if scaler else X_test
    preds_prob = model.predict_proba(X_sc)[:, 1]
    preds      = (preds_prob >= threshold).astype(int)
    names      = class_names or ['Class 0', 'Class 1']

    print('=' * 50)
    print(classification_report(y_test, preds, target_names=names))
    print(f'AUC-ROC:  {roc_auc_score(y_test, preds_prob):.3f}')
    print(f'PR-AUC:   {average_precision_score(y_test, preds_prob):.3f}')
    print(f'MCC:      {matthews_corrcoef(y_test, preds):.3f}')
    print(f'Bal. Acc: {balanced_accuracy_score(y_test, preds):.3f}')
    print(f'Log Loss: {log_loss(y_test, preds_prob):.3f}')

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=names, yticklabels=names)
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    fpr, tpr, _ = roc_curve(y_test, preds_prob)
    axes[1].plot(fpr, tpr, color='steelblue', lw=2,
                 label=f'AUC={auc(fpr, tpr):.3f}')
    axes[1].plot([0,1],[0,1],'k--', label='Random')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve')
    axes[1].legend()

    precision, recall, _ = precision_recall_curve(y_test, preds_prob)
    pr_auc = average_precision_score(y_test, preds_prob)
    axes[2].plot(recall, precision, color='tomato', lw=2, label=f'PR-AUC={pr_auc:.3f}')
    axes[2].axhline(y_test.mean(), color='k', linestyle='--',
                    label=f'Baseline={y_test.mean():.2f}')
    axes[2].set_xlabel('Recall')
    axes[2].set_ylabel('Precision')
    axes[2].set_title('Precision-Recall Curve')
    axes[2].legend()

    plt.tight_layout()
    plt.show()


def tune_threshold(model, X_test, y_test, scaler=None,
                    optimize_for='f1', plot=True):
    """
    Sweeps decision thresholds from 0.1 to 0.9 to find the one that
    maximizes the chosen metric.

    optimize_for: 'f1' | 'precision' | 'recall'

    ZS pharma context:
    - Sales targeting → 'precision' (avoid wasted visits)
    - Patient identification → 'recall' (don't miss patients)
    """
    X_sc       = scaler.transform(X_test) if scaler else X_test
    preds_prob = model.predict_proba(X_sc)[:, 1]
    thresholds = np.arange(0.1, 0.91, 0.05)

    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        p = (preds_prob >= t).astype(int)
        tp = np.sum((p == 1) & (y_test == 1))
        precisions.append(tp / (np.sum(p == 1) + 1e-9))
        recalls.append(tp / (np.sum(y_test == 1) + 1e-9))
        f1s.append(f1_score(y_test, p, zero_division=0))

    metric_map = {'f1': f1s, 'precision': precisions, 'recall': recalls}
    chosen     = metric_map[optimize_for]
    best_idx   = np.argmax(chosen)
    best_t     = thresholds[best_idx]

    print(f'\n🎚️  Best threshold for {optimize_for}: {best_t:.2f}')
    print(f'   Precision: {precisions[best_idx]:.3f}')
    print(f'   Recall:    {recalls[best_idx]:.3f}')
    print(f'   F1:        {f1s[best_idx]:.3f}')

    if plot:
        plt.figure(figsize=(10, 4))
        plt.plot(thresholds, precisions, label='Precision', color='steelblue')
        plt.plot(thresholds, recalls,    label='Recall',    color='tomato')
        plt.plot(thresholds, f1s,        label='F1',        color='green')
        plt.axvline(best_t, color='black', linestyle='--',
                    label=f'Best={best_t:.2f}')
        plt.xlabel('Threshold')
        plt.title(f'Threshold Tuning — optimizing {optimize_for}')
        plt.legend()
        plt.tight_layout()
        plt.show()

    return best_t


def plot_probability_distribution(model, X_test, y_test, scaler=None):
    """
    Plots predicted probability distributions per class.
    Well-separated humps = model discriminates well.
    Overlapping = model is uncertain.
    Also useful for visually choosing a threshold.
    """
    X_sc       = scaler.transform(X_test) if scaler else X_test
    preds_prob = model.predict_proba(X_sc)[:, 1]

    plt.figure(figsize=(8, 4))
    plt.hist(preds_prob[np.array(y_test) == 0], bins=30,
             alpha=0.6, color='steelblue', label='Class 0')
    plt.hist(preds_prob[np.array(y_test) == 1], bins=30,
             alpha=0.6, color='tomato', label='Class 1')
    plt.axvline(0.5, color='black', linestyle='--', label='Default threshold=0.5')
    plt.xlabel('Predicted Probability')
    plt.title('Predicted Probability Distribution by Class')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_cumulative_gains(y_test, preds_prob):
    """
    Cumulative Gains Curve:
    'If I target the top X% of doctors by predicted probability,
     what % of actual prescribers do I capture?'

    Key for ZS sales targeting — translates model output into
    a direct business decision.
    """
    df = pd.DataFrame({'prob': preds_prob, 'actual': np.array(y_test)})
    df = df.sort_values('prob', ascending=False).reset_index(drop=True)
    df['cumulative_actual'] = df['actual'].cumsum() / df['actual'].sum()
    df['pct_targeted']      = (df.index + 1) / len(df)

    plt.figure(figsize=(8, 5))
    plt.plot(df['pct_targeted'], df['cumulative_actual'],
             color='steelblue', lw=2, label='Model')
    plt.plot([0, 1], [0, 1], 'k--', label='Random baseline')
    plt.plot([0, df['actual'].mean(), 1], [0, 1, 1],
             'r--', alpha=0.5, label='Perfect model')
    plt.xlabel('% of Doctors Targeted')
    plt.ylabel('% of Prescribers Captured')
    plt.title('Cumulative Gains Curve')
    plt.legend()
    plt.tight_layout()
    plt.show()


# ── Multiclass ─────────────────────────────────────────────────────────────────

def train_multiclass(X_train, y_train, X_test, y_test,
                      scale=True, cv_folds=5):
    """
    Trains classifiers for multiclass problems.
    Primary metric: AUC-ROC OvR macro.
    Also reports macro F1 (all classes equal weight) and
    weighted F1 (accounts for class frequency).

    Returns trained_models, results_df, best_model_name, scaler.
    """
    if scale:
        scaler     = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)
    else:
        X_train_sc, X_test_sc = X_train, X_test
        scaler = None

    models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced',
                                                   multi_class='multinomial',
                                                   max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(class_weight='balanced',
                                                       n_estimators=100, random_state=42),
        'GBM':                 GradientBoostingClassifier(n_estimators=100, random_state=42),
    }
    if XGBOOST_AVAILABLE:
        models['XGBoost'] = XGBClassifier(objective='multi:softprob', random_state=42,
                                           verbosity=0, eval_metric='mlogloss')

    skf     = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}
    trained = {}

    for name, model in models.items():
        cv_f1 = cross_val_score(model, X_train_sc, y_train,
                                 cv=skf, scoring='f1_macro')
        model.fit(X_train_sc, y_train)
        preds      = model.predict(X_test_sc)
        preds_prob = model.predict_proba(X_test_sc)
        auc_ovr    = roc_auc_score(y_test, preds_prob,
                                    multi_class='ovr', average='macro')

        results[name] = {
            'CV F1 macro (mean)': round(cv_f1.mean(), 3),
            'CV F1 macro (std)':  round(cv_f1.std(),  3),
            'Test AUC (OvR)':     round(auc_ovr, 3),
            'Test F1 macro':      round(f1_score(y_test, preds, average='macro'), 3),
            'Test F1 weighted':   round(f1_score(y_test, preds, average='weighted'), 3),
            'Test Accuracy':      round(accuracy_score(y_test, preds), 3),
        }
        trained[name] = model

    results_df = pd.DataFrame(results).T.sort_values('Test AUC (OvR)', ascending=False)
    print('\n📊 MULTICLASS MODEL COMPARISON:')
    print(results_df.to_string())
    best_name = results_df.index[0]
    print(f'\n🏆 Best: {best_name} (AUC={results_df.loc[best_name, "Test AUC (OvR)"]})')

    return trained, results_df, best_name, scaler


def evaluate_multiclass(model, X_test, y_test, class_names, scaler=None):
    """
    Full multiclass evaluation:
    1. Classification report per class
    2. Normalized confusion matrix (shows % — better when class sizes differ)
    3. OvR ROC curves — one per class
    4. Per-class F1 bar chart
    """
    X_sc       = scaler.transform(X_test) if scaler else X_test
    preds      = model.predict(X_sc)
    preds_prob = model.predict_proba(X_sc)
    classes    = np.unique(y_test)
    y_bin      = label_binarize(y_test, classes=classes)

    print('=' * 50)
    print(classification_report(y_test, preds, target_names=class_names))
    print(f'AUC-ROC (macro OvR): {roc_auc_score(y_bin, preds_prob, multi_class="ovr", average="macro"):.3f}')

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Normalized confusion matrix
    cm = confusion_matrix(y_test, preds, normalize='true')
    sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', ax=axes[0],
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title('Normalized Confusion Matrix\n(row sums to 1)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # OvR ROC curves
    colors = plt.cm.Set2(np.linspace(0, 1, len(classes)))
    for i, (cls, color) in enumerate(zip(classes, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], preds_prob[:, i])
        axes[1].plot(fpr, tpr, color=color, lw=2,
                     label=f'{class_names[i]} (AUC={auc(fpr, tpr):.2f})')
    axes[1].plot([0,1],[0,1],'k--')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curves — One vs Rest')
    axes[1].legend(loc='lower right')

    # Per-class F1 bar chart
    report    = classification_report(y_test, preds,
                                       target_names=class_names, output_dict=True)
    metrics_df = pd.DataFrame(report).T.iloc[:-3][['precision', 'recall', 'f1-score']]
    metrics_df.plot(kind='bar', ax=axes[2],
                    color=['steelblue', 'tomato', 'green'], edgecolor='white')
    axes[2].set_title('Per-Class Metrics')
    axes[2].set_xticklabels(class_names, rotation=45)

    plt.tight_layout()
    plt.show()


# ── Calibration ────────────────────────────────────────────────────────────────

def check_and_calibrate(model, X_train, y_train, X_test, y_test,
                          scaler=None, method='isotonic'):
    """
    Plots reliability diagram before and after calibration.

    Perfect calibration: predicted probability of 0.8 means
    the event actually happens 80% of the time.

    Tree models (RF, GBM) tend to be overconfident — probabilities
    pushed toward 0 or 1. Calibration fixes this.

    method: 'isotonic' (flexible, needs >1000 samples)
            'sigmoid'  (Platt scaling, works with less data)

    Returns the calibrated model.
    """
    X_train_sc = scaler.transform(X_train) if scaler else X_train
    X_test_sc  = scaler.transform(X_test)  if scaler else X_test

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    prob_before         = model.predict_proba(X_test_sc)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, prob_before, n_bins=10)
    axes[0].plot(mean_pred, frac_pos, 's-', color='steelblue', label='Model')
    axes[0].plot([0,1],[0,1],'k--', label='Perfect')
    axes[0].set_title('Before Calibration')
    axes[0].set_xlabel('Mean Predicted Probability')
    axes[0].set_ylabel('Fraction of Positives')
    axes[0].legend()

    calibrated            = CalibratedClassifierCV(model, method=method, cv='prefit')
    calibrated.fit(X_train_sc, y_train)
    prob_after            = calibrated.predict_proba(X_test_sc)[:, 1]
    frac_pos2, mean_pred2 = calibration_curve(y_test, prob_after, n_bins=10)
    axes[1].plot(mean_pred2, frac_pos2, 's-', color='tomato', label='Calibrated')
    axes[1].plot([0,1],[0,1],'k--', label='Perfect')
    axes[1].set_title(f'After Calibration ({method})')
    axes[1].set_xlabel('Mean Predicted Probability')
    axes[1].set_ylabel('Fraction of Positives')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    print(f'Log Loss before: {log_loss(y_test, prob_before):.3f}')
    print(f'Log Loss after:  {log_loss(y_test, prob_after):.3f}')
    print('(Lower = better calibrated)')

    return calibrated
