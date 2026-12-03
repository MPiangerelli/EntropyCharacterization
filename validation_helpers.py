#!/usr/bin/env python3
"""Helpers shared by the secondary analyses.  Models, folds and decision rule
are those of validation_protocol.py:
  * models: training-fold median imputation, scaling, fixed hyperparameters;
  * folds: segment_folds / grouped_folds with seed SEED + repeat;
  * decision: argmax of the probabilities for segments; mean probability over
    the segments of a subject, then argmax, for subjects.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score)
from sklearn.model_selection import LeaveOneGroupOut

import validation_protocol as vp

SEED = vp.SEED
FEATURE_DIR = 'results/features'
DATASETS = {
    'Synthetic-easy': (f'{FEATURE_DIR}/features_easy.csv', 'label', None),
    'Synthetic-hard': (f'{FEATURE_DIR}/features_hard.csv', 'label', None),
    'Bonn EEG':       (f'{FEATURE_DIR}/features_eeg.csv', 'cls', None),
    'HRV':            (f'{FEATURE_DIR}/features_hrv.csv', 'cls', 'subject'),
    'Gait':           (f'{FEATURE_DIR}/features_gait.csv', 'cls', 'subject'),
}
META_COLS = {'label', 'cls', 'cls_name', 'subject'}


def fixed_models():
    """Ladder with the a-priori hyperparameters, as in the validation."""
    return {name: vp.make_model(name) for name in vp.MODELS}


def descriptive_matrix(X):
    """Column-median fill for analyses with no held-out evaluation.

    The feature tables contain one missing value (the multiscale
    slope of one gait window).  Rankings, correlations and embeddings need a
    complete matrix; classifiers do not use this function, they impute inside
    the training fold.
    """
    X = np.array(X, dtype=float)
    med = np.nanmedian(X, axis=0)
    idx = np.where(~np.isfinite(X))
    X[idx] = med[idx[1]]
    return X


def seg_metrics(y, yhat):
    return {'acc': accuracy_score(y, yhat),
            'bal_acc': balanced_accuracy_score(y, yhat),
            'macro_f1': f1_score(y, yhat, average='macro'),
            'kappa': cohen_kappa_score(y, yhat)}


def subject_level(y, proba, groups):
    subj, ys, p = vp.aggregate_subjects(y, proba, groups)
    return ys, p.argmax(axis=1), subj


def bootstrap_ci(correct, n_boot=5000, seed=SEED):
    """Percentile interval over resampled subjects, predictions held fixed."""
    correct = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(correct)
    means = correct[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def splits_for(y, groups, rep):
    if groups is None:
        return vp.segment_folds(y, SEED + rep)
    return vp.grouped_folds(y, groups, SEED + rep)


def cv_predict(model, X, y, splits, n_classes):
    """Out-of-fold probabilities; the model is cloned and refitted per fold."""
    proba = np.zeros((len(y), n_classes))
    for tr, te in splits:
        m = clone(model).fit(X[tr], y[tr])
        proba[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return proba


def run_repeated(name, model, X, y, groups, regime, n_rep, n_classes):
    """V1 (segments, groups ignored) or V2 (subject groups), repeated 5-fold."""
    rows = []
    for rep in range(n_rep):
        splits = splits_for(y, None if regime == 'V1' else groups, rep)
        proba = cv_predict(model, X, y, splits, n_classes)
        m = seg_metrics(y, proba.argmax(axis=1))
        if regime == 'V2':
            ys, yhs, _ = subject_level(y, proba, groups)
            m['subj_acc'] = accuracy_score(ys, yhs)
            m['subj_bal_acc'] = balanced_accuracy_score(ys, yhs)
        rows.append(m)
    df = pd.DataFrame(rows)
    out = {f'{c}_mean': df[c].mean() for c in df}
    out.update({f'{c}_sd': df[c].std(ddof=0) for c in df})
    out['unit'] = f'{n_rep} repeats of 5-fold'
    return out, None


def run_loso(name, model, X, y, groups, n_classes):
    """V3: leave one subject out, fixed configuration."""
    proba = cv_predict(model, X, y,
                       list(LeaveOneGroupOut().split(X, y, groups)), n_classes)
    out = {f'{k}_mean': v for k, v in seg_metrics(y, proba.argmax(axis=1)).items()}
    ys, yhs, subj = subject_level(y, proba, groups)
    correct = (ys == yhs).astype(float)
    lo, hi = bootstrap_ci(correct)
    out.update({'subj_acc_mean': correct.mean(),
                'subj_bal_acc_mean': balanced_accuracy_score(ys, yhs),
                'subj_acc_ci_lo': lo, 'subj_acc_ci_hi': hi,
                'unit': f'{len(subj)} held-out subjects'})
    per_subject = pd.DataFrame({'subject': subj, 'y_true': ys,
                                'y_pred': yhs, 'correct': correct})
    return out, per_subject
