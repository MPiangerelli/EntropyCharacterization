"""Validation hierarchy (segment-level and subject-level) on the feature tables.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, ParameterGrid, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import raw_data

SEED = 42
DISPLAY_NAMES = {'easy': 'Synthetic-easy', 'hard': 'Synthetic-hard', 'eeg': 'Bonn EEG',
                 'hrv': 'HRV', 'gait': 'Gait'}
MODELS = ('LR', 'kNN', 'SVM', 'RF')
REGIMES = ('V1', 'V2', 'V3', 'V4', 'T1n', 'T3n')
MI_CACHE = OrderedDict()


def mi_score(matrix, target):
    """Cache scores only by the complete fold-training arrays and targets."""
    digest = hashlib.sha256(np.ascontiguousarray(matrix).tobytes())
    digest.update(np.ascontiguousarray(target).tobytes())
    digest.update(str(matrix.shape).encode())
    key = digest.hexdigest()
    if key not in MI_CACHE:
        MI_CACHE[key] = mutual_info_classif(matrix, target, random_state=SEED)
        if len(MI_CACHE) > 4096:
            MI_CACHE.popitem(last=False)
    return MI_CACHE[key].copy()


def make_model(name, selection=False):
    classifiers = {
        'LR': LogisticRegression(C=1., max_iter=5000, random_state=SEED),
        'kNN': KNeighborsClassifier(n_neighbors=5, n_jobs=1),
        'SVM': SVC(C=10., kernel='rbf', gamma='scale', probability=True, random_state=SEED),
        'RF': RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1),
    }
    steps = [('imp', SimpleImputer(strategy='median', keep_empty_features=True))]
    if name != 'RF':
        steps.append(('sc', StandardScaler()))
    if selection:
        steps.append(('sel', SelectKBest(mi_score)))
    steps.append(('clf', classifiers[name]))
    return Pipeline(steps)


def parameter_grid(name, n_features):
    selected = [value for value in (7, 12) if value < n_features] + ['all']
    parameters = {
        'LR': {'clf__C': [.1, 1., 10.]},
        'kNN': {'clf__n_neighbors': [3, 5, 7]},
        'SVM': {'clf__C': [1., 10., 100.]},
        'RF': {'clf__max_depth': [None, 5]},
    }[name]
    return list(ParameterGrid({'sel__k': selected, **parameters}))


def validate_groups(target, groups):
    unique, first = np.unique(groups, return_index=True)
    labels = target[first]
    for group, label in zip(unique, labels):
        if not np.all(target[groups == group] == label):
            raise ValueError(f'A subject has inconsistent labels: {group}')
    return unique, labels


def grouped_folds(target, groups, seed=SEED, n_splits=5):
    """Stratify actual subjects, then expand their windows; every fold has all classes."""
    unique, labels = validate_groups(target, groups)
    n_splits = min(n_splits, int(np.bincount(labels).min()))
    if n_splits < 2:
        raise ValueError('Too few subjects per class for grouped validation')
    splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    folds = []
    for training_groups, testing_groups in splitter.split(unique, labels):
        training = np.flatnonzero(np.isin(groups, unique[training_groups]))
        testing = np.flatnonzero(np.isin(groups, unique[testing_groups]))
        assert not set(groups[training]) & set(groups[testing])
        assert set(target[training]) == set(target[testing]) == set(target)
        folds.append((training, testing))
    return folds


def segment_folds(target, seed=SEED, n_splits=5):
    n_splits = min(n_splits, int(np.bincount(target).min()))
    if n_splits < 2:
        raise ValueError('Too few observations per class')
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(target)), target))


def aggregate_subjects(target, probabilities, groups):
    unique, labels = validate_groups(target, groups)
    averaged = np.array([probabilities[groups == subject].mean(axis=0) for subject in unique])
    return unique, labels, averaged


def aligned_probabilities(fitted, matrix, n_classes):
    probabilities = np.zeros((len(matrix), n_classes))
    probabilities[:, fitted.classes_] = fitted.predict_proba(matrix)
    return probabilities


def fit_checked(model, matrix, target, warning_rows, context):
    if np.isnan(matrix).all(axis=0).any():
        raise ValueError(f'An entire training feature is missing: {context}')
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        fitted = clone(model).fit(matrix, target)
    for item in captured:
        warning_rows.append({'context': context, 'category': item.category.__name__, 'message': str(item.message)})
    return fitted


def select_parameters(model_name, matrix, target, groups, grouped, warning_rows, context):
    folds = grouped_folds(target, groups) if grouped else segment_folds(target)
    records = []
    best_score, best_parameters = -np.inf, None
    for parameters in parameter_grid(model_name, matrix.shape[1]):
        probabilities = np.zeros((len(target), len(np.unique(target))))
        model = make_model(model_name, selection=True).set_params(**parameters)
        for fold, (training, testing) in enumerate(folds):
            fitted = fit_checked(model, matrix[training], target[training], warning_rows,
                                 f'{context}:inner{fold}:{json.dumps(parameters, sort_keys=True)}')
            probabilities[testing] = aligned_probabilities(fitted, matrix[testing], probabilities.shape[1])
        if grouped:
            _, truth, scores = aggregate_subjects(target, probabilities, groups)
        else:
            truth, scores = target, probabilities
        score = balanced_accuracy_score(truth, scores.argmax(axis=1))
        records.append({'parameters': parameters, 'pooled_oof_balanced_accuracy': float(score)})
        if score > best_score:
            best_score, best_parameters = score, parameters
    return best_parameters, records, folds


def metrics_for(target, predicted, n_classes):
    return {'acc': float(accuracy_score(target, predicted)),
            'bal_acc': float(balanced_accuracy_score(target, predicted)),
            'macro_f1': float(f1_score(target, predicted, labels=list(range(n_classes)), average='macro', zero_division=0)),
            'kappa': float(cohen_kappa_score(target, predicted)),
            'correct': int(np.count_nonzero(target == predicted)), 'n_units': len(target)}


def load_dataset(name, extraction_root):
    root = Path(extraction_root)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['status'] != 'complete' or manifest['scope'] != 'feature_extraction_only':
        raise ValueError('Complete extracted features are required')
    for filename in (f'features/features_{name}.csv', f'features/metadata_{name}.csv'):
        if raw_data.file_hash(root / filename) != manifest['outputs'][filename]:
            raise ValueError(f'Input hash mismatch: {filename}')
    frame = pd.read_csv(root / 'features' / f'features_{name}.csv', float_precision='round_trip')
    metadata = pd.read_csv(root / 'features' / f'metadata_{name}.csv')
    names = raw_data.feature_names(frame)
    if len(names) != 23 or len(metadata) != len(frame):
        raise ValueError('Invalid feature schema or provenance length')
    matrix = frame[names].to_numpy(dtype=float)
    if np.isinf(matrix).any():
        raise ValueError('Infinite inputs require an explicit upstream policy')
    if [raw_data.signal_hash(row) for row in matrix] != metadata.feature_sha256.tolist():
        raise ValueError('Feature row order or content differs from provenance')
    encoder = LabelEncoder()
    target = encoder.fit_transform(frame['label' if name in ('easy', 'hard') else 'cls'])
    groups = frame.subject.astype(str).to_numpy() if name in ('hrv', 'gait') else None
    if groups is not None:
        validate_groups(target, groups)
    return {'name': name, 'matrix': matrix, 'target': target, 'groups': groups,
            'classes': encoder.classes_.astype(str).tolist(), 'features': names,
            'row_ids': metadata.row_id.tolist()}


def outer_folds(data, regime, repeat):
    if regime in ('V3', 'V4'):
        return list(LeaveOneGroupOut().split(data['matrix'], data['target'], data['groups']))
    if regime in ('V2', 'T3n'):
        return grouped_folds(data['target'], data['groups'], SEED + repeat)
    return segment_folds(data['target'], SEED + repeat)


def run_task(data, regime, model_name, n_repeats, output):
    directory = Path(output) / 'runs' / f'{data["name"]}_{regime}_{model_name}'
    directory.mkdir(parents=True, exist_ok=False)
    matrix, target, groups = data['matrix'], data['target'], data['groups']
    n_classes = len(data['classes'])
    grouped = regime in ('V2', 'V3', 'V4', 'T3n')
    nested = regime in ('V4', 'T1n', 'T3n') and model_name != 'Majority'
    repetitions = 1 if regime in ('V3', 'V4') else (3 if regime in ('T1n', 'T3n') else n_repeats)
    predictions, subject_rows, repeat_scores, split_records, tuning_records, warning_rows = [], [], [], [], [], []
    started = time.monotonic()
    for repeat in range(repetitions):
        probabilities = np.full((len(target), n_classes), np.nan)
        for fold, (training, testing) in enumerate(outer_folds(data, regime, repeat)):
            context = f'{data["name"]}:{regime}:{model_name}:rep{repeat}:fold{fold}'
            if grouped and set(groups[training]) & set(groups[testing]):
                raise ValueError(f'Subject leakage: {context}')
            record = {'repeat': repeat, 'fold': fold,
                      'training_row_ids': [data['row_ids'][index] for index in training],
                      'testing_row_ids': [data['row_ids'][index] for index in testing],
                      'training_class_counts': np.bincount(target[training], minlength=n_classes).tolist(),
                      'testing_class_counts': np.bincount(target[testing], minlength=n_classes).tolist()}
            if model_name == 'Majority':
                baseline_target = validate_groups(target[training], groups[training])[1] if grouped else target[training]
                decision = int(np.bincount(baseline_target, minlength=n_classes).argmax())
                probabilities[testing] = np.eye(n_classes)[decision]
            else:
                if nested:
                    parameters, candidates, inner = select_parameters(
                        model_name, matrix[training], target[training],
                        groups[training] if grouped else None, grouped, warning_rows, context)
                    model = make_model(model_name, selection=True).set_params(**parameters)
                    tuning_records.append({'repeat': repeat, 'fold': fold, 'selected_parameters': parameters,
                                           'objective': 'pooled subject balanced accuracy' if grouped else 'pooled segment balanced accuracy',
                                           'candidates': candidates})
                    record['inner'] = [{'training_row_ids': [data['row_ids'][training[index]] for index in inner_train],
                                        'testing_row_ids': [data['row_ids'][training[index]] for index in inner_test],
                                        'training_class_counts': np.bincount(target[training][inner_train], minlength=n_classes).tolist(),
                                        'testing_class_counts': np.bincount(target[training][inner_test], minlength=n_classes).tolist()}
                                       for inner_train, inner_test in inner]
                else:
                    model = make_model(model_name)
                fitted = fit_checked(model, matrix[training], target[training], warning_rows, context)
                probabilities[testing] = aligned_probabilities(fitted, matrix[testing], n_classes)
                record['training_missing_cells'] = int(np.isnan(matrix[training]).sum())
                record['testing_missing_cells'] = int(np.isnan(matrix[testing]).sum())
                record['imputer_statistics'] = dict(zip(data['features'], fitted.named_steps['imp'].statistics_.tolist()))
                if nested:
                    record['selected_features'] = np.asarray(data['features'])[fitted.named_steps['sel'].get_support()].tolist()
            split_records.append(record)
            if regime in ('V3', 'V4') and (fold + 1) % 10 == 0:
                print(f'{context}: {fold + 1} outer subjects completed', flush=True)
        if not np.isfinite(probabilities).all():
            raise ValueError('Incomplete or nonfinite out-of-fold predictions')
        decisions = probabilities.argmax(axis=1)
        scores = {'repeat': repeat, **metrics_for(target, decisions, n_classes)}
        for index, identifier in enumerate(data['row_ids']):
            predictions.append({'repeat': repeat, 'row_id': identifier,
                                'subject': groups[index] if groups is not None else None,
                                'y_true': int(target[index]), 'y_pred': int(decisions[index]),
                                'true_label': data['classes'][target[index]], 'predicted_label': data['classes'][decisions[index]],
                                **{f'p_{column}': float(value) for column, value in enumerate(probabilities[index])}})
        if grouped:
            unique, truth, averages = aggregate_subjects(target, probabilities, groups)
            predicted = averages.argmax(axis=1)
            subject_metrics = metrics_for(truth, predicted, n_classes)
            scores.update({f'subj_{key}': value for key, value in subject_metrics.items()})
            for index, subject in enumerate(unique):
                subject_rows.append({'repeat': repeat, 'subject': subject, 'y_true': int(truth[index]),
                                     'y_pred': int(predicted[index]), 'correct': int(truth[index] == predicted[index]),
                                     'true_label': data['classes'][truth[index]], 'predicted_label': data['classes'][predicted[index]],
                                     'tied_maximum': int(np.count_nonzero(averages[index] == averages[index].max()) > 1),
                                     **{f'p_{column}': float(value) for column, value in enumerate(averages[index])}})
        repeat_scores.append(scores)
    repeats = pd.DataFrame(repeat_scores)
    summary = {'dataset': DISPLAY_NAMES[data['name']], 'dataset_key': data['name'], 'regime': regime, 'clf': model_name,
               'n': len(target), 'repeats': repetitions, 'chance': 1. / n_classes,
               'unit': 'held-out subjects' if regime in ('V3', 'V4') else f'{repetitions} repeated out-of-fold evaluations',
               'wall_seconds': time.monotonic() - started}
    for column in repeats:
        if column != 'repeat':
            summary[f'{column}_mean'] = float(repeats[column].mean())
            summary[f'{column}_sd'] = float(repeats[column].std(ddof=0))
    repeats.to_csv(directory / 'scores_by_repeat.csv', index=False)
    pd.DataFrame(predictions).to_csv(directory / 'predictions.csv', index=False)
    if subject_rows:
        pd.DataFrame(subject_rows).to_csv(directory / 'subjects.csv', index=False)
    for name, value in (('splits', split_records), ('tuning', tuning_records), ('warnings', warning_rows),
                        ('classes', data['classes']), ('summary', summary)):
        (directory / f'{name}.json').write_text(json.dumps(value, indent=2) + '\n')
    print(f'{data["name"]} {regime} {model_name}: segment={summary["acc_mean"]:.4f} '
          f'subject={summary.get("subj_acc_mean", float("nan")):.4f}', flush=True)
    return summary


def run(extraction_root, output, jobs=4, n_repeats=10, resume=False):
    output = Path(output)
    source = Path(__file__).resolve()
    extraction_root = Path(extraction_root)
    signature = {'script_sha256': raw_data.file_hash(source),
                 'feature_manifest_sha256': raw_data.file_hash(extraction_root / 'manifest.json'),
                 'repeats_fixed': n_repeats, 'repeats_nested': 3, 'seed': SEED,
                 'decision': 'argmax predict_proba for segments; average probabilities then argmax for subjects',
                 'group_folds': 'stratify unique subjects, five folds when supported',
                 'nested_objective': 'pooled inner OOF balanced accuracy at the evaluated unit',
                 'imputation': 'training-fold median; no missingness indicators',
                 'svm_calibration': 'SVC internal calibration on training rows only, not group-calibrated; no risk-calibration claim'}
    manifest_path = output / 'manifest.json'
    if resume:
        previous = json.loads(manifest_path.read_text())
        if previous['signature'] != signature:
            raise ValueError('Cannot mix results from different code, features or settings')
    else:
        output.mkdir(parents=True, exist_ok=False)
    manifest = {'status': 'running', 'signature': signature, 'completed_runs': 0,
                'python': platform.python_version(), 'platform': platform.platform(),
                'jobs': jobs, 'packages': {name: importlib.metadata.version(name)
                                         for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib')},
                'thread_environment': {name: os.environ.get(name) for name in
                                       ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')}}
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    completed, tasks = [], []
    for regime in REGIMES:
        for name in raw_data.DATASETS:
            if regime in ('V2', 'V3', 'V4', 'T3n') and name not in ('hrv', 'gait'):
                continue
            data = load_dataset(name, extraction_root)
            for model in (*MODELS, 'Majority'):
                summary_path = output / 'runs' / f'{name}_{regime}_{model}' / 'summary.json'
                if resume and summary_path.exists():
                    completed.append(json.loads(summary_path.read_text()))
                else:
                    directory = summary_path.parent
                    if directory.exists():
                        raise ValueError(f'An incomplete run needs investigation before resume: {directory}')
                    tasks.append((data, regime, model))
    manifest['planned_runs'] = len(tasks) + len(completed)
    try:
        generated = Parallel(n_jobs=jobs, return_as='generator_unordered', batch_size=1)(
            delayed(run_task)(data, regime, model, n_repeats, output) for data, regime, model in tasks)
        for summary in generated:
            completed.append(summary)
            pd.DataFrame(completed).sort_values(['dataset', 'regime', 'clf']).to_csv(output / 'validation_summary.csv', index=False)
            manifest['completed_runs'] = len(completed)
            manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        manifest['status'] = 'complete'
        manifest['completed_runs'] = len(completed)
    except Exception as error:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    return pd.DataFrame(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extraction', default='results', type=Path)
    parser.add_argument('--output', default='results/validation', type=Path)
    parser.add_argument('--jobs', default=4, type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.extraction, args.output, args.jobs, resume=args.resume)


if __name__ == '__main__':
    main()
