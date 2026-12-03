#!/usr/bin/env python3
"""Comparison with the complexity-entropy causality plane (CECP).

The plane (H, C) is compared with planes of the same dimension: every pair of
the 23 descriptors (253 planes), same classifier, same cross-validation.

Cross-validation
  easy, hard, Bonn EEG : repeated stratified 5-fold on segments
  HRV, gait            : repeated subject-grouped stratified 5-fold

Outputs (results/csv)
  cecp_planes_all.csv      accuracy of every plane, per dataset and classifier
  cecp_planes_summary.csv  accuracy of the CECP, its rank among 254 planes,
                           best plane, reference accuracies (PE alone, all 23)
"""
import argparse
import itertools
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

import entropy_metrics as em
import raw_data
from validation_helpers import splits_for

SEED = 42
OUT_DIR = os.path.join('results', 'csv')
# Ordinal order for the CECP.  m = 5 as in the manuscript where N = 1000;
# m = 4 on the 128-stride gait windows so that N >= 5 m! still holds.
CECP_M = {'easy': 5, 'hard': 5, 'eeg': 5, 'hrv': 5, 'gait': 4}


def models():
    return {
        'SVM': Pipeline([('imp', SimpleImputer(strategy='median')),
                         ('sc', StandardScaler()),
                         ('clf', SVC(kernel='rbf', C=10, gamma='scale'))]),
        'LR':  Pipeline([('imp', SimpleImputer(strategy='median')),
                         ('sc', StandardScaler()),
                         ('clf', LogisticRegression(C=1.0, max_iter=5000))]),
    }


def make_splits(y, groups, n_rep):
    return [splits_for(y, groups, rep) for rep in range(n_rep)]


def score(model, X, y, splits):
    """Mean over repeats of (accuracy, balanced accuracy) on pooled folds."""
    acc, bal = [], []
    for rep in splits:
        pred = np.empty_like(y)
        for tr, te in rep:
            pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
        acc.append((pred == y).mean())
        bal.append(balanced_accuracy_score(y, pred))
    return float(np.mean(acc)), float(np.std(acc)), float(np.mean(bal))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    warnings.filterwarnings('ignore')
    os.makedirs(OUT_DIR, exist_ok=True)
    n_rep = 1 if args.smoke else 5
    all_rows, summ = [], []
    for name in ('easy', 'hard', 'eeg', 'hrv', 'gait'):
        sig, lab, groups, df = raw_data.load(name)
        feats = raw_data.feature_names(df)
        X = df[feats].values.astype(float)
        y = LabelEncoder().fit_transform(lab)
        groups = None if groups is None else np.asarray(groups).astype(str)
        m = CECP_M[name]
        HC = np.array([em.statistical_complexity(s, m=m) for s in sig])
        splits = make_splits(y, groups, n_rep)
        pairs = list(itertools.combinations(range(len(feats)), 2))
        if args.smoke:
            pairs = pairs[:10]
        print(f'=== {name}: n={len(y)}, CECP order m={m}, '
              f'{"subject-grouped" if groups is not None else "segment-level"}'
              f' CV', flush=True)
        for mname, model in models().items():
            a, s, b = score(model, HC, y, splits)
            rows = [{'dataset': name, 'clf': mname, 'plane': 'CECP (H, C)',
                     'acc': a, 'acc_sd': s, 'bal_acc': b}]
            for i, j in pairs:
                a2, s2, b2 = score(model, X[:, [i, j]], y, splits)
                rows.append({'dataset': name, 'clf': mname,
                             'plane': f'{feats[i]} + {feats[j]}',
                             'acc': a2, 'acc_sd': s2, 'bal_acc': b2})
            r = pd.DataFrame(rows)
            all_rows.append(r)
            others = r.iloc[1:]
            best = others.sort_values('acc', ascending=False).iloc[0]
            h_only = score(model, HC[:, [0]], y, splits)[0]
            c_only = score(model, HC[:, [1]], y, splits)[0]
            full = score(model, X, y, splits)[0]
            summ.append({
                'dataset': name, 'clf': mname, 'n': len(y),
                'chance': 1 / len(np.unique(y)), 'cecp_order_m': m,
                'cv': 'subject-grouped' if groups is not None else 'segment',
                'acc_H_only': h_only, 'acc_C_only': c_only,
                'acc_CECP': a, 'acc_CECP_sd': s,
                'rank_CECP_of_%d' % len(r): 1 + int((others.acc > a).sum()),
                'n_planes_better': int((others.acc > a).sum()),
                'median_plane_acc': others.acc.median(),
                'best_plane': best.plane, 'best_plane_acc': best.acc,
                'acc_23_features': full})
            x = summ[-1]
            print(f'  {mname}: H {h_only*100:.1f} | CECP {a*100:.1f} '
                  f'(rank {x["rank_CECP_of_%d" % len(r)]}/{len(r)}) | '
                  f'median plane {x["median_plane_acc"]*100:.1f} | best '
                  f'{best.plane} {best.acc*100:.1f} | all 23 {full*100:.1f}',
                  flush=True)
    tag = '_smoke' if args.smoke else ''
    pd.concat(all_rows).to_csv(
        os.path.join(OUT_DIR, f'cecp_planes_all{tag}.csv'), index=False)
    pd.DataFrame(summ).to_csv(
        os.path.join(OUT_DIR, f'cecp_planes_summary{tag}.csv'), index=False)
    print('Saved to', OUT_DIR)


if __name__ == '__main__':
    main()
