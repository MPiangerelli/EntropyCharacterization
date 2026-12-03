#!/usr/bin/env python3
"""Permutation importance on held-out data, compared with the MI ranking.

For each dataset, for LR and RF:
  * out-of-fold permutation importance (drop in balanced accuracy when one
    descriptor is shuffled in the test fold); folds are subject-grouped on
    HRV and gait and segment-level otherwise;
  * RF Gini importance (in-sample);
  * MI(descriptor; class) ranking;
  * Kendall tau between the rankings.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import LabelEncoder

import validation_protocol as vp
from validation_helpers import descriptive_matrix, splits_for

SEED = 42
OUT = os.path.join('results', 'csv')
DATASETS = {
    'Synthetic-easy': ('results/features/features_easy.csv', 'label', None),
    'Synthetic-hard': ('results/features/features_hard.csv',
                       'label', None),
    'Bonn EEG':       ('results/features/features_eeg.csv', 'cls', None),
    'HRV':            ('results/features/features_hrv.csv', 'cls', 'subject'),
    'Gait':           ('results/features/features_gait.csv', 'cls', 'subject'),
}
META = {'label', 'cls', 'cls_name', 'subject'}


def models():
    # same pipelines as the validation (training-fold median imputation)
    return {'LR': vp.make_model('LR'), 'RF': vp.make_model('RF')}


def main():
    warnings.filterwarnings('ignore')
    imp_rows, tau_rows = [], []
    for ds, (path, ycol, gcol) in DATASETS.items():
        df = pd.read_csv(path)
        feats = [c for c in df.columns if c not in META]
        X = df[feats].values.astype(float)
        y = LabelEncoder().fit_transform(df[ycol].values)
        splits = splits_for(y, df[gcol].astype(str).values if gcol else None, 0)
        Xd = descriptive_matrix(X)
        mi = np.mean([mutual_info_classif(Xd, y, random_state=s)
                      for s in range(10)], axis=0)
        table = pd.DataFrame({'dataset': ds, 'feature': feats, 'MI': mi})
        for mname, model in models().items():
            folds = []
            for tr, te in splits:
                m = clone(model).fit(X[tr], y[tr])
                pi = permutation_importance(
                    m, X[te], y[te], scoring='balanced_accuracy',
                    n_repeats=30, random_state=SEED, n_jobs=6)
                folds.append(pi.importances_mean)
            table[f'perm_{mname}'] = np.mean(folds, axis=0)
            table[f'perm_{mname}_sd'] = np.std(folds, axis=0)
        rf = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xd, y)
        table['gini_RF'] = rf.feature_importances_
        for c in ('MI', 'perm_LR', 'perm_RF', 'gini_RF'):
            table[f'rank_{c}'] = table[c].rank(ascending=False).astype(int)
        imp_rows.append(table)
        for a, b in (('MI', 'perm_LR'), ('MI', 'perm_RF'), ('MI', 'gini_RF'),
                     ('perm_LR', 'perm_RF'), ('gini_RF', 'perm_RF')):
            t, p = kendalltau(table[a], table[b])
            tau_rows.append({'dataset': ds, 'ranking_A': a, 'ranking_B': b,
                             'kendall_tau': t, 'p': p})
        top = lambda c: ', '.join(table.sort_values(c, ascending=False)
                                  .feature.head(5))
        print(f'=== {ds}\n  MI      : {top("MI")}\n  perm LR : {top("perm_LR")}'
              f'\n  perm RF : {top("perm_RF")}\n  Gini RF : {top("gini_RF")}',
              flush=True)
    pd.concat(imp_rows).to_csv(os.path.join(OUT, 'explainability_importance.csv'),
                               index=False)
    tau = pd.DataFrame(tau_rows)
    tau.to_csv(os.path.join(OUT, 'explainability_kendall.csv'), index=False)
    print(tau.pivot(index=['ranking_A', 'ranking_B'], columns='dataset',
                    values='kendall_tau').round(2))


if __name__ == '__main__':
    main()
