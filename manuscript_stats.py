#!/usr/bin/env python3
"""Descriptive statistics of the manuscript, computed from results/features.
Outputs: results/csv/ms_*.csv.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.model_selection import (StratifiedKFold, learning_curve,
                                     permutation_test_score)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from statsmodels.stats.multitest import multipletests

import feature_analysis as fa
from validation_helpers import DATASETS, META_COLS, descriptive_matrix, fixed_models

warnings.filterwarnings('ignore')
OUT = 'results/csv'
SYN = {0: 'Regular', 1: 'Chaotic', 2: 'Stochastic'}
ORDER = {'Synthetic-easy': ['Regular', 'Chaotic', 'Stochastic'],
         'Synthetic-hard': ['Regular', 'Chaotic', 'Stochastic'],
         'Bonn EEG': ['Z', 'O', 'N', 'F', 'S'],
         'HRV': ['NSR', 'CHF'],
         'Gait': ['Healthy', 'Parkinson', 'Huntington', 'ALS']}


def load(ds):
    path, ycol, gcol = DATASETS[ds]
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c not in META_COLS]
    lab = df[ycol].map(SYN) if ycol == 'label' else df[ycol].astype(str)
    g = df[gcol].astype(str) if gcol else None
    return df, feats, lab.values, (g.values if g is not None else None)


def cliff(a, b):
    """Cliff's delta, positive when a tends to be larger than b."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    u = mannwhitneyu(a, b, alternative='two-sided').statistic
    return 2 * u / (len(a) * len(b)) - 1


def main():
    mi_all = pd.read_csv(f'{OUT}/mi_all_datasets.csv', index_col=0)

    # MI, Kruskal-Wallis and class means on every dataset (unit: segment,
    # or subject mean where subjects exist)
    rows, means = [], []
    for ds in DATASETS:
        df, feats, lab, g = load(ds)
        X = df[feats].astype(float)
        if g is not None:                      # subject means
            X = X.groupby(g).mean()
            lab_u = pd.Series(lab).groupby(g).first().reindex(X.index).values
        else:
            lab_u = lab
        k, n = len(ORDER[ds]), len(X)
        for f in feats:
            groups = [X[f].values[lab_u == c] for c in ORDER[ds]]
            groups = [v[np.isfinite(v)] for v in groups]
            H, p = kruskal(*groups)
            nn = sum(map(len, groups))
            rows.append({'dataset': ds, 'feature': f, 'unit_n': nn,
                         'MI': mi_all.loc[f, ds], 'KW_H': H, 'KW_p': p,
                         'eta2': max(0.0, (H - k + 1) / (nn - k))})
            for c, v in zip(ORDER[ds], groups):
                means.append({'dataset': ds, 'feature': f, 'class': c, 'n': len(v),
                              'mean': v.mean(), 'sd': v.std(ddof=1),
                              'median': np.median(v)})
    T = pd.DataFrame(rows)
    T['rank_MI'] = T.groupby('dataset').MI.rank(ascending=False).astype(int)
    T['rank_eta2'] = T.groupby('dataset').eta2.rank(ascending=False, method='min').astype(int)
    T['KW_p_holm'] = np.nan
    for ds, idx in T.groupby('dataset').groups.items():
        T.loc[idx, 'KW_p_holm'] = multipletests(T.loc[idx, 'KW_p'], method='holm')[1]
    T.to_csv(f'{OUT}/ms_mi_kw.csv', index=False)
    M = pd.DataFrame(means)
    M.to_csv(f'{OUT}/ms_class_means.csv', index=False)

    # NMI matrix on the easy benchmark and strongest pairs
    df, feats, lab, _ = load('Synthetic-easy')
    Xe = descriptive_matrix(df[feats].values)
    ye = LabelEncoder().fit(ORDER['Synthetic-easy']).transform(lab)
    N = fa.compute_nmi_matrix(Xe, feats)
    pd.DataFrame(N, index=feats, columns=feats).to_csv(f'{OUT}/ms_nmi_easy.csv')
    pairs = [(feats[i], feats[j], N[i, j]) for i in range(23) for j in range(i + 1, 23)]
    pd.DataFrame(pairs, columns=['a', 'b', 'nmi']).sort_values('nmi', ascending=False)\
        .to_csv(f'{OUT}/ms_nmi_pairs.csv', index=False)

    # MI estimator stability, easy vs hard
    dh, _, labh, _ = load('Synthetic-hard')
    Xh = descriptive_matrix(dh[feats].values)
    yh = LabelEncoder().fit(ORDER['Synthetic-hard']).transform(labh)
    bin_e, bin_h = fa._mi_ranking_binning(Xe, ye), fa._mi_ranking_binning(Xh, yh)
    knn_e, knn_h = mi_all['Synthetic-easy'].values, mi_all['Synthetic-hard'].values
    st = [('Easy benchmark, kNN vs binning', *kendalltau(knn_e, bin_e)),
          ('Hard benchmark, kNN vs binning', *kendalltau(knn_h, bin_h)),
          ('Easy vs hard benchmark, kNN estimator', *kendalltau(knn_e, knn_h)),
          ('Easy vs hard benchmark, binning estimator', *kendalltau(bin_e, bin_h))]
    pd.DataFrame(st, columns=['comparison', 'tau', 'p']).to_csv(
        f'{OUT}/ms_mi_stability.csv', index=False)

    # Bonn EEG, descriptive ordering of the five conditions
    df, feats, lab, _ = load('Bonn EEG')
    er = []
    for f in feats:
        v = {c: df[f].values[lab == c].astype(float) for c in 'ZONFS'}
        med = {c: np.median(v[c]) for c in v}
        er.append({'feature': f,
                   'delta_Z_S': cliff(v['Z'], v['S']), 'delta_N_S': cliff(v['N'], v['S']),
                   'delta_Z_N': cliff(v['Z'], v['N']), 'delta_F_S': cliff(v['F'], v['S']),
                   'delta_N_F': cliff(v['N'], v['F']),
                   'mean_Z': v['Z'].mean(), 'mean_S': v['S'].mean(),
                   'median_order': ''.join(sorted(med, key=med.get, reverse=True)),
                   'monotone_ZNFS': bool(med['Z'] > med['N'] > med['F'] > med['S'])})
    pd.DataFrame(er).to_csv(f'{OUT}/ms_eeg_effects.csv', index=False)

    # PCA of the standardised descriptors on every dataset
    pr, load_rows = [], []
    for ds in DATASETS:
        df, feats, lab, _ = load(ds)
        Z = StandardScaler().fit_transform(descriptive_matrix(df[feats].values))
        pca = PCA().fit(Z)
        ev = pca.explained_variance_ratio_
        pr.append({'dataset': ds, 'PC1': ev[0], 'PC2': ev[1], 'PC3': ev[2],
                   'cum3': ev[:3].sum()})
        for k in range(3):
            o = np.argsort(-np.abs(pca.components_[k]))[:5]
            load_rows.append({'dataset': ds, 'PC': k + 1,
                              'top5': ', '.join(f'{feats[i]} ({pca.components_[k][i]:+.2f})'
                                                for i in o)})
    pd.DataFrame(pr).to_csv(f'{OUT}/ms_pca_variance.csv', index=False)
    pd.DataFrame(load_rows).to_csv(f'{OUT}/ms_pca_loadings.csv', index=False)

    # Easy benchmark: permutation test and learning curve (random forest of
    # the ladder).  The learning curve shuffles the training indices: the
    # series are stored class by class, and without shuffling the smallest
    # training sets contain a single class.
    rf = fixed_models()['RF']
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    obs, perm, p = permutation_test_score(rf, df_easy_X(), ye, cv=cv, n_permutations=500,
                                          scoring='accuracy', random_state=42, n_jobs=6)
    sizes, tr, va = learning_curve(rf, df_easy_X(), ye, cv=cv, scoring='accuracy',
                                   train_sizes=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0],
                                   shuffle=True, random_state=42, n_jobs=6)
    json.dump({'perm_observed': float(obs), 'perm_mean': float(perm.mean()),
               'perm_sd': float(perm.std()), 'perm_max': float(perm.max()),
               'perm_p': float(p), 'n_perm': 500, 'perm_scores': perm.tolist(),
               'lc_sizes': sizes.tolist(), 'lc_val_mean': va.mean(1).tolist(),
               'lc_val_sd': va.std(1).tolist(), 'lc_train_mean': tr.mean(1).tolist()},
              open(f'{OUT}/ms_easy_robustness.json', 'w'), indent=1)
    print(T.groupby('dataset').apply(lambda d: d.sort_values('rank_MI').feature.head(7).tolist()))
    print(pd.DataFrame(st, columns=['comparison', 'tau', 'p']))
    print(pd.DataFrame(pr))
    print('perm', obs, perm.mean(), p, 'lc', sizes, va.mean(1).round(3))


def df_easy_X():
    df = pd.read_csv(DATASETS['Synthetic-easy'][0])
    return df[[c for c in df.columns if c not in META_COLS]].values.astype(float)


if __name__ == '__main__':
    main()
