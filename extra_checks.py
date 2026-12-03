#!/usr/bin/env python3
"""1. Seven-descriptor subset against all 23 descriptors and against 200 random
   subsets of seven (same cross-validation).
2. Group tests with the subject as statistical unit (HRV, gait), on the
   per-subject means, next to the segment-level tests.
3. Redundancy on every dataset: Gaussian-copula total correlation, mean
   |Spearman| and number of principal components.
4. MI ranking on every dataset and Kendall tau between datasets.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, kruskal, mannwhitneyu, norm, rankdata
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from validation_helpers import (DATASETS, META_COLS, cv_predict,
                                descriptive_matrix, fixed_models, splits_for)

SEED = 42
OUT = os.path.join('results', 'csv')
S_STAR = ['WPE', 'SlopEn', 'SE', 'MSE_slope', 'HFD', 'HVGEn', 'PersEn_LSF']


def load(ds):
    path, ycol, gcol = DATASETS[ds]
    df = pd.read_csv(path)
    feats = [c for c in df.columns if c not in META_COLS]
    y = LabelEncoder().fit_transform(df[ycol].values)
    g = df[gcol].astype(str).values if gcol else None
    return df, feats, df[feats].values.astype(float), y, g


def cv_acc(model, X, y, g, seed=SEED):
    splits = (splits_for(y, None, 0) if g is None
              else list(LeaveOneGroupOut().split(X, y, g)))
    proba = cv_predict(model, X, y, splits, len(np.unique(y)))
    return accuracy_score(y, proba.argmax(axis=1))


def minimal_set():
    rows = []
    rng = np.random.default_rng(SEED)
    for ds in DATASETS:
        df, feats, X, y, g = load(ds)
        idx = [feats.index(f) for f in S_STAR]
        for mname in ('LR', 'SVM'):
            m = fixed_models()[mname]
            a_all = cv_acc(m, X, y, g)
            a_s = cv_acc(m, X[:, idx], y, g)
            rnd = [cv_acc(m, X[:, rng.choice(len(feats), 7, replace=False)],
                          y, g) for _ in range(200 if mname == 'LR' else 0)]
            rows.append({'dataset': ds, 'clf': mname,
                         'cv': 'LOSO' if g is not None else '5-fold segments',
                         'acc_23': a_all, 'acc_Sstar': a_s,
                         'random7_median': np.median(rnd) if rnd else np.nan,
                         'random7_q05': np.quantile(rnd, .05) if rnd else np.nan,
                         'random7_q95': np.quantile(rnd, .95) if rnd else np.nan,
                         'Sstar_percentile_among_random7':
                             100 * np.mean(np.array(rnd) < a_s) if rnd else np.nan})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, 'minimal_set.csv'), index=False)


def subject_tests():
    rows = []
    for ds in ('HRV', 'Gait'):
        df, feats, X, y, g = load(ds)
        ycol = DATASETS[ds][1]
        sub = df.groupby('subject')[feats].mean()   # missing windows skipped
        scls = df.groupby('subject')[ycol].first()
        for f in feats:
            seg = [df.loc[df[ycol] == c, f].dropna().values for c in sorted(df[ycol].unique())]
            sbj = [sub.loc[scls == c, f].dropna().values for c in sorted(scls.unique())]
            if len(seg) == 2:
                p_seg = mannwhitneyu(*seg, alternative='two-sided')[1]
                p_sub = mannwhitneyu(*sbj, alternative='two-sided')[1]
                u = mannwhitneyu(*sbj, alternative='two-sided')[0]
                eff = 2 * u / (len(sbj[0]) * len(sbj[1])) - 1   # rank-biserial
            else:
                p_seg = kruskal(*seg)[1]
                h, p_sub = kruskal(*sbj)
                n = sum(map(len, sbj))
                eff = (h - len(sbj) + 1) / (n - len(sbj))        # eta^2
            rows.append({'dataset': ds, 'feature': f, 'p_segment': p_seg,
                         'p_subject': p_sub, 'effect_subject': eff,
                         'n_segments': len(df), 'n_subjects': sum(map(len, sbj))})
    out = pd.DataFrame(rows)
    for ds, d in out.groupby('dataset'):
        m = len(d)
        d = d.sort_values('p_subject')
        holm = (d.p_subject.values * (m - np.arange(m))).clip(max=1)
        holm = np.maximum.accumulate(holm)
        out.loc[d.index, 'p_subject_holm'] = holm
    out.to_csv(os.path.join(OUT, 'subject_level_tests.csv'), index=False)
    for ds, d in out.groupby('dataset'):
        print(ds, 'p<0.05: segment', (d.p_segment < .05).sum(),
              '| subject', (d.p_subject < .05).sum(),
              '| subject Holm', (d.p_subject_holm < .05).sum(), 'of', len(d))
        print(d.sort_values('p_subject').head(6)[
            ['feature', 'p_segment', 'p_subject', 'p_subject_holm',
             'effect_subject']].to_string(index=False))


def _binned_tc(X, n_bins=8):
    H = 0.0
    codes = []
    for j in range(X.shape[1]):
        q = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_bins + 1)))
        d = np.clip(np.searchsorted(q, X[:, j], side='right') - 1, 0, len(q) - 2)
        p = np.bincount(d) / len(d)
        p = p[p > 0]
        H += -(p * np.log2(p)).sum()
        codes.append(d)
    _, cnt = np.unique(np.stack(codes, 1), axis=0, return_counts=True)
    p = cnt / cnt.sum()
    return H, -(p * np.log2(p)).sum()


def redundancy():
    rows = []
    for ds in DATASETS:
        df, feats, X, y, g = load(ds)
        X = descriptive_matrix(X)
        n, k = X.shape
        Xs = (X - X.mean(0)) / X.std(0)
        ev_lin = np.clip(np.linalg.eigvalsh(np.corrcoef(Xs, rowvar=False)), 0, None)
        Z = norm.ppf((np.apply_along_axis(rankdata, 0, X) - 0.5) / n)
        R = np.corrcoef(Z, rowvar=False)
        ev = np.clip(np.linalg.eigvalsh(R), 1e-12, None)
        rho = np.abs(pd.DataFrame(X).corr('spearman').values)
        sumH, jointH = _binned_tc(X)
        rows.append({
            'dataset': ds, 'n': n,
            'binned_sum_marginals_bits': sumH, 'binned_joint_bits': jointH,
            'log2_n': np.log2(n), 'binned_TC_bits': sumH - jointH,
            'mean_abs_spearman': rho[np.triu_indices(k, 1)].mean(),
            'frac_pairs_abs_rho_gt_0.8': (rho[np.triu_indices(k, 1)] > .8).mean(),
            'n_PC_90pct': int(np.searchsorted(
                np.cumsum(np.sort(ev_lin)[::-1]) / ev_lin.sum(), 0.90) + 1),
            'n_PC_90pct_normal_scores': int(np.searchsorted(
                np.cumsum(np.sort(ev)[::-1]) / ev.sum(), 0.90) + 1),
            'participation_ratio': ev.sum() ** 2 / (ev ** 2).sum(),
            'gaussian_copula_TC_bits': -0.5 * np.log2(ev).sum(),
            'smallest_eigenvalue': ev.min()})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, 'redundancy_all_datasets.csv'), index=False)
    print(out.round(3).T.to_string())


def rankings():
    mi = {}
    for ds in DATASETS:
        df, feats, X, y, g = load(ds)
        X = descriptive_matrix(X)
        mi[ds] = pd.Series(np.mean([mutual_info_classif(X, y, random_state=s)
                                    for s in range(10)], axis=0), index=feats)
    tab = pd.DataFrame(mi)
    tab.to_csv(os.path.join(OUT, 'mi_all_datasets.csv'))
    for ds in tab:
        print(f'{ds:15s}', ', '.join(tab[ds].sort_values(ascending=False).index[:6]))
    names = list(tab)
    K = pd.DataFrame([[kendalltau(tab[a], tab[b])[0] for b in names]
                      for a in names], index=names, columns=names)
    K.to_csv(os.path.join(OUT, 'mi_kendall_between_datasets.csv'))
    print(K.round(2).to_string())
    r = tab.rank(ascending=False)
    print('S* ranks per dataset:\n', r.loc[S_STAR].astype(int).to_string())
    print('mean rank, best 8:\n', r.mean(1).sort_values().head(8).round(1).to_string())


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    redundancy()
    rankings()
    subject_tests()
    minimal_set()
