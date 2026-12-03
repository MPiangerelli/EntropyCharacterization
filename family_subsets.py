#!/usr/bin/env python3
"""Subsets of seven descriptors with one member of each family against subsets
of seven drawn without regard to the families (200 each, logistic regression,
cross-validation as in extra_checks.minimal_set).
Output: results/csv/family_subsets.csv
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from extra_checks import cv_acc, load
from validation_helpers import DATASETS, fixed_models

warnings.filterwarnings('ignore')
FAMILIES = [['ApEn', 'SampEn', 'FuzzyEn', 'BE', 'DistEn'],
            ['PE', 'WPE', 'DE', 'FDispEn', 'SlopEn'],
            ['SE', 'WE', 'HjorthMob', 'HjorthComp'],
            ['MSE_mean', 'MSE_std', 'MSE_slope'],
            ['HFD', 'SVDE'], ['HVGEn'],
            ['PersEn_H0', 'PersEn_H1', 'PersEn_LSF']]
N = 200
rows = []
m = fixed_models()['LR']
for ds in DATASETS:
    df, feats, X, y, g = load(ds)
    rng = np.random.default_rng(42)
    fam = [cv_acc(m, X[:, [feats.index(rng.choice(f)) for f in FAMILIES]], y, g) for _ in range(N)]
    rnd = [cv_acc(m, X[:, rng.choice(len(feats), 7, replace=False)], y, g) for _ in range(N)]
    u = mannwhitneyu(fam, rnd, alternative='two-sided')
    rows.append({'dataset': ds, 'acc_23': cv_acc(m, X, y, g),
                 'family_median': np.median(fam), 'family_q05': np.quantile(fam, .05),
                 'family_q95': np.quantile(fam, .95),
                 'random_median': np.median(rnd), 'random_q05': np.quantile(rnd, .05),
                 'random_q95': np.quantile(rnd, .95),
                 'prob_family_better': u.statistic / N ** 2, 'p': u.pvalue})
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('results/csv/family_subsets.csv', index=False)
print((100 * pd.DataFrame(rows).set_index('dataset').drop(columns='p')).round(1).to_string())
