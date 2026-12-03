#!/usr/bin/env python3
"""Effect of the embedding delay of PE, WPE and SVDE.

For tau in {1, 2, 3, 5, tau_MI} (tau_MI: first minimum of the auto-mutual
information of each series) the three descriptors are recomputed on all five
datasets.  Reported: their MI rank among the 23, and the accuracy with the
fixed classifiers (segments everywhere, leave-one-subject-out on HRV and
gait).  Outputs: results/tau/.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

import entropy_metrics as em
import raw_data
from validation_helpers import (descriptive_matrix, fixed_models, run_loso,
                                run_repeated)

OUT = os.path.join('results', 'tau')
TAUS = [1, 2, 3, 5, 'MI']
NAMES = {'easy': 'Synthetic-easy', 'hard': 'Synthetic-hard', 'eeg': 'Bonn EEG',
         'hrv': 'HRV', 'gait': 'Gait'}


def three(x, tau, m_ord):
    x = np.asarray(x, dtype=float)
    if tau == 'MI':
        tau = int(em._estimate_tau(x, max_tau=min(50, len(x) // 8)))
    tau = max(1, min(tau, (len(x) - 1) // 5))
    return (em.permutation_entropy(x, m=m_ord, tau=tau),
            em.weighted_permutation_entropy(x, m=m_ord, tau=tau),
            em.svd_entropy(x, tau=tau), tau)


def main(smoke=False):
    warnings.filterwarnings('ignore')
    os.makedirs(OUT, exist_ok=True)
    rank_rows, clf_rows = [], []
    for key, ds in NAMES.items():
        sig, y, g, df = raw_data.load(key)
        if smoke:
            keep = np.arange(0, len(sig), max(1, len(sig) // 40))
            sig = [sig[i] for i in keep]
            y, df = y[keep], df.iloc[keep].reset_index(drop=True)
            g = g[keep] if g is not None else None
        y = LabelEncoder().fit_transform(y)
        feats = raw_data.feature_names(df)
        m_ord = 3 if key == 'gait' else 5
        for tau in TAUS:
            d = df.copy()
            F = np.array(Parallel(n_jobs=6)(delayed(three)(s, tau, m_ord)
                                            for s in sig))
            d[['PE', 'WPE', 'SVDE']] = F[:, :3]
            if tau == 1:
                assert np.allclose(d[['PE', 'WPE', 'SVDE']], df[['PE', 'WPE', 'SVDE']]), key
            if not smoke:
                d.to_csv(os.path.join(OUT, f'features_{key}_tau{tau}.csv'), index=False)
            X = d[feats].values.astype(float)
            Xd = descriptive_matrix(X)
            mi = pd.Series(np.mean([mutual_info_classif(Xd, y, random_state=s)
                                    for s in range(10)], axis=0), index=feats)
            rk = mi.rank(ascending=False)
            for f in ('PE', 'WPE', 'SVDE'):
                rank_rows.append({'dataset': ds, 'tau': tau, 'feature': f,
                                  'MI': mi[f], 'rank_of_23': int(rk[f]),
                                  'median_tau_used': float(np.median(F[:, 3]))})
            nc = len(np.unique(y))
            for clf, model in fixed_models().items():
                if smoke and clf == 'RF':
                    continue
                r1, _ = run_repeated(ds, model, X, y, g, 'V1', 2 if smoke else 10, nc)
                row = {'dataset': ds, 'tau': tau, 'clf': clf,
                       'V1_acc': r1['acc_mean'], 'V1_bal_acc': r1['bal_acc_mean']}
                if g is not None:
                    r3, _ = run_loso(ds, model, X, y, g, nc)
                    row.update({'V3_acc': r3['acc_mean'],
                                'V3_subject_acc': r3['subj_acc_mean'],
                                'V3_ci_lo': r3['subj_acc_ci_lo'],
                                'V3_ci_hi': r3['subj_acc_ci_hi']})
                clf_rows.append(row)
            print(ds, 'tau', tau, 'done', flush=True)
    R, Cl = pd.DataFrame(rank_rows), pd.DataFrame(clf_rows)
    tag = '_smoke' if smoke else ''
    R.to_csv(os.path.join(OUT, f'tau_ranks{tag}.csv'), index=False)
    Cl.to_csv(os.path.join(OUT, f'tau_classification{tag}.csv'), index=False)
    R['tau'] = R.tau.astype(str); Cl['tau'] = Cl.tau.astype(str)
    order = [str(t) for t in TAUS]
    print(R.pivot_table(index=['dataset', 'feature'], columns='tau',
                        values='rank_of_23', sort=False)[order].astype(int).to_string())
    print((100 * Cl.pivot_table(index=['dataset', 'clf'], columns='tau',
                                values='V1_acc', sort=False)[order]).round(1).to_string())
    s = Cl.dropna(subset=['V3_subject_acc'])
    print((100 * s.pivot_table(index=['dataset', 'clf'], columns='tau',
                               values='V3_subject_acc', sort=False)[order]).round(1).to_string())


if __name__ == '__main__':
    main('--smoke' in sys.argv)
