#!/usr/bin/env python3
"""Reads the runs of validation_protocol.py (results/validation) and writes
  results/csv/validation_hierarchy.csv    one row per dataset/protocol/model,
      with the bootstrap 95% interval over subjects for the LOSO protocols;
  results/csv/validation_per_subject.csv  subject-level decisions (LOSO);
  results/csv/validation_class_recall.csv per-class subject recall (LOSO).
"""
import os

import numpy as np
import pandas as pd

from validation_helpers import bootstrap_ci

RUN = 'results/validation'
OUT = 'results/csv'


def main():
    s = pd.read_csv(os.path.join(RUN, 'validation_summary.csv'))
    s['subj_acc_ci_lo'] = np.nan
    s['subj_acc_ci_hi'] = np.nan
    per, rec = [], []
    for i, r in s.iterrows():
        f = os.path.join(RUN, 'runs', f'{r.dataset_key}_{r.regime}_{r.clf}', 'subjects.csv')
        if r.regime not in ('V3', 'V4') or not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        lo, hi = bootstrap_ci(d.correct.values)
        s.loc[i, ['subj_acc_ci_lo', 'subj_acc_ci_hi']] = lo, hi
        d.insert(0, 'clf', r.clf); d.insert(0, 'regime', r.regime)
        d.insert(0, 'dataset', r.dataset)
        per.append(d)
        for cls, g in d.groupby('true_label'):
            rec.append({'dataset': r.dataset, 'regime': r.regime, 'clf': r.clf,
                        'class': cls, 'correct': int(g.correct.sum()),
                        'n': len(g), 'recall': g.correct.mean()})
    s.to_csv(os.path.join(OUT, 'validation_hierarchy.csv'), index=False)
    pd.concat(per).to_csv(os.path.join(OUT, 'validation_per_subject.csv'), index=False)
    pd.DataFrame(rec).to_csv(os.path.join(OUT, 'validation_class_recall.csv'), index=False)
    print(len(s), 'runs')


if __name__ == '__main__':
    main()
