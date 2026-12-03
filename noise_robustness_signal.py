#!/usr/bin/env python3
"""Noise robustness measured on the signals.

White Gaussian noise is added to each series at a given SNR, the 23
descriptors are recomputed, and classifiers fitted on clean training folds
are tested on the noisy held-out series.  Easy benchmark, 5-fold stratified
CV, five noise realisations per SNR.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

import entropy_metrics as em
import raw_data
from validation_helpers import fixed_models, splits_for

SEED = 42
OUT = os.path.join('results', 'csv', 'noise_robustness_signal.csv')
SNRS = [20, 10, 5, 0]
N_REAL = 5   # independent noise realisations per SNR


def feats(x):
    f = em.compute_all_features(x, mse_scales=10)
    # non-estimable values stay missing: the pipeline imputes them with the
    # median of the clean training fold
    return {k: (v if np.isfinite(v) else np.nan) for k, v in f.items()}


def main(smoke=False):
    warnings.filterwarnings('ignore')
    sig, y, _, df = raw_data.load('easy')
    names = raw_data.feature_names(df)
    keep = np.arange(0, 300, 10) if smoke else np.arange(300)
    sig = [sig[i] for i in keep]
    y, Xc = y[keep], df[names].values[keep]
    rng = np.random.default_rng(SEED)
    y = np.unique(y, return_inverse=True)[1]
    n_real = 1 if smoke else N_REAL
    noisy = {}
    for snr in (SNRS[-1:] if smoke else SNRS):
        for real in range(n_real):
            xs = [s + rng.normal(0, np.std(s) / 10 ** (snr / 20), len(s)) for s in sig]
            F = Parallel(n_jobs=6)(delayed(feats)(x) for x in xs)
            noisy[snr, real] = pd.DataFrame(F)[names].values.astype(float)
            print('features at', snr, 'dB, realisation', real, 'done', flush=True)
    rows = []
    splits = splits_for(y, None, 0)
    for mname, model in fixed_models().items():
        clean = []
        acc = {k: [] for k in noisy}
        for tr, te in splits:
            m = clone(model).fit(Xc[tr], y[tr])
            clean.append(m.score(Xc[te], y[te]))
            for k, Xn in noisy.items():
                acc[k].append(m.score(Xn[te], y[te]))
        rows.append({'clf': mname, 'snr_db': 'clean', 'acc_mean': np.mean(clean),
                     'acc_sd_realisations': 0.0, 'n_realisations': 1})
        for snr in sorted({k[0] for k in noisy}, reverse=True):
            per_real = [np.mean(acc[snr, r]) for r in range(n_real)]
            rows.append({'clf': mname, 'snr_db': snr, 'acc_mean': np.mean(per_real),
                         'acc_sd_realisations': np.std(per_real),
                         'n_realisations': n_real})
    out = pd.DataFrame(rows)
    if not smoke:
        out.to_csv(OUT, index=False)
    out['snr_db'] = out.snr_db.astype(str)
    print(out.pivot(index='clf', columns='snr_db', values='acc_mean').round(3))
    print(out.pivot(index='clf', columns='snr_db', values='acc_sd_realisations').round(3))


if __name__ == '__main__':
    main('--smoke' in sys.argv)
