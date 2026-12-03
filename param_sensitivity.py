#!/usr/bin/env python3
"""Sensitivity of the MI ranking to the parameters of the descriptors.

Each parameterised descriptor is recomputed on a grid of settings on the easy
benchmark, the hard benchmark and the Bonn EEG segments.  For each setting:
MI with the class, Kruskal-Wallis eta^2, and the rank the descriptor would
take among the 23 with the others at their defaults.

python3 param_sensitivity.py --smoke   # 12 series per dataset
python3 param_sensitivity.py           # full run
"""
import argparse
import os
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.feature_selection import mutual_info_classif

import entropy_metrics as em
import raw_data

SEED = 42
OUT_DIR = os.path.join('results', 'csv')
MAXQ = 300   # same sub-sampling as compute_all_features for O(N^2) measures


def fast(x):
    return x if len(x) <= MAXQ else x[::max(1, len(x) // MAXQ)][:MAXQ]


def mse_summary(x, max_scale):
    """(mean, sd, slope, n_finite_scales) of the MSE profile.

    Same rule as entropy_metrics.compute_all_features: the summaries use the
    scales with a finite sample entropy, and the slope needs at least two.
    """
    vals = em.multiscale_entropy_robust(x, max_scale=max_scale)
    ok = np.where(np.isfinite(vals))[0]
    if len(ok) == 0:
        return np.nan, np.nan, np.nan, 0
    slope = np.polyfit(ok, vals[ok], 1)[0] if len(ok) >= 2 else np.nan
    return np.mean(vals[ok]), np.std(vals[ok]), slope, len(ok)


def variants(x):
    """All (feature, setting) values for one series."""
    out = {}
    xf = fast(x)
    sd = np.std(xf)
    tau_mi = em._estimate_tau(x)
    out[('tau_MI', 'value')] = tau_mi
    for m in (3, 4, 5, 6):
        for tname, tau in (('tau=1', 1), ('tau=MI', tau_mi)):
            if (m - 1) * tau >= len(x) - 10:
                out[('PE', f'm={m},{tname}')] = np.nan
                out[('WPE', f'm={m},{tname}')] = np.nan
                continue
            out[('PE', f'm={m},{tname}')] = em.permutation_entropy(x, m, tau)
            out[('WPE', f'm={m},{tname}')] = \
                em.weighted_permutation_entropy(x, m, tau)
    for m in (2, 3):
        for rf in (0.10, 0.15, 0.20, 0.25):
            key = f'm={m},r={rf:.2f}'
            out[('ApEn', key)] = em.approximate_entropy(xf, m, rf * sd)
            v = em.sample_entropy(xf, m, rf * sd + 1e-12)
            out[('SampEn', key)] = v if np.isfinite(v) else np.nan
            out[('FuzzyEn', key)] = em.fuzzy_entropy(xf, m, rf * sd)
    for m in (2, 3):
        for c in (4, 6, 8):
            out[('DE', f'm={m},c={c}')] = em.dispersion_entropy(x, m, c)
            out[('FDispEn', f'm={m},c={c}')] = \
                em.fluctuation_dispersion_entropy(x, m, c)
    for m in (3, 5, 7):
        for tname, tau in (('tau=1', 1), ('tau=MI', tau_mi)):
            out[('SVDE', f'm={m},{tname}')] = em.svd_entropy(x, m, tau)
    for smax in (5, 10, 20):
        tag = f'scales=1..{smax}'
        mu, sg, sl, nv = mse_summary(x, smax)
        out[('MSE_mean', tag)] = mu
        out[('MSE_std', tag)] = sg
        out[('MSE_slope', tag)] = sl
        out[('MSE_nvalid', tag)] = nv
    return out


def _work(x):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return variants(np.asarray(x, dtype=float))


DEFAULT = {'PE': 'm=5,tau=1', 'WPE': 'm=5,tau=1', 'ApEn': 'm=2,r=0.20',
           'SampEn': 'm=2,r=0.20', 'FuzzyEn': 'm=2,r=0.20',
           'DE': 'm=3,c=6', 'FDispEn': 'm=3,c=6', 'SVDE': 'm=5,tau=1',
           'MSE_mean': 'scales=1..10', 'MSE_std': 'scales=1..10',
           'MSE_slope': 'scales=1..10'}


def load_datasets(smoke):
    # signals and feature tables through the same loader
    ds = {}
    for name in ('easy', 'hard', 'eeg'):
        sig, lab, _, frame = raw_data.load(name)
        ds[name] = (sig, np.asarray(lab), frame)
    if smoke:
        for k, (s, y, c) in ds.items():
            idx = np.linspace(0, len(s) - 1, 12).astype(int)
            ds[k] = ([s[i] for i in idx], y[idx], c.iloc[idx].reset_index(drop=True))
    return ds


def eta2(v, y):
    groups = [v[y == c] for c in np.unique(y)]
    h, p = kruskal(*groups)
    return (h - len(groups) + 1) / (len(v) - len(groups)), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--jobs', type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = '_smoke' if args.smoke else ''
    rows, checks = [], []
    for name, (sig, y, cached) in load_datasets(args.smoke).items():
        print(f'=== {name}: {len(sig)} series', flush=True)
        with Pool(args.jobs) as pool:
            res = pool.map(_work, sig, chunksize=4)
        V = pd.DataFrame(res)
        V.columns = pd.MultiIndex.from_tuples(V.columns)
        V.to_pickle(os.path.join(OUT_DIR, f'param_variants_{name}{tag}.pkl'))
        meta = {'label', 'cls', 'cls_name', 'subject'}
        feats = [c for c in cached.columns if c not in meta]
        yy = pd.factorize(y)[0]
        # consistency check against the stored table
        for f, dflt in DEFAULT.items():
            d = np.nanmax(np.abs(V[(f, dflt)].values - cached[f].values))
            checks.append({'dataset': name, 'feature': f, 'max_abs_diff': d})
        if args.smoke:
            continue
        base = cached[feats].values
        mi_base = np.mean([mutual_info_classif(base, yy, random_state=s)
                           for s in range(10)], axis=0)
        for (f, setting) in V.columns:
            if f in ('tau_MI', 'MSE_nvalid'):
                continue
            v = V[(f, setting)].values.astype(float)
            n_nan = int(np.isnan(v).sum())
            ok = np.isfinite(v)
            if ok.sum() < 30:
                continue
            mi = np.mean([mutual_info_classif(v[ok, None], yy[ok],
                                              random_state=s)[0]
                          for s in range(10)])
            e2, p = eta2(v[ok], yy[ok])
            others = np.delete(mi_base, feats.index(f))
            rows.append({'dataset': name, 'feature': f, 'setting': setting,
                         'default': setting == DEFAULT[f], 'MI': mi,
                         'eta2': e2, 'p_KW': p,
                         'rank_MI_of_23': 1 + int((others > mi).sum()),
                         'n_undefined': n_nan})
        tm = V[('tau_MI', 'value')]
        print(f'  tau_MI: median {tm.median():.0f}, '
              f'IQR {tm.quantile(.25):.0f}-{tm.quantile(.75):.0f}')
    ck = pd.DataFrame(checks)
    ck.to_csv(os.path.join(OUT_DIR, f'param_default_check{tag}.csv'),
              index=False)
    print(ck.pivot(index='feature', columns='dataset',
                   values='max_abs_diff').round(6))
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(OUT_DIR, 'param_sensitivity.csv'), index=False)
    print('Saved to', OUT_DIR)


if __name__ == '__main__':
    main()
