#!/usr/bin/env python3
"""Time per descriptor on Bonn EEG segments, at N = 1000 and N = 4097, next to
three geometrical descriptors (second-order difference plot, Poincare plot)
implemented only to be timed.  Single-thread medians over series.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd

import entropy_metrics as em
import raw_data  # noqa: F401  (keeps the working-directory convention)
import eeg_analysis as ea

OUT = os.path.join('results', 'csv', 'timing.csv')
N_SERIES = 15
MAXQ = 300


def fast(x):
    return x if len(x) <= MAXQ else x[::max(1, len(x) // MAXQ)][:MAXQ]


# geometrical descriptors (timing only)
def sodp_ellipse_area(x):
    """Area of the 95% ellipse of the second-order difference plot."""
    a, b = np.diff(x)[:-1], np.diff(x)[1:]
    sx, sy, sxy = np.mean(a * a), np.mean(b * b), np.mean(a * b)
    d = np.sqrt((sx + sy) ** 2 - 4 * (sx * sy - sxy ** 2))
    return np.pi * 1.7321 ** 2 * np.sqrt(max(sx + sy + d, 0)) \
        * np.sqrt(max(sx + sy - d, 0))


def sodp_ctm(x, r=0.1):
    """Central tendency measure of the second-order difference plot."""
    a, b = np.diff(x)[:-1], np.diff(x)[1:]
    return float(np.mean(np.hypot(a, b) < r * np.std(x)))


def poincare_sd(x):
    """SD1/SD2 of the lag-1 Poincare plot."""
    a, b = x[:-1], x[1:]
    return float(np.std((b - a) / np.sqrt(2)) / (np.std((b + a) / np.sqrt(2)) + 1e-12))


def mse3(x):
    v = em.multiscale_entropy_robust(x, max_scale=10)
    return np.mean(v[np.isfinite(v)])


def persen_vr(x):
    return em.persistent_entropy(x)


DESCRIPTORS = [
    # (name, family, function, uses 300-point sub-sample)
    ('ApEn', 'template', em.approximate_entropy, True),
    ('SampEn', 'template', em.sample_entropy, True),
    ('FuzzyEn', 'template', em.fuzzy_entropy, True),
    ('BE', 'template', em.bubble_entropy, True),
    ('DistEn', 'template', em.distribution_entropy, True),
    ('PE', 'ordinal', em.permutation_entropy, False),
    ('WPE', 'ordinal', em.weighted_permutation_entropy, False),
    ('DE', 'ordinal', em.dispersion_entropy, False),
    ('SlopEn', 'ordinal', em.slope_entropy, False),
    ('FDispEn', 'ordinal', em.fluctuation_dispersion_entropy, False),
    ('SE', 'spectral', em.spectral_entropy, False),
    ('WE', 'spectral', em.wavelet_entropy, False),
    ('Hjorth mob.', 'spectral', em.hjorth_mobility, False),
    ('Hjorth comp.', 'spectral', em.hjorth_complexity, False),
    ('MSE (3 summaries)', 'multiscale', mse3, False),
    ('HFD', 'fractal', em.higuchi_fd, False),
    ('SVDE', 'fractal', em.svd_entropy, False),
    ('HVGEn', 'graph', em.hvg_entropy, False),
    ('PersEn H0+H1 (Rips)', 'topological', persen_vr, False),
    ('PersEn LSF', 'topological', em.persistent_entropy_lsf, False),
    ('SODP ellipse area', 'geometrical', sodp_ellipse_area, False),
    ('SODP CTM', 'geometrical', sodp_ctm, False),
    ('Poincare SD1/SD2', 'geometrical', poincare_sd, False),
]
S_STAR = ['WPE', 'SlopEn', 'SE', 'MSE (3 summaries)', 'HFD', 'HVGEn',
          'PersEn LSF']


def main():
    warnings.filterwarnings('ignore')
    segs = []
    for c in ea.EEG_CLASSES:
        d = os.path.join('data', 'eeg_bonn', c)
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(d)
                       for f in fs if f.lower().endswith('.txt'))
        segs += [ea._parse_segment(f) for f in files[:N_SERIES // 5]]
    rows = []
    for name, fam, fn, sub in DESCRIPTORS:
        row = {'descriptor': name, 'family': fam,
               'input': '300-point sub-sample' if sub else 'full window'}
        for n in (1000, 4097):
            ts = []
            for s in segs:
                x = np.asarray(s[:n], dtype=float)
                x = fast(x) if sub else x
                t0 = time.perf_counter()
                fn(x)
                ts.append(time.perf_counter() - t0)
            row[f'ms_N{n}'] = 1e3 * float(np.median(ts))
        rows.append(row)
        print(f'{name:22s} {row["ms_N1000"]:9.2f} ms  {row["ms_N4097"]:9.2f} ms',
              flush=True)
    df = pd.DataFrame(rows)
    ent = df[df.family != 'geometrical']
    for label, sel in (('TOTAL 23 features', ent),
                       ('TOTAL S* (7 features)', ent[ent.descriptor.isin(S_STAR)]),
                       ('TOTAL 3 geometrical', df[df.family == 'geometrical'])):
        df.loc[len(df)] = {'descriptor': label, 'family': 'total', 'input': '',
                           'ms_N1000': sel.ms_N1000.sum(),
                           'ms_N4097': sel.ms_N4097.sum()}
    df.to_csv(OUT, index=False)
    print(df.tail(3).round(2).to_string(index=False))
    print('Saved', OUT)


if __name__ == '__main__':
    main()
