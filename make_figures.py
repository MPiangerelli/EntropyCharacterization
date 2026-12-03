#!/usr/bin/env python3
"""Figures of the manuscript and of the supplementary material, from
results/features and results/csv.  Output: figures/*.pdf and png previews.
"""
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder, StandardScaler

import eeg_analysis
import entropy_metrics as em
import feature_analysis as fa
import gait_analysis
import hrv_analysis
import raw_data
from validation_helpers import descriptive_matrix

warnings.filterwarnings('ignore')
OUT, CSV = 'figures', 'results/csv'
INK, MUTED, GRID = '#222222', '#666666', '#e3e3e3'
C3 = ['#0072B2', '#D55E00', '#009E73']                       # regular, chaotic, stochastic
C5 = ['#0072B2', '#56B4E9', '#009E73', '#E69F00', '#D55E00']  # Z O N F S
fa.CLASS_NAMES = ['Regular', 'Chaotic', 'Stochastic']
fa.COLORS = C3
matplotlib.text.Text.set_fontweight = lambda self, w: None
matplotlib.text.Text.set_weight = lambda self, w: None

PRETTY = {'MSE_mean': r'MSE$_\mu$', 'MSE_std': r'MSE$_\sigma$', 'MSE_slope': r'MSE$_{\rm slope}$',
          'PersEn_H0': r'PersEn$_{H_0}$', 'PersEn_H1': r'PersEn$_{H_1}$',
          'PersEn_LSF': r'PersEn$_{\rm LSF}$', 'HjorthMob': r'$H_{\rm mob}$',
          'HjorthComp': r'$H_{\rm comp}$'}
P = lambda f: PRETTY.get(f, f)


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    print('saved', name, flush=True)


def clean(ax):
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)


def data(name):
    sig, y, g, df = raw_data.load(name)
    feats = raw_data.feature_names(df)
    return sig, np.asarray(y), g, df, feats, descriptive_matrix(df[feats].values)


def fig_nmi():
    N = pd.read_csv(f'{CSV}/ms_nmi_easy.csv', index_col=0)
    f = [P(c) for c in N.columns]
    fig, ax = plt.subplots(figsize=(11.5, 10))
    im = ax.imshow(N.values, vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(23)); ax.set_yticks(range(23))
    ax.set_xticklabels(f, rotation=50, ha='right', fontsize=12)
    ax.set_yticklabels(f, fontsize=12)
    for i in range(23):
        for j in range(23):
            v = N.values[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.5,
                    color='white' if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label('Normalised mutual information', fontsize=12)
    save(fig, 'nmi_matrix_easy')


def fig_mi():
    T = pd.read_csv(f'{CSV}/ms_mi_kw.csv')
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex='col')
    for c, ds in enumerate(('Synthetic-easy', 'Synthetic-hard')):
        d = T[T.dataset == ds].sort_values('MI', ascending=False)
        x = np.arange(len(d))
        axes[0, c].bar(x, d.MI, color='#0072B2', width=0.7)
        axes[1, c].bar(x, d.eta2, color='#888888', width=0.7)
        axes[0, c].set_title(ds.replace('Synthetic-', '').capitalize() + ' benchmark',
                             fontsize=11, loc='left', color=INK)
        axes[1, c].set_xticks(x)
        axes[1, c].set_xticklabels([P(v) for v in d.feature], rotation=60, ha='right', fontsize=9)
        for ax in axes[:, c]:
            clean(ax)
    axes[0, 0].set_ylabel('MI with the class (nats)', fontsize=10)
    axes[1, 0].set_ylabel(r'Kruskal-Wallis $\eta^2$', fontsize=10)
    fig.tight_layout()
    save(fig, 'mi_eta2_easy_hard')


def fig_geometry():
    import umap
    emb = {}
    for name in ('easy', 'hard'):
        _, y, _, df, feats, X = data(name)
        fa.pca_biplot(X, y, feats, path=f'{OUT}/pca_biplot_{name}.pdf')
        plt.close('all')
        Xs = StandardScaler().fit_transform(X)
        emb[name] = (umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Xs), y)
        if name == 'easy':
            fa.umap_embedding_3d(X, y, path=f'{OUT}/umap3d_easy.pdf')
            plt.close('all')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, name in zip(axes, emb):
        E, y = emb[name]
        for k, (cn, col, mk) in enumerate(zip(fa.CLASS_NAMES, C3, 'os^')):
            ax.scatter(*E[y == k].T, s=22, c=col, marker=mk, alpha=0.8, linewidths=0, label=cn)
        ax.set_title(f'{name.capitalize()} benchmark', fontsize=11, loc='left', color=INK)
        ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
        clean(ax)
    axes[0].legend(fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, 'umap_easy_hard')


def fig_eeg():
    import umap
    _, y, _, df, feats, X = data('eeg')
    eeg_analysis.plot_eeg_entropy_profiles(X, y, feats, f'{OUT}/eeg_profiles.pdf')
    plt.close('all')
    Xs = StandardScaler().fit_transform(X)
    pca = PCA(2).fit(Xs)
    E = {'PCA': pca.transform(Xs),
         'UMAP': umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(Xs)}
    names = {'Z': 'Z, healthy, eyes open', 'O': 'O, healthy, eyes closed',
             'N': 'N, interictal, opposite hemisphere', 'F': 'F, interictal, epileptogenic zone',
             'S': 'S, seizure'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (m, Z) in zip(axes, E.items()):
        for c, col, mk in zip('ZONFS', C5, 'osD^v'):
            ax.scatter(*Z[y == c].T, s=20, c=col, marker=mk, alpha=0.8, linewidths=0, label=names[c])
        v = pca.explained_variance_ratio_
        ax.set_xlabel(f'PC 1 ({100 * v[0]:.1f}% of variance)' if m == 'PCA' else 'UMAP 1', fontsize=9)
        ax.set_ylabel(f'PC 2 ({100 * v[1]:.1f}% of variance)' if m == 'PCA' else 'UMAP 2', fontsize=9)
        ax.set_title(m, fontsize=11, loc='left', color=INK)
        clean(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, 'eeg_pca_umap')


def fig_cecp():
    sig, y, _, df, feats, X = data('easy')
    HC = np.array([em.statistical_complexity(s, m=5) for s in sig])
    Hmax, Cmax, Hmin, Cmin = fa._cecp_bounds(5)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    grid = np.linspace(0, 1, 600)
    ax.fill_between(grid, np.interp(grid, Hmin, Cmin, left=0, right=0),
                    np.interp(grid, Hmax, Cmax, left=0, right=0), color='#f0f0f0', zorder=0)
    ax.plot(Hmax, Cmax, color=INK, lw=1.3, label=r'$C_{\max}(H)$')
    ax.plot(Hmin, Cmin, color=INK, lw=1.0, ls='--', label=r'$C_{\min}(H)$')
    for k, (cn, col, mk) in enumerate(zip(fa.CLASS_NAMES, C3, 'os^')):
        ax.scatter(HC[y == k, 0], HC[y == k, 1], s=22, c=col, marker=mk, alpha=0.75,
                   linewidths=0, label=cn, zorder=3)
    ax.set_xlabel(r'Normalised permutation entropy $H$', fontsize=10)
    ax.set_ylabel(r'Statistical complexity $C$', fontsize=10)
    ax.legend(fontsize=9, frameon=False, loc='upper left')
    clean(ax)
    save(fig, 'cecp_plane_easy')

    A = pd.read_csv(f'{CSV}/cecp_planes_all.csv')
    S = pd.read_csv(f'{CSV}/cecp_planes_summary.csv')
    titles = {'easy': 'Synthetic-easy', 'hard': 'Synthetic-hard', 'eeg': 'Bonn EEG',
              'hrv': 'HRV', 'gait': 'Gait'}
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.1), sharey=False)
    for ax, (k, t) in zip(axes, titles.items()):
        d = A[(A.dataset == k) & (A.clf == 'SVM')]
        s = S[(S.dataset == k) & (S.clf == 'SVM')].iloc[0]
        others = 100 * d[d.plane != 'CECP (H, C)'].acc
        ax.hist(others, bins=22, color='#bdbdbd', edgecolor='white', linewidth=0.4)
        ax.axvline(100 * s.acc_CECP, color='#D55E00', lw=2, label='Entropy-complexity plane')
        ax.axvline(100 * s.median_plane_acc, color=INK, lw=1.2, ls='--', label='Median plane')
        ax.axvline(100 * s.acc_23_features, color='#0072B2', lw=1.2, ls=':', label='All 23 descriptors')
        ax.set_title(f'{t} (rank {int(s.rank_CECP_of_254)} of 254)', fontsize=9.5, loc='left', color=INK)
        ax.set_xlabel('Accuracy (%)', fontsize=9)
        clean(ax)
    axes[0].set_ylabel('Number of planes', fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, 'cecp_plane_distribution')


def fig_subjects():
    for name, mod, fn in (('hrv', hrv_analysis, 'plot_hrv_profiles'),
                          ('gait', gait_analysis, 'plot_gait_profiles')):
        _, y, g, df, feats, X = data(name)
        d = pd.DataFrame(X, columns=feats).groupby(np.asarray(g).astype(str)).mean()
        lab = pd.Series(y).groupby(np.asarray(g).astype(str)).first().reindex(d.index).values
        getattr(mod, fn)(d.values, lab, feats, f'{OUT}/{name}_profiles.pdf')
        plt.close('all')
        print('saved', name, 'profiles', len(d), 'subjects')


def fig_robustness():
    R = json.load(open(f'{CSV}/ms_easy_robustness.json'))
    Z = pd.read_csv(f'{CSV}/noise_robustness_signal.csv')
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    ax.hist(100 * np.array(R['perm_scores']), bins=25, color='#bdbdbd', edgecolor='white', linewidth=0.4)
    ax.axvline(100 * R['perm_observed'], color='#D55E00', lw=2)
    ax.set_xlabel('Accuracy with shuffled labels (%)', fontsize=9)
    ax.set_ylabel('Number of permutations', fontsize=9)
    ax.set_title('Permutation test', fontsize=10.5, loc='left', color=INK)
    ax = axes[1]
    n = np.array(R['lc_sizes']) / 3
    m, s = 100 * np.array(R['lc_val_mean']), 100 * np.array(R['lc_val_sd'])
    ax.plot(n, m, 'o-', color='#0072B2', ms=4)
    ax.fill_between(n, m - s, m + s, color='#0072B2', alpha=0.15, linewidth=0)
    ax.set_xlabel('Training series per class', fontsize=9)
    ax.set_ylabel('Held-out accuracy (%)', fontsize=9)
    ax.set_title('Learning curve', fontsize=10.5, loc='left', color=INK)
    ax = axes[2]
    lev = ['clean', '30', '20', '15', '10', '5', '0']
    lev = [v for v in lev if v in set(Z.snr_db.astype(str))]
    for clf, col, mk in zip(('LR', 'kNN', 'SVM', 'RF'), ('#0072B2', '#E69F00', '#009E73', '#D55E00'), 'os^D'):
        d = Z[Z.clf == clf].assign(s=lambda q: q.snr_db.astype(str)).set_index('s').loc[lev]
        ax.plot(range(len(lev)), 100 * d.acc_mean, marker=mk, color=col, ms=4, label=clf)
    ax.axhline(100 / 3, color=MUTED, lw=1, ls='--')
    ax.set_xticks(range(len(lev))); ax.set_xticklabels(lev)
    ax.set_xlabel('Signal-to-noise ratio of the test series (dB)', fontsize=9)
    ax.set_ylabel('Accuracy (%)', fontsize=9)
    ax.set_title('White noise added to the signals', fontsize=10.5, loc='left', color=INK)
    ax.legend(fontsize=8.5, frameon=False)
    for ax in axes:
        clean(ax)
    fig.tight_layout()
    save(fig, 'easy_robustness')


def fig_pca_all():
    spec = (('easy', 'Synthetic-easy', fa.CLASS_NAMES, C3), ('hard', 'Synthetic-hard', fa.CLASS_NAMES, C3),
            ('eeg', 'Bonn EEG', list('ZONFS'), C5), ('hrv', 'HRV', ['NSR', 'CHF'], ['#0072B2', '#D55E00']),
            ('gait', 'Gait', ['Healthy', 'Parkinson', 'Huntington', 'ALS'],
             ['#0072B2', '#E69F00', '#009E73', '#D55E00']))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (k, title, classes, cols) in zip(axes.ravel(), spec):
        _, y, _, df, feats, X = data(k)
        y = np.array([fa.CLASS_NAMES[int(v)] for v in y]) if k in ('easy', 'hard') else y.astype(str)
        pca = PCA(2).fit(StandardScaler().fit_transform(X))
        E = pca.transform(StandardScaler().fit_transform(X))
        for c, col, mk in zip(classes, cols, 'os^Dv'):
            ax.scatter(*E[y == c].T, s=18, c=col, marker=mk, alpha=0.8, linewidths=0, label=c)
        v = 100 * pca.explained_variance_ratio_
        ax.set_xlabel(f'PC 1 ({v[0]:.1f}%)', fontsize=9); ax.set_ylabel(f'PC 2 ({v[1]:.1f}%)', fontsize=9)
        ax.set_title(title, fontsize=11, loc='left', color=INK)
        ax.legend(fontsize=8, frameon=False)
        clean(ax)
    axes.ravel()[-1].set_axis_off()
    fig.tight_layout()
    save(fig, 'pca_all_datasets')


def fig_eeg_on_synthetic():
    """Bonn EEG segments projected on the space fitted on the easy benchmark."""
    import umap
    _, y, _, _, feats, X = data('easy')
    _, ye, _, _, _, Xe = data('eeg')
    sc = StandardScaler().fit(X)
    Xs, Xes = sc.transform(X), sc.transform(Xe)
    pca = PCA(2).fit(Xs)
    um = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit(Xs)
    E = {'PCA': (pca.transform(Xs), pca.transform(Xes)),
         'UMAP': (um.embedding_, um.transform(Xes))}
    gen = np.arange(100) % 3                      # logistic, Lorenz, Henon
    syn = [('Regular', y == 0, 'o'), ('Chaotic, Lorenz flow', None, 's'),
           ('Chaotic, maps', None, 'D'), ('Stochastic', y == 2, '^')]
    idx = np.flatnonzero(y == 1)
    lor = np.zeros(len(y), bool); lor[idx[gen == 1]] = True
    maps = np.zeros(len(y), bool); maps[idx[gen != 1]] = True
    syn[1] = (syn[1][0], lor, 's'); syn[2] = (syn[2][0], maps, 'D')
    greys = ['#c9c9c9', '#9a9a9a', '#6e6e6e', '#444444']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, (m, (S, Q)) in zip(axes, E.items()):
        for (lab, mask, mk), g in zip(syn, greys):
            ax.scatter(*S[mask].T, s=26, facecolors='none', edgecolors=g, marker=mk,
                       linewidths=0.9, label=lab)
        for c, col in zip('ZONFS', C5):
            ax.scatter(*Q[ye == c].T, s=12, c=col, alpha=0.75, linewidths=0, label='EEG ' + c)
        ax.set_title(m + ', fitted on the easy benchmark', fontsize=11, loc='left', color=INK)
        ax.set_xlabel(m + ' 1', fontsize=9); ax.set_ylabel(m + ' 2', fontsize=9)
        clean(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save(fig, 'eeg_on_synthetic')
    # where the EEG segments fall: class of the 5 nearest synthetic series in the 23-d space
    from sklearn.neighbors import KNeighborsClassifier
    lab4 = np.where(y == 0, 'Regular', np.where(lor, 'Lorenz', np.where(maps, 'Maps', 'Stochastic')))
    pred = KNeighborsClassifier(5).fit(Xs, lab4).predict(Xes)
    tab = pd.crosstab(pd.Series(ye, name='set'), pd.Series(pred, name='nearest')).reindex(list('ZONFS'))
    tab.to_csv(f'{CSV}/ms_eeg_nearest_synthetic.csv')
    print(tab)
    d = np.sqrt(((Xes[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)).min(1)
    dd = np.sqrt(((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(dd, np.inf)
    print('median distance to nearest synthetic series: EEG', np.median(d).round(2),
          '| synthetic to synthetic', np.median(dd.min(1)).round(2))
    pd.DataFrame({'set': ye, 'dist_nearest_synthetic': d}).groupby('set').median().to_csv(
        f'{CSV}/ms_eeg_distance_to_synthetic.csv')
    print(pd.DataFrame({'set': ye, 'd': d}).groupby('set').d.median().round(2).to_dict())


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    todo = sys.argv[1:] or ['nmi', 'mi', 'geometry', 'eeg', 'cecp', 'subjects', 'robustness', 'pca_all']
    for t in todo:
        globals()['fig_' + t]()
