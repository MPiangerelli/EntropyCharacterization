#!/usr/bin/env python3
"""Sub-clusters of the synthetic classes.

Within each class the standardised descriptors are clustered with k-means
(k = number of generators) and compared with the generator labels (adjusted
Rand index, silhouette).  Figure: PCA and UMAP of both benchmarks with the
chaotic class coloured by generator.
"""
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

import raw_data

SEED = 42
CSV = os.path.join('results', 'csv', 'subclusters.csv')
FIG = os.path.join('results', 'figures', 'subclusters_chaotic')
CHAOTIC = ['Logistic map', 'Lorenz flow', 'Hénon map']
STOCH = ['white', 'pink', 'red', 'blue', 'violet', 'black',
         'fBm anti-persistent', 'fBm persistent']
# one colour and one marker per generator
GEN_STYLE = [('#2a78d6', 'o'), ('#eb6834', 's'), ('#1baf7a', '^')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def subtype_labels(n_per_class=100):
    """Generator index of every series (see generate_dataset.py: i % 3, i % 8)."""
    i = np.arange(n_per_class)
    return i % 3, i % 8


def main():
    warnings.filterwarnings('ignore')
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.2), facecolor='white')
    for r, name in enumerate(('easy', 'hard')):
        _, y, _, df = raw_data.load(name)
        feats = raw_data.feature_names(df)
        Xs = StandardScaler().fit_transform(df[feats].values)
        gen, noise = subtype_labels()
        for cls, lab, names in ((1, gen, CHAOTIC), (2, noise, STOCH)):
            Xc = Xs[y == cls]
            km = KMeans(len(names), n_init=20, random_state=SEED).fit(Xc)
            rows.append({
                'benchmark': name,
                'class': 'Chaotic' if cls == 1 else 'Stochastic',
                'n_generators': len(names),
                'ARI_kmeans_vs_generator': adjusted_rand_score(lab, km.labels_),
                'silhouette_generator_labels': silhouette_score(Xc, lab)})
        emb = {
            'PCA': PCA(2, random_state=SEED).fit_transform(Xs),
            'UMAP': umap.UMAP(n_neighbors=15, min_dist=0.1,
                              random_state=SEED).fit_transform(Xs)}
        for c, (mname, E) in enumerate(emb.items()):
            ax = axes[r, c]
            ax.scatter(*E[y == 0].T, s=16, c='#b9b8b2', marker='D',
                       linewidths=0, label='Regular')
            ax.scatter(*E[y == 2].T, s=16, c='#7d7c76', marker='x',
                       linewidths=0.9, label='Stochastic')
            for g, (col, mk) in enumerate(GEN_STYLE):
                pts = E[y == 1][gen == g]
                ax.scatter(*pts.T, s=34, c=col, marker=mk,
                           edgecolors='white', linewidths=0.6,
                           label=f'Chaotic: {CHAOTIC[g]}')
            ax.set_title(f'{name.capitalize()} benchmark, {mname}',
                         fontsize=10.5, color=INK, loc='left')
            ax.set_xlabel(f'{mname} 1', fontsize=9, color=MUTED)
            ax.set_ylabel(f'{mname} 2', fontsize=9, color=MUTED)
            ax.tick_params(labelsize=8, colors=MUTED, length=0)
            ax.grid(color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=9,
               handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(FIG + '.pdf')
    fig.savefig(FIG + '.png', dpi=170)
    out = pd.DataFrame(rows)
    out.to_csv(CSV, index=False)
    print(out.round(3).to_string(index=False))
    print('Saved', CSV, 'and', FIG + '.pdf/.png')


def pca_vs_umap():
    """PCA next to UMAP on every dataset.

    Variance explained and class silhouette are descriptive (embedding fitted
    on all rows).  The k-NN accuracies are held-out: scaler and embedding are
    fitted on the training folds only (5-fold on segments, or on subject
    groups for HRV and gait) and the test rows are projected.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder
    from validation_helpers import descriptive_matrix, splits_for

    def heldout(make_embedding, X, y, splits):
        pred = np.empty_like(y)
        for tr, te in splits:
            steps = [SimpleImputer(strategy='median'), StandardScaler()]
            if make_embedding is not None:
                steps.append(make_embedding())
            steps.append(KNeighborsClassifier(5))
            pred[te] = make_pipeline(*steps).fit(X[tr], y[tr]).predict(X[te])
        return float((pred == y).mean())

    rows = []
    for name in ('easy', 'hard', 'eeg', 'hrv', 'gait'):
        _, lab, groups, df = raw_data.load(name)
        feats = raw_data.feature_names(df)
        X = df[feats].values.astype(float)
        y = LabelEncoder().fit_transform(lab)
        groups = None if groups is None else np.asarray(groups).astype(str)
        Xs = StandardScaler().fit_transform(descriptive_matrix(X))
        pca = PCA(3, random_state=SEED).fit(Xs)
        P2 = pca.transform(Xs)[:, :2]
        U2 = umap.UMAP(n_neighbors=15, min_dist=0.1,
                       random_state=SEED).fit_transform(Xs)
        splits = splits_for(y, groups, 0)
        ev = pca.explained_variance_ratio_
        rows.append({
            'dataset': name, 'cv': 'segments' if groups is None else 'subject groups',
            'var_PC1': ev[0], 'var_PC12': ev[:2].sum(), 'var_PC123': ev.sum(),
            'sil_PCA2': silhouette_score(P2, y), 'sil_UMAP2': silhouette_score(U2, y),
            'knn_PCA2': heldout(lambda: PCA(2, random_state=SEED), X, y, splits),
            'knn_UMAP2': heldout(lambda: umap.UMAP(n_neighbors=15, min_dist=0.1,
                                                   random_state=SEED), X, y, splits),
            'knn_23': heldout(None, X, y, splits)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join('results', 'csv', 'pca_vs_umap.csv'), index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
    pca_vs_umap()
