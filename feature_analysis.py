"""
Shared helpers: normalised mutual information between descriptors, binned MI
ranking, PCA biplot, bounds of the entropy-complexity plane, 3-D UMAP.
"""

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
FIG_DIR     = os.path.join(RESULTS_DIR, "figures")

CLASS_NAMES  = ["Deterministic", "Chaotic", "Stochastic"]
CLASS_LABELS = [0, 1, 2]
COLORS       = ["#2196F3", "#F44336", "#4CAF50"]   # blue, red, green
MARKERS      = ["o", "s", "^"]


def discretize(x: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Equal-frequency binning for MI estimation."""
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(x, quantiles)
    edges[-1] += 1e-9
    return np.digitize(x, edges[1:-1])


def entropy_discrete(x: np.ndarray) -> float:
    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p + 1e-100))


def mutual_information_discrete(x: np.ndarray, y: np.ndarray) -> float:
    """MI between two discretised variables (bits)."""
    n = len(x)
    xy = np.stack([x, y], axis=1)
    _, counts_xy = np.unique(xy, axis=0, return_counts=True)
    _, counts_x  = np.unique(x,  return_counts=True)
    _, counts_y  = np.unique(y,  return_counts=True)
    H_x  = -np.sum((counts_x  / n) * np.log2(counts_x  / n + 1e-100))
    H_y  = -np.sum((counts_y  / n) * np.log2(counts_y  / n + 1e-100))
    H_xy = -np.sum((counts_xy / n) * np.log2(counts_xy / n + 1e-100))
    return max(0.0, H_x + H_y - H_xy)


def nmi(x: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Normalised Mutual Information in [0,1]: I(x;y) / sqrt(H(x)*H(y))."""
    xd = discretize(x, n_bins)
    yd = discretize(y, n_bins)
    mi = mutual_information_discrete(xd, yd)
    hx = entropy_discrete(xd)
    hy = entropy_discrete(yd)
    denom = np.sqrt(hx * hy)
    return mi / denom if denom > 0 else 0.0


# Pairwise NMI between descriptors

def compute_nmi_matrix(X: np.ndarray, feature_names: list) -> np.ndarray:
    k = X.shape[1]
    M = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            if i == j:
                M[i, j] = 1.0
            elif j > i:
                M[i, j] = M[j, i] = nmi(X[:, i], X[:, j])
    return M


def _mi_ranking_binning(X: np.ndarray, y: np.ndarray,
                         n_bins: int = 10) -> np.ndarray:
    """Discrete-binning MI estimator: returns I(f_i; Y) in bits for each
    feature column of X."""
    yd = y.astype(int)
    mi = np.empty(X.shape[1])
    for i in range(X.shape[1]):
        xd = discretize(X[:, i], n_bins)
        mi[i] = mutual_information_discrete(xd, yd)
    return mi


# PCA biplot

def pca_biplot(X: np.ndarray, y: np.ndarray, feature_names: list,
               extra_X: np.ndarray = None, extra_labels: list = None,
               path: str = None):
    """
    Seven-panel PCA figure (3×2 grid + scree plot):
      Rows 0-2 – Score plot | Correlation circle  for PC pairs
                 (PC1-PC2), (PC1-PC3), (PC2-PC3)
      Right col – Scree plot spanning all 3 rows
    """
    from matplotlib.patches import Ellipse
    from matplotlib.lines import Line2D
    from matplotlib.gridspec import GridSpec

    LABEL_MAP = {
        'ApEn':        r'ApEn',       'SampEn':    r'SampEn',
        'PE':          r'PE',         'DE':        r'DE',
        'FuzzyEn':     r'FuzzyEn',
        'MSE_mean':    r'MSE$_\mu$',  'MSE_std':   r'MSE$_\sigma$',
        'MSE_slope':   r'MSE$_{\rm sl}$',
        'PersEn_H0':   r'$\mathrm{PEn}_{H_0}$',
        'PersEn_H1':   r'$\mathrm{PEn}_{H_1}$',
        'PersEn_LSF':  r'$\mathrm{PEn}_{\rm LSF}$',
        'SE':          r'SE',
        'HjorthMob':   r'$H_{\rm mob}$', 'HjorthComp': r'$H_{\rm comp}$',
        'WPE':         r'WPE',
        'HFD':         r'HFD',        'SVDE':      r'SVDE',
    }
    GROUP_COLORS = {
        'ApEn':       '#C62828', 'SampEn':    '#C62828', 'FuzzyEn':    '#C62828',
        'PE':         '#6A1B9A', 'DE':        '#6A1B9A', 'WPE':        '#6A1B9A',
        'SE':         '#E65100', 'HjorthMob': '#E65100', 'HjorthComp': '#E65100',
        'MSE_mean':   '#1565C0', 'MSE_std':   '#1565C0', 'MSE_slope':  '#1565C0',
        'HFD':        '#00695C', 'SVDE':      '#00695C',
        'PersEn_H0':  '#2E7D32', 'PersEn_H1': '#2E7D32', 'PersEn_LSF': '#2E7D32',
    }

    # PCA on standardised features
    scaler  = StandardScaler()
    Xs      = scaler.fit_transform(X)
    pca     = PCA()
    scores  = pca.fit_transform(Xs)
    ev      = pca.explained_variance_ratio_
    eigvals = pca.explained_variance_
    loadings    = pca.components_.T           # (n_features, n_components)
    corr_load   = loadings * np.sqrt(eigvals) # correlation loadings ∈ [-1, 1]

    # EEG projection (if provided)
    sc_e = None
    if extra_X is not None and extra_labels is not None:
        Xe_s = scaler.transform(extra_X)
        sc_e = pca.transform(Xe_s)

    # Helper: 95% confidence ellipse
    def _add_ellipse(ax, xs, ys, color):
        if len(xs) < 3:
            return
        cov = np.cov(np.vstack([xs, ys]))
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
        w, h = 2 * 2.0 * np.sqrt(np.abs(vals))
        ell = Ellipse((xs.mean(), ys.mean()), w, h,
                      angle=angle, color=color, alpha=0.12, zorder=0,
                      linewidth=1.5, edgecolor=color, fill=True)
        ax.add_patch(ell)

    # Helper: draw one correlation circle
    theta = np.linspace(0, 2 * np.pi, 300)

    def _draw_circle(ax, pc_a, pc_b, la, lb, show_legend=False):
        ax.plot(np.cos(theta), np.sin(theta), 'k--', lw=0.8, alpha=0.4)
        ax.axhline(0, color='gray', lw=0.5, ls='--')
        ax.axvline(0, color='gray', lw=0.5, ls='--')
        for i, fn in enumerate(feature_names):
            col = GROUP_COLORS.get(fn, 'gray')
            lx, ly = corr_load[i, pc_a], corr_load[i, pc_b]
            ax.annotate('', xy=(lx, ly), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color=col,
                                        lw=1.8, mutation_scale=13))
            norm = np.sqrt(lx**2 + ly**2) + 1e-9
            dx, dy = lx / norm * 0.11, ly / norm * 0.11
            ax.text(lx + dx, ly + dy, LABEL_MAP.get(fn, fn),
                    fontsize=8, color=col,
                    ha='left' if lx >= 0 else 'right',
                    va='bottom' if ly >= 0 else 'top',
                    fontweight='bold')
        ax.set_xlim(-1.28, 1.28); ax.set_ylim(-1.28, 1.28)
        ax.set_aspect('equal')
        ax.set_xlabel(f'{la}  ({ev[pc_a]*100:.1f}%)', fontsize=9)
        ax.set_ylabel(f'{lb}  ({ev[pc_b]*100:.1f}%)', fontsize=9)
        ax.set_title(f'Correlation circle  {la}–{lb}', fontsize=9, pad=5)
        if show_legend:
            legend_elements = [
                Line2D([0],[0], color='#C62828', lw=2,
                       label='Template matching'),
                Line2D([0],[0], color='#6A1B9A', lw=2,
                       label='Ordinal/symbolic'),
                Line2D([0],[0], color='#E65100', lw=2,
                       label='Spectral/Hjorth'),
                Line2D([0],[0], color='#1565C0', lw=2,
                       label='Multiscale (MSE)'),
                Line2D([0],[0], color='#00695C', lw=2,
                       label='Fractal/geometric'),
                Line2D([0],[0], color='#2E7D32', lw=2,
                       label='TDA (PersEn)'),
            ]
            ax.legend(handles=legend_elements, fontsize=7,
                      loc='lower right', framealpha=0.85)

    def _draw_score(ax, pc_a, pc_b, la, lb, show_legend=False):
        sa = scores[:, pc_a] / scores[:, pc_a].std()
        sb = scores[:, pc_b] / scores[:, pc_b].std()
        for lbl, cn, col, mk in zip(CLASS_LABELS, CLASS_NAMES, COLORS, MARKERS):
            mask = y == lbl
            ax.scatter(sa[mask], sb[mask],
                       c=col, marker=mk, s=26, alpha=0.65,
                       label=cn, zorder=2)
            _add_ellipse(ax, sa[mask], sb[mask], col)
        if sc_e is not None:
            eeg_c = ['#9C27B0', '#FF9800', '#00BCD4', '#795548', '#607D8B']
            eeg_m = ['D', 'P', 'X', 'v', '>']
            se_a = sc_e[:, pc_a] / scores[:, pc_a].std()
            se_b = sc_e[:, pc_b] / scores[:, pc_b].std()
            for k, el in enumerate(sorted(set(extra_labels))):
                me = np.array(extra_labels) == el
                ax.scatter(se_a[me], se_b[me],
                           c=eeg_c[k % 5], marker=eeg_m[k % 5],
                           s=44, alpha=0.82, label=f'EEG-{el}',
                           edgecolors='k', linewidths=0.35, zorder=3)
        ax.axhline(0, color='gray', lw=0.5, ls='--')
        ax.axvline(0, color='gray', lw=0.5, ls='--')
        ax.set_xlabel(f'{la}  ({ev[pc_a]*100:.1f}% var.)', fontsize=9)
        ax.set_ylabel(f'{lb}  ({ev[pc_b]*100:.1f}% var.)', fontsize=9)
        ax.set_title(f'Score plot  {la}–{lb}\n(95% conf. ellipses)', fontsize=9, pad=5)
        if show_legend:
            ax.legend(fontsize=7.5, loc='best', framealpha=0.8)

    # Figure layout: 3 rows × 3 cols
    # cols 0,1 = score+circle pairs; col 2 = scree (spanning all rows)
    fig = plt.figure(figsize=(21, 16))
    gs  = GridSpec(3, 3, figure=fig,
                   width_ratios=[2.0, 2.0, 1.4],
                   hspace=0.38, wspace=0.30)

    pc_pairs    = [(0, 1), (0, 2), (1, 2)]
    pair_labels = [('PC1', 'PC2'), ('PC1', 'PC3'), ('PC2', 'PC3')]

    for row, ((pa, pb), (la, lb)) in enumerate(zip(pc_pairs, pair_labels)):
        ax_score  = fig.add_subplot(gs[row, 0])
        ax_circle = fig.add_subplot(gs[row, 1])
        _draw_score(ax_score,  pa, pb, la, lb, show_legend=(row == 0))
        _draw_circle(ax_circle, pa, pb, la, lb, show_legend=(row == 0))

    # Scree plot spanning all rows
    ax_sc = fig.add_subplot(gs[:, 2])
    n_show  = min(8, len(ev))
    ev_show = ev[:n_show] * 100
    cumev   = np.cumsum(ev[:n_show]) * 100
    ax_sc.bar(range(1, n_show + 1), ev_show,
              color='#455A64', alpha=0.82, label='Per-PC variance')
    ax_sc.plot(range(1, n_show + 1), cumev, 'o-',
               color='#E53935', lw=1.8, ms=5, label='Cumulative')
    cumul3 = sum(ev[:3]) * 100
    ax_sc.axhline(cumul3, color='#E53935', lw=0.9, ls=':', alpha=0.7)
    ax_sc.text(n_show - 0.15, cumul3 + 1.5,
               f'{cumul3:.1f}%', color='#E53935', fontsize=8, ha='right')
    ax_sc.set_xlabel('Principal Component', fontsize=10)
    ax_sc.set_ylabel('Explained variance (%)', fontsize=10)
    ax_sc.set_title('Scree plot', fontsize=10, pad=6)
    ax_sc.set_xticks(range(1, n_show + 1))
    ax_sc.set_ylim(0, 112)
    ax_sc.legend(fontsize=9)

    plt.suptitle(
        f'PCA of the {len(feature_names)}-dimensional entropy feature space  '
        r'($N{=}300$ synthetic series, standardised)',
        fontsize=12, fontweight='bold', y=1.005)
    if path:
        plt.savefig(path, dpi=160, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()
    return pca, scaler, ev, loadings


# Entropy-complexity plane (Rosso et al. 2007)

def _cecp_bounds(m: int = 5, n_pts: int = 800):
    """
    Compute the theoretical C_max and C_min boundary curves of the CECP
    for embedding dimension m (N_p = m! ordinal patterns).

    C_max(H): achieved by the K-equal-probability family — K patterns each
              with probability 1/K, the remaining N_p − K patterns have
              probability 0.  This is the correct upper envelope for JS-based
              statistical complexity (Lamberti et al. 2004).
    C_min(H): achieved by a two-point distribution (λ, 1-λ, 0, …, 0).

    Returns four arrays: H_cmax, C_cmax, H_cmin, C_cmin  (already sorted
    by H so they can be plotted / interpolated directly).
    """
    from math import factorial, log as mlog
    N_p = factorial(m)
    pe  = np.ones(N_p) / N_p
    H_pe = mlog(N_p)

    # Pre-compute JS_max (P = delta distribution)
    p_delta   = np.zeros(N_p); p_delta[0] = 1.0
    mix_delta = (p_delta + pe) / 2.0
    H_mix_delta = -np.sum(mix_delta * np.log(mix_delta + 1e-100))
    JS_max    = H_mix_delta - 0.5 * H_pe  # H(delta)=0

    def _HC(p):
        H      = -np.sum(p * np.log(p + 1e-100))
        H_norm = H / H_pe
        mix    = (p + pe) / 2.0
        H_mix  = -np.sum(mix * np.log(mix + 1e-100))
        JS     = H_mix - 0.5 * H - 0.5 * H_pe
        Q_JS   = max(0.0, JS / JS_max)
        return H_norm, Q_JS * H_norm

    # C_max: K-equal-probability family (K = 1 … N_p)
    # Each point corresponds to exactly K patterns equally probable (1/K each).
    # This gives the true upper envelope for JS complexity.
    H_cmax, C_cmax = [], []
    for K in range(1, N_p + 1):
        p = np.zeros(N_p)
        p[:K] = 1.0 / K
        h, c = _HC(p)
        H_cmax.append(h); C_cmax.append(c)

    # C_min: one-spike + uniform background family
    # p = [(1-λ)/N_p + λ, (1-λ)/N_p, …, (1-λ)/N_p]
    # This spans the FULL H range [0,1] and gives the lower envelope.
    H_cmin, C_cmin = [], []
    lambdas = np.linspace(1e-6, 1 - 1e-6, n_pts)
    for lam in lambdas:
        p = np.full(N_p, (1 - lam) / N_p)
        p[0] += lam
        h, c = _HC(p)
        H_cmin.append(h); C_cmin.append(c)

    # Sort by H (monotone parametrisations, but be safe)
    H_cmax = np.array(H_cmax); C_cmax = np.array(C_cmax)
    ord_max = np.argsort(H_cmax)

    H_cmin = np.array(H_cmin); C_cmin = np.array(C_cmin)
    ord_min = np.argsort(H_cmin)

    return (H_cmax[ord_max], C_cmax[ord_max],
            H_cmin[ord_min], C_cmin[ord_min])


# 3-D UMAP embedding

def umap_embedding_3d(X: np.ndarray, y: np.ndarray,
                      extra_X: np.ndarray = None, extra_labels: list = None,
                      sun_X: np.ndarray = None,
                      path: str = None) -> object:
    """
    3D UMAP embedding (n_components=3) shown as a 2×2 figure
    with four complementary viewing angles.

    The reducer is fitted on the synthetic benchmark X.
    If extra_X (EEG) and/or sun_X (sunspot) are provided they are
    projected out-of-sample and overlaid on all four panels.

    Returns the fitted UMAP reducer.
    """
    try:
        import umap as umap_lib
    except ImportError:
        print("  umap-learn not installed; skipping 3D UMAP.")
        return None

    from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3d projection)

    EEG_STYLE = {
        'Z': ('#7B1FA2', 'D', 'Z – healthy open'),
        'O': ('#E65100', 'P', 'O – healthy closed'),
        'N': ('#00838F', 'X', 'N – interictal hippoc.'),
        'F': ('#558B2F', 'v', 'F – interictal cortex'),
        'S': ('#B71C1C', '>', 'S – ictal (seizure)'),
    }

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    print("  Fitting 3-component UMAP ...", end="", flush=True)
    reducer3 = umap_lib.UMAP(n_components=3, n_neighbors=15, min_dist=0.1,
                              random_state=42)
    emb3 = reducer3.fit_transform(Xs)
    print(" done.")

    # Project extras
    emb_sun3 = None
    if sun_X is not None:
        emb_sun3 = reducer3.transform(scaler.transform(sun_X))

    emb_eeg3 = None
    if extra_X is not None:
        emb_eeg3 = reducer3.transform(scaler.transform(extra_X))

    # Four viewing angles: (elevation, azimuth)
    VIEWS = [
        (25,  45,  'Perspective A'),
        (25, 215,  'Perspective B'),
        (70,  60,  'Top view'),
        (10, 135,  'Side view'),
    ]

    fig = plt.figure(figsize=(14, 11))

    for idx, (elev, azim, vlabel) in enumerate(VIEWS):
        ax = fig.add_subplot(2, 2, idx + 1, projection='3d')

        # Synthetic points
        for lbl, cn, col, mk in zip(CLASS_LABELS, CLASS_NAMES, COLORS, MARKERS):
            mask = y == lbl
            ax.scatter(emb3[mask, 0], emb3[mask, 1], emb3[mask, 2],
                       c=col, marker=mk, s=18, alpha=0.55,
                       label=cn if idx == 0 else None, depthshade=True)

        # Sunspot overlay
        if emb_sun3 is not None:
            ax.scatter(emb_sun3[:, 0], emb_sun3[:, 1], emb_sun3[:, 2],
                       c='#F9A825', marker='*', s=70, alpha=0.90,
                       label=f'Sunspot (n={len(emb_sun3)})' if idx == 0 else None,
                       edgecolors='#E65100', linewidths=0.5, depthshade=False)

        # EEG overlay
        if emb_eeg3 is not None and extra_labels is not None:
            elabs = list(extra_labels)
            for code in ['Z', 'O', 'N', 'F', 'S']:
                col_e, mk_e, lname = EEG_STYLE[code]
                me = np.array(elabs) == code
                if me.sum() == 0:
                    continue
                ax.scatter(emb_eeg3[me, 0], emb_eeg3[me, 1], emb_eeg3[me, 2],
                           c=col_e, marker=mk_e, s=45, alpha=0.85,
                           label=f'EEG {lname}' if idx == 0 else None,
                           edgecolors='black', linewidths=0.4, depthshade=False)

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel('U1', fontsize=8, labelpad=1)
        ax.set_ylabel('U2', fontsize=8, labelpad=1)
        ax.set_zlabel('U3', fontsize=8, labelpad=1)
        ax.set_title(vlabel, fontsize=9, pad=4)
        ax.tick_params(labelsize=6)

    # Single legend on first panel
    ax0 = fig.axes[0]
    ax0.legend(fontsize=7, loc='upper left', framealpha=0.75,
               bbox_to_anchor=(-0.05, 1.05))

    plt.suptitle('3D UMAP embedding of the entropy feature space\n'
                 r'($n_{\rm neigh}{=}15$, $d_{\rm min}{=}0.1$, '
                 'fitted on synthetic benchmark)',
                 fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=160, bbox_inches='tight')
        print(f"  Saved: {path}")
    plt.close()
    return reducer3
