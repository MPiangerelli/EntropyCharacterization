"""
eeg_analysis.py
---------------
Loader, group statistics and figure for the Bonn University EEG dataset.

Bonn EEG Dataset
----------------
Reference: Andrzejak RG et al. (2001). Indications of nonlinear deterministic
           and finite-dimensional structures in time series of brain electrical
           activity: dependence on recording region and brain state.
           Physical Review E, 64(6), 061907.

5 classes (each: 100 single-channel segments, 4097 samples @ 173.6 Hz ≈ 23.6 s):
  Z  – healthy volunteers, eyes OPEN   (scalp EEG)
  O  – healthy volunteers, eyes CLOSED (scalp EEG)
  N  – epileptic patients, seizure-FREE, hippocampus (intracranial)
  F  – epileptic patients, seizure-FREE, cortex      (intracranial)
  S  – epileptic patients, ICTAL (during seizure)    (intracranial)
"""

import os, zipfile, ssl, urllib.request, warnings
import numpy as np
import pandas as pd

DATA_DIR    = "data/eeg_bonn"
RESULTS_DIR = "results"

# Bonn EEG: hosted at multiple mirrors; try in order
EEG_CLASSES = ['Z', 'O', 'N', 'F', 'S']

EEG_CLASS_NAMES = {
    'Z': 'Healthy (eyes open)',
    'O': 'Healthy (eyes closed)',
    'N': 'Interictal – contralateral hippocampal formation',
    'F': 'Interictal – epileptogenic zone',
    'S': 'Ictal (seizure)',
}

# Primary mirror: University of Bonn
BASE_URL_BONN = "https://www.upf.edu/documents/220426843/220528977/{cls}.zip"

# Zenodo fallback (H=healthy, E=epileptic; 4097 samples, same format as Bonn)
# DOI: 10.5281/zenodo.3684992
ZENODO_BASE = "https://zenodo.org/api/records/3684992/files/{fname}/content"
ZENODO_RECORD = "3684992"


def _ssl_ctx():
    return ssl.create_default_context()


def _download_class(cls: str) -> bool:
    """Download and unzip one EEG class. Returns True on success."""
    zip_path = os.path.join(DATA_DIR, f"{cls}.zip")
    cls_dir  = os.path.join(DATA_DIR, cls)

    if os.path.isdir(cls_dir) and len(os.listdir(cls_dir)) >= 90:
        return True

    urls = [
        f"https://www.meb.uni-bonn.de/epileptologie/science/physik/eegdata/{cls}.zip",
        f"https://isip.piconepress.com/projects/tuh_eeg/downloads/bonn-epilepsy/{cls}.zip",
        BASE_URL_BONN.format(cls=cls),
    ]
    for url in urls:
        try:
            print(f"    Trying: {url}")
            urllib.request.urlretrieve.__doc__   # just to confirm it exists
            with urllib.request.urlopen(url, timeout=20, context=_ssl_ctx()) as resp:
                data = resp.read()
            with open(zip_path, 'wb') as f:
                f.write(data)
            os.makedirs(cls_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(cls_dir)
            print(f"    OK  ({len(data)//1024} KB)")
            return True
        except Exception as e:
            print(f"    Failed ({e})")
            continue
    return False


def _parse_segment(filepath: str) -> np.ndarray:
    """Read a Bonn EEG .txt segment (one value per line)."""
    vals = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                try:
                    vals.append(float(line.replace(',', '.')))
                except ValueError:
                    pass
    return np.array(vals, dtype=float)


def load_bonn_eeg(max_per_class: int = 100) -> dict:
    """
    Download (if needed) and load all 5 Bonn EEG classes.
    Returns dict: {cls_label: list of np.ndarray segments}
    """
    print("=== Loading Bonn University EEG Dataset ===")
    dataset = {}
    failed  = []
    for cls in EEG_CLASSES:
        print(f"\n  Class {cls} ({EEG_CLASS_NAMES[cls]}):")
        ok = _download_class(cls)
        if not ok:
            print(f"    WARNING: Could not download class {cls}. Skipping.")
            failed.append(cls)
            continue
        cls_dir = os.path.join(DATA_DIR, cls)
        files = sorted([os.path.join(cls_dir, f)
                        for f in os.listdir(cls_dir)
                        if f.lower().endswith('.txt')])
        # Also check for subdirectory (some zips nest)
        if not files:
            for sub in os.listdir(cls_dir):
                sub_path = os.path.join(cls_dir, sub)
                if os.path.isdir(sub_path):
                    files = sorted([os.path.join(sub_path, f)
                                    for f in os.listdir(sub_path)
                                    if f.lower().endswith('.txt')])
                    if files:
                        break
        if not files:
            print(f"    No .txt files found in {cls_dir}")
            failed.append(cls)
            continue
        segs = []
        for fp in files[:max_per_class]:
            try:
                s = _parse_segment(fp)
                if len(s) >= 500:
                    s = (s - s.mean()) / (s.std() + 1e-12)
                    segs.append(s)
            except Exception as e:
                print(f"    Parse error: {fp} – {e}")
        print(f"    Loaded {len(segs)} segments, length {len(segs[0]) if segs else 0}")
        dataset[cls] = segs
    return dataset, failed


def compute_eeg_features(dataset: dict, cache_path: str = None) -> tuple:
    """Compute segment descriptors; participant groups are unavailable for Bonn."""
    from entropy_metrics import compute_all_features

    if cache_path is not None:
        raise ValueError('Use the provenance-aware extraction entry point for caches')
    rows, labels = [], []
    feature_names = None
    for label in EEG_CLASSES:
        for signal in dataset.get(label, []):
            features = compute_all_features(np.asarray(signal[:1000], dtype=float))
            feature_names = list(features)
            rows.append(list(features.values()))
            labels.append(label)
    return np.asarray(rows), np.asarray(labels), None, feature_names


def analyze_edge_of_chaos(X_eeg: np.ndarray, labels: np.ndarray,
                           feature_names: list) -> dict:
    """
    Agnostic analysis: where do EEG classes fall on the entropy spectrum?
    Compare Z/O (healthy), N/F (interictal), S (ictal) for each feature.

    Edge-of-chaos prediction: complexity Z/O > N/F > S (or Z/O > S with N/F in between)
    Paradoxical prediction:   S has LOWEST entropy (most ordered during seizure)
    """
    from scipy.stats import kruskal, mannwhitneyu
    from statsmodels.stats.multitest import multipletests

    results = {}
    cls_order = [c for c in EEG_CLASSES if c in np.unique(labels)]

    print("\n=== Edge-of-Chaos Analysis ===")
    print(f"\n  Classes present: {cls_order}")

    # Mean ± std per class per feature
    print(f"\n  {'Feature':>15s}", end="")
    for c in cls_order:
        print(f"  {c:>10s}", end="")
    print()
    print("  " + "-" * (15 + 12 * len(cls_order)))

    feature_stats = {}
    for j, fn in enumerate(feature_names):
        row_str = f"  {fn:>15s}"
        class_vals = {}
        for c in cls_order:
            mask = labels == c
            vals = X_eeg[mask, j]
            class_vals[c] = vals
            row_str += f"  {vals.mean():6.3f}±{vals.std():4.3f}"
        print(row_str)

        # Kruskal-Wallis across all EEG classes
        groups = [class_vals[c] for c in cls_order if len(class_vals.get(c, [])) > 1]
        try:
            H, p = kruskal(*groups) if len(groups) >= 2 else (0.0, 1.0)
        except ValueError:
            H, p = 0.0, 1.0

        # Mann-Whitney U: Z vs S (healthy vs ictal) — key test
        mw_results = {}
        for pair in [('Z', 'S'), ('O', 'S'), ('N', 'S'), ('F', 'S'),
                     ('Z', 'N'), ('Z', 'F')]:
            c1, c2 = pair
            if c1 in class_vals and c2 in class_vals:
                if len(class_vals[c1]) > 0 and len(class_vals[c2]) > 0:
                    u, p_mw = mannwhitneyu(class_vals[c1], class_vals[c2],
                                           alternative='two-sided')
                    # Effect size r = Z / sqrt(N)
                    n1, n2 = len(class_vals[c1]), len(class_vals[c2])
                    z_score = (u - n1*n2/2) / np.sqrt(n1*n2*(n1+n2+1)/12)
                    r_eff = z_score / np.sqrt(n1 + n2)
                    mw_results[f'{c1}_vs_{c2}'] = {
                        'U': float(u), 'p': float(p_mw), 'r': float(r_eff)
                    }
        feature_stats[fn] = {
            'KW_H': float(H), 'KW_p': float(p),
            'class_means': {c: float(class_vals[c].mean())
                            for c in cls_order if c in class_vals},
            'class_stds':  {c: float(class_vals[c].std())
                            for c in cls_order if c in class_vals},
            'pairwise': mw_results
        }

    # Summary: ordering test for edge-of-chaos
    print("\n=== Ordering test (edge-of-chaos: healthy > interictal > ictal) ===")
    print(f"  {'Feature':>15s}  {'Z>S?':>6s}  {'N>S?':>6s}  {'Z>N?':>6s}  {'p(Z-S)':>10s}")
    print("  " + "-" * 52)
    for fn, stat in feature_stats.items():
        cm = stat['class_means']
        pw = stat['pairwise']
        z_gt_s = (cm.get('Z', 0) > cm.get('S', 0))
        n_gt_s = (cm.get('N', 0) > cm.get('S', 0))
        z_gt_n = (cm.get('Z', 0) > cm.get('N', 0))
        p_zs   = pw.get('Z_vs_S', {}).get('p', float('nan'))
        print(f"  {fn:>15s}  {'YES' if z_gt_s else 'no':>6s}  "
              f"{'YES' if n_gt_s else 'no':>6s}  "
              f"{'YES' if z_gt_n else 'no':>6s}  {p_zs:>10.4f}")
        results[fn] = stat

    return results


def plot_eeg_entropy_profiles(X_eeg: np.ndarray, labels: np.ndarray,
                               feature_names: list, path: str,
                               n_top: int = 8):
    """
    Two-panel figure for Bonn EEG entropy profiles.

    Left  – Violin distributions for the n_top most discriminating features
             (ranked by Kruskal-Wallis H across the 5 EEG classes).
    Right – Normalised mean entropy profile (±1 std shaded) across all features,
             showing the consistent decrease from healthy (Z/O) to ictal (S).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from scipy.stats import kruskal

    cls_order  = [c for c in EEG_CLASSES if c in np.unique(labels)]
    n_cls      = len(cls_order)
    # Colour gradient: dark blue (healthy) → dark red (ictal)
    eeg_colors = ['#1565C0', '#42A5F5', '#2E7D32', '#EF6C00', '#C62828'][:n_cls]

    # Select top features by KW H-statistic across the 5 classes
    kw_h = []
    for fi in range(len(feature_names)):
        groups = [X_eeg[labels == cls, fi] for cls in cls_order]
        try:
            h, _ = kruskal(*groups)
        except Exception:
            h = 0.0
        kw_h.append(h)
    top_idx   = np.argsort(kw_h)[::-1][:n_top]
    top_feats = [feature_names[i] for i in top_idx]

    # Normalise all features to [0,1] for the right panel
    xmin = X_eeg.min(axis=0)
    xmax = X_eeg.max(axis=0)
    X_norm = (X_eeg - xmin) / (xmax - xmin + 1e-12)

    # Pretty labels (same as LABEL_MAP in feature_analysis)
    LABEL_MAP = {
        'ApEn': 'ApEn', 'SampEn': 'SampEn', 'PE': 'PE', 'DE': 'DE',
        'FuzzyEn': 'FuzzyEn', 'MSE_mean': r'MSE$_\mu$',
        'MSE_std': r'MSE$_\sigma$', 'MSE_slope': r'MSE$_{\rm sl}$',
        'PersEn_H0': r'PEn$_{H_0}$', 'PersEn_H1': r'PEn$_{H_1}$',
        'PersEn_LSF': r'PEn$_{\rm LSF}$', 'SE': 'SE',
        'HjorthMob': r'$H_{\rm mob}$', 'HjorthComp': r'$H_{\rm comp}$',
        'WPE': 'WPE', 'HFD': 'HFD', 'SVDE': 'SVDE',
    }

    fig, axes = plt.subplots(1, 2, figsize=(17, 6))

    # LEFT: violin distributions for top features
    ax = axes[0]
    gap      = 1                              # gap between feature groups
    n_slots  = n_cls + gap
    positions, all_data, colors_violin = [], [], []

    for fi, fn in enumerate(top_feats):
        j = feature_names.index(fn)
        for ci, cls in enumerate(cls_order):
            mask = labels == cls
            pos  = fi * n_slots + ci
            positions.append(pos)
            all_data.append(X_eeg[mask, j])
            colors_violin.append(eeg_colors[ci])

    parts = ax.violinplot(all_data, positions=positions,
                          showmedians=True, showextrema=False, widths=0.8)
    for pc, col in zip(parts['bodies'], colors_violin):
        pc.set_facecolor(col)
        pc.set_alpha(0.72)
    parts['cmedians'].set_color('black')
    parts['cmedians'].set_linewidth(1.5)

    group_centers = [fi * n_slots + (n_cls - 1) / 2 for fi in range(n_top)]
    ax.set_xticks(group_centers)
    ax.set_xticklabels([LABEL_MAP.get(fn, fn) for fn in top_feats], fontsize=9)
    ax.set_ylabel('Feature value', fontsize=10)
    ax.set_title(f'Top {n_top} most discriminating features\n(Kruskal-Wallis ranking)',
                 fontsize=10, pad=6)
    ax.grid(True, axis='y', lw=0.4, alpha=0.4)

    patches = [mpatches.Patch(color=eeg_colors[i],
                               label=f'{c}  {EEG_CLASS_NAMES[c]}')
               for i, c in enumerate(cls_order)]
    ax.legend(handles=patches, fontsize=7.5, loc='upper right', framealpha=0.85)

    # RIGHT: normalised mean entropy profile
    ax2 = axes[1]
    x_pos   = np.arange(len(feature_names))
    xlabels = [LABEL_MAP.get(fn, fn) for fn in feature_names]

    for ci, cls in enumerate(cls_order):
        mask  = labels == cls
        means = X_norm[mask].mean(axis=0)
        stds  = X_norm[mask].std(axis=0)
        ax2.plot(x_pos, means, 'o-', color=eeg_colors[ci],
                 label=f'{cls}  {EEG_CLASS_NAMES[cls]}',
                 linewidth=1.8, markersize=4, alpha=0.9)
        ax2.fill_between(x_pos, means - stds, means + stds,
                         color=eeg_colors[ci], alpha=0.10)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(xlabels, rotation=40, ha='right', fontsize=8)
    ax2.set_ylabel('Normalised feature value [0, 1]', fontsize=10)
    ax2.set_title('Normalised mean entropy profile per class\n(±1 std shaded)',
                  fontsize=10, pad=6)
    ax2.legend(fontsize=7.5, loc='upper left', framealpha=0.85)
    ax2.set_ylim(-0.08, 1.18)
    ax2.grid(True, axis='y', lw=0.4, alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
