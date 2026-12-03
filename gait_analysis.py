"""
gait_analysis.py
----------------
Gait stride-interval complexity analysis.

Dataset (PhysioNet, freely available):
  Gait in Neurodegenerative Disease Database (gaitndd 1.0.0)
  Hausdorff et al. (2000) — 64 subjects:
    16 healthy controls, 15 Parkinson's disease,
    20 Huntington's disease, 13 ALS

Pipeline:
  1. Download .ts (derived time series) files for each record.
  2. Extract left-foot stride intervals (column index 1, seconds).
  3. Clean physiologically implausible values (< 0.3 s or > 3.0 s).
  4. Segment each recording into non-overlapping windows of 128 strides.

Classes
-------
  control   → Healthy
  park      → Parkinson's disease
  hunt      → Huntington's disease
  als       → ALS
"""

import os, urllib.request, ssl, numpy as np, pandas as pd

_SSL_CTX = ssl.create_default_context()

DATA_DIR  = os.path.join("data", "gait")
CACHE     = os.path.join(DATA_DIR, "features_gait.csv")
BASE_URL  = "https://physionet.org/files/gaitndd/1.0.0"
N_STRIDE  = 128      # stride intervals per segment
MIN_SEGS  = 1        # keep records with at least 1 full segment

# All 64 records from the RECORDS file
ALL_RECORDS = (
    [f"als{i}"     for i in range(1, 14)] +   # 13 ALS
    [f"control{i}" for i in range(1, 17)] +   # 16 healthy
    [f"hunt{i}"    for i in range(1, 21)] +   # 20 Huntington
    [f"park{i}"    for i in range(1, 16)]     # 15 Parkinson
)

CLASS_MAP = {
    "als":     "ALS",
    "control": "Healthy",
    "hunt":    "Huntington",
    "park":    "Parkinson",
}
CLASS_NAMES = {
    "Healthy":    "Healthy controls",
    "Parkinson":  "Parkinson's disease",
    "Huntington": "Huntington's disease",
    "ALS":        "Amyotrophic Lateral Sclerosis",
}
# Colour scheme: Healthy=blue, Parkinson=orange, Huntington=green, ALS=red
CLASS_COLORS = {
    "Healthy":    "#1565C0",
    "Parkinson":  "#E65100",
    "Huntington": "#2E7D32",
    "ALS":        "#C62828",
}


# Download helpers

def _download(url: str, dest: str) -> bool:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        req = urllib.request.urlopen(url, context=_SSL_CTX)
        with open(dest, "wb") as f:
            f.write(req.read())
        return True
    except Exception as e:
        print(f"    [warn] cannot download {url}: {e}")
        return False


def _record_class(record: str) -> str:
    """Map record name to class label."""
    for prefix, cls in CLASS_MAP.items():
        if record.startswith(prefix):
            return cls
    return "Unknown"


# Parse .ts file → stride interval array

def _load_ts(ts_path: str) -> np.ndarray:
    """
    Read a gaitndd .ts file (whitespace-separated, 13 columns).
    Returns the left-foot stride interval series (column index 1, seconds).
    Removes physiologically implausible values (< 0.3 s or > 3.0 s) and NaNs.
    """
    try:
        data = np.loadtxt(ts_path)
    except Exception:
        return np.array([])
    if data.ndim < 2 or data.shape[1] < 2:
        return np.array([])
    strides = data[:, 1]                              # left stride interval
    strides = strides[np.isfinite(strides)]
    strides = strides[(strides >= 0.3) & (strides <= 3.0)]
    return strides


def _segment(arr: np.ndarray, n: int = N_STRIDE) -> list:
    return [arr[i:i+n] for i in range(0, len(arr) - n + 1, n)]


def load_gait(max_segs_per_record: int = 3,
              cache_path: str = CACHE,
              force_recompute: bool = False):
    """
    Load (or compute) gait stride-interval feature matrix.

    Returns
    -------
    X          : ndarray (n_segments, n_features)
    labels     : ndarray of str ('Healthy','Parkinson','Huntington','ALS')
    subjects   : ndarray of str  (gaitndd record id; one entry per segment)
    feat_names : list of str
    """
    from entropy_metrics import compute_all_features

    if os.path.exists(cache_path) and not force_recompute:
        df = pd.read_csv(cache_path)
        if "subject" in df.columns:
            print(f"  Loading cached gait features from {cache_path}")
            labels = df["cls"].values
            subjects = df["subject"].astype(str).values
            feat_names = [c for c in df.columns if c not in ("cls", "subject")]
            return df[feat_names].values, labels, subjects, feat_names
        print(f"  Cached gait features at {cache_path} miss 'subject' column"
              f" — recomputing.")

    os.makedirs(DATA_DIR, exist_ok=True)
    rows, labels, subjects = [], [], []

    for record in ALL_RECORDS:
        cls      = _record_class(record)
        ts_local = os.path.join(DATA_DIR, record + ".ts")

        if not os.path.exists(ts_local):
            ok = _download(f"{BASE_URL}/{record}.ts", ts_local)
            if not ok:
                continue

        strides = _load_ts(ts_local)
        segs    = _segment(strides)
        if len(segs) < MIN_SEGS:
            continue

        for seg in segs[:max_segs_per_record]:
            feats = compute_all_features(seg, mse_scales=4, ordinal_order=3, verbose=False)
            rows.append(list(feats.values()))
            labels.append(cls)
            subjects.append(record)

    feat_names = list(compute_all_features(np.ones(N_STRIDE),
                                           mse_scales=4, ordinal_order=3).keys())
    df = pd.DataFrame(rows, columns=feat_names)
    df["cls"] = labels
    df["subject"] = subjects
    df.to_csv(cache_path, index=False)
    print(f"  Saved: {cache_path}  ({len(df)} segments)")

    for cls_name in ["Healthy", "Parkinson", "Huntington", "ALS"]:
        n = (np.array(labels) == cls_name).sum()
        print(f"    {cls_name}: {n} segments")

    return (df[feat_names].values, np.array(labels),
            np.array(subjects), feat_names)


def analyze_gait_complexity(X, labels, feat_names):
    """
    Pairwise Mann-Whitney U tests: Healthy vs. each disease group.
    Also returns per-class means ± std.
    """
    from scipy.stats import mannwhitneyu
    cls_order = ["Healthy", "Parkinson", "Huntington", "ALS"]
    results   = {}
    for fi, fn in enumerate(feat_names):
        entry = {}
        for cls in cls_order:
            vals = X[labels == cls, fi]
            entry[f"{cls}_mean"] = float(vals.mean()) if len(vals) else np.nan
            entry[f"{cls}_std"]  = float(vals.std())  if len(vals) else np.nan
        # Healthy > each disease?
        h_vals = X[labels == "Healthy", fi]
        for cls in ["Parkinson", "Huntington", "ALS"]:
            d_vals = X[labels == cls, fi]
            if len(h_vals) > 0 and len(d_vals) > 0:
                _, p = mannwhitneyu(h_vals, d_vals, alternative="two-sided")
                entry[f"p_H_vs_{cls}"] = float(p)
                entry[f"H_gt_{cls}"]   = bool(h_vals.mean() > d_vals.mean())
        results[fn] = entry
    return results


def plot_gait_profiles(X, labels, feat_names, path: str):
    """
    Two-panel figure: violin plots for top discriminating features
    + normalised mean entropy profile ±1 std per class.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from scipy.stats import kruskal

    cls_order = ["Healthy", "Parkinson", "Huntington", "ALS"]
    colors    = [CLASS_COLORS[c] for c in cls_order]

    LABEL_MAP = {
        "ApEn": "ApEn", "SampEn": "SampEn", "PE": "PE", "DE": "DE",
        "FuzzyEn": "FuzzyEn", "MSE_mean": r"MSE$_\mu$",
        "MSE_std": r"MSE$_\sigma$", "MSE_slope": r"MSE$_{\rm sl}$",
        "PersEn_H0": r"PEn$_{H_0}$", "PersEn_H1": r"PEn$_{H_1}$",
        "PersEn_LSF": r"PEn$_{\rm LSF}$", "SE": "SE",
        "HjorthMob": r"$H_{\rm mob}$", "HjorthComp": r"$H_{\rm comp}$",
        "WPE": "WPE", "HFD": "HFD", "SVDE": "SVDE",
    }

    # Top 8 by KW H across 4 classes
    kw_h = []
    for fi in range(len(feat_names)):
        groups = [X[labels == cls, fi] for cls in cls_order if (labels == cls).sum() > 1]
        try:
            h, _ = kruskal(*groups)
        except Exception:
            h = 0.0
        kw_h.append(h)
    top_idx   = np.argsort(kw_h)[::-1][:8]
    top_feats = [feat_names[i] for i in top_idx]

    xmin = X.min(axis=0);  xmax = X.max(axis=0)
    X_norm = (X - xmin) / (xmax - xmin + 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))

    ax = axes[0]
    n_cls, gap = len(cls_order), 1
    n_slots    = n_cls + gap
    positions, all_data, v_colors = [], [], []
    for fi, fn in enumerate(top_feats):
        j = feat_names.index(fn)
        for ci, cls in enumerate(cls_order):
            mask = labels == cls
            if mask.sum() < 2:
                continue
            positions.append(fi * n_slots + ci)
            all_data.append(X[mask, j])
            v_colors.append(colors[ci])
    parts = ax.violinplot(all_data, positions=positions,
                          showmedians=True, showextrema=False, widths=0.75)
    for pc, col in zip(parts["bodies"], v_colors):
        pc.set_facecolor(col);  pc.set_alpha(0.72)
    parts["cmedians"].set_color("black");  parts["cmedians"].set_linewidth(1.5)

    group_centers = [fi * n_slots + (n_cls - 1) / 2 for fi in range(len(top_feats))]
    ax.set_xticks(group_centers)
    ax.set_xticklabels([LABEL_MAP.get(fn, fn) for fn in top_feats], fontsize=9)
    ax.set_ylabel("Feature value", fontsize=10)
    ax.set_title("Top 8 most discriminating features\n(Kruskal-Wallis ranking)", fontsize=10)
    ax.grid(True, axis="y", lw=0.4, alpha=0.4)
    patches = [mpatches.Patch(color=colors[i], label=CLASS_NAMES[c])
               for i, c in enumerate(cls_order)]
    ax.legend(handles=patches, fontsize=8, loc="upper right")

    ax2 = axes[1]
    x_pos = np.arange(len(feat_names))
    for ci, cls in enumerate(cls_order):
        mask = labels == cls
        if mask.sum() < 2:
            continue
        means = X_norm[mask].mean(axis=0)
        stds  = X_norm[mask].std(axis=0)
        ax2.plot(x_pos, means, "o-", color=colors[ci],
                 label=CLASS_NAMES[cls], linewidth=1.8, markersize=4, alpha=0.9)
        ax2.fill_between(x_pos, means - stds, means + stds,
                         color=colors[ci], alpha=0.10)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([LABEL_MAP.get(fn, fn) for fn in feat_names],
                        rotation=40, ha="right", fontsize=8)
    ax2.set_ylabel("Normalised feature value [0, 1]", fontsize=10)
    ax2.set_title("Normalised mean entropy profile\n(±1 std shaded)", fontsize=10)
    ax2.legend(fontsize=8, loc="upper left")
    ax2.set_ylim(-0.08, 1.18)
    ax2.grid(True, axis="y", lw=0.4, alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
