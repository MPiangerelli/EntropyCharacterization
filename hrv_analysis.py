"""
hrv_analysis.py
---------------
Heart Rate Variability (HRV) complexity analysis.

Datasets (PhysioNet, freely available):
  • MIT-BIH Normal Sinus Rhythm DB  (nsrdb)  – 18 healthy subjects
  • BIDMC Congestive Heart Failure DB (chfdb) – 15 CHF subjects

Pipeline:
  1. Download .hea (header) + .atr (beat annotations) for each record.
  2. Parse the binary WFDB annotation file to extract beat times.
  3. Compute RR intervals (seconds between consecutive beats).
  4. Segment each long recording into non-overlapping windows of
     N_RR = 1000 consecutive intervals.
"""

import os, struct, urllib.request, ssl, numpy as np, pandas as pd

_SSL_CTX = ssl.create_default_context()

DATA_DIR  = os.path.join("data", "hrv")
CACHE     = os.path.join(DATA_DIR, "features_hrv.csv")
BASE_URL  = "https://physionet.org/files"
N_RR      = 1000      # RR intervals per segment
MIN_SEGS  = 2         # discard records with fewer segments

NSR_DB    = "nsrdb/1.0.0"
CHF_DB    = "chfdb/1.0.0"
NSR_RECS  = ["16265","16272","16273","16420","16483","16539",
             "16773","16786","16795","17052","17453","18177",
             "18184","19088","19090","19093","19140","19830"]
CHF_RECS  = [f"chf{i:02d}" for i in range(1, 16)]

CLASS_NAMES = {"NSR": "Normal Sinus Rhythm",
               "CHF": "Congestive Heart Failure"}


# WFDB helpers (minimal, no wfdb library required)

def _download(url: str, dest: str) -> bool:
    """Download url → dest; return True on success."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        req = urllib.request.urlopen(url, context=_SSL_CTX)
        with open(dest, "wb") as f:
            f.write(req.read())
        return True
    except Exception as e:
        print(f"    [warn] cannot download {url}: {e}")
        return False


def _read_fs(hea_path: str) -> float:
    """Parse sampling frequency from WFDB header file."""
    with open(hea_path) as f:
        line = f.readline().split()
    frequency = float(line[2].split('/')[0])
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError('Invalid annotation sampling frequency')
    return frequency


def _read_beat_samples(atr_path: str) -> np.ndarray:
    """Decode MIT-format annotation times; metadata never advances time."""
    beat_types = set(range(1, 14)) | {25, 30, 34, 35, 38, 41}
    beat_samples = []
    t = 0

    with open(atr_path, "rb") as f:
        raw = f.read()

    i = 0
    while i + 1 < len(raw):
        word = raw[i] | (raw[i + 1] << 8)
        dt      = word & 0x3FF
        anntyp  = (word >> 10) & 0x3F
        i += 2

        if anntyp == 0 and dt == 0:
            break  # end-of-file marker

        if anntyp == 59:
            if i + 4 > len(raw):
                raise ValueError('Truncated WFDB SKIP payload')
            high = int.from_bytes(raw[i:i + 2], 'little')
            low = int.from_bytes(raw[i + 2:i + 4], 'little')
            skip_dt = (high << 16) | low
            if skip_dt & (1 << 31):
                skip_dt -= 1 << 32
            t += skip_dt
            i += 4
            continue

        if anntyp in {60, 61, 62}:
            continue

        if anntyp == 63:
            payload_size = dt + (dt & 1)
            if i + payload_size > len(raw):
                raise ValueError('Truncated WFDB AUX payload')
            i += payload_size
            continue

        if anntyp > 49:
            raise ValueError(f'Unsupported WFDB annotation code: {anntyp}')
        t += dt
        if anntyp in beat_types:
            beat_samples.append(t)

    if i < len(raw) and i + 1 == len(raw):
        raise ValueError('Truncated WFDB annotation word')
    return np.asarray(beat_samples, dtype=np.int64)


def _read_rr_details(atr_path: str, fs: float) -> tuple:
    """All selected beat types, not NN; retain indices before range filtering."""
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('Sampling frequency must be positive and finite')
    samples = _read_beat_samples(atr_path)
    intervals = np.diff(samples) / fs
    retained = np.flatnonzero((intervals >= 0.3) & (intervals <= 2.0))
    return intervals[retained], retained, samples


def _read_atr(atr_path: str, fs: float) -> np.ndarray:
    """Return range-filtered RR intervals in seconds, without asserting NN."""
    return _read_rr_details(atr_path, fs)[0]


# Download and extract RR intervals

def _fetch_rr(db: str, record: str) -> np.ndarray:
    """Download .hea + annotation file for `record` in `db`; return RR array.

    Tries .atr first (standard WFDB); falls back to .ecg (used by chfdb,
    which stores beat annotations in WFDB binary format with .ecg extension).
    """
    rec_dir = os.path.join(DATA_DIR, db.split("/")[0], record)
    hea_f   = os.path.join(rec_dir, record + ".hea")

    if not os.path.exists(hea_f):
        ok = _download(f"{BASE_URL}/{db}/{record}.hea", hea_f)
        if not ok:
            return np.array([])

    # Determine annotation extension (.atr preferred, .ecg fallback)
    ann_ext = None
    for ext in (".atr", ".ecg"):
        ann_local = os.path.join(rec_dir, record + ext)
        if os.path.exists(ann_local):
            ann_ext = ext
            break
    if ann_ext is None:
        # Try to download: .atr first (standard), then .ecg (chfdb uses this)
        # For chfdb we skip the .atr attempt to avoid noisy 404 warnings
        exts = (".ecg",) if "chfdb" in db else (".atr", ".ecg")
        for ext in exts:
            ann_local = os.path.join(rec_dir, record + ext)
            ok = _download(f"{BASE_URL}/{db}/{record}{ext}", ann_local)
            if ok:
                ann_ext = ext
                break
        if ann_ext is None:
            return np.array([])

    atr_f = os.path.join(rec_dir, record + ann_ext)
    try:
        fs = _read_fs(hea_f)
        return _read_atr(atr_f, fs)
    except Exception as e:
        print(f"    [warn] parse error for {record}: {e}")
        return np.array([])


def _segment_rr(rr: np.ndarray, n: int = N_RR) -> list:
    """Split RR array into non-overlapping windows of length n."""
    return [rr[i:i+n] for i in range(0, len(rr) - n + 1, n)]


def load_hrv(max_segs_per_record: int = 5,
             cache_path: str = CACHE,
             force_recompute: bool = False):
    """
    Load (or compute) HRV feature matrix.

    Returns
    -------
    X          : ndarray (n_segments, n_features)
    labels     : ndarray of str  ('NSR' or 'CHF')
    subjects   : ndarray of str  (PhysioNet record id; one entry per segment)
    feat_names : list of str
    """
    from entropy_metrics import compute_all_features

    if os.path.exists(cache_path) and not force_recompute:
        df = pd.read_csv(cache_path)
        if "subject" in df.columns:
            print(f"  Loading cached HRV features from {cache_path}")
            labels = df["cls"].values
            subjects = df["subject"].astype(str).values
            feat_names = [c for c in df.columns if c not in ("cls", "subject")]
            return df[feat_names].values, labels, subjects, feat_names
        print(f"  Cached HRV features at {cache_path} miss 'subject' column"
              f" — recomputing.")

    os.makedirs(DATA_DIR, exist_ok=True)
    rows, labels, subjects = [], [], []

    for cls, db, recs in [("NSR", NSR_DB, NSR_RECS),
                           ("CHF", CHF_DB, CHF_RECS)]:
        print(f"  Fetching {cls} records ({len(recs)} recordings)…")
        n_segs = 0
        for rec in recs:
            rr = _fetch_rr(db, rec)
            segs = _segment_rr(rr)
            if len(segs) < MIN_SEGS:
                continue
            for seg in segs[:max_segs_per_record]:
                feats = compute_all_features(seg, verbose=False)
                rows.append(list(feats.values()))
                labels.append(cls)
                subjects.append(rec)
                n_segs += 1
        print(f"    → {n_segs} segments extracted")

    feat_names = list(compute_all_features(np.ones(N_RR)).keys())
    df = pd.DataFrame(rows, columns=feat_names)
    df["cls"] = labels
    df["subject"] = subjects
    df.to_csv(cache_path, index=False)
    print(f"  Saved: {cache_path}  ({len(df)} segments)")
    return (df[feat_names].values, np.array(labels),
            np.array(subjects), feat_names)


# Edge-of-complexity ordering test

def analyze_hrv_complexity(X, labels, feat_names):
    """
    Test Costa et al. (2002) prediction:
      At fine scales (scale 1) NSR ≈ CHF,
      but at coarser scales (scale > 5) healthy > CHF.
    Also computes MSE profiles per class.
    """
    from scipy.stats import mannwhitneyu
    results = {}
    for fi, fn in enumerate(feat_names):
        nsr = X[labels == "NSR", fi]
        chf = X[labels == "CHF", fi]
        _, p = mannwhitneyu(nsr, chf, alternative="greater")
        results[fn] = {
            "NSR_mean": float(nsr.mean()), "NSR_std": float(nsr.std()),
            "CHF_mean": float(chf.mean()), "CHF_std": float(chf.std()),
            "p_NSR_gt_CHF": float(p),
            "NSR_gt_CHF": bool(nsr.mean() > chf.mean()),
        }
    return results


def plot_hrv_profiles(X, labels, feat_names, path: str):
    """
    Two-panel figure: violin plots for top discriminating features
    + normalised mean entropy profile ±1 std.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from scipy.stats import kruskal

    cls_order  = ["NSR", "CHF"]
    cls_colors = ["#1565C0", "#C62828"]
    cls_labels = ["NSR (healthy)", "CHF (heart failure)"]

    LABEL_MAP = {
        "ApEn": "ApEn", "SampEn": "SampEn", "PE": "PE", "DE": "DE",
        "FuzzyEn": "FuzzyEn", "MSE_mean": r"MSE$_\mu$",
        "MSE_std": r"MSE$_\sigma$", "MSE_slope": r"MSE$_{\rm sl}$",
        "PersEn_H0": r"PEn$_{H_0}$", "PersEn_H1": r"PEn$_{H_1}$",
        "PersEn_LSF": r"PEn$_{\rm LSF}$", "SE": "SE",
        "HjorthMob": r"$H_{\rm mob}$", "HjorthComp": r"$H_{\rm comp}$",
        "WPE": "WPE", "HFD": "HFD", "SVDE": "SVDE",
    }

    # Select top 8 by KW H across 2 classes
    kw_h = []
    for fi in range(len(feat_names)):
        groups = [X[labels == cls, fi] for cls in cls_order]
        try:
            h, _ = kruskal(*groups)
        except Exception:
            h = 0.0
        kw_h.append(h)
    top_idx   = np.argsort(kw_h)[::-1][:8]
    top_feats = [feat_names[i] for i in top_idx]

    xmin = X.min(axis=0);  xmax = X.max(axis=0)
    X_norm = (X - xmin) / (xmax - xmin + 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))

    ax = axes[0]
    n_cls, gap = len(cls_order), 1
    n_slots    = n_cls + gap
    positions, all_data, v_colors = [], [], []
    for fi, fn in enumerate(top_feats):
        j = feat_names.index(fn)
        for ci, cls in enumerate(cls_order):
            positions.append(fi * n_slots + ci)
            all_data.append(X[labels == cls, j])
            v_colors.append(cls_colors[ci])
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
    patches = [mpatches.Patch(color=cls_colors[i], label=cls_labels[i])
               for i in range(n_cls)]
    ax.legend(handles=patches, fontsize=9, loc="upper right")

    ax2 = axes[1]
    x_pos = np.arange(len(feat_names))
    for ci, cls in enumerate(cls_order):
        mask  = labels == cls
        means = X_norm[mask].mean(axis=0)
        stds  = X_norm[mask].std(axis=0)
        ax2.plot(x_pos, means, "o-", color=cls_colors[ci],
                 label=cls_labels[ci], linewidth=1.8, markersize=4, alpha=0.9)
        ax2.fill_between(x_pos, means - stds, means + stds,
                         color=cls_colors[ci], alpha=0.12)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([LABEL_MAP.get(fn, fn) for fn in feat_names],
                        rotation=40, ha="right", fontsize=8)
    ax2.set_ylabel("Normalised feature value [0, 1]", fontsize=10)
    ax2.set_title("Normalised mean entropy profile\n(±1 std shaded)", fontsize=10)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.set_ylim(-0.08, 1.18)
    ax2.grid(True, axis="y", lw=0.4, alpha=0.4)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")
