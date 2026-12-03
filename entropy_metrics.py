"""
entropy_metrics.py
------------------
Entropy metrics for time-series characterisation.

Implemented metrics
-------------------
1.  Approximate Entropy          (ApEn)        -- Pincus 1991
2.  Sample Entropy               (SampEn)      -- Richman & Moorman 2000
3.  Permutation Entropy          (PE)          -- Bandt & Pompe 2002
4.  Persistent Entropy – VR      (PersEn_H0/1) -- Chintakunta et al. 2015 /
                                                   Atienza et al. 2020
5.  Persistent Entropy – LSF     (PersEn_LSF)  -- Lower Star Filtration on
                                                   path graph (this work)
6.  Multiscale Entropy (robust)  (MSE)         -- Costa et al. 2002
7.  Dispersion Entropy           (DE)          -- Rostaghi & Azami 2016
8.  Fuzzy Entropy                (FuzzyEn)     -- Chen et al. 2007
9.  Lempel-Ziv Complexity        (LZC)         -- Lempel & Ziv 1976
                                                   (kept for reference, not used
                                                    in the main feature vector)
10. Spectral Entropy             (SE)          -- Inouye et al. 1991
11. Hjorth Mobility & Complexity (HjorthMob,  -- Hjorth 1970
                                  HjorthComp)
12. Weighted Permutation Entropy (WPE)         -- Fadlallah et al. 2013
13. Higuchi Fractal Dimension    (HFD)         -- Higuchi 1988
14. SVD Entropy                  (SVDE)        -- Roberts et al. 1999
15. Bubble Entropy               (BE)          -- Manis et al. 2017
16. Slope Entropy                (SlopEn)      -- Cuesta-Frau 2019
17. Distribution Entropy         (DistEn)      -- Li et al. 2015
18. Wavelet Entropy              (WE)          -- Rosso et al. 2001
19. Horizontal Visibility Graph
    Entropy                      (HVGEn)       -- Lacasa et al. 2008
20. Fluctuation-based Dispersion
    Entropy                      (FDispEn)     -- Azami & Escudero 2018

Usage
-----
    from entropy_metrics import compute_all_features
    features = compute_all_features(x)   # x: 1-D numpy array
"""

import numpy as np
from itertools import permutations
from math import factorial, log2
from ripser import ripser


# Approximate Entropy  (ApEn)

def approximate_entropy(x: np.ndarray, m: int = 2, r: float = None) -> float:
    """
    ApEn(m, r) as defined by Pincus (1991).
    Signed Phi(m)-Phi(m+1), including self matches and inclusive tolerance.
    r defaults to 0.2 * std(x).
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if r is None:
        r = 0.2 * np.std(x, ddof=0) + 1e-12

    def _phi(m_):
        # Build template matrix (N-m+1) x m  without explicit loop
        idx = np.arange(m_)[None, :] + np.arange(N - m_ + 1)[:, None]
        templates = x[idx]                           # shape (N-m+1, m)
        # Chebyshev distance via broadcasting
        diff = np.abs(templates[:, None, :] - templates[None, :, :])  # (K,K,m)
        match = np.max(diff, axis=2) <= r            # (K, K) bool
        C = match.sum(axis=1) / (N - m_ + 1)
        return np.sum(np.log(C + 1e-100)) / (N - m_ + 1)

    return float(_phi(m) - _phi(m + 1))


# Sample Entropy  (SampEn)

def sample_entropy_counts(x: np.ndarray, m: int = 2, r: float = None) -> tuple:
    """Return (B, A) on identical extensible starts, excluding self matches."""
    from scipy.spatial.distance import pdist

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError('SampEn requires a finite one-dimensional signal')
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('m must be a positive integer')
    if r is None:
        r = 0.2 * np.std(x, ddof=0) + 1e-12
    if not np.isfinite(r) or r < 0:
        raise ValueError('r must be finite and nonnegative')
    if len(x) - m < 2:
        return 0, 0
    windows = np.lib.stride_tricks.sliding_window_view(x, m + 1)
    denominator = int(np.count_nonzero(pdist(windows[:, :m], 'chebyshev') <= r))
    numerator = int(np.count_nonzero(pdist(windows, 'chebyshev') <= r))
    return denominator, numerator


def sample_entropy(x: np.ndarray, m: int = 2, r: float = None) -> float:
    """
    SampEn(m, r) as defined by Richman & Moorman (2000).
    Common extensible starts; inclusive tolerance; natural logarithm.
    B=0 returns NaN, while B>0 and A=0 returns positive infinity.
    """
    B, A = sample_entropy_counts(x, m=m, r=r)
    if B == 0:
        return float('nan')
    if A == 0:
        return float('inf')
    return float(-np.log(A / B))


# Permutation Entropy  (PE)

def permutation_entropy(x: np.ndarray, m: int = 5, tau: int = 1,
                        normalise: bool = True) -> float:
    """
    PE(m, tau) -- Bandt & Pompe (2002).
    m: embedding dimension (order), tau: time delay.
    normalise=True divides by log2(m!) to obtain PE in [0,1].
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    patterns = {}
    for i in range(N - (m - 1) * tau):
        sub = x[i:i + m * tau:tau]
        key = tuple(np.argsort(sub, kind='stable'))
        patterns[key] = patterns.get(key, 0) + 1

    total = sum(patterns.values())
    probs = np.array(list(patterns.values()), dtype=float) / total
    H = -np.sum(probs * np.log2(probs + 1e-100))
    if normalise:
        H /= log2(factorial(m))
    return H


# Persistent Entropy  (PersEn)  -- via Ripser (Vietoris-Rips)

def _estimate_tau(x: np.ndarray, max_tau: int = 50) -> int:
    """
    Estimate optimal time delay tau as the first minimum of the
    mutual information function I(x_t; x_{t+tau}).
    Uses a histogram-based estimator (Fraser & Swinney 1986).
    Falls back to tau=1 if no minimum is found within max_tau.
    """
    x = np.asarray(x, dtype=float)
    n_bins = max(10, int(np.sqrt(len(x))))
    edges = np.linspace(x.min(), x.max() + 1e-10, n_bins + 1)

    def _mi(tau_):
        xi = x[:-tau_]
        xj = x[tau_:]
        hist2d, _, _ = np.histogram2d(xi, xj, bins=edges)
        pxy = hist2d / hist2d.sum()
        px  = pxy.sum(axis=1, keepdims=True)
        py  = pxy.sum(axis=0, keepdims=True)
        mask = pxy > 0
        return np.sum(pxy[mask] * np.log(pxy[mask] / (px * py + 1e-100)[mask]))

    mis = [_mi(t) for t in range(1, min(max_tau + 1, len(x) // 4))]
    # First local minimum
    for i in range(1, len(mis) - 1):
        if mis[i] < mis[i-1] and mis[i] < mis[i+1]:
            return i + 1   # tau is 1-based
    # No minimum found: use first value below half the initial MI
    threshold = mis[0] / 2 if mis else 1
    for i, v in enumerate(mis):
        if v < threshold:
            return i + 1
    return 1


def _time_delay_embedding(x: np.ndarray, m: int = 3, tau: int = 1) -> np.ndarray:
    """Takens delay embedding of 1-D signal."""
    N = len(x)
    M = N - (m - 1) * tau
    return np.array([x[i:i + m * tau:tau] for i in range(M)])


def persistent_entropy(x: np.ndarray, m: int = 3, tau: int = None,
                       max_dim: int = 1, n_subsample: int = 400) -> dict:
    """
    Persistent Entropy for each homological dimension.

    Pipeline:
      1. Estimate optimal tau via first minimum of mutual information
         (Fraser & Swinney 1986) if tau is not provided.
      2. Build Takens delay-embedding point cloud in R^m.
      3. Random subsample to n_subsample points (stratified by time,
         not uniform linspace, to preserve local topology better).
      4. Compute Vietoris-Rips persistent homology via Ripser.
      5. Compute Shannon entropy of the finite bar lengths.

    Returns dict:  {'H0': float, 'H1': float, 'tau_used': int}

    References:
      Chintakunta et al. (2015); Atienza et al. (2020);
      Fraser & Swinney (1986) Phys Rev A 33(2):1134.
    """
    x = np.asarray(x, dtype=float)

    if tau is None:
        tau = _estimate_tau(x)

    cloud = _time_delay_embedding(x, m=m, tau=tau)

    # Step 3: subsample — random (not linspace) to avoid imposing
    # artificial periodic structure on the point cloud
    if len(cloud) > n_subsample:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(cloud), size=n_subsample, replace=False)
        idx.sort()
        cloud = cloud[idx]

    dgms = ripser(cloud, maxdim=max_dim)['dgms']
    result = {'tau_used': tau}
    for dim, dgm in enumerate(dgms):
        # Filter out infinite bars (H0 always has one infinite bar)
        dgm_fin = dgm[np.isfinite(dgm[:, 1])]
        if len(dgm_fin) == 0:
            result[f'H{dim}'] = 0.0
            continue
        lengths = dgm_fin[:, 1] - dgm_fin[:, 0]
        L = lengths.sum()
        if L == 0:
            result[f'H{dim}'] = 0.0
            continue
        probs = lengths / L
        result[f'H{dim}'] = -np.sum(probs * np.log(probs + 1e-100))
    return result


# Multiscale Entropy  (MSE)

def _coarse_grain(x: np.ndarray, scale: int) -> np.ndarray:
    """Non-overlapping coarse-graining: consecutive means of length `scale`."""
    n = len(x) // scale * scale
    return x[:n].reshape(-1, scale).mean(axis=1)


def multiscale_entropy(x: np.ndarray, max_scale: int = 20,
                       m: int = 2, r: float = None) -> np.ndarray:
    """
    MSE -- Costa et al. (2002).
    Returns array of SampEn values at scales 1..max_scale.
    r is computed once from the original signal.
    """
    x = np.asarray(x, dtype=float)
    if r is None:
        r = 0.15 * np.std(x, ddof=0)
    mse = np.empty(max_scale)
    for s in range(1, max_scale + 1):
        cg = _coarse_grain(x, s)
        mse[s-1] = sample_entropy(cg, m=m, r=r)
    return mse


# Dispersion Entropy  (DE)

def dispersion_entropy(x: np.ndarray, m: int = 3, c: int = 6,
                       tau: int = 1, normalise: bool = True) -> float:
    """
    DE -- Rostaghi & Azami (2016).
    Maps signal through the normal CDF into c classes,
    then computes Shannon entropy of dispersion patterns of length m.
    """
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    N = len(x)

    # Map to [1, c] via normal CDF
    u = norm.cdf(x, loc=x.mean(), scale=x.std(ddof=0) + 1e-12)
    y = np.clip(np.ceil(u * c).astype(int), 1, c)  # class labels in {1,...,c}

    patterns = {}
    for i in range(N - (m - 1) * tau):
        key = tuple(y[i:i + m * tau:tau])
        patterns[key] = patterns.get(key, 0) + 1

    total = sum(patterns.values())
    probs = np.array(list(patterns.values()), dtype=float) / total
    H = -np.sum(probs * np.log(probs + 1e-100))
    if normalise:
        H /= np.log(c**m)
    return H


# Fuzzy Entropy  (FuzzyEn)

def fuzzy_entropy(x: np.ndarray, m: int = 2, r: float = None,
                  n_fuzz: float = 2.0) -> float:
    """
    FuzzyEn -- Chen et al. (2007).
    Common N-m starts at both orders, with each template locally centered.
    Membership is exp(-(d**n_fuzz)/r); r defaults to 0.2 * std(x).
    Log-mean similarities are evaluated without an underflow zero sentinel.
    """
    from scipy.spatial.distance import pdist
    from scipy.special import logsumexp

    signal = np.asarray(x, dtype=float)
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError('FuzzyEn requires a finite one-dimensional signal')
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError('m must be a positive integer')
    if not np.isfinite(n_fuzz) or n_fuzz <= 0:
        raise ValueError('n_fuzz must be positive and finite')
    if len(signal) - m < 2:
        return float('nan')
    if r is None:
        r = 0.2 * np.std(signal, ddof=0) + 1e-12
    if not np.isfinite(r) or r <= 0:
        raise ValueError('r must be positive and finite')
    windows = np.lib.stride_tricks.sliding_window_view(signal, m + 1)

    def log_mean_similarity(length):
        templates = windows[:, :length]
        centered = templates - templates.mean(axis=1, keepdims=True)
        distances = pdist(centered, 'chebyshev')
        return logsumexp(-(distances ** n_fuzz) / r) - np.log(len(distances))

    return float(log_mean_similarity(m) - log_mean_similarity(m + 1))


# Lempel-Ziv Complexity  (LZC)  -- normalised

def lempel_ziv_complexity(x: np.ndarray) -> float:
    """
    Normalised Lempel-Ziv complexity (Lempel & Ziv 1976 / Kaspar & Schuster 1987).
    Binarises the signal at its median, then computes LZ76 complexity.
    Normalised by N/log2(N) so the result is in [0,1].
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    bits = (x >= np.median(x)).astype(int)
    s = ''.join(map(str, bits))

    # LZ76 exhaustive parsing
    c = 1
    l, i, k, k_max = 1, 0, 1, 1
    while i + k <= N:
        if s[i:i+k] in s[l:i+k_max]:
            k += 1
        else:
            c += 1
            l = i + k_max
            i += k_max
            k, k_max = 1, 1
        if k > k_max:
            k_max = k
    if N == 0 or np.log2(N) == 0:
        return 0.0
    return c / (N / log2(N))


# Lower Star Filtration + Persistent Entropy (PersEn_LSF)

def lower_star_filtration_h0(x: np.ndarray) -> list:
    """
    H0 persistent homology via Lower Star Filtration on the 1-D path graph.

    The signal x is treated as a function on the vertices {0, 1, …, N-1}
    of a path graph. The simplicial complex (vertices + edges) is filtered in
    increasing order of function value:

    * A vertex v is added at filtration time f(v) = x[v].
    * An edge (v, v+1) is added at max(x[v], x[v+1]).

    Connected components are tracked with a union-find (disjoint-set) structure.
    The ``elder rule'' is applied at each merge: the younger component (higher
    birth value) dies at the current filtration time.

    Returns a list of finite (birth, death) pairs.
    Zero-length bars (birth == death) are filtered out — they arise at
    non-local-minimum vertices and carry no topological information.

    Reference: Edelsbrunner & Harer (2008), §VIII; de Silva et al. (2011).
    """
    x = np.asarray(x, dtype=float)
    N = len(x)

    # Union-Find with path compression
    parent     = np.arange(N, dtype=int)
    comp_birth = x.copy()          # birth time indexed by root vertex

    def find(v: int) -> int:
        while parent[v] != v:
            parent[v] = parent[parent[v]]   # path halving (compression)
            v = parent[v]
        return v

    # Process vertices in ascending function-value order
    order     = np.argsort(x, kind='stable')
    processed = np.zeros(N, dtype=bool)
    bars: list = []

    for v in order:
        processed[v] = True
        death = x[v]            # all edges added here have filtration value x[v]

        for nb in (v - 1, v + 1):
            if nb < 0 or nb >= N or not processed[nb]:
                continue

            rv  = find(v)
            rnb = find(nb)
            if rv == rnb:
                continue                    # already in the same component

            # Elder rule: younger component (higher birth) dies
            if comp_birth[rv] <= comp_birth[rnb]:
                # rnb's component is younger → it dies
                bar_birth    = comp_birth[rnb]
                parent[rnb]  = rv           # merge into elder root rv
            else:
                # rv's component is younger → it dies
                bar_birth    = comp_birth[rv]
                parent[rv]   = rnb          # merge into elder root rnb

            if death > bar_birth:           # filter zero-length bars
                bars.append((bar_birth, death))

    return bars


def persistent_entropy_lsf(x: np.ndarray) -> float:
    """
    Persistent Entropy of the H0 barcode produced by Lower Star Filtration.

    Unlike the Vietoris-Rips pipeline (which requires a Takens embedding and
    a Ripser computation), LSF operates directly on the raw signal, treating
    it as a height function on a path graph.  This makes LSF:
    (a) O(N log N) — dominated by sorting,
    (b) invariant to the choice of embedding dimension and delay,
    (c) sensitive to the local extrema structure of the signal.

    Returns Shannon entropy (nats) of the normalised bar lengths in [0, ∞).
    Returns 0.0 if there are no finite bars.
    """
    bars = lower_star_filtration_h0(x)
    if not bars:
        return 0.0
    lengths = np.array([d - b for b, d in bars], dtype=float)
    L = lengths.sum()
    if L == 0.0:
        return 0.0
    probs = lengths / L
    return float(-np.sum(probs * np.log(probs + 1e-100)))


# Robust Multiscale Entropy

def multiscale_entropy_robust(x: np.ndarray, max_scale: int = 20,
                               m: int = 2, r: float = None,
                               min_points: int = 30) -> np.ndarray:
    """
    Robust variant of MSE (Costa et al. 2002).

    Identical to ``multiscale_entropy`` but returns NaN for any scale s where
    the coarse-grained series has fewer than ``min_points`` points.  This
    prevents numerical divergence of SampEn on very short sequences (which
    can cause B=0 → log(0) issues) and allows summary statistics to be
    computed safely with np.nanmean / np.nanstd.

    Parameters
    ----------
    x          : 1-D signal
    max_scale  : maximum coarse-graining scale (default 20)
    m          : SampEn template length (default 2)
    r          : SampEn tolerance (default 0.15 * std(x))
    min_points : minimum coarse-grained series length; scales below
                 this threshold are set to NaN (default 30)

    Returns
    -------
    mse : ndarray; unsupported or B=0 scales are NaN; A=0 scales are +inf.
    """
    x = np.asarray(x, dtype=float)
    if r is None:
        r = 0.15 * np.std(x, ddof=0)
    mse = np.full(max_scale, np.nan)
    for s in range(1, max_scale + 1):
        cg = _coarse_grain(x, s)
        if len(cg) < min_points:
            continue                        # leave as NaN
        mse[s - 1] = sample_entropy(cg, m=m, r=r)
    return mse


# Spectral Entropy  (SE)

def spectral_entropy(x: np.ndarray, normalise: bool = True) -> float:
    """
    Shannon entropy of the normalised FFT power spectral density.
    SE ≈ 0 for a pure sinusoid; SE ≈ 1 for white noise.
    Directly distinguishes colored-noise sub-types via their spectral shape.
    Reference: Inouye et al. (1991) Electroenceph. Clin. Neurophysiol. 79(1):53-63.
    """
    x = np.asarray(x, dtype=float)
    psd = np.abs(np.fft.rfft(x)) ** 2
    psd_norm = psd / (psd.sum() + 1e-100)
    H = -np.sum(psd_norm * np.log(psd_norm + 1e-100))
    if normalise:
        H /= np.log(len(psd_norm))
    return float(H)


# Hjorth Parameters  (Mobility, Complexity)

def hjorth_mobility(x: np.ndarray) -> float:
    """
    Hjorth Mobility = sqrt(Var(x') / Var(x)).
    Measures mean frequency content; high for irregular/noisy signals.
    Reference: Hjorth (1970) Electroenceph. Clin. Neurophysiol. 29(3):306-310.
    """
    x  = np.asarray(x, dtype=float)
    dx = np.diff(x)
    return float(np.sqrt((np.var(dx, ddof=0) + 1e-12) /
                         (np.var(x,  ddof=0) + 1e-12)))


def hjorth_complexity(x: np.ndarray) -> float:
    """
    Hjorth Complexity = Mobility(x') / Mobility(x).
    Measures deviation from a pure sinusoid; > 1 for irregular signals.
    Reference: Hjorth (1970).
    """
    x   = np.asarray(x, dtype=float)
    dx  = np.diff(x)
    ddx = np.diff(dx)
    mob_x  = np.sqrt((np.var(dx,  ddof=0) + 1e-12) / (np.var(x,   ddof=0) + 1e-12))
    mob_dx = np.sqrt((np.var(ddx, ddof=0) + 1e-12) / (np.var(dx,  ddof=0) + 1e-12))
    return float(mob_dx / (mob_x + 1e-12))


# Weighted Permutation Entropy  (WPE)

def weighted_permutation_entropy(x: np.ndarray, m: int = 5, tau: int = 1,
                                  normalise: bool = True) -> float:
    """
    WPE -- Fadlallah et al. (2013).
    Permutation patterns weighted by the variance of each embedding window,
    giving more influence to high-amplitude, informative patterns and
    reducing sensitivity to low-amplitude noise.
    Reference: Fadlallah et al. (2013) Phys Rev E 87(2):022911.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    pattern_weights: dict = {}
    for i in range(N - (m - 1) * tau):
        sub = x[i:i + m * tau:tau]
        key = tuple(np.argsort(sub, kind='stable'))
        w = float(np.var(sub, ddof=0))
        pattern_weights[key] = pattern_weights.get(key, 0.0) + w

    total = sum(pattern_weights.values()) + 1e-100
    probs = np.array(list(pattern_weights.values()), dtype=float) / total
    H = -np.sum(probs * np.log(probs + 1e-100))
    if normalise:
        H /= np.log(factorial(m))
    return float(H)


# Statistical Complexity  (for Entropy-Complexity Plane, Rosso et al. 2007)

def _ordinal_dist(x: np.ndarray, m: int = 5, tau: int = 1) -> np.ndarray:
    """
    Full ordinal-pattern probability distribution over all m! patterns.
    Returns array of length m! (entries may be zero for unseen patterns).
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    counts: dict = {}
    for i in range(N - (m - 1) * tau):
        sub = x[i:i + m * tau:tau]
        key = tuple(np.argsort(sub, kind='stable'))
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values()) + 1e-100
    all_perms = list(permutations(range(m)))
    return np.array([counts.get(p, 0) / total for p in all_perms])


def statistical_complexity(x: np.ndarray,
                            m: int = 5, tau: int = 1) -> tuple:
    """
    Jensen-Shannon statistical complexity C[P] and normalised PE H[P].

    Implements the Causality Entropy-Complexity Plane (CECP) coordinates
    introduced by Rosso et al. (2007) PRL 99, 154102:

        C[P] = Q_JS[P, Pe] * H_S[P]

    where
      H_S[P] = -Σ p_i ln(p_i) / ln(N_p)   ∈ [0, 1]  (normalised PE)
      Q_JS    = JS(P, Pe) / JS_max           ∈ [0, 1]  (normalised JS divergence)
      Pe      = uniform over the N_p = m! ordinal patterns
      JS_max  = JS(delta, Pe)  (maximum JS, achieved by a delta distribution)

    Returns
    -------
    H_norm : float   normalised permutation entropy ∈ [0, 1]
    C      : float   statistical complexity        ∈ [0, 1]
    """
    N_p  = factorial(m)
    p    = _ordinal_dist(x, m=m, tau=tau)           # (N_p,)
    pe   = np.ones(N_p) / N_p                       # uniform reference

    H_P    = -np.sum(p  * np.log(p  + 1e-100))     # nats
    H_pe   = np.log(N_p)                            # H(uniform) = ln(N_p)
    H_norm = H_P / H_pe                             # [0, 1]

    # Jensen-Shannon divergence JS(P, Pe)
    mix    = (p + pe) / 2.0
    H_mix  = -np.sum(mix * np.log(mix + 1e-100))
    JS     = H_mix - 0.5 * H_P - 0.5 * H_pe

    # JS_max: delta distribution (H=0 → JS is maximised)
    p_delta       = np.zeros(N_p); p_delta[0] = 1.0
    mix_max       = (p_delta + pe) / 2.0
    H_mix_max     = -np.sum(mix_max * np.log(mix_max + 1e-100))
    JS_max        = H_mix_max - 0.0 - 0.5 * H_pe   # H(delta) = 0

    Q_JS = max(0.0, JS / JS_max) if JS_max > 1e-100 else 0.0
    C    = Q_JS * H_norm

    return float(H_norm), float(C)


# Higuchi Fractal Dimension  (HFD)

def higuchi_fd(x: np.ndarray, kmax: int = 10) -> float:
    """
    Higuchi (1988) fractal dimension via regression of log(L(k)) on log(k).
    FD ∈ [1, 2]:  ≈1 → smooth/deterministic,  ≈2 → white noise.
    Reliable separator of chaotic (~1.3-1.7) from stochastic (~1.8-2.0) signals.
    Reference: Higuchi (1988) Physica D 31(2):277-283.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    L = []
    for k in range(1, kmax + 1):
        Lk = []
        for m_start in range(1, k + 1):
            idx = np.arange(m_start - 1, N, k)
            if len(idx) < 2:
                continue
            # Higuchi (1988) normalisation: (N-1) / (k^2 * M_m)
            # where M_m = len(idx)-1 is the number of intervals
            norm = (N - 1) / ((len(idx) - 1) * k * k)
            Lk.append(np.sum(np.abs(np.diff(x[idx]))) * norm)
        if Lk:
            L.append(float(np.mean(Lk)))
    if len(L) < 2:
        return 1.0
    log_k = np.log(np.arange(1, len(L) + 1))
    log_L = np.log(np.array(L) + 1e-100)
    slope, _ = np.polyfit(log_k, log_L, 1)
    return float(-slope)


# SVD Entropy  (SVDE)

def svd_entropy(x: np.ndarray, m: int = 5, tau: int = 1,
                normalise: bool = True) -> float:
    """
    Entropy of the squared singular values of the delay-embedding matrix.
    Captures the effective rank (dimensionality) of the reconstructed attractor.
    Low SVDE → low-dimensional (deterministic); high SVDE → full-rank (random).
    Reference: Roberts et al. (1999); Rosso et al. (2001) Phys Lett A 282(3):126-132.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    M = N - (m - 1) * tau
    if M < m:
        return 0.0
    emb = np.array([x[i:i + m * tau:tau] for i in range(M)])
    _, sv, _ = np.linalg.svd(emb, full_matrices=False)
    sv2 = sv ** 2
    total = sv2.sum() + 1e-100
    probs = sv2 / total
    H = -np.sum(probs * np.log(probs + 1e-100))
    if normalise:
        H /= np.log(len(sv))
    return float(H)


# Bubble Entropy  (BE)

def _bubble_swaps(v: np.ndarray) -> int:
    """Number of swaps required by bubble-sort to order vector v ascendingly."""
    v = list(v)
    n = len(v)
    swaps = 0
    for i in range(n - 1):
        for j in range(n - 1 - i):
            if v[j] > v[j + 1]:
                v[j], v[j + 1] = v[j + 1], v[j]
                swaps += 1
    return swaps


def bubble_entropy(x: np.ndarray, m: int = 10, tau: int = 1) -> float:
    """
    Bubble Entropy (Manis et al. 2017, IEEE Trans. Inf. Theory).

    Counts bubble-sort swaps for each delay-embedding window of size m and m+1,
    and computes the Renyi-2 entropy of the resulting swap-count distributions:
        BE(m) = (H_R2(m+1) - H_R2(m)) / log((m+1)/(m-1))
    where H_R2(P) = -log Σ p_k^2.
    Parameter-light: depends only on m (no tolerance r).
    Reference: Manis G., Aktaruzzaman Md., Sassi R. (2017).
    """
    x = np.asarray(x, dtype=float)
    N = len(x)

    def _renyi2(m_):
        K = N - (m_ - 1) * tau
        if K <= 1:
            return 0.0
        counts: dict = {}
        for i in range(K):
            sub = x[i:i + m_ * tau:tau]
            s = _bubble_swaps(sub)
            counts[s] = counts.get(s, 0) + 1
        probs = np.array(list(counts.values()), dtype=float) / K
        return -np.log(np.sum(probs ** 2) + 1e-100)

    H_m   = _renyi2(m)
    H_m1  = _renyi2(m + 1)
    denom = np.log((m + 1) / (m - 1)) if m > 1 else 1.0
    return float((H_m1 - H_m) / (denom + 1e-100))


# Slope Entropy  (SlopEn)

def slope_entropy(x: np.ndarray, m: int = 4,
                  gamma: float = 1.0, delta: float = 1e-3,
                  normalise: bool = True) -> float:
    """
    Slope Entropy (Cuesta-Frau 2019, Entropy 21(12):1167).

    Quantises the first differences Δx_i = x_{i+1} - x_i into 5 symbols:
        +2 if  Δx >  γ
        +1 if  δ < Δx ≤ γ
         0 if  |Δx| ≤ δ
        -1 if -γ ≤ Δx < -δ
        -2 if  Δx < -γ
    then forms patterns of length m and computes their Shannon entropy.
    Combines slope direction and slope magnitude — complementary to PE/WPE.
    """
    x = np.asarray(x, dtype=float)
    d = np.diff(x)
    sym = np.zeros_like(d, dtype=int)
    sym[d >  gamma]                   =  2
    sym[(d <= gamma) & (d >  delta)]  =  1
    sym[(np.abs(d) <= delta)]         =  0
    sym[(d <  -delta) & (d >= -gamma)] = -1
    sym[d < -gamma]                   = -2

    N = len(sym)
    if N < m:
        return 0.0
    counts: dict = {}
    for i in range(N - m + 1):
        key = tuple(sym[i:i + m])
        counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    probs = np.array(list(counts.values()), dtype=float) / total
    H = -np.sum(probs * np.log(probs + 1e-100))
    if normalise:
        H /= np.log(5 ** m)
    return float(H)


# Distribution Entropy  (DistEn)

def distribution_entropy(x: np.ndarray, m: int = 3, tau: int = 1,
                         M_bins: int = 64, normalise: bool = True,
                         max_pairs: int = 20000) -> float:
    """
    Distribution Entropy (Li et al. 2015, IEEE Eng. Med. Biol.).

    Builds Takens delay-embedding vectors of length m, computes the Chebyshev
    distance for all pairs (i, j), bins distances into M_bins bins on [0, d_max],
    and returns the Shannon entropy of the empirical distance distribution.
    Robust on short series (no tolerance r required).
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    K = N - (m - 1) * tau
    if K < 3:
        return 0.0
    idx = np.arange(m)[None, :] * tau + np.arange(K)[:, None]
    emb = x[idx]                                       # (K, m)

    # Chebyshev pairwise distances; subsample for speed if K is large
    if K * (K - 1) // 2 > max_pairs:
        rng = np.random.default_rng(0)
        ii = rng.integers(0, K, size=max_pairs)
        jj = rng.integers(0, K, size=max_pairs)
        mask = ii != jj
        ii, jj = ii[mask], jj[mask]
        d = np.max(np.abs(emb[ii] - emb[jj]), axis=1)
    else:
        diff = np.abs(emb[:, None, :] - emb[None, :, :])
        d = np.max(diff, axis=2)
        iu = np.triu_indices(K, k=1)
        d = d[iu]

    if d.size == 0 or d.max() == 0:
        return 0.0
    edges = np.linspace(0.0, d.max() + 1e-12, M_bins + 1)
    hist, _ = np.histogram(d, bins=edges)
    p = hist / hist.sum()
    H = -np.sum(p[p > 0] * np.log(p[p > 0]))
    if normalise:
        H /= np.log(M_bins)
    return float(H)


# Wavelet Entropy  (WE)

def wavelet_entropy(x: np.ndarray, wavelet: str = 'db4',
                    level: int = None, normalise: bool = True,
                    mode: str = 'symmetric') -> float:
    """
    Wavelet (Relative) Entropy — Rosso et al. (2001) J. Neurosci. Methods.

    Performs a discrete wavelet decomposition (default Daubechies-4),
    computes the relative energy of each detail/approximation band, then
    returns Shannon entropy of those relative energies.
    Time-frequency complement to spectral entropy (which is FFT-global).
    """
    import pywt
    x = np.asarray(x, dtype=float)
    if level is None:
        level = min(6, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    if level < 1:
        return float('nan')
    coeffs = pywt.wavedec(x, wavelet, mode=mode, level=level)
    energies = np.array([np.sum(c ** 2) for c in coeffs], dtype=float)
    total = energies.sum() + 1e-100
    p = energies / total
    H = -np.sum(p[p > 0] * np.log(p[p > 0]))
    if normalise:
        H /= np.log(len(p))
    return float(H)


# Horizontal Visibility Graph Entropy  (HVGEn)

def hvg_entropy(x: np.ndarray, normalise: bool = True) -> float:
    """
    Horizontal Visibility Graph Entropy (Lacasa et al. 2008, PNAS 105:4972).

    Two samples (i, x_i) and (j, x_j) (i<j) are connected if
        x_i, x_j > x_k   for all  i < k < j.
    The degree distribution P(k) discriminates dynamical regimes:
      - Periodic: discrete spectrum (low entropy)
      - Chaotic: P(k) ~ exp(-λ_HVG k), with λ_HVG = ln(3/2) at edge of chaos
      - White noise / fBm: characteristic exponential tails
    Entropy is computed on the empirical degree distribution.
    O(N) using the divide-and-conquer construction.
    """
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 3:
        return 0.0
    deg = np.zeros(N, dtype=int)

    # O(N) construction via stack: a sample sees previous samples
    # until a strictly larger one blocks the line of sight.
    stack: list = []
    for i in range(N):
        while stack and x[stack[-1]] < x[i]:
            j = stack.pop()
            deg[j] += 1
            deg[i] += 1
            # the strictly-blocked one keeps blocking; if equal, also breaks
        if stack and x[stack[-1]] >= x[i]:
            j = stack[-1]
            deg[j] += 1
            deg[i] += 1
            if x[j] == x[i]:
                stack.pop()
        stack.append(i)

    counts = np.bincount(deg)
    p = counts[counts > 0] / counts.sum()
    H = -np.sum(p * np.log(p))
    if normalise and len(p) > 1:
        H /= np.log(len(p))
    return float(H)


# Fluctuation-based Dispersion Entropy  (FDispEn)

def fluctuation_dispersion_entropy(x: np.ndarray, m: int = 3, c: int = 6,
                                    tau: int = 1,
                                    normalise: bool = True) -> float:
    """
    Fluctuation-based Dispersion Entropy (Azami & Escudero 2018,
    Med. Biol. Eng. Comput.).

    Maps the signal through the normal CDF into c classes (as in DE), forms
    embedding patterns of length m, and uses *first differences* of the class
    sequence to obtain dispersion patterns. This makes the measure sensitive
    to fluctuations and transitions rather than absolute class levels.
    The number of distinct fluctuation patterns is (2c-1)^(m-1).
    """
    from scipy.stats import norm
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < (m - 1) * tau + 2:
        return 0.0

    u = norm.cdf(x, loc=x.mean(), scale=x.std(ddof=0) + 1e-12)
    y = np.clip(np.ceil(u * c).astype(int), 1, c)

    counts: dict = {}
    for i in range(N - (m - 1) * tau):
        emb = y[i:i + m * tau:tau]
        diffs = tuple(np.diff(emb))                  # m-1 differences
        counts[diffs] = counts.get(diffs, 0) + 1

    total = sum(counts.values())
    probs = np.array(list(counts.values()), dtype=float) / total
    H = -np.sum(probs * np.log(probs + 1e-100))
    if normalise:
        H /= np.log((2 * c - 1) ** (m - 1))
    return float(H)


# Aggregate feature extractor

def compute_all_features(x: np.ndarray,
                          mse_scales: int = 10,
                          verbose: bool = False,
                          max_len_quadratic: int = 300,
                          ordinal_order: int = 5,
                          dispersion_order: int = 3,
                          wavelet_level: int = None,
                          wavelet_mode: str = 'symmetric') -> dict:
    """
    Compute all entropy features for a single time series x.

    Returns a flat dict of scalar features suitable for use as an ML feature vector.
    MSE is summarised as: mean, std, and slope across scales.
    Persistent entropy returns H0 and H1 separately.
    """
    import warnings
    feats = {}

    # For O(N^2) metrics, subsample to max_len_quadratic for speed
    x_fast = x if len(x) <= max_len_quadratic else x[::max(1, len(x)//max_len_quadratic)][:max_len_quadratic]

    if verbose:
        print("  ApEn ...", end="", flush=True)
    feats['ApEn'] = approximate_entropy(x_fast)

    if verbose:
        print(" SampEn ...", end="", flush=True)
    feats['SampEn'] = sample_entropy(x_fast)

    if verbose:
        print(" PE ...", end="", flush=True)
    feats['PE'] = permutation_entropy(x, m=ordinal_order)

    if verbose:
        print(" DE ...", end="", flush=True)
    feats['DE'] = dispersion_entropy(x, m=dispersion_order)

    if verbose:
        print(" FuzzyEn ...", end="", flush=True)
    feats['FuzzyEn'] = fuzzy_entropy(x_fast)

    if verbose:
        print(" MSE ...", end="", flush=True)
    mse_vals = multiscale_entropy_robust(x, max_scale=mse_scales)
    valid_idx = np.where(np.isfinite(mse_vals))[0]
    finite_mse = mse_vals[valid_idx]
    feats['MSE_mean'] = float(np.mean(finite_mse)) if len(valid_idx) else float('nan')
    feats['MSE_std'] = float(np.std(finite_mse)) if len(valid_idx) else float('nan')
    if len(valid_idx) >= 2:
        slope = np.polyfit(valid_idx, mse_vals[valid_idx], 1)[0]
    else:
        slope = float('nan')
    feats['MSE_slope'] = float(slope)

    if verbose:
        print(" PersEn ...", end="", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pens = persistent_entropy(x)
    feats['PersEn_H0'] = pens.get('H0', 0.0)
    feats['PersEn_H1'] = pens.get('H1', 0.0)

    if verbose:
        print(" PersEn_LSF ...", end="", flush=True)
    feats['PersEn_LSF'] = persistent_entropy_lsf(x)

    if verbose:
        print(" SE ...", end="", flush=True)
    feats['SE'] = spectral_entropy(x)

    if verbose:
        print(" Hjorth ...", end="", flush=True)
    feats['HjorthMob']  = hjorth_mobility(x)
    feats['HjorthComp'] = hjorth_complexity(x)

    if verbose:
        print(" WPE ...", end="", flush=True)
    feats['WPE'] = weighted_permutation_entropy(x, m=ordinal_order)

    if verbose:
        print(" HFD ...", end="", flush=True)
    feats['HFD'] = higuchi_fd(x)

    if verbose:
        print(" SVDE ...", end="", flush=True)
    feats['SVDE'] = svd_entropy(x)

    if verbose:
        print(" BE ...", end="", flush=True)
    feats['BE'] = bubble_entropy(x_fast)

    if verbose:
        print(" SlopEn ...", end="", flush=True)
    feats['SlopEn'] = slope_entropy(x)

    if verbose:
        print(" DistEn ...", end="", flush=True)
    feats['DistEn'] = distribution_entropy(x_fast)

    if verbose:
        print(" WE ...", end="", flush=True)
    feats['WE'] = wavelet_entropy(x, level=wavelet_level, mode=wavelet_mode)

    if verbose:
        print(" HVGEn ...", end="", flush=True)
    feats['HVGEn'] = hvg_entropy(x)

    if verbose:
        print(" FDispEn ...", end="", flush=True)
    feats['FDispEn'] = fluctuation_dispersion_entropy(x, m=dispersion_order)

    if verbose:
        print(" done.")
    return feats


def compute_feature_matrix(dataset: np.ndarray,
                            label: int,
                            verbose: bool = False) -> tuple:
    """
    Compute feature matrix for a dataset of shape (n_samples, length).
    Returns (X, y) where X has shape (n_samples, n_features).
    """
    rows = []
    for i, x in enumerate(dataset):
        if verbose:
            print(f"  sample {i+1}/{len(dataset)}")
        feats = compute_all_features(x, verbose=False)
        rows.append(list(feats.values()))
    X = np.array(rows)
    y = np.full(len(dataset), label, dtype=int)
    feature_names = list(compute_all_features(dataset[0]).keys())
    return X, y, feature_names


if __name__ == "__main__":
    # Quick smoke-test on a known signal
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 500)

    x_det = np.sin(2 * np.pi * 10 * t)
    x_cha = np.empty(500)
    x_cha[0] = 0.5
    for n in range(1, 500):
        x_cha[n] = 3.99 * x_cha[n-1] * (1 - x_cha[n-1])
    x_rnd = rng.standard_normal(500)

    print("Feature comparison (500 samples)")
    print(f"{'Feature':>15s}  {'Deterministic':>14s}  {'Chaotic':>14s}  {'Random':>14s}")
    print("-" * 64)

    f_det = compute_all_features(x_det, verbose=True)
    f_cha = compute_all_features(x_cha, verbose=True)
    f_rnd = compute_all_features(x_rnd, verbose=True)

    for key in f_det:
        print(f"{key:>15s}  {f_det[key]:14.4f}  {f_cha[key]:14.4f}  {f_rnd[key]:14.4f}")
