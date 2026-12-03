"""
generate_dataset.py
-------------------
Generates three classes of synthetic time series for entropy-based characterization:
  - Deterministic: multi-harmonic sinusoids with linear trends
  - Chaotic:       Logistic Map, Lorenz System, Hénon Map (positive Lyapunov exponents verified)
  - Stochastic:    eight sub-types — White, Pink, Red/Brown, Blue, Violet, Black colored noise
                   (spectral exponents beta in {-2,-1,0,1,2,3}) plus anti-persistent and
                   persistent fractional Brownian Motion (Hurst H in [0.2,0.85])

Parameters: N=1000 samples per series, 100 series per class.
"""

import numpy as np
from scipy.integrate import solve_ivp
import os

RNG = np.random.default_rng(42)
N = 1000          # length of each time series
N_SAMPLES = 100   # number of series per class


# DETERMINISTIC – multi-harmonic sinusoids + linear trend

def generate_deterministic(n_samples: int = N_SAMPLES, length: int = N) -> np.ndarray:
    """
    x(t) = A1*sin(2π f1 t) + A2*sin(2π f2 t) + A3*sin(2π f3 t) + slope*t + noise_floor
    Frequencies, amplitudes, slopes and phases are randomised slightly per sample
    to create intra-class variability while keeping the series deterministic in nature.
    """
    t = np.linspace(0, 1, length)
    series = np.empty((n_samples, length))
    for i in range(n_samples):
        f1  = RNG.uniform(2, 6)
        f2  = RNG.uniform(10, 20)
        f3  = RNG.uniform(25, 40)
        A1, A2, A3 = RNG.uniform(0.5, 1.5, 3)
        phi1, phi2, phi3 = RNG.uniform(0, 2*np.pi, 3)
        slope = RNG.uniform(-0.5, 0.5)
        series[i] = (A1 * np.sin(2*np.pi*f1*t + phi1)
                   + A2 * np.sin(2*np.pi*f2*t + phi2)
                   + A3 * np.sin(2*np.pi*f3*t + phi3)
                   + slope * t)
    return series


# CHAOTIC – Logistic Map, Lorenz System, Hénon Map

def logistic_map(r: float = 3.99, x0: float = 0.5, length: int = N) -> np.ndarray:
    """
    x_{n+1} = r * x_n * (1 - x_n)
    Lyapunov exponent: λ = <log|r(1-2x)|> > 0 for r ≈ 4.
    """
    x = np.empty(length)
    x[0] = x0
    for n in range(1, length):
        x[n] = r * x[n-1] * (1 - x[n-1])
    return x


def lorenz_series(sigma=10.0, rho=28.0, beta=8/3,
                  length: int = N, dt: float = 0.02) -> np.ndarray:
    """
    Classic Lorenz attractor – returns the x-component.
    Positive maximal Lyapunov exponent ≈ 0.9 nats/s.
    """
    def lorenz(t, state):
        x, y, z = state
        return [sigma*(y - x), x*(rho - z) - y, x*y - beta*z]

    t_span = (0, (length + 500) * dt)
    t_eval = np.arange(0, (length + 500) * dt, dt)
    ic = RNG.uniform(-1, 1, 3)
    sol = solve_ivp(lorenz, t_span, ic, t_eval=t_eval, method='RK45', rtol=1e-9)
    x_comp = sol.y[0][-length:]          # discard transient (first 500 steps)
    return x_comp


def henon_map(a: float = 1.4, b: float = 0.3,
              length: int = N) -> np.ndarray:
    """
    x_{n+1} = 1 - a*x_n^2 + y_n
    y_{n+1} = b * x_n
    Maximal Lyapunov exponent approx 0.42 for (a=1.4, b=0.3).
    Returns x-component. Restarts with fixed IC if divergence detected.
    """
    transient = 200
    total = length + transient
    # Try multiple initial conditions; the attractor basin is bounded
    for attempt in range(20):
        x = np.empty(total)
        y = np.empty(total)
        if attempt == 0:
            x[0], y[0] = 0.1, 0.1      # known-good IC for standard Henon
        else:
            x[0], y[0] = RNG.uniform(-0.4, 0.4, 2)
        diverged = False
        for n in range(1, total):
            xn = 1 - a * x[n-1]**2 + y[n-1]
            yn = b * x[n-1]
            if not np.isfinite(xn) or abs(xn) > 1e6:
                diverged = True
                break
            x[n], y[n] = xn, yn
        if not diverged:
            return x[transient:]
    # Fallback: use fixed canonical parameters and IC
    a, b = 1.4, 0.3
    x[0], y[0] = 0.0, 0.0
    for n in range(1, total):
        x[n] = 1 - a * x[n-1]**2 + y[n-1]
        y[n] = b * x[n-1]
    return x[transient:]


def lyapunov_logistic(r: float = 3.99, n_iter: int = 10_000) -> float:
    """Estimate Lyapunov exponent for the logistic map analytically."""
    x = 0.5
    lyap = 0.0
    for _ in range(n_iter):
        lyap += np.log(abs(r * (1 - 2*x)))
        x = r * x * (1 - x)
    return lyap / n_iter


def generate_chaotic(n_samples: int = N_SAMPLES, length: int = N) -> np.ndarray:
    """
    Mix of three chaotic generators (roughly 1/3 each).
    r for logistic map is sampled in [3.95, 3.999] to ensure chaos.
    """
    series = np.empty((n_samples, length))
    generators = ['logistic', 'lorenz', 'henon']
    for i in range(n_samples):
        gen = generators[i % 3]
        if gen == 'logistic':
            r = RNG.uniform(3.95, 3.999)
            x0 = RNG.uniform(0.1, 0.9)
            s = logistic_map(r=r, x0=x0, length=length)
        elif gen == 'lorenz':
            s = lorenz_series(length=length)
        else:
            a = RNG.uniform(1.35, 1.4)
            s = henon_map(a=a, length=length)
        # z-score normalise for comparability
        series[i] = (s - s.mean()) / (s.std() + 1e-12)
    return series


# RANDOM – Gaussian noise and Fractional Brownian Motion

def fractional_brownian_motion(H: float, length: int = N) -> np.ndarray:
    """
    Davies-Harte method for exact simulation of fBm with Hurst exponent H.
    H < 0.5 → anti-persistent, H = 0.5 → standard BM, H > 0.5 → persistent.

    Reference: Davies & Harte (1987); Wood & Chan (1994).
    """
    n = length
    # Autocovariance of fGn
    k = np.arange(n)
    cov = 0.5 * (np.abs(k+1)**(2*H) - 2*np.abs(k)**(2*H) + np.abs(k-1)**(2*H))
    cov[0] = 1.0  # variance

    # Embed in circulant matrix of size 2(n-1)
    m = 2 * (n - 1)
    row = np.zeros(m)
    row[:n] = cov
    row[n:] = cov[n-2:0:-1]
    lam = np.real(np.fft.fft(row))
    lam = np.maximum(lam, 0)          # numerical non-negativity

    z = (RNG.standard_normal(m) + 1j * RNG.standard_normal(m))
    w = np.fft.ifft(np.sqrt(lam) * z)
    fgn = np.real(w[:n])

    # Cumulative sum → fBm
    fbm = np.cumsum(fgn)
    return (fbm - fbm.mean()) / (fbm.std() + 1e-12)


def colored_noise(beta: float, length: int = N, seed=None) -> np.ndarray:
    """
    Generate colored noise with power spectral density S(f) ∝ f^{-beta}
    via spectral synthesis (FFT shaping of independent random phases).

    beta =  0  → White  noise  – flat PSD, no temporal correlation
    beta =  1  → Pink   noise  – 1/f, equal power per octave
    beta =  2  → Red    noise  – 1/f² (Brownian), long-range persistence
    beta = -1  → Blue   noise  – PSD ∝ f, anti-correlated
    beta = -2  → Violet noise  – PSD ∝ f², stronger anti-correlation
    beta =  3  → Black  noise  – 1/f³, very long-range persistence

    The Hurst exponent relates to beta as H ≈ (beta+1)/2 for 0 < beta < 3
    (fractional Brownian motion limit).

    Reference: Mandelbrot & Van Ness (1968); Kasdin (1995) Proc IEEE 83(5):802-827.
    """
    rng_local = np.random.default_rng(seed)
    f = np.fft.rfftfreq(length)
    f[0] = 1.0                            # avoid DC division by zero
    amplitude = f ** (-beta / 2.0)
    amplitude[0] = 0.0                    # zero mean (no DC offset)
    phases = rng_local.uniform(0.0, 2 * np.pi, len(f))
    spectrum = amplitude * (np.cos(phases) + 1j * np.sin(phases))
    noise = np.fft.irfft(spectrum, n=length)
    return (noise - noise.mean()) / (noise.std() + 1e-12)


def generate_random(n_samples: int = N_SAMPLES, length: int = N) -> np.ndarray:
    """
    Mix of eight stochastic process sub-types (uniformly distributed):
      0 – White  (beta= 0)   flat PSD
      1 – Pink   (beta= 1)   1/f noise, equal energy per octave
      2 – Red    (beta= 2)   1/f² (Brownian), long-range persistence
      3 – Blue   (beta=-1)   PSD ∝ f, anti-correlated high-frequency
      4 – Violet (beta=-2)   PSD ∝ f², stronger anti-correlation
      5 – Black  (beta= 3)   1/f³, very long-range persistence
      6 – fBm anti-persistent (H ∈ [0.2, 0.45])
      7 – fBm persistent      (H ∈ [0.55, 0.85])
    """
    BETA = [0, 1, 2, -1, -2, 3]          # beta values for sub-types 0-5
    series = np.empty((n_samples, length))
    for i in range(n_samples):
        r = i % 8
        if r < 6:
            s = colored_noise(BETA[r], length, seed=42 + i)
        elif r == 6:
            H = RNG.uniform(0.2, 0.45)
            s = fractional_brownian_motion(H, length)
        else:
            H = RNG.uniform(0.55, 0.85)
            s = fractional_brownian_motion(H, length)
        series[i] = (s - s.mean()) / (s.std() + 1e-12)
    return series


# LYAPUNOV & HURST UTILITIES

def estimate_lyapunov_rosenstein(x: np.ndarray, m: int = 5,
                                  tau: int = 1, mean_period: int = 5) -> float:
    """
    Rosenstein et al. (1993) algorithm for the maximal Lyapunov exponent.
    Returns λ_max estimated via linear regression on the divergence curve.
    """
    n = len(x)
    # Phase-space reconstruction
    M = n - (m - 1) * tau
    X = np.array([x[i:i + m*tau:tau] for i in range(M)])

    # Nearest neighbour (excluding mean-period neighbourhood)
    nn = np.full(M, -1, dtype=int)
    for i in range(M):
        dists = np.linalg.norm(X - X[i], axis=1)
        dists[max(0, i-mean_period):min(M, i+mean_period+1)] = np.inf
        nn[i] = np.argmin(dists)

    # Average log divergence
    max_iter = min(50, M - 1)
    d = np.zeros(max_iter)
    count = np.zeros(max_iter, dtype=int)
    for i in range(M):
        j = nn[i]
        if j < 0:
            continue
        for k in range(max_iter):
            if i + k >= M or j + k >= M:
                break
            dist_k = np.linalg.norm(X[i+k] - X[j+k])
            if dist_k > 0:
                d[k] += np.log(dist_k)
                count[k] += 1

    valid = count > 0
    d[valid] /= count[valid]
    slope, _ = np.polyfit(np.where(valid)[0], d[valid], 1)
    return slope


def estimate_hurst_rs(x: np.ndarray) -> float:
    """
    Classic R/S analysis (Hurst 1951) – returns the Hurst exponent.
    """
    n = len(x)
    lags = np.unique(np.logspace(1, np.log10(n // 2), 20, dtype=int))
    rs_vals = []
    for lag in lags:
        sub = x[:lag]
        mean_sub = sub.mean()
        z = np.cumsum(sub - mean_sub)
        R = z.max() - z.min()
        S = sub.std(ddof=1) + 1e-12
        rs_vals.append(R / S)

    log_lags = np.log10(lags)
    log_rs   = np.log10(rs_vals)
    H, _ = np.polyfit(log_lags, log_rs, 1)
    return H


# Hard benchmark: boundary regimes that keep the classifiers below the ceiling.
# Regular class: quasi-periodic sums of sinusoids with incommensurate frequencies.
# Chaotic class: the same generators plus observational noise at 0-20 dB SNR.
# Stochastic class: unchanged.

PHI = 0.5 * (1.0 + np.sqrt(5.0))     # golden ratio
# Five rationally-independent frequency multipliers (1, φ, √2, √3, √5)
QP_MULTIPLIERS = np.array([1.0, PHI, np.sqrt(2.0), np.sqrt(3.0), np.sqrt(5.0)])


def generate_deterministic_hard(n_samples: int = N_SAMPLES,
                                 length: int = N) -> np.ndarray:
    """
    Quasi-periodic signals: 5 sinusoids whose frequencies are pairwise
    incommensurate (multipliers ``1, φ, √2, √3, √5``). No additive noise.
    The trajectory is strictly deterministic (zero Lyapunov exponent,
    smooth motion on a 5-torus) but has no exact period and densely fills
    the available phase space; ordinal-pattern and TDA descriptors then
    look much closer to the chaotic class than the easy multi-sine
    benchmark does.
    """
    t = np.linspace(0, 1, length)
    series = np.empty((n_samples, length))
    n_comp = len(QP_MULTIPLIERS)
    for i in range(n_samples):
        f1 = RNG.uniform(2, 6)
        amps   = RNG.uniform(0.5, 1.5, n_comp)
        phases = RNG.uniform(0, 2 * np.pi, n_comp)
        s = np.zeros_like(t)
        for k in range(n_comp):
            s += amps[k] * np.sin(2 * np.pi * QP_MULTIPLIERS[k] * f1 * t
                                  + phases[k])
        series[i] = s
    return series


def _add_observational_noise(x: np.ndarray, snr_db: float) -> np.ndarray:
    """Add zero-mean Gaussian noise to ``x`` at the requested SNR (dB)."""
    sigma_x = x.std() + 1e-12
    sigma_n = sigma_x * 10.0 ** (-snr_db / 20.0)
    return x + RNG.normal(0.0, sigma_n, size=x.shape)


def generate_chaotic_hard(n_samples: int = N_SAMPLES,
                           length: int = N,
                           snr_db_range: tuple = (-5.0, 10.0)) -> np.ndarray:
    """
    Same three chaotic generators as ``generate_chaotic``, but every sample
    is corrupted with Gaussian observational noise at an SNR drawn uniformly
    from ``snr_db_range`` (default [-5, 10] dB). At SNR = 0 dB the noise
    power equals the chaotic signal power; at -5 dB the noise dominates the
    measurement, putting the trajectory well inside the chaotic/stochastic
    boundary.
    """
    series = np.empty((n_samples, length))
    generators = ['logistic', 'lorenz', 'henon']
    for i in range(n_samples):
        gen = generators[i % 3]
        if gen == 'logistic':
            r = RNG.uniform(3.95, 3.999)
            x0 = RNG.uniform(0.1, 0.9)
            s = logistic_map(r=r, x0=x0, length=length)
        elif gen == 'lorenz':
            s = lorenz_series(length=length)
        else:
            a = RNG.uniform(1.35, 1.4)
            s = henon_map(a=a, length=length)
        s = (s - s.mean()) / (s.std() + 1e-12)
        snr = RNG.uniform(*snr_db_range)
        s = _add_observational_noise(s, snr)
        series[i] = (s - s.mean()) / (s.std() + 1e-12)
    return series


def generate_random_hard(n_samples: int = N_SAMPLES,
                          length: int = N) -> np.ndarray:
    """Stochastic class is unchanged in the hard benchmark; this alias is
    provided for symmetry with the other hard generators."""
    return generate_random(n_samples=n_samples, length=length)


def generate_all_hard(output_dir: str = "data/synthetic_hard") -> dict:
    """Generate and persist all three hard classes."""
    os.makedirs(output_dir, exist_ok=True)

    print("Generating hard deterministic (quasi-periodic) series...")
    det = generate_deterministic_hard()
    np.save(os.path.join(output_dir, "deterministic_hard.npy"), det)

    print("Generating hard chaotic (noisy) series...")
    cha = generate_chaotic_hard()
    np.save(os.path.join(output_dir, "chaotic_hard.npy"), cha)

    print("Generating hard stochastic series (= easy stochastic)...")
    rnd = generate_random_hard()
    np.save(os.path.join(output_dir, "random_hard.npy"), rnd)

    print("\n=== Hard benchmark summary ===")
    for name, arr in [("Det-quasiper.", det), ("Cha+noise", cha),
                      ("Stochastic", rnd)]:
        print(f"  {name:>15s}: shape={arr.shape}, "
              f"mean={arr.mean():.3f}, std={arr.std():.3f}")
    return {"deterministic": det, "chaotic": cha, "random": rnd}


# MAIN – generate & save

def generate_all(output_dir: str = ".") -> dict:
    """
    Generate all three classes and save as .npy files.
    Returns dict with keys 'deterministic', 'chaotic', 'random'.
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Generating deterministic series...")
    det = generate_deterministic()
    np.save(os.path.join(output_dir, "deterministic.npy"), det)

    print("Generating chaotic series...")
    cha = generate_chaotic()
    np.save(os.path.join(output_dir, "chaotic.npy"), cha)

    print("Generating random series...")
    rnd = generate_random()
    np.save(os.path.join(output_dir, "random.npy"), rnd)

    print("\n=== Dataset summary ===")
    for name, arr in [("Deterministic", det), ("Chaotic", cha), ("Random", rnd)]:
        print(f"  {name:>15s}: shape={arr.shape}, "
              f"mean={arr.mean():.3f}, std={arr.std():.3f}")

    # Lyapunov spot-check on one chaotic sample
    ly = estimate_lyapunov_rosenstein(cha[0])
    print(f"\n  Lyapunov exponent (chaotic[0], Rosenstein): {ly:.4f}  (should be > 0)")

    # Hurst spot-check
    H_rand  = estimate_hurst_rs(rnd[0])
    H_det   = estimate_hurst_rs(det[0])
    print(f"  Hurst exponent   (random[0],  R/S):        {H_rand:.3f}")
    print(f"  Hurst exponent   (determin.[0], R/S):      {H_det:.3f}")

    return {"deterministic": det, "chaotic": cha, "random": rnd}


if __name__ == "__main__":
    data = generate_all(output_dir="data")
