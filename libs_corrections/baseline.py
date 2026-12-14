"""Steps 4-5: smoothing (Savitzky-Golay) and continuum/baseline removal (ALS)."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.sparse import diags, csc_matrix
from scipy.sparse.linalg import spsolve


def smooth(y, window=7, order=3):
    window = int(window) | 1          # must be odd
    window = min(window, len(y) - (1 - len(y) % 2))
    return savgol_filter(y, window, min(order, window - 1))


def baseline_als(y, lam=1e5, p=0.01, n_iter=15):
    """Asymmetric Least Squares (Eilers & Boelens). A larger lam gives a smoother baseline."""
    y = np.asarray(y, float)
    L = len(y)
    D = diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2))
    DDT = float(lam) * D.dot(D.T)
    w = np.ones(L)
    z = y
    for _ in range(n_iter):
        W = diags(w, 0, format="csc")
        z = spsolve(csc_matrix(W + DDT), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def remove_baseline(y, lam=1e5, p=0.01, n_iter=15):
    b = baseline_als(y, lam, p, n_iter)
    return y - b, b


def noise_sigma(y, region=None):
    """Noise sigma: from a peak-free region (indices) if given, otherwise from the MAD of the whole spectrum."""
    y = np.asarray(y, float)
    if region is not None:
        return np.std(y[region], ddof=1)
    return 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)


def snr(peak_height, sigma):
    return peak_height / sigma if sigma > 0 else np.inf
