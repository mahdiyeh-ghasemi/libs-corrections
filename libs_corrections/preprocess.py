"""Steps 1-3: dark current, spectral response, wavelength calibration, averaging and outlier-shot removal."""
import numpy as np
from scipy.interpolate import interp1d
from scipy import stats


def subtract_dark_divide_response(wl, raw, dark=None, response=None, response_wl=None):
    """I_corr = (I_raw - I_dark) / R.  The response may be given on another axis; it is interpolated."""
    y = np.asarray(raw, float).copy()
    if dark is not None:
        y = y - np.asarray(dark, float)
    if response is not None:
        response = np.asarray(response, float)
        if response_wl is not None:
            response = interp1d(response_wl, response, bounds_error=False,
                                fill_value="extrapolate")(wl)
        y = y / response
    return y


def calibrate_wavelength(wl, measured_lines, true_lines, order=1):
    """λ_true = a0 + a1 λ + a2 λ² ... from several reference lines. Returns (new_wl, coefficients)."""
    coef = np.polyfit(measured_lines, true_lines, order)
    return np.polyval(coef, wl), coef


def grubbs_outliers(x, alpha=0.05):
    """Iterative Grubbs test; returns a mask that is True for the kept points."""
    x = np.asarray(x, float)
    keep = np.ones(len(x), bool)
    while keep.sum() > 3:
        xs = x[keep]
        n = len(xs)
        s = xs.std(ddof=1)
        if s == 0:
            break
        idx_local = np.argmax(np.abs(xs - xs.mean()))
        G = np.abs(xs[idx_local] - xs.mean()) / s
        t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        Gcrit = (n - 1) / np.sqrt(n) * np.sqrt(t**2 / (n - 2 + t**2))
        if G > Gcrit:
            keep[np.flatnonzero(keep)[idx_local]] = False
        else:
            break
    return keep


def average_shots(shots, method="mad", k=3.5, alpha=0.05):
    """
    shots: array (n_spectral_points x n_shots).
    Checks the total intensity of each shot, drops outlier shots and returns mean/SD/RSD.
    """
    shots = np.asarray(shots, float)
    if shots.ndim == 1:
        return dict(mean=shots, std=np.zeros_like(shots), rsd=np.zeros_like(shots),
                    kept=np.array([True]), n_used=1)
    total = shots.sum(axis=0)
    if method == "grubbs":
        keep = grubbs_outliers(total, alpha)
    elif method == "mad":
        med = np.median(total)
        mad = 1.4826 * np.median(np.abs(total - med))
        keep = np.abs(total - med) <= k * mad if mad > 0 else np.ones(len(total), bool)
    elif method == "sigma":
        keep = np.abs(total - total.mean()) <= k * total.std(ddof=1)
    else:
        keep = np.ones(shots.shape[1], bool)
    used = shots[:, keep]
    mean = used.mean(axis=1)
    std = used.std(axis=1, ddof=1) if used.shape[1] > 1 else np.zeros_like(mean)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = np.where(mean != 0, std / mean * 100, np.nan)
    return dict(mean=mean, std=std, rsd=rsd, kept=keep, n_used=int(keep.sum()))
