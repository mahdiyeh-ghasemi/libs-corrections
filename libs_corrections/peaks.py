"""Step 6: peak finding, multi-peak Voigt fitting, instrument-width removal, deconvolution."""
import numpy as np
from scipy.signal import find_peaks, fftconvolve
from scipy.special import voigt_profile
from scipy.optimize import curve_fit

FWHM_G_FACTOR = 2.0 * np.sqrt(2.0 * np.log(2.0))


def voigt_fwhm(fL, fG):
    """Olivero-Longbothum approximation."""
    return 0.5346 * fL + np.sqrt(0.2166 * fL**2 + fG**2)


def detect_peaks(wl, y, min_snr=5.0, sigma=None, min_distance_pts=3, prominence=None):
    if sigma is None:
        sigma = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)
    prom = prominence if prominence is not None else min_snr * sigma
    idx, _ = find_peaks(y, prominence=prom, distance=min_distance_pts)
    return idx


def _multi_voigt(x, *p):
    """p = [c0, c1, (A, x0, sigma, gamma)*n]   A = area."""
    y = p[0] + p[1] * (x - x.mean())
    for i in range(2, len(p), 4):
        A, x0, s, g = p[i:i + 4]
        y = y + A * voigt_profile(x - x0, abs(s) + 1e-12, abs(g) + 1e-12)
    return y


def fit_voigt_clusters(wl, y, peak_idx, cluster_nm=0.6, half_window_nm=0.6,
                       inst_fwhm_nm=0.05):
    """
    Peaks closer than cluster_nm are fitted together (separation of overlapping lines).
    Returns a list of dicts with x0, area, fG, fL, FWHM_Voigt and fit quality.
    """
    wl = np.asarray(wl, float)
    y = np.asarray(y, float)
    peak_idx = np.sort(np.asarray(peak_idx, int))
    clusters, cur = [], []
    for i in peak_idx:
        if cur and wl[i] - wl[cur[-1]] > cluster_nm:
            clusters.append(cur)
            cur = []
        cur.append(i)
    if cur:
        clusters.append(cur)

    results = []
    for cl in clusters:
        lo, hi = wl[cl[0]] - half_window_nm, wl[cl[-1]] + half_window_nm
        m = (wl >= lo) & (wl <= hi)
        x, yy = wl[m], y[m]
        if len(x) < 6 + 4 * len(cl):
            continue
        dx = np.median(np.diff(x))
        p0 = [np.percentile(yy, 5), 0.0]
        lb, ub = [-np.inf, -np.inf], [np.inf, np.inf]
        for i in cl:
            s0 = max(inst_fwhm_nm / FWHM_G_FACTOR, dx)
            A0 = max(y[i], 1e-9) * s0 * np.sqrt(2 * np.pi)
            p0 += [A0, wl[i], s0, s0 / 2]
            lb += [0, wl[i] - 3 * dx, dx / 4, 1e-6]
            ub += [np.inf, wl[i] + 3 * dx, half_window_nm, half_window_nm]
        try:
            popt, pcov = curve_fit(_multi_voigt, x, yy, p0=p0, bounds=(lb, ub), maxfev=20000)
        except Exception:
            continue
        perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
        resid = yy - _multi_voigt(x, *popt)
        for k in range(len(cl)):
            A, x0, s, g = popt[2 + 4 * k: 6 + 4 * k]
            fG, fL = FWHM_G_FACTOR * abs(s), 2 * abs(g)
            results.append(dict(x0=x0, area=A, area_err=perr[2 + 4 * k], fwhm_G=fG, fwhm_L=fL,
                                fwhm_V=voigt_fwhm(fL, fG),
                                height=A * voigt_profile(0, abs(s), abs(g)),
                                r2=1 - resid.var() / yy.var() if yy.var() > 0 else np.nan))
    return sorted(results, key=lambda d: d["x0"])


def remove_instrument_width(fwhm_meas, fwhm_inst, kind="gauss"):
    """Gauss: Δλ_true² = Δλ_meas² − Δλ_inst². Lorentz: linear difference."""
    if kind == "gauss":
        v = fwhm_meas**2 - fwhm_inst**2
        return np.sqrt(v) if v > 0 else 0.0
    return max(fwhm_meas - fwhm_inst, 0.0)


def doppler_fwhm(wl0_nm, T_K, mass_amu):
    return 7.16e-7 * wl0_nm * np.sqrt(T_K / mass_amu)


def richardson_lucy(measured, psf, n_iter=30):
    """f^{k+1} = f^k · [ (g / (f^k ⊗ h)) ⊗ h* ]. For a 1-D spectrum on a uniform grid."""
    g = np.clip(np.asarray(measured, float), 0, None)
    h = np.asarray(psf, float)
    h = h / h.sum()
    h_flip = h[::-1]
    f = np.full_like(g, max(g.mean(), 1e-12))
    for _ in range(n_iter):
        conv = fftconvolve(f, h, mode="same")
        ratio = g / np.clip(conv, 1e-12, None)
        f = f * fftconvolve(ratio, h_flip, mode="same")
    return f


def gaussian_psf(dx, fwhm, n_sigma=5):
    s = fwhm / FWHM_G_FACTOR
    half = int(np.ceil(n_sigma * s / dx))
    x = np.arange(-half, half + 1) * dx
    return np.exp(-x**2 / (2 * s**2))
