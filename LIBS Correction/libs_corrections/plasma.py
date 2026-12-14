"""Step 8: n_e, McWhirter criterion, Boltzmann and Saha-Boltzmann plots."""
import numpy as np
from scipy.stats import linregress
from .constants import KB_EV, KB_J, H, ME


def mcwhirter_limit(T_K, dE_eV):
    """n_e ≥ 1.6e12 T^{1/2} ΔE^3  [cm^-3]."""
    return 1.6e12 * np.sqrt(T_K) * dE_eV**3


def mcwhirter_ok(ne_cm3, T_K, dE_eV):
    lim = mcwhirter_limit(T_K, dE_eV)
    return bool(ne_cm3 >= lim), lim


def ne_from_stark_w(fwhm_nm, w_ref_nm):
    """n_e = 1e16 · Δλ/(2w)  [cm^-3] (linear approximation, w given at n_e = 1e16 cm^-3)."""
    return 1e16 * fwhm_nm / (2.0 * w_ref_nm)


def ne_from_halpha(fwhm_nm, c=1.098, expo=0.6822, ne_ref_m3=1e23):
    """
    H-alpha (Gigosos-Cardenoso type): Δλ_1/2[nm] = c·(n_e/1e23 m^-3)^expo  ⇒ n_e [cm^-3].
    WARNING: check the coefficients (c, expo) and their T dependence against your reference.
    The input width must already be corrected for the instrument width.
    """
    ne_m3 = ne_ref_m3 * (fwhm_nm / c) ** (1.0 / expo)
    return ne_m3 * 1e-6


def boltzmann_plot(I, wl_nm, g, A, Ek_eV):
    """ln(Iλ/gA) versus E_k. T = -1/(kB·slope)."""
    I, wl_nm, g, A, Ek_eV = map(lambda a: np.asarray(a, float), (I, wl_nm, g, A, Ek_eV))
    y = np.log(I * wl_nm / (g * A))
    fit = linregress(Ek_eV, y)
    T = -1.0 / (KB_EV * fit.slope)
    T_err = T * fit.stderr / abs(fit.slope)
    return dict(T_K=T, T_err_K=T_err, r2=fit.rvalue**2, slope=fit.slope,
                intercept=fit.intercept, x=Ek_eV, y=y)


def _saha_term(T_K, ne_cm3):
    ne_m3 = ne_cm3 * 1e6
    return np.log(2.0 * (2 * np.pi * ME * KB_J * T_K / H**2) ** 1.5 / ne_m3)


def saha_boltzmann_plot(I, wl_nm, g, A, Ek_eV, ion_stage, Eion_eV, ne_cm3,
                        T0=10000.0, tol=1.0, max_iter=100):
    """
    Neutral (ion_stage=1) and ionic (=2) lines on a single line:
      neutral: x=E_k,  y=ln(I*lambda/gA)
      ionic:   x=E_k+E_ion,  y=ln(I*lambda/gA) − ln[2(2π m kT/h²)^{3/2}/n_e]
    T is converged iteratively.
    """
    I, wl_nm, g, A, Ek_eV, Eion_eV = map(lambda a: np.asarray(a, float),
                                          (I, wl_nm, g, A, Ek_eV, Eion_eV))
    ion = np.asarray(ion_stage) >= 2
    y0 = np.log(I * wl_nm / (g * A))
    T = T0
    for _ in range(max_iter):
        y = y0 - np.where(ion, _saha_term(T, ne_cm3), 0.0)
        x = Ek_eV + np.where(ion, Eion_eV, 0.0)
        fit = linregress(x, y)
        T_new = -1.0 / (KB_EV * fit.slope)
        if not np.isfinite(T_new) or T_new <= 0:
            break
        if abs(T_new - T) < tol:
            T = T_new
            break
        T = T_new
    return dict(T_K=T, r2=fit.rvalue**2, slope=fit.slope, intercept=fit.intercept, x=x, y=y)
