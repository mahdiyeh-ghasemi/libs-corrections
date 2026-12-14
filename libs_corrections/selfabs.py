"""مرحله ۷: بررسی و اصلاح خودجذبی."""
import numpy as np


def sa_factor_tau(tau):
    """SA = (1 - e^{-τ})/τ  (SA=1 یعنی بدون جذب)."""
    tau = np.asarray(tau, float)
    return np.where(tau < 1e-8, 1.0, (1 - np.exp(-tau)) / np.where(tau == 0, 1, tau))


def growth_curve_slope(conc, intensity):
    """شیب log I - log C. ≈1: بدون خودجذبی، <1: خودجذبی."""
    b, loga = np.polyfit(np.log10(conc), np.log10(intensity), 1)
    return b, 10**loga


def doublet_ratio_check(I1, I2, g1, A1, wl1, g2, A2, wl2):
    """نسبت اندازه‌گیری‌شده به نسبت تئوری (thin). <1 ⇒ خط ۱ (قوی‌تر) خودجذب شده."""
    thin = (g1 * A1 * wl2) / (g2 * A2 * wl1)
    return (I1 / I2) / thin, thin


def stark_width_nm(ne_cm3, w_ref_nm):
    """Δλ0 ≈ 2 w (n_e/1e16)  ؛ w پارامتر الکترونی اشتارک (nm) در n_e=1e16."""
    return 2.0 * w_ref_nm * (ne_cm3 / 1e16)


def sa_factor_stark(width_meas, width_thin, alpha):
    """
    روش پهنای اشتارک (El Sherbini): SA = (Δλ/Δλ0)^(-1/α).
    ⚠ شکل دقیق رابطه و مقدار α را از مقاله مرجع برای خط مورد نظر چک کنید.
    """
    return (width_meas / width_thin) ** (-1.0 / alpha)


def correct_intensity(I_meas, SA):
    return I_meas / SA
