"""Build a synthetic spectrum (Boltzmann-distributed Fe lines + Stark-broadened H-alpha + continuum + noise + one outlier shot)."""
import numpy as np
import pandas as pd
from scipy.special import voigt_profile

KB = 8.617333e-5
FWHM_G = 2.0 * np.sqrt(2 * np.log(2))


def make(path="examples/synthetic_spectrum.csv", T=10000.0, ne_cm3=1e16, n_shots=10, seed=0):
    rng = np.random.default_rng(seed)
    wl = np.arange(365.0, 670.0, 0.02)
    tab = pd.read_csv("data/nist_lines.csv", comment="#")
    fe = tab[tab.element == "Fe"]
    clean = np.zeros_like(wl)
    for _, r in fe.iterrows():
        area = r.g * r.A / r.wavelength_nm * np.exp(-r.Ek_eV / (KB * T))
        area *= 1e-7 * 1e3
        s = 0.06 / FWHM_G
        clean += area * voigt_profile(wl - r.wavelength_nm, s, 0.01)
    fwhm_ha = 1.098 * (ne_cm3 * 1e6 / 1e23) ** 0.6822
    s = 0.06 / FWHM_G
    clean += 0.05 * voigt_profile(wl - 656.279, s, fwhm_ha / 2)
    cont = 0.01 + 0.004 * np.exp(-(wl - 365) / 120)
    cols = {"wavelength_nm": wl}
    for k in range(n_shots):
        scale = rng.normal(1.0, 0.08)
        if k == n_shots - 1:
            scale = 3.0          # outlier shot
        cols[f"shot{k+1}"] = scale * (clean + cont) + rng.normal(0, 0.0006, wl.size)
    pd.DataFrame(cols).to_csv(path, index=False)
    return path, dict(T=T, ne=ne_cm3)


if __name__ == "__main__":
    print(make())
