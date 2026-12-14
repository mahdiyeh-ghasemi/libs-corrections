"""Full pipeline: from a raw spectrum file to a corrected spectrum plus a report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import preprocess, baseline, peaks, plasma, selfabs, calibration
from .io import load_spectrum, load_optional_column


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _match_lines(fits, table, tol_nm):
    """Assign each fitted peak to the nearest line in the NIST table (within tol_nm)."""
    rows = []
    wl_tab = table["wavelength_nm"].to_numpy(float)
    for p in fits:
        j = int(np.argmin(np.abs(wl_tab - p["x0"])))
        if abs(wl_tab[j] - p["x0"]) <= tol_nm:
            rows.append({**p, **table.iloc[j].to_dict(), "delta_nm": p["x0"] - wl_tab[j]})
    return pd.DataFrame(rows)


def run(spectrum_path, config, outdir="outputs", plot=True):
    cfg = config if isinstance(config, dict) else load_config(config)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    report = {"steps": [], "warnings": []}

    wl, shots = load_spectrum(spectrum_path)
    report["input"] = dict(n_points=len(wl), n_shots=shots.shape[1],
                           wl_range_nm=[float(wl.min()), float(wl.max())])

    # 1) dark + spectral response
    c = cfg.get("dark_response", {})
    dark = resp = None
    if c.get("enabled") and c.get("dark_file"):
        w, v = load_optional_column(c["dark_file"])
        dark = np.interp(wl, w, v)
    if c.get("enabled") and c.get("response_file"):
        w, v = load_optional_column(c["response_file"])
        resp = np.interp(wl, w, v)
    if dark is not None or resp is not None:
        shots = np.column_stack([preprocess.subtract_dark_divide_response(wl, shots[:, i], dark, resp)
                                 for i in range(shots.shape[1])])
        report["steps"].append("dark/response")

    # 2) wavelength calibration
    c = cfg.get("wavelength_calibration", {})
    if c.get("enabled"):
        wl, coef = preprocess.calibrate_wavelength(wl, c["measured_lines_nm"], c["true_lines_nm"],
                                                   c.get("order", 1))
        report["wavelength_calibration_coef"] = [float(x) for x in coef]
        report["steps"].append("wavelength calibration")

    # 3) averaging + outlier removal
    c = cfg.get("averaging", {})
    avg = preprocess.average_shots(shots, c.get("outlier_method", "mad"), c.get("k", 3.5),
                                   c.get("alpha", 0.05))
    y = avg["mean"]
    report["averaging"] = dict(n_used=avg["n_used"], n_total=shots.shape[1],
                               median_RSD_pct=float(np.nanmedian(avg["rsd"])))
    report["steps"].append("averaging")

    # 4) smoothing
    c = cfg.get("smoothing", {})
    y_s = baseline.smooth(y, c.get("window", 7), c.get("order", 3)) if c.get("enabled", True) else y
    report["steps"].append("smoothing")

    # 5) baseline / continuum
    c = cfg.get("baseline", {})
    if c.get("enabled", True):
        y_net, bg = baseline.remove_baseline(y_s, c.get("lam", 1e5), c.get("p", 0.01))
        report["steps"].append("baseline (ALS)")
    else:
        y_net, bg = y_s, np.zeros_like(y_s)
    sigma = baseline.noise_sigma(y_net)
    report["noise_sigma"] = float(sigma)

    # 6) peaks + Voigt + deconvolution
    c = cfg.get("peaks", {})
    inst = c.get("instrument_fwhm_nm", 0.05)
    idx = peaks.detect_peaks(wl, y_net, c.get("min_snr", 5.0), sigma)
    fits = peaks.fit_voigt_clusters(wl, y_net, idx, c.get("cluster_nm", 0.6),
                                    c.get("half_window_nm", 0.6), inst)
    for p in fits:
        p["stark_fwhm_nm"] = p["fwhm_L"]
        p["gauss_true_nm"] = peaks.remove_instrument_width(p["fwhm_G"], inst, "gauss")
        p["snr"] = p["height"] / sigma if sigma > 0 else np.nan
    report["steps"].append(f"peaks: {len(fits)} fitted (Voigt)")

    dc = cfg.get("deconvolution", {})
    y_dec = None
    if dc.get("enabled"):
        dx = float(np.median(np.diff(wl)))
        psf = peaks.gaussian_psf(dx, dc.get("fwhm_nm", inst))
        y_dec = peaks.richardson_lucy(np.clip(y_net, 0, None), psf, dc.get("n_iter", 30))
        report["steps"].append("Richardson-Lucy deconvolution")

    peaks_df = pd.DataFrame(fits)

    # match against the line table
    plasma_cfg = cfg.get("plasma", {})
    matched = pd.DataFrame()
    if plasma_cfg.get("lines_file") and len(peaks_df):
        table = pd.read_csv(plasma_cfg["lines_file"], comment="#")
        matched = _match_lines(fits, table, plasma_cfg.get("match_tol_nm", 0.05))
        report["n_matched_lines"] = int(len(matched))

    # 8) electron density n_e
    ne = plasma_cfg.get("ne_cm3")
    ne_src = "config" if ne else None
    ha = plasma_cfg.get("halpha_nm", 656.279)
    if len(peaks_df):
        j = int(np.argmin(np.abs(peaks_df["x0"] - ha)))
        if abs(peaks_df["x0"].iloc[j] - ha) < 0.2 and plasma_cfg.get("use_halpha", True):
            ne_h = plasma.ne_from_halpha(peaks_df["stark_fwhm_nm"].iloc[j])
            report["ne_halpha_cm3"] = float(ne_h)
            if ne is None:
                ne, ne_src = ne_h, "Halpha Stark width"
    report["ne_cm3"], report["ne_source"] = ne, ne_src

    # 7) self-absorption
    sa_cfg = cfg.get("self_absorption", {})
    if sa_cfg.get("enabled") and len(matched) and ne:
        sa_vals = []
        for _, r in matched.iterrows():
            if pd.notna(r.get("stark_w_nm")) and pd.notna(r.get("sa_alpha")):
                w0 = selfabs.stark_width_nm(ne, r["stark_w_nm"])
                sa = selfabs.sa_factor_stark(r["stark_fwhm_nm"], w0, r["sa_alpha"])
                sa = float(np.clip(sa, 0.05, 1.0))
            else:
                sa = 1.0
            sa_vals.append(sa)
        matched["SA"] = sa_vals
        matched["area_corr"] = matched["area"] / matched["SA"]
        report["steps"].append("self-absorption")
    elif len(matched):
        matched["SA"] = 1.0
        matched["area_corr"] = matched["area"]

    # 8) temperature, McWhirter
    if len(matched) and plasma_cfg.get("compute_temperature", True):
        col = "area_corr"
        temps = {}
        for el, grp in matched.groupby("element"):
            neutral = grp[grp["ion_stage"] == 1]
            if len(neutral) >= 3 and neutral["Ek_eV"].nunique() >= 3:
                bz = plasma.boltzmann_plot(neutral[col], neutral["x0"], neutral["g"],
                                           neutral["A"], neutral["Ek_eV"])
                temps[el] = dict(T_K=float(bz["T_K"]), T_err_K=float(bz["T_err_K"]), r2=float(bz["r2"]),
                                 n_lines=int(len(neutral)))
        report["boltzmann_by_element"] = temps
        T_use = plasma_cfg.get("T_K") or (np.mean([v["T_K"] for v in temps.values()]) if temps else None)

        if ne and plasma_cfg.get("saha_boltzmann_element"):
            el = plasma_cfg["saha_boltzmann_element"]
            g = matched[matched["element"] == el]
            if (g["ion_stage"] == 1).sum() >= 2 and (g["ion_stage"] == 2).sum() >= 1:
                sb = plasma.saha_boltzmann_plot(g[col], g["x0"], g["g"], g["A"], g["Ek_eV"],
                                                g["ion_stage"], g["Eion_eV"], ne, T0=T_use or 1e4)
                report["saha_boltzmann"] = dict(element=el, T_K=float(sb["T_K"]), r2=float(sb["r2"]))
                T_use = sb["T_K"]
        report["T_K"] = float(T_use) if T_use else None

        if ne and T_use:
            dE = plasma_cfg.get("mcwhirter_dE_eV")
            if dE is None and len(matched):
                dE = float(matched["Ek_eV"].max())
            ok, lim = plasma.mcwhirter_ok(ne, T_use, dE)
            report["mcwhirter"] = dict(satisfied=ok, limit_cm3=float(lim), dE_eV=float(dE))
            if not ok:
                report["warnings"].append(
                    "McWhirter criterion not satisfied: LTE is questionable (consider changing the delay/gate time in the experiment).")
    elif plasma_cfg.get("compute_temperature", True):
        report["warnings"].append("No line table (lines_file) given or no line matched: temperature and LTE check were not computed.")

    # 9) normalization
    c = cfg.get("normalization", {})
    y_out = y_net
    if c.get("enabled"):
        mode = c.get("mode", "area")
        if mode == "ref_line":
            i0 = int(np.argmin(np.abs(wl - c["ref_line_nm"])))
            ref = y_net[max(i0 - 2, 0): i0 + 3].max()
            y_out = y_net / ref
        else:
            y_out = calibration.normalize(y_net, mode, wl=wl)
        report["steps"].append(f"normalization ({mode})")

    # outputs
    df = pd.DataFrame(dict(wavelength_nm=wl, mean_raw=y, smoothed=y_s, baseline=bg,
                           corrected=y_net, normalized=y_out, std_shots=avg["std"], rsd_pct=avg["rsd"]))
    if y_dec is not None:
        df["deconvolved"] = y_dec
    df.to_csv(out / "corrected_spectrum.csv", index=False)
    peaks_df.to_csv(out / "peaks.csv", index=False)
    if len(matched):
        matched.to_csv(out / "matched_lines.csv", index=False)
    with open(out / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=float)

    if plot:
        _plots(out, wl, y, y_s, bg, y_net, peaks_df, matched, report)
    return dict(report=report, spectrum=df, peaks=peaks_df, matched=matched)


def _plots(out, wl, y, y_s, bg, y_net, peaks_df, matched, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(wl, y, lw=0.7, label="mean raw")
    ax[0].plot(wl, y_s, lw=0.7, label="smoothed")
    ax[0].plot(wl, bg, "r", lw=1, label="baseline")
    ax[0].legend(); ax[0].set_ylabel("Intensity")
    ax[1].plot(wl, y_net, lw=0.8, color="k", label="corrected")
    if len(peaks_df):
        ax[1].plot(peaks_df["x0"], peaks_df["height"], "rv", ms=4, label="Voigt peaks")
    ax[1].legend(); ax[1].set_xlabel("Wavelength (nm)"); ax[1].set_ylabel("Intensity")
    fig.tight_layout(); fig.savefig(out / "spectrum.png", dpi=150); plt.close(fig)

    el = report.get("boltzmann_by_element")
    if el and len(matched):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for name, grp in matched[matched["ion_stage"] == 1].groupby("element"):
            if name in el:
                bz = plasma.boltzmann_plot(grp["area_corr"], grp["x0"], grp["g"], grp["A"], grp["Ek_eV"])
                ax.plot(bz["x"], bz["y"], "o", label=f"{name} T={bz['T_K']:.0f} K")
                xs = np.linspace(bz["x"].min(), bz["x"].max(), 10)
                ax.plot(xs, bz["slope"] * xs + bz["intercept"], "-", lw=0.8)
        ax.set_xlabel("E_k (eV)"); ax.set_ylabel("ln(Iλ/gA)"); ax.legend()
        fig.tight_layout(); fig.savefig(out / "boltzmann.png", dpi=150); plt.close(fig)
