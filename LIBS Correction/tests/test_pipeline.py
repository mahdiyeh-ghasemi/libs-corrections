import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from libs_corrections import peaks, baseline, preprocess, plasma, selfabs, calibration
from libs_corrections.pipeline import run


def test_voigt_recovery():
    x = np.arange(500, 502, 0.01)
    from scipy.special import voigt_profile
    y = 2.0 * voigt_profile(x - 501, 0.03, 0.02) + 0.1
    fits = peaks.fit_voigt_clusters(x, y - 0.1, peaks.detect_peaks(x, y - 0.1, 5, 0.01), half_window_nm=0.6)
    assert len(fits) == 1
    assert abs(fits[0]["x0"] - 501) < 0.01
    assert abs(fits[0]["fwhm_L"] - 0.04) < 0.005
    assert abs(fits[0]["area"] - 2.0) < 0.1


def test_baseline_removes_continuum():
    x = np.linspace(0, 1, 2000)
    y = 5 * np.exp(-x) + np.exp(-(x - 0.5) ** 2 / 1e-4)
    net, b = baseline.remove_baseline(y, lam=1e6)
    assert abs(np.median(net)) < 0.1


def test_outlier_shot_removed():
    rng = np.random.default_rng(1)
    shots = rng.normal(1, 0.02, (200, 12)); shots[:, -1] *= 3
    r = preprocess.average_shots(shots, "sigma", 3)
    assert not r["kept"][-1]
    assert preprocess.grubbs_outliers(shots.sum(axis=0))[-1] == False


def test_boltzmann_temperature():
    T = 9000.0
    Ek = np.array([3.0, 3.5, 4.0, 4.5, 5.0]); g = np.array([5, 7, 9, 11, 13.]); A = np.full(5, 1e7)
    wl = np.full(5, 400.0)
    I = g * A / wl * np.exp(-Ek / (plasma.KB_EV * T))
    assert abs(plasma.boltzmann_plot(I, wl, g, A, Ek)["T_K"] - T) < 1


def test_mcwhirter():
    ok, lim = plasma.mcwhirter_ok(1e17, 10000, 4.0)
    assert ok and abs(lim - 1.6e12 * 100 * 64) < 1


def test_selfabs_limits():
    assert abs(float(selfabs.sa_factor_tau(1e-10)) - 1) < 1e-6
    assert float(selfabs.sa_factor_tau(3.0)) < 0.4


def test_lod():
    c = np.array([0, 1, 2, 3, 4.]); s = 10 * c + 1 + np.array([.1, -.1, .05, -.05, 0])
    r = calibration.calibration_curve(c, s)
    assert abs(r["slope"] - 10) < 0.1 and r["LOD"] > 0


def test_full_pipeline(tmp_path):
    from examples.make_synthetic import make
    path, truth = make(str(tmp_path / "s.csv"))
    res = run(path, "config.yaml", str(tmp_path / "out"), plot=True)
    rep = res["report"]
    assert rep["averaging"]["n_used"] < rep["averaging"]["n_total"]    # outlier shot was removed
    assert abs(rep["ne_cm3"] - truth["ne"]) / truth["ne"] < 0.25
    assert abs(rep["boltzmann_by_element"]["Fe"]["T_K"] - truth["T"]) / truth["T"] < 0.2
    assert (tmp_path / "out" / "corrected_spectrum.csv").exists()
