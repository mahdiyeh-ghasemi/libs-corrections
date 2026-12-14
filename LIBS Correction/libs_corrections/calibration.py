"""Step 9: normalization, calibration curve, LOD/LOQ, PCA and PLS."""
import numpy as np
from scipy.stats import linregress


def normalize(y, mode="area", ref_idx=None, wl=None):
    y = np.asarray(y, float)
    if mode == "area":
        return y / (np.trapezoid(y, wl) if wl is not None else y.sum())
    if mode == "max":
        return y / y.max()
    if mode == "ref_line":
        return y / y[ref_idx].max() if np.ndim(ref_idx) else y / y[ref_idx]
    raise ValueError(mode)


def calibration_curve(conc, signal, blank_signals=None):
    """I = S*C + b; LOD = 3*sigma_b/S, LOQ = 10*sigma_b/S (sigma_b from blanks, otherwise from the fit residuals)."""
    fit = linregress(conc, signal)
    if blank_signals is not None and len(blank_signals) > 1:
        sb = np.std(blank_signals, ddof=1)
    else:
        resid = np.asarray(signal) - (fit.slope * np.asarray(conc) + fit.intercept)
        sb = resid.std(ddof=2)
    return dict(slope=fit.slope, intercept=fit.intercept, r2=fit.rvalue**2,
                LOD=3 * sb / fit.slope, LOQ=10 * sb / fit.slope, sigma_b=sb)


def pca(X, n_components=3):
    from sklearn.decomposition import PCA
    m = PCA(n_components=n_components)
    scores = m.fit_transform(X)
    return dict(scores=scores, loadings=m.components_, explained=m.explained_variance_ratio_)


def pls_calibration(X, y, max_components=10, cv=5):
    """PLS with the number of components chosen by RMSECV. X: (samples x wavelengths)."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import cross_val_predict
    X, y = np.asarray(X, float), np.asarray(y, float)
    max_components = min(max_components, X.shape[0] - 2, X.shape[1])
    cv = min(cv, X.shape[0])
    rmsecv = []
    for n in range(1, max_components + 1):
        p = cross_val_predict(PLSRegression(n_components=n), X, y, cv=cv).ravel()
        rmsecv.append(np.sqrt(np.mean((y - p) ** 2)))
    best = int(np.argmin(rmsecv)) + 1
    model = PLSRegression(n_components=best).fit(X, y)
    rmsec = np.sqrt(np.mean((y - model.predict(X).ravel()) ** 2))
    return dict(model=model, n_components=best, RMSEC=rmsec, RMSECV=min(rmsecv),
                rmsecv_curve=np.array(rmsecv))
