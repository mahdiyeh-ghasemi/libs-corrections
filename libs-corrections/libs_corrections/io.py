import numpy as np
import pandas as pd


def load_spectrum(path, delimiter=None):
    """ستون اول = طول‌موج (nm)، بقیه ستون‌ها = شات‌ها (یک ستون هم قبول است)."""
    df = pd.read_csv(path, sep=delimiter, engine="python", comment="#")
    if df.shape[1] < 2:
        raise ValueError("حداقل دو ستون لازم است: طول‌موج و شدت")
    wl = df.iloc[:, 0].to_numpy(float)
    order = np.argsort(wl)
    shots = df.iloc[:, 1:].to_numpy(float)[order]
    return wl[order], shots


def load_optional_column(path, delimiter=None):
    """فایل ۲ستونه (wl, value) برای dark یا response. برمی‌گرداند (wl, value)."""
    df = pd.read_csv(path, sep=delimiter, engine="python", comment="#")
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
