import re
import numpy as np

_SPLIT = re.compile(r"[,;\t ]+")


def _read_numeric_table(path):
    """Keep only lines whose values are all numbers; headers and footer text are skipped."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in _SPLIT.split(line) if p]
            try:
                vals = [float(p.replace(",", ".")) for p in parts]
            except ValueError:
                continue
            if len(vals) >= 2:
                rows.append(vals)
    if not rows:
        raise ValueError("No numeric line with at least two columns found in the file")
    lengths = [len(r) for r in rows]
    ncol = max(set(lengths), key=lengths.count)
    return np.array([r for r in rows if len(r) == ncol], float)


def load_spectrum(path, delimiter=None):
    """First column = wavelength (nm), remaining columns = shots (a single column is fine)."""
    data = _read_numeric_table(path)
    data = data[np.argsort(data[:, 0])]
    return data[:, 0], data[:, 1:]


def load_optional_column(path, delimiter=None):
    """Two-column file (wl, value) for dark or response. Returns (wl, value)."""
    data = _read_numeric_table(path)
    return data[:, 0], data[:, 1]
