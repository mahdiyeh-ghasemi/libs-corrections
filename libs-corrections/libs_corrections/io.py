import re
import numpy as np

_SPLIT = re.compile(r"[,;\t ]+")


def _read_numeric_table(path):
    """فقط خطوطی را نگه می‌دارد که همه مقادیرشان عدد است؛ هدرها و متن‌ها رد می‌شوند."""
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("#", "##")):
                continue
            parts = [p for p in _SPLIT.split(line) if p]
            try:
                vals = [float(p.replace(",", ".")) for p in parts]
            except ValueError:
                continue
            if len(vals) >= 2:
                rows.append(vals)
    if not rows:
        raise ValueError("هیچ خط عددی با حداقل دو ستون در فایل پیدا نشد")
    ncol = max(set(len(r) for r in rows), key=[len(r) for r in rows].count)
    rows = [r for r in rows if len(r) == ncol]
    return np.array(rows, float)


def load_spectrum(path, delimiter=None):
    """ستون اول = طول‌موج (nm)، بقیه ستون‌ها = شات‌ها (یک ستون هم قبول است)."""
    data = _read_numeric_table(path)
    order = np.argsort(data[:, 0])
    data = data[order]
    return data[:, 0], data[:, 1:]


def load_optional_column(path, delimiter=None):
    data = _read_numeric_table(path)
    return data[:, 0], data[:, 1]
