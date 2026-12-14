#!/usr/bin/env python
"""اجرا:  python run_pipeline.py my_spectrum.csv --config config.yaml --out outputs"""
import argparse, json
from libs_corrections.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="اصلاح و تحلیل طیف LIBS")
    ap.add_argument("spectrum", help="CSV: ستون اول طول‌موج (nm)، بقیه شات‌ها")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    res = run(a.spectrum, a.config, a.out, plot=not a.no_plot)
    print(json.dumps(res["report"], indent=2, ensure_ascii=False, default=float))
    print(f"\nخروجی‌ها در پوشه «{a.out}» ذخیره شد.")


if __name__ == "__main__":
    main()
