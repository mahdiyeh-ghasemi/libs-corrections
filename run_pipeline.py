#!/usr/bin/env python
"""Usage:  python run_pipeline.py my_spectrum.csv --config config.yaml --out outputs"""
import argparse, json
from libs_corrections.pipeline import run


def main():
    ap = argparse.ArgumentParser(description="Correction and analysis of LIBS spectra")
    ap.add_argument("spectrum", help="text/CSV: first column wavelength (nm), remaining columns shots")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    res = run(a.spectrum, a.config, a.out, plot=not a.no_plot)
    print(json.dumps(res["report"], indent=2, ensure_ascii=False, default=float))
    print(f"\nResults saved in folder '{a.out}'.")


if __name__ == "__main__":
    main()
