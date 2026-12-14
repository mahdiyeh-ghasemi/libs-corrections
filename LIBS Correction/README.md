# libs-corrections

A Python equivalent of the Origin workflow for processing and correcting LIBS spectra: dark current and spectral response, wavelength calibration, averaging and outlier-shot removal, smoothing, baseline, Voigt fitting and deconvolution, self-absorption, LTE checks (McWhirter, n_e, Boltzmann, Saha-Boltzmann), normalization, LOD, PCA and PLS.

## Install
```bash
pip install -r requirements.txt
```

## Run
```bash
python run_pipeline.py my_spectrum.txt --config config.yaml --out outputs
```
Input format: a text/CSV file whose first column is wavelength (nm) and whose remaining columns are shots (a single intensity column is fine). Header and footer text lines are skipped automatically.

Outputs in `outputs/`: `corrected_spectrum.csv`, `peaks.csv`, `matched_lines.csv`, `report.json`, `spectrum.png`, `boltzmann.png`.

## Test with a synthetic spectrum
```bash
python examples/make_synthetic.py
python run_pipeline.py examples/synthetic_spectrum.csv
python -m pytest
```

## Important scientific notes
- `data/nist_lines.csv` is only an illustrative sample; take g, A and E_k from the NIST ASD.
- Check the H-alpha coefficients (`ne_from_halpha`) and the El Sherbini self-absorption relation (`sa_factor_stark`) against your reference paper.
- The Lorentzian width of the Voigt fit is used as the Stark width; the instrument width enters through the Gaussian part.
- If the McWhirter criterion is not satisfied, the report issues a warning (the fix is experimental: delay/gate time).
- Sample-phase effects (solid/liquid/gas) cannot be solved in software; the pipeline only shows them through RSD and averaging.
- For non-LIBS data (e.g. Raman), use a dedicated config such as `config_raman.yaml` with the plasma section disabled.

## Structure
`libs_corrections/` contains `preprocess`, `baseline`, `peaks`, `selfabs`, `plasma`, `calibration`, `pipeline` and `io`.
