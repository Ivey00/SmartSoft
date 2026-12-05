# CO₂: Bolzano soft-sensor task

CO₂ is the fifth independent pollutant, measured in ppm. Two explicit feature configurations share the same room/year and chronological evaluation timestamps. Internally, `co2` identifies A (Full-feature) and `co2_esp32` identifies B (ESP32-compatible); the frontend presents one CO₂ pollutant and a separate configuration selector. Profiles never mix their fitted schema or comparison cohort.

## Source and audit

Pozza, C. (2026), *Indoor Environmental Quality – Residential Apartment, Bolzano, Italy (2023–2026)*, [Zenodo DOI 10.5281/zenodo.20098783](https://zenodo.org/records/20098783), CC BY 4.0, MODERATE GA 101069834. Attribution and modifications are retained in the dataset report and executed notebook.

The local 2024 file's MD5 equals the official record. The other three small annual CSVs were downloaded from the official record into `datasets/bolzano/raw/` and checksum-verified. All four files were audited (311,692 readings total); no occupancy-detection, emissions-factor or unrelated dataset was merged. Manufacturer documentation describes the monitor's measured CO₂ channel and calibration, not an advertised VOC-derived eCO₂ proxy. The particular unit's exact optical design, calibration traceability and maintenance history remain unverified.

The initial experiment uses the complete 2024 calendar year: 100,325 source readings, reduced to 8,784 hourly rows. This remains below the 50,000-observation budget and reuses the established hourly pipeline. Raw data stay unchanged. Every hourly bin is `[t−1h,t)`, labeled at its end, and requires at least nine readings per channel. Missing/insufficient coverage stays unavailable (122 rows); no input or target filling is applied. Peaks remain in the source and descriptive daily-max plot, while the model target is the hourly mean.

The publisher does not specify a timezone. Repeated, interleaved autumn timestamps cannot be assigned reliable DST folds. Potentially ambiguous/nonexistent Europe/Rome civil hours are excluded from the modelling copy (22 source rows), without claiming a verified acquisition timezone. Source-local naive clock labels and gaps are retained. There is no interpolation over DST ambiguity or missing hourly coverage.

Audit: `datasets/reports/co2/dataset_audit.md` and `dataset_audit.json`. Processed copy: `datasets/processed/bolzano_2024_hourly.csv`.

## Features and leakage controls

- A: Temperature (°C), Humidity (%), Noise (dB), Pressure (hPa): 42 engineered features/hour.
- B: Temperature and Humidity only: 24 engineered features/hour. No pressure, noise, occupancy, CO₂ history or other unsupported DHT11 channel.
- Both: hour/weekday/month cyclic encodings; input lags at 1/3/6 hours; past-only mean/std over 3/6 hours; one-hour input differences. These reuse `FeatureEngineer`.
- CO₂ and all target-derived features are forbidden. Persistence using previous physical CO₂ is a labeled reference baseline only, not a deployed predictor.
- Chronological 70/15/15 splits, 24-hour windows, horizon zero, seed 42. Feature and target standardization fit training only. No partition context is carried. Gaps remain missing and affected windows are rejected.
- Accepted sequences, identical across profiles: train 4,859; validation 1,007; test 1,104. Validation starts `2024-09-13T05:00:00`; test starts `2024-11-07T03:00:00`.

Inference needs 24 feature vectors plus six prior raw hourly observations for lag/rolling context (30 hourly records). It uses saved transforms; no target values enter the model. Missing context yields an unavailable result. Reported concentrations/metrics inverse-transform the target to ppm. Neural loss curves use standardized-target MSE, not ppm². Physical-range checks reject negative CO₂/noise, nonpositive pressure, out-of-range humidity and physically impossible absolute-zero temperatures in the processed copy; suspicious but possible readings, including sub-400 ppm CO₂, are retained and documented.

## Original models and minimal integration changes

All architectures and original trainers are reused: OLS Linear Regression; CNN 32/64 channels; MLP dense 64/32; LSTM recurrent 64/32 and dense 16. Neural runs use predeclared Adam/MSE, 40 epochs maximum, batch 64, learning rate .001 and validation early stopping with patience 8. No test score changes training parameters. The complete fixed contract is `configs/co2_benchmark.json`.

CNN and MLP inference now recognize the registered CO₂ benchmark while preserving the original four tasks' configuration. MLP inference restores target units when scaling is enabled and retains causal per-stream feature context for optional temporal features. These changes do not alter architectures or the original fitted models. Shared preparation, manifests, loaders and the existing web adapter recognize both profiles. Existing 20 original manifests (16 full models plus 4 smoke runs) and artifact hashes remain preserved.

## Supervision and interpretation

Each of the eight runs receives a training-residual calibration record. The validation-selected model in each configuration replays six faults: spike, offset, drift, frozen, missing and disconnection (12 controlled replays total). Data are copied; no raw file is altered. CUSUM settings and fault magnitudes/durations are illustrative diagnostics. Residual thresholds use training residuals with a 100 ppm precision floor informed by the monitor's documentation. These are not health-concentration alerts or validated failure thresholds.

Raw `actual − predicted` chart residuals are distinct from the supervisor's availability/trust-gated monitoring residual. Statistical evidence remains SUSPECT; confirmed FAULT requires external confirmation. Conditional reconstruction is exercised with an explicit simulation-only trusted-estimator assumption and valid independent inputs. No physical device is declared faulty and no trained model is approved to replace a safety sensor.

The validation-selected model is reported with its untouched test results, even if another model has lower test error. A single room/year, seasonal covariate shift, missing windows, calibration uncertainty and hourly averaging limit generalization. A compatible DHT11 input schema does not establish transferable CO₂ accuracy. ESP32/MQTT are disconnected; historical mode remains visible.

## Reproduce (PowerShell, SmartSoft root)

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check

# Regenerate/check the deterministic audit/processed copy; never overwrite differing data
cd smart-soft-saas-backend
python -m utils.bolzano
cd ..

# Sequential execution; existing verified CO₂ checkpoints are reused
python -u smart-soft-saas-backend\co2_experiments.py

# Comparisons, calibrated supervision and executed notebook; no model fitting
python -u smart-soft-saas-backend\co2_analysis.py
# Notebook-only recovery/export
python -u smart-soft-saas-backend\co2_analysis.py --notebook-only

# Backend regressions and CO₂-specific checks
python -m pytest tests -q -o addopts= --basetemp .cache\co2-verification

# Build and serve the existing frontend
npm.cmd --prefix smart-soft-saas-frontend run build
python smart-soft-saas-backend\web_api.py
```

Open `http://127.0.0.1:8765`, select CO₂ and choose A or B. Restart an already running backend to load the extended registry. Use Refresh after copying new artifacts.

For a second development terminal: `npm.cmd --prefix smart-soft-saas-frontend run dev`, then open `http://127.0.0.1:5173`.

With the server running, verify native inference for all 24 original/new combinations and 12 aligned task/split comparisons:

```powershell
python smart-soft-saas-backend\verify_co2_integration.py --api http://127.0.0.1:8765
$env:SMARTSOFT_BASE_URL='http://127.0.0.1:8765'
$env:SMARTSOFT_VERIFY_MODELS='mlp,linear,cnn,lstm'
$env:SMARTSOFT_VERIFY_TASKS='co,nox,so2,o3'
npm.cmd --prefix smart-soft-saas-frontend test
```

The notebook uses a project-local `.venv` kernel with encrypted local transport, and stores runtime configuration under `.cache/co2-jupyter/`. No external kernel installation or global Python upgrade is required. Source/model binaries remain unstaged and ignored where appropriate; no automatic commit/push is performed.
