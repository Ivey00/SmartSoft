# SmartSoft research platform

SmartSoft provides a React dashboard and Python API for trained Linear Regression, MLP, LSTM and 1D CNN soft sensors, historical CO, NOx, SO2, O3 and CO2 datasets, scientific evaluation, replay and sensor fault simulation. The recorded thermal experiment has four additional fitted models. Local development also supports opt-in hardware telemetry and ESP32/DHT11 acquisition. The professor's `projet_soft_sensor` remains read-only.

## Live application and demo video

- **Live production app:** [Open SmartSoft](https://smartsoft-uv8u.onrender.com/)
- **Demo video:** [Watch the walkthrough with spontaneous explanations](https://drive.google.com/file/d/1V4vIFwAb_NKe7fL91xU7fHspdPvNVbR3/view?usp=sharing)

The deployed application demonstrates trained models, recorded datasets, performance comparisons, replay and fault simulations. Real-time PC monitoring and live ESP32/DHT11 acquisition are available in local development only.

## Windows environment

The working `.venv` uses Python 3.13.18. All declared requirements have been installed and imported, including PyTorch. The verified installation is CPU-only; CUDA is unavailable. `requirements-lock.txt` records the resolved Windows environment. It is an environment snapshot, not a guarantee of identical wheels on another OS/Python version.

From the SmartSoft project root, without activation:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q --junitxml=.cache/foundation/final_tests.xml
```

To recreate the environment on another Windows machine, use a compatible Python installation and install `requirements-lock.txt` into its local virtual environment. Do not overwrite a working environment unnecessarily. The development `requirements.txt` remains the list of direct dependencies.

## Same benchmark for each team member

The common settings are in [configs/shared_benchmark.json](configs/shared_benchmark.json). Default input schemas contain 14 numeric features for CO/NOx and 18 for SO2/O3. Global chronological timestamp boundaries use 70/15/15 proportions before any target filtering, shared across PRSA stations. The primary context is 24 hours, stride 1, same-hour target (`horizon=0`). Historical state resets at partition boundaries. Optional feature expansion and training medians remain disabled. All fitted transformations learn training data only.

```python
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model

prepared = prepare_dataset("co", window_size=24)

# Pick exactly one adapter; all share identical samples/labels/metadata.
linear = adapt_for_model(prepared.train, "linear")  # N, 336 (or 432 for PRSA)
mlp = adapt_for_model(prepared.train, "mlp")        # N, 336 / 432
lstm = adapt_for_model(prepared.train, "lstm")      # N, 24, 14 / 18
cnn = adapt_for_model(prepared.train, "cnn")        # N, 14 / 18, 24
batch = next(lstm.iter_batches(64))
```

Each partition exposes `.sequences`. Windows are lazy views into a contiguous float32 base matrix, indexed by accepted starts/endpoints. Labels/original physical targets use float64 and timestamps retain nanoseconds. `sample_id`, timestamps, station, physical targets, and ordering survive adapters. Static flattening is oldest-time-first, canonical features within each time step. `memory_estimate()` precedes explicit materialization; the default guard is 256 MiB. Data are never silently truncated. Alternative windows or feature configurations are training/validation experiments only until all members agree a common final benchmark; never select them using test results.

Missing source values remain unresolved after at most three causal forward-filled hours. Targets are never imputed. Missing intermediate labels do not invalidate complete input histories, but a supervised endpoint needs a finite label. Unsupported hourly gaps, station boundaries, partition boundaries, and unresolved input outages invalidate windows. Statistical anomaly flags remain separate evidence, not automatic corrections or confirmed sensor failures.

## Metrics, charts, supervision, and results

```python
from utils.metrics import evaluate_regression, evaluate_acceptance

# Supply real physical-unit predictions only after a member trains a model.
# With target scaling, first inverse-transform predictions using prepared.scaler.
# evaluation = evaluate_regression(actual, predicted, target_unit=prepared.target_unit,
#     dataset_id="co", sample_ids=sample_ids, prediction_sample_ids=prediction_ids)
# decision = evaluate_acceptance(evaluation)  # NOT_CONFIGURED without criteria
```

Residual is actual minus predicted; positive mean bias indicates underprediction. NRMSE divides RMSE by a recorded target-range denominator. Undefined metrics are null with explanations, not perfect scores. Failed predictions and coverage are explicit. Model comparisons require identical sample identifiers, actual values, dataset, and units; raw gas RMSE values with differing units are not ranked together.

Charts and animations accept the [shared result schema](docs/experiment_schema.md). HTML is the primary interactive format and supports offline operation; PNG and Pillow GIF exports are available. Display station/date/frame limits never change evaluation samples. Curves are segmented at station, partition, and hourly gaps. Demonstration predictions, losses, and faults are explicitly synthetic and are **not** trained SmartSoft results.

`SensorSupervisor` is an incremental model-independent state machine with independent station state, optional configured residual/CUSUM/frozen/spike/drift checks, availability/timeout checks, and recovery rules. Statistical evidence yields SUSPECT; external confirmation is required for FAULT. A soft estimate is published only when appropriate target health and independently valid inputs permit it. No sensor value is fabricated. Thresholds are not scientifically validated by the demos, and final test observations never calibrate supervision.

`create_experiment` creates collision-resistant run directories under the existing model directories and records provenance, configuration, raw hashes, ordered schemas, and artifact paths. Save only applicable real artifacts: non-iterative models need no invented history; absent results create no fake checkpoints or metrics. Paths are relative and traversal-checked. Only trusted joblib artifacts may be loaded; PyTorch uses state dictionaries and `weights_only=True` loading. Synthetic persistence demos use a separate root and are excluded from ordinary discovery.

## Reproduce reports and synthetic demonstrations

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location).Path 'smart-soft-saas-backend')
.\.venv\Scripts\python.exe -m utils.time_series_reports
.\.venv\Scripts\python.exe -m utils.visualization_demo
.\.venv\Scripts\python.exe -m utils.supervision_demo
.\.venv\Scripts\python.exe -m utils.persistence_demo
.\.venv\Scripts\python.exe -m pytest -q --junitxml=.cache/foundation/final_tests.xml
.\.venv\Scripts\python.exe -m utils.foundation_report
```

Persistence demonstrations create a new synthetic run on each invocation, retaining earlier results. Time-series reports save fitted preparation objects but never massive window arrays. HTML files reuse a local Plotly bundle when exported in directory mode. MP4 is optional and requires an already installed FFmpeg; it is not mandatory.

Read [shared utilities documentation](smart-soft-saas-backend/utils/README.md), [time-series reports](datasets/reports/time_series/time_series_summary.md), and the [consolidated implementation report](datasets/reports/shared_foundation_summary.md). Raw CSVs are unchanged and their initial SHA256 digests are verified. Nothing is committed or pushed automatically. The next stage after approval is Step 10, shared frontend setup.
# CO₂ extension

CO₂ is available as a fifth pollutant with separate Full-feature and ESP32-compatible profiles. See [the CO₂ workflow](docs/co2.md), [dataset audit](datasets/reports/co2/dataset_audit.md), and `datasets/reports/co2/` for real model results, scientific figures and the executed analysis notebook. Existing CO, NOx, SO₂ and O₃ runs are preserved. Live ESP32/MQTT data remain disconnected.
## Local development and cloud demonstration

SmartSoft now supports an explicit `development` / `production` mode. Local development retains PC hardware telemetry and opt-in ESP32/DHT11 MQTT acquisition. The production Docker build excludes their navigation, live controls, API routes, transport modules and background workers. It demonstrates saved model predictions, datasets, replay, fault simulations, metrics and recorded thermal experiments without physical hardware.

See [Render deployment instructions](deployment/README.md) and the [production validation report](deployment/PRODUCTION_REPORT.md) for the architecture, commands, measured resources and manual deployment steps. Production now defaults to a low-memory mode for Render Free (512 MB), retaining all trained models and interactive predictions through station-specific reads, request-scoped model loading and serialized heavy requests. The original memory-test failure is retained as historical evidence in the report. Free services can be slower and need a wake-up wait after inactivity. No commit, push or redeployment is performed automatically.
